"""Training loops and evaluation routines for NoProp-DT and Overlapping-Window ablations.

Implements:
- `global_bp`: End-to-end backpropagation ceiling reference.
- `noprop_pure`: d_m = 0, w = 1, anchored NoProp-DT rail.
- `noprop_scratchpad_detached`: d_m > 0, w = 1 (detached scratchpad).
- `window_no_rail`: d_m > 0, w = 2, local MSE losses without NoProp noise rail.
- `hybrid_noprop`: d_m > 0, w = 2, Split-Channel State (anchored rail + free scratchpad).

Overlapping window (w = 2) gradient weighting:
Each window W_t = (t, t+1) for t = 1..T-1 runs block t on m_{t-1}.detach() and passes
an ATTACHED m_t to block t+1. To avoid double-counting internal blocks t in {2..T-1}
(which appear as the second block of W_{t-1} and the first block of W_t):
- Window W_1 = (1, 2) backpropagates L_1 + L_2.
- Window W_t = (t, t+1) for t >= 2 backpropagates L_{t+1} ONLY (since L_t was already
  backpropagated into theta_t and theta_{t-1} with weight 1.0 in W_{t-1}).
Thus every local loss L_t and every 1-hop cross-block term dL_{t+1}/dtheta_t enters
the accumulated gradient with exact weight 1.0, while dL_{t+k}/dtheta_t === 0 for k >= 2,
and peak activation memory remains O(2) before a single optimizer.step() per batch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import InductionBatch, InductionTaskGenerator
from model import HybridNoPropModel, ModelConfig

VariantName = Literal[
    "global_bp",
    "noprop_pure",
    "noprop_scratchpad_detached",
    "window_no_rail",
    "hybrid_noprop",
]

ALL_VARIANTS: Tuple[VariantName, ...] = (
    "global_bp",
    "noprop_pure",
    "noprop_scratchpad_detached",
    "window_no_rail",
    "hybrid_noprop",
)


@dataclass(frozen=True)
class VariantSpec:
    """Resolved structural and training parameters for an ablation variant."""

    name: VariantName
    window_size: int  # 0 means global end-to-end backprop; 1 or 2 for local/windowed
    d_m: int
    use_rail: bool


def get_variant_spec(variant: VariantName, d_m: int = 32) -> VariantSpec:
    """Map an ablation name to its exact (window_size, d_m, use_rail) configuration."""
    if variant == "global_bp":
        return VariantSpec(name=variant, window_size=0, d_m=d_m, use_rail=False)
    if variant == "noprop_pure":
        return VariantSpec(name=variant, window_size=1, d_m=0, use_rail=True)
    if variant == "noprop_scratchpad_detached":
        return VariantSpec(name=variant, window_size=1, d_m=d_m, use_rail=True)
    if variant == "window_no_rail":
        return VariantSpec(name=variant, window_size=2, d_m=d_m, use_rail=False)
    if variant == "hybrid_noprop":
        return VariantSpec(name=variant, window_size=2, d_m=d_m, use_rail=True)
    raise ValueError(f"Unknown variant: {variant}")


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters."""

    steps: int = 3000
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batch_size: int = 256


@dataclass
class EvalMetrics:
    """Dual evaluation snapshot (Free-Running + Teacher-Forced + Early Exit)."""

    step: int
    train_loss: float
    fr_acc: float
    fr_loss: float
    fr_early_exit: List[float]
    tf_acc: float
    tf_early_exit: List[float]
    exposure_bias_gap: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_local_loss(
    model: HybridNoPropModel,
    u_hat: torch.Tensor,
    u_y: torch.Tensor,
    t: int,
) -> torch.Tensor:
    """Compute local denoising loss L_t for block t in {1, ..., T}.

    With NoProp rail:
        L_t = (T / 2) * eta * (SNR(t) - SNR(t-1)) * E[||u_hat_t - u_y||_2^2]
    Without NoProp rail (`window_no_rail`):
        L_t = E[||u_hat_t - u_y||_2^2]
    """
    sq_l2 = (u_hat - u_y).pow(2).sum(dim=-1).mean()
    if model.cfg.use_rail:
        weight = model.schedule.loss_weight(t=t, eta=model.cfg.eta)
        return weight * sq_l2
    return sq_l2


@torch.no_grad()
def evaluate_model(
    model: HybridNoPropModel,
    eval_batch: InductionBatch,
    step: int,
    train_loss: float,
    eval_batch_size: int = 256,
    use_readout_for_ee: bool = False,
) -> EvalMetrics:
    """Evaluate Free-Running, Teacher-Forced, and Early-Exit accuracies."""
    was_training = model.training
    model.eval()

    N = eval_batch.x.shape[0]
    T = model.num_blocks

    fr_correct = 0
    fr_loss_sum = 0.0
    fr_ee_correct = [0 for _ in range(T)]

    tf_correct = 0
    tf_ee_correct = [0 for _ in range(T)]

    for start in range(0, N, eval_batch_size):
        end = min(start + eval_batch_size, N)
        xb = eval_batch.x[start:end]
        yb = eval_batch.y[start:end]

        # 1. Free-Running inference (pure noise z_0 ~ N(0, I), m_0 = 0)
        fr_out = model.forward_free_running(xb, deterministic_posterior=False)
        fr_logits = fr_out["logits"]
        assert isinstance(fr_logits, torch.Tensor)
        fr_loss_sum += F.cross_entropy(fr_logits, yb, reduction="sum").item()
        fr_correct += (fr_logits.argmax(dim=-1) == yb).sum().item()

        fr_u_hats = fr_out["u_hats"]
        assert isinstance(fr_u_hats, list)
        for t_idx, u_hat in enumerate(fr_u_hats):
            ee_logits = model.readout_head(u_hat) if use_readout_for_ee else model.decode_u_hat(u_hat)
            preds = ee_logits.argmax(dim=-1)
            fr_ee_correct[t_idx] += (preds == yb).sum().item()

        # 2. Teacher-Forced evaluation (z_{t-1} sampled from true y)
        tf_out = model.forward_teacher_forced(xb, yb, deterministic_posterior=False)
        tf_logits = tf_out["logits"]
        assert isinstance(tf_logits, torch.Tensor)
        tf_correct += (tf_logits.argmax(dim=-1) == yb).sum().item()

        tf_u_hats = tf_out["u_hats"]
        assert isinstance(tf_u_hats, list)
        for t_idx, u_hat in enumerate(tf_u_hats):
            ee_logits = model.readout_head(u_hat) if use_readout_for_ee else model.decode_u_hat(u_hat)
            preds = ee_logits.argmax(dim=-1)
            tf_ee_correct[t_idx] += (preds == yb).sum().item()

    if was_training:
        model.train()

    fr_acc = fr_correct / float(N)
    tf_acc = tf_correct / float(N)
    return EvalMetrics(
        step=step,
        train_loss=float(train_loss),
        fr_acc=fr_acc,
        fr_loss=fr_loss_sum / float(N),
        fr_early_exit=[c / float(N) for c in fr_ee_correct],
        tf_acc=tf_acc,
        tf_early_exit=[c / float(N) for c in tf_ee_correct],
        exposure_bias_gap=tf_acc - fr_acc,
    )


class NoPropTrainer:
    """Unified trainer supporting global backprop, w=1 NoProp, and w=2 overlapping windows."""

    def __init__(
        self,
        model: HybridNoPropModel,
        variant: VariantName,
        train_cfg: TrainConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.variant = variant
        self.spec = get_variant_spec(variant, d_m=model.cfg.d_m)
        self.train_cfg = train_cfg
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
        )

    @torch.no_grad()
    def _phase_a_cache_scratchpads(
        self,
        x: torch.Tensor,
        u_y: torch.Tensor,
    ) -> List[Optional[torch.Tensor]]:
        """Phase A (torch.no_grad): fast forward pass caching detached {m_0, ..., m_{T-1}}."""
        B = x.shape[0]
        T = self.model.num_blocks
        if self.model.cfg.d_m <= 0:
            return [None for _ in range(T)]

        m_curr = self.model.zero_scratchpad(B, x.device)
        m_cache: List[Optional[torch.Tensor]] = [m_curr]

        for idx in range(T - 1):
            z_prev = (
                self.model.schedule.sample_z(u_y, t=idx)
                if self.model.cfg.use_rail
                else None
            )
            _, m_next = self.model.blocks[idx](x, z_prev=z_prev, m_prev=m_curr)
            assert m_next is not None
            m_curr = m_next.detach()
            m_cache.append(m_curr)

        return m_cache

    def _step_global_bp(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Standard end-to-end backprop through all T blocks."""
        self.optimizer.zero_grad(set_to_none=True)
        out = self.model.forward_end_to_end(x)
        logits = out["logits"]
        assert isinstance(logits, torch.Tensor)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        if self.train_cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
        self.optimizer.step()
        return float(loss.item())

    def _step_window1(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Strictly decoupled block-local updates (w=1): dL_{t+1}/dtheta_t === 0."""
        self.optimizer.zero_grad(set_to_none=True)
        u_y = self.model.get_target_embeddings(y)
        T = self.model.num_blocks

        # Phase A: cache detached scratchpads {m_0, ..., m_{T-1}}
        m_cache = self._phase_a_cache_scratchpads(x, u_y)

        # Phase B: independent per-block forward + backward
        total_loss = 0.0
        last_u_hat: Optional[torch.Tensor] = None
        for idx in range(T):
            z_prev = (
                self.model.schedule.sample_z(u_y, t=idx)
                if self.model.cfg.use_rail
                else None
            )
            m_prev = m_cache[idx]
            if m_prev is not None:
                m_prev = m_prev.detach()
            u_hat, _ = self.model.blocks[idx](x, z_prev=z_prev, m_prev=m_prev)
            loss_t = compute_local_loss(self.model, u_hat, u_y, t=idx + 1)
            loss_t.backward()
            total_loss += float(loss_t.item())
            last_u_hat = u_hat

        # Final linear readout head supervision
        if self.model.cfg.use_rail:
            z_T = self.model.schedule.sample_z(u_y, t=T)
            ce_loss = F.cross_entropy(self.model.readout_head(z_T), y)
        else:
            assert last_u_hat is not None
            ce_loss = F.cross_entropy(self.model.readout_head(last_u_hat.detach()), y)
        ce_loss.backward()
        total_loss += float(ce_loss.item())

        if self.train_cfg.grad_clip > 0:
            self._clip_gradients_locally()
        self.optimizer.step()
        return total_loss

    def _clip_gradients_locally(self) -> None:
        """Clip gradient norms independently per block to preserve strict block locality."""
        for block in self.model.blocks:
            nn.utils.clip_grad_norm_(block.parameters(), self.train_cfg.grad_clip)
        nn.utils.clip_grad_norm_(self.model.readout_head.parameters(), self.train_cfg.grad_clip)

    def _step_window2(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Overlapping-window updates (w=2): pairs (t, t+1) with exact non-double-counted losses."""
        T = self.model.num_blocks
        if T == 1:
            return self._step_window1(x, y)

        self.optimizer.zero_grad(set_to_none=True)
        u_y = self.model.get_target_embeddings(y)

        # Phase A: fast no-grad forward pass caching detached {m_0, ..., m_{T-1}}
        m_cache = self._phase_a_cache_scratchpads(x, u_y)

        # Phase B: pairwise updates for windows W_1=(1,2), ..., W_{T-1}=(T-1, T)
        total_loss = 0.0
        last_u_hat_T: Optional[torch.Tensor] = None

        for idx in range(T - 1):
            t1 = idx + 1  # 1-indexed first block in window
            t2 = idx + 2  # 1-indexed second block in window

            # Freshly noised rail states for block t1 and block t2
            z_prev_1 = (
                self.model.schedule.sample_z(u_y, t=idx)
                if self.model.cfg.use_rail
                else None
            )
            z_prev_2 = (
                self.model.schedule.sample_z(u_y, t=idx + 1)
                if self.model.cfg.use_rail
                else None
            )

            # Input m_{t1 - 1} is strictly DETACHED (blocks gradients from >= 2 hops away)
            m_prev = m_cache[idx]
            if m_prev is not None:
                m_prev = m_prev.detach()

            # Block t1 produces attached scratchpad m_{t1}
            u_hat_1, m_mid = self.model.blocks[idx](x, z_prev=z_prev_1, m_prev=m_prev)

            # Block t2 consumes attached m_{t1} -> backprop reaches block t1 ONLY via m_{t1}
            u_hat_2, _ = self.model.blocks[idx + 1](x, z_prev=z_prev_2, m_prev=m_mid)

            loss_2 = compute_local_loss(self.model, u_hat_2, u_y, t=t2)
            if idx == 0:
                # Block 1 only appears in window W_1; include its direct loss L_1 once.
                loss_1 = compute_local_loss(self.model, u_hat_1, u_y, t=t1)
                win_loss = loss_1 + loss_2
            else:
                # Internal block t1's own loss L_{t1} was already backpropagated in W_{t1-1}.
                win_loss = loss_2

            # Backward frees this 2-block autograd graph immediately; grads accumulate.
            win_loss.backward()
            total_loss += float(win_loss.item())

            if idx == T - 2:
                last_u_hat_T = u_hat_2

        # Final linear readout head supervision (does not leak extra multi-hop grads)
        if self.model.cfg.use_rail:
            z_T = self.model.schedule.sample_z(u_y, t=T)
            ce_loss = F.cross_entropy(self.model.readout_head(z_T), y)
        else:
            assert last_u_hat_T is not None
            ce_loss = F.cross_entropy(self.model.readout_head(last_u_hat_T.detach()), y)
        ce_loss.backward()
        total_loss += float(ce_loss.item())

        if self.train_cfg.grad_clip > 0:
            self._clip_gradients_locally()
        self.optimizer.step()
        return total_loss

    def train_step(self, batch: InductionBatch) -> float:
        """Execute one optimization step according to the active variant."""
        self.model.train()
        x = batch.x.to(self.device)
        y = batch.y.to(self.device)
        if self.spec.window_size == 0:
            return self._step_global_bp(x, y)
        if self.spec.window_size == 1:
            return self._step_window1(x, y)
        if self.spec.window_size == 2:
            return self._step_window2(x, y)
        raise ValueError(f"Unsupported window_size: {self.spec.window_size}")

    def train(
        self,
        task_gen: InductionTaskGenerator,
        eval_batch: InductionBatch,
        verbose: bool = True,
    ) -> Dict[str, object]:
        """Run full training loop with periodic dual evaluation, VRAM and timing logs."""
        history: List[Dict[str, object]] = []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        use_readout_for_ee = self.variant == "global_bp"

        # Initial evaluation before any gradient step (step 0)
        init_metrics = evaluate_model(
            self.model,
            eval_batch,
            step=0,
            train_loss=float("nan"),
            eval_batch_size=self.train_cfg.eval_batch_size,
            use_readout_for_ee=use_readout_for_ee,
        )
        history.append(init_metrics.to_dict())

        step_times_ms: List[float] = []
        running_loss = 0.0
        running_count = 0

        for step in range(1, self.train_cfg.steps + 1):
            batch = task_gen.sample_batch(self.train_cfg.batch_size, device=self.device)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            loss_val = self.train_step(batch)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)

            running_loss += loss_val
            running_count += 1

            if step % self.train_cfg.eval_every == 0 or step == self.train_cfg.steps:
                avg_loss = running_loss / max(1, running_count)
                running_loss = 0.0
                running_count = 0

                metrics = evaluate_model(
                    self.model,
                    eval_batch,
                    step=step,
                    train_loss=avg_loss,
                    eval_batch_size=self.train_cfg.eval_batch_size,
                    use_readout_for_ee=use_readout_for_ee,
                )
                history.append(metrics.to_dict())
                if verbose:
                    ee_str = ", ".join(f"{a:.2f}" for a in metrics.fr_early_exit)
                    print(
                        f"[{self.variant:26s} | dm={self.model.cfg.d_m:2d}] "
                        f"step {step:4d}/{self.train_cfg.steps} | "
                        f"loss={avg_loss:.3f} | "
                        f"FR={metrics.fr_acc:.3f} | TF={metrics.tf_acc:.3f} | "
                        f"gap={metrics.exposure_bias_gap:+.3f} | "
                        f"EE_FR=[{ee_str}]",
                        flush=True,
                    )

        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )
        avg_ms_per_step = sum(step_times_ms) / max(1, len(step_times_ms))

        return {
            "variant": self.variant,
            "model_config": asdict(self.model.cfg),
            "train_config": asdict(self.train_cfg),
            "history": history,
            "final_metrics": history[-1],
            "peak_vram_mb": peak_vram_mb,
            "ms_per_step": avg_ms_per_step,
        }


def build_model_for_variant(
    variant: VariantName,
    *,
    vocab_size: int = 32,
    seq_len: int = 32,
    num_blocks: int = 4,
    d_model: int = 64,
    n_heads: int = 4,
    mlp_ratio: int = 2,
    d_m: int = 32,
    embed_type: Literal["onehot", "orthogonal"] = "onehot",
    eta: float = 0.1,
) -> HybridNoPropModel:
    """Instantiate a HybridNoPropModel configured for a specific ablation variant."""
    spec = get_variant_spec(variant, d_m=d_m)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        num_blocks=num_blocks,
        d_model=d_model,
        n_heads=n_heads,
        mlp_ratio=mlp_ratio,
        d_m=spec.d_m,
        use_rail=spec.use_rail,
        embed_type=embed_type,
        eta=eta,
    )
    return HybridNoPropModel(cfg)
