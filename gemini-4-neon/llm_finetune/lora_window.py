"""Pure-PyTorch LoRA injection + Overlapping-Window (w=2) Logit-Lens Fine-Tuning for HF LLMs.

Works natively with Qwen2 / Qwen2.5 / Llama / SmolLM2 / Mistral decoder architectures:
    embed_tokens -> layers[0 .. T-1] -> norm -> lm_head

Key mechanisms:
1. Base weights are frozen; lightweight LoRA adapters (rank r) are injected into attention
   projections (q_proj, k_proj, v_proj, o_proj) of every layer t in {0, ..., T-1}.
2. Phase A (`torch.no_grad()`): caches ONLY detached layer-boundary hidden states h_0..h_{T-1}
   (optionally offloaded to CPU for near-zero cache VRAM).
3. Phase B (Overlapping windows of width w=2):
   For each consecutive pair (t, t+1):
     - Layer t runs on detached h_t -> produces ATTACHED h_{t+1}.
     - Layer t+1 runs on attached h_{t+1} -> produces h_{t+2}.
     - Logit-Lens local loss on lm_head(norm(h_{t+2})), weighted by our NoProp-DT
       CosineNoiseSchedule delta_SNR depth ramp (gently downweighting early layers so
       Logit Lens never distorts pre-trained syntax, while putting full weight on deep layers).
     - `.backward()` immediately frees the 2-layer autograd graph -> O(2) activation VRAM!
   Strictly guarantees grad_{LoRA_t}(L_{t+1}) != 0 and grad_{LoRA_t}(L_{t+k}) === 0 for k >= 2.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint as grad_checkpoint

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import CosineNoiseSchedule

LLMMode = Literal["global_bp_lora", "global_bp_ckpt_lora", "local_w1_lora", "window_w2_lora", "streaming_w2_lora"]


class ResidualTunedLens(nn.Module):
    """Lightweight low-rank residual Tuned Lens (Belrose et al., 2023) for intermediate layers.

    Maps hidden state h_t -> h_t + B(A(h_t)) before the frozen final norm + lm_head.
    Zero-initialized on B so step 0 equals the exact identity Logit Lens; discarded at inference!
    """

    def __init__(self, hidden_size: int, rank: int = 32, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(rank, hidden_size, bias=True, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.down(h))


class LoRALinear(nn.Module):
    """Drop-in pure-PyTorch LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / float(rank)
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + delta


def inject_lora_into_llm(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> List[List[nn.Parameter]]:
    """Freeze entire LLM and inject LoRA adapters into every decoder layer.

    Returns:
        layer_lora_params: list of length T where entry t lists all trainable LoRA
                           parameters belonging strictly to decoder layer t.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    layers = model.model.layers  # type: ignore[attr-defined]
    layer_lora_params: List[List[nn.Parameter]] = []

    for layer in layers:
        params_t: List[nn.Parameter] = []
        attn = layer.self_attn
        for name in target_modules:
            if hasattr(attn, name):
                orig = getattr(attn, name)
                if isinstance(orig, nn.Linear):
                    wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
                    setattr(attn, name, wrapped)
                    params_t.extend([wrapped.lora_A, wrapped.lora_B])
        layer_lora_params.append(params_t)

    return layer_lora_params


def _run_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Call a HuggingFace Qwen2/Llama/SmolLM2 decoder layer cleanly (supports tensor or tuple return)."""
    out = layer(
        hidden_states,
        attention_mask=None,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
    )
    if isinstance(out, tuple):
        return out[0]
    return out


def _masked_shifted_ce(
    norm: nn.Module,
    lm_head: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 128,
    lens: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Reference shifted Cross-Entropy (differentiable tensor return, used for eval/testing)."""
    shift_h = hidden_states[:, :-1, :].contiguous()   # [B, L-1, D]
    shift_y = labels[:, 1:].contiguous()              # [B, L-1]

    flat_h = shift_h.view(-1, shift_h.shape[-1])
    flat_y = shift_y.view(-1)
    valid_mask = flat_y != -100
    if not valid_mask.any():
        return hidden_states.sum() * 0.0

    sel_h = flat_h[valid_mask]
    sel_y = flat_y[valid_mask]
    n_valid = sel_y.shape[0]

    total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_in = lens(sel_h[start:end]) if lens is not None else sel_h[start:end]
        logits_chunk = lm_head(norm(h_in)).float()
        chunk_loss = F.cross_entropy(logits_chunk, sel_y[start:end], reduction="sum")
        total_loss = total_loss + chunk_loss

    return total_loss / float(n_valid)


def _chunked_ce_and_backward(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    norm: nn.Module,
    lm_head: nn.Module,
    loss_weight: float = 1.0,
    chunk_size: int = 128,
    lens: Optional[nn.Module] = None,
    label_smoothing: float = 0.0,
    token_weights: Optional[torch.Tensor] = None,
    return_p_true: bool = False,
) -> Tuple[float, Optional[torch.Tensor]] | float:
    """Exact mathematically equivalent chunked Cross-Entropy + backward with O(chunk_size * V) VRAM.

    Supports:
      - `label_smoothing`: NoProp depth-tempered smoothing eps_t = eps_max * (1 - alpha_bar_t).
      - `token_weights`: Depth-Boosting focal weights [n_valid] computed from prior window's p_true.
      - Always returns the UNWEIGHTED exact NLL for honest logging (plus optional p_true [n_valid]).
    """
    B, L, D = hidden_states.shape
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_mask = shift_y != -100
    if not valid_mask.any():
        return (0.0, None) if return_p_true else 0.0

    with torch.no_grad():
        flat_h_det = hidden_states[:, :-1, :].detach().contiguous().view(-1, D)
        sel_h_det = flat_h_det[valid_mask]
    sel_y = shift_y[valid_mask]
    n_valid = int(sel_y.shape[0])
    scale = float(loss_weight) / float(n_valid)

    grad_sel = torch.empty_like(sel_h_det)
    p_true_out = torch.empty(n_valid, device=hidden_states.device, dtype=torch.float32) if return_p_true else None
    loss_sum = 0.0

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_c = sel_h_det[start:end].detach().requires_grad_(True)
        h_mapped = lens(h_c) if lens is not None else h_c
        logits_c = lm_head(norm(h_mapped)).float()
        y_c = sel_y[start:end]

        with torch.no_grad():
            nll_c = F.cross_entropy(logits_c, y_c, reduction="sum")
            loss_sum += float(nll_c.item())
            if p_true_out is not None:
                log_p = F.log_softmax(logits_c, dim=-1)
                p_true_out[start:end] = log_p.gather(-1, y_c.unsqueeze(-1)).squeeze(-1).exp()

        if token_weights is not None:
            ce_vec = F.cross_entropy(logits_c, y_c, reduction="none", label_smoothing=label_smoothing)
            ce_obj = (ce_vec * token_weights[start:end]).sum()
        else:
            ce_obj = F.cross_entropy(logits_c, y_c, reduction="sum", label_smoothing=label_smoothing)

        (ce_obj * scale).backward()
        assert h_c.grad is not None
        grad_sel[start:end] = h_c.grad.detach()
        del logits_c, ce_obj, h_mapped, h_c

    grad_shift = torch.zeros(B, L - 1, D, device=hidden_states.device, dtype=hidden_states.dtype)
    grad_shift.view(-1, D)[valid_mask] = grad_sel.to(hidden_states.dtype)
    grad_full = torch.zeros_like(hidden_states)
    grad_full[:, :-1, :] = grad_shift
    del grad_shift, grad_sel, sel_h_det, flat_h_det

    hidden_states.backward(grad_full)
    val = loss_sum / float(n_valid)
    return (val, p_true_out) if return_p_true else val


def _sampled_ce_and_backward(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    norm: nn.Module,
    lm_head: nn.Module,
    loss_weight: float = 1.0,
    num_negatives: int = 1024,
    chunk_size: int = 1024,
    lens: Optional[nn.Module] = None,
    label_smoothing: float = 0.0,
    token_weights: Optional[torch.Tensor] = None,
    return_p_true: bool = False,
) -> Tuple[float, Optional[torch.Tensor]] | float:
    """Fast Sampled-Softmax CE + backward for intermediate local windows (100x faster than 152k lm_head).

    Supports NoProp depth-tempered `label_smoothing` and Depth-Boosting `token_weights` [n_valid].
    Returns unweighted sampled CE (plus optional detached `p_true` [n_valid] for the next window).
    """
    B, L, D = hidden_states.shape
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_mask = shift_y != -100
    if not valid_mask.any():
        return (0.0, None) if return_p_true else 0.0

    sel_y = shift_y[valid_mask]
    n_valid = int(sel_y.shape[0])
    vocab_size = int(lm_head.weight.shape[0])  # type: ignore[union-attr]

    # Unique positive targets in this batch + deduplicated random negatives
    pos_ids, inv_targets = torch.unique(sel_y, return_inverse=True)
    n_neg = max(128, num_negatives - int(pos_ids.numel()))
    neg_raw = torch.randint(0, vocab_size, (n_neg,), device=hidden_states.device)
    neg_ids = neg_raw[~torch.isin(neg_raw, pos_ids)]
    cand_ids = torch.cat([pos_ids, neg_ids], dim=0)
    w_sub = lm_head.weight[cand_ids]  # type: ignore[index]  # [C, D], frozen
    b_sub = lm_head.bias[cand_ids] if getattr(lm_head, "bias", None) is not None else None  # type: ignore[index]

    with torch.no_grad():
        flat_h_det = hidden_states[:, :-1, :].detach().contiguous().view(-1, D)
        sel_h_det = flat_h_det[valid_mask]

    scale = float(loss_weight) / float(n_valid)
    grad_sel = torch.empty_like(sel_h_det)
    p_true_out = torch.empty(n_valid, device=hidden_states.device, dtype=torch.float32) if return_p_true else None
    loss_sum = 0.0

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_c = sel_h_det[start:end].detach().requires_grad_(True)
        h_mapped = lens(h_c) if lens is not None else h_c
        logits_c = F.linear(norm(h_mapped), w_sub, b_sub).float()
        t_c = inv_targets[start:end]

        with torch.no_grad():
            nll_c = F.cross_entropy(logits_c, t_c, reduction="sum")
            loss_sum += float(nll_c.item())
            if p_true_out is not None:
                log_p = F.log_softmax(logits_c, dim=-1)
                p_true_out[start:end] = log_p.gather(-1, t_c.unsqueeze(-1)).squeeze(-1).exp()

        if token_weights is not None:
            ce_vec = F.cross_entropy(logits_c, t_c, reduction="none", label_smoothing=label_smoothing)
            ce_obj = (ce_vec * token_weights[start:end]).sum()
        else:
            ce_obj = F.cross_entropy(logits_c, t_c, reduction="sum", label_smoothing=label_smoothing)

        (ce_obj * scale).backward()
        assert h_c.grad is not None
        grad_sel[start:end] = h_c.grad.detach()
        del logits_c, ce_obj, h_mapped, h_c

    grad_shift = torch.zeros(B, L - 1, D, device=hidden_states.device, dtype=hidden_states.dtype)
    grad_shift.view(-1, D)[valid_mask] = grad_sel.to(hidden_states.dtype)
    grad_full = torch.zeros_like(hidden_states)
    grad_full[:, :-1, :] = grad_shift
    del grad_shift, grad_sel, sel_h_det, flat_h_det, w_sub

    hidden_states.backward(grad_full)
    val = loss_sum / float(n_valid)
    return (val, p_true_out) if return_p_true else val


def _chunked_ce_and_td_kl_backward(
    h_out: torch.Tensor,
    h_mid: torch.Tensor,
    labels: torch.Tensor,
    norm: nn.Module,
    lm_head: nn.Module,
    lens_out: Optional[nn.Module],
    lens_mid: Optional[nn.Module],
    kl_weight: float = 0.0,
    kl_temp: float = 2.0,
    dpo_weight: float = 0.0,
    dpo_beta: float = 0.5,
    chunk_size: int = 128,
) -> float:
    """Exact full-vocab chunked CE on h_out + optional Depth-DPO margin loss + optional Depth-TD KL on h_mid.

    - Depth-DPO: -alpha * log sigmoid(beta * [Delta_{t+1}(y, y_hard) - sg(Delta_t(y, y_hard))])
      where y_hard = argmax_{v != y} logit_t(v) is layer t's worst confuser (partition Z cancels!).
    - Depth-TD KL: lambda * tau^2 * KL(sg[q_{t+1}^(tau)] || q_t^(tau)) on h_mid.
    Uses a single backward pass (zero retain_graph, O(chunk_size * V) peak VRAM).
    """
    B, L, D = h_out.shape
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_mask = shift_y != -100
    if not valid_mask.any():
        return 0.0

    with torch.no_grad():
        sel_out_det = h_out[:, :-1, :].detach().contiguous().view(-1, D)[valid_mask]
        sel_mid_det = h_mid[:, :-1, :].detach().contiguous().view(-1, D)[valid_mask]
    sel_y = shift_y[valid_mask]
    n_valid = int(sel_y.shape[0])
    ce_scale = 1.0 / float(n_valid)
    kl_scale = (float(kl_weight) * float(kl_temp * kl_temp)) / float(n_valid)
    use_kl = kl_weight > 0.0
    use_dpo = dpo_weight > 0.0

    grad_sel_out = torch.empty_like(sel_out_det)
    grad_sel_mid = torch.empty_like(sel_mid_det) if use_kl else None
    loss_sum = 0.0

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        y_c = sel_y[start:end]

        # 0. Reference logits from layer t (h_mid) for Depth-DPO hard-confuser mining
        y_hard: Optional[torch.Tensor] = None
        delta_ref: Optional[torch.Tensor] = None
        if use_dpo:
            with torch.no_grad():
                hm_ref = sel_mid_det[start:end]
                hm_ref_map = lens_mid(hm_ref) if lens_mid is not None else hm_ref
                logits_ref = lm_head(norm(hm_ref_map)).float()
                masked_ref = logits_ref.clone()
                masked_ref.scatter_(-1, y_c.unsqueeze(-1), float("-inf"))
                y_hard = masked_ref.argmax(dim=-1)
                delta_ref = (
                    logits_ref.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
                    - logits_ref.gather(-1, y_hard.unsqueeze(-1)).squeeze(-1)
                ).clamp(min=-6.0, max=4.0)
                del logits_ref, masked_ref, hm_ref_map

        # 1. Layer t+1 (h_out): exact full-vocab CE + optional Depth-DPO
        ho_c = sel_out_det[start:end].detach().requires_grad_(True)
        ho_map = lens_out(ho_c) if lens_out is not None else ho_c
        logits_out = lm_head(norm(ho_map)).float()
        ce_c = F.cross_entropy(logits_out, y_c, reduction="sum")
        loss_sum += float(ce_c.detach().item())

        obj_out = ce_c
        if use_dpo and y_hard is not None and delta_ref is not None:
            delta_out = (
                logits_out.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
                - logits_out.gather(-1, y_hard.unsqueeze(-1)).squeeze(-1)
            )
            dpo_c = (-F.logsigmoid(dpo_beta * (delta_out - delta_ref))).sum()
            obj_out = obj_out + float(dpo_weight) * dpo_c

        (obj_out * ce_scale).backward()
        assert ho_c.grad is not None
        grad_sel_out[start:end] = ho_c.grad.detach()

        p_teacher: Optional[torch.Tensor] = None
        if use_kl:
            with torch.no_grad():
                p_teacher = F.softmax(logits_out.detach() / kl_temp, dim=-1)
        del logits_out, ce_c, obj_out, ho_map, ho_c

        # 2. Optional Layer t (h_mid) Depth-TD KL backup toward sg[q_{t+1}^{(tau)}]
        if use_kl and p_teacher is not None and grad_sel_mid is not None:
            hm_c = sel_mid_det[start:end].detach().requires_grad_(True)
            hm_map = lens_mid(hm_c) if lens_mid is not None else hm_c
            logits_mid = lm_head(norm(hm_map)).float()
            log_q_mid = F.log_softmax(logits_mid / kl_temp, dim=-1)
            kl_c = F.kl_div(log_q_mid, p_teacher, reduction="sum")
            (kl_c * kl_scale).backward()
            assert hm_c.grad is not None
            grad_sel_mid[start:end] = hm_c.grad.detach()
            del logits_mid, log_q_mid, kl_c, p_teacher, hm_map, hm_c

    grad_shift_out = torch.zeros(B, L - 1, D, device=h_out.device, dtype=h_out.dtype)
    grad_shift_out.view(-1, D)[valid_mask] = grad_sel_out.to(h_out.dtype)
    grad_full_out = torch.zeros_like(h_out)
    grad_full_out[:, :-1, :] = grad_shift_out
    del grad_shift_out, grad_sel_out, sel_out_det

    if use_kl and grad_sel_mid is not None:
        grad_shift_mid = torch.zeros(B, L - 1, D, device=h_mid.device, dtype=h_mid.dtype)
        grad_shift_mid.view(-1, D)[valid_mask] = grad_sel_mid.to(h_mid.dtype)
        grad_full_mid = torch.zeros_like(h_mid)
        grad_full_mid[:, :-1, :] = grad_shift_mid
        del grad_shift_mid, grad_sel_mid, sel_mid_det
        torch.autograd.backward([h_out, h_mid], [grad_full_out, grad_full_mid])
    else:
        del sel_mid_det
        h_out.backward(grad_full_out)

    return loss_sum / float(n_valid)


def _sampled_ce_and_td_kl_backward(
    h_out: torch.Tensor,
    h_mid: torch.Tensor,
    labels: torch.Tensor,
    norm: nn.Module,
    lm_head: nn.Module,
    lens_out: Optional[nn.Module],
    lens_mid: Optional[nn.Module],
    kl_weight: float = 0.0,
    kl_temp: float = 2.0,
    dpo_weight: float = 0.0,
    dpo_beta: float = 0.5,
    num_negatives: int = 1024,
    chunk_size: int = 1024,
) -> float:
    """Fast Sampled-Softmax CE on h_out + optional Depth-DPO + optional Depth-TD KL on h_mid.

    Both layers project onto the exact same [C, D] shortlist W_sub (batch positives + deduplicated
    random negatives), so hard-confuser mining y_hard includes all real task alternatives!
    """
    B, L, D = h_out.shape
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_mask = shift_y != -100
    if not valid_mask.any():
        return 0.0

    sel_y = shift_y[valid_mask]
    n_valid = int(sel_y.shape[0])
    vocab_size = int(lm_head.weight.shape[0])  # type: ignore[union-attr]

    pos_ids, inv_targets = torch.unique(sel_y, return_inverse=True)
    n_neg = max(128, num_negatives - int(pos_ids.numel()))
    neg_raw = torch.randint(0, vocab_size, (n_neg,), device=h_out.device)
    neg_ids = neg_raw[~torch.isin(neg_raw, pos_ids)]
    cand_ids = torch.cat([pos_ids, neg_ids], dim=0)
    w_sub = lm_head.weight[cand_ids]  # type: ignore[index]
    b_sub = lm_head.bias[cand_ids] if getattr(lm_head, "bias", None) is not None else None  # type: ignore[index]

    with torch.no_grad():
        sel_out_det = h_out[:, :-1, :].detach().contiguous().view(-1, D)[valid_mask]
        sel_mid_det = h_mid[:, :-1, :].detach().contiguous().view(-1, D)[valid_mask]

    ce_scale = 1.0 / float(n_valid)
    kl_scale = (float(kl_weight) * float(kl_temp * kl_temp)) / float(n_valid)
    use_kl = kl_weight > 0.0
    use_dpo = dpo_weight > 0.0

    grad_sel_out = torch.empty_like(sel_out_det)
    grad_sel_mid = torch.empty_like(sel_mid_det) if use_kl else None
    loss_sum = 0.0

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        t_c = inv_targets[start:end]

        # 0. Reference shortlist logits from layer t (h_mid) for Depth-DPO hard-confuser mining
        y_hard: Optional[torch.Tensor] = None
        delta_ref: Optional[torch.Tensor] = None
        if use_dpo:
            with torch.no_grad():
                hm_ref = sel_mid_det[start:end]
                hm_ref_map = lens_mid(hm_ref) if lens_mid is not None else hm_ref
                logits_ref = F.linear(norm(hm_ref_map), w_sub, b_sub).float()
                masked_ref = logits_ref.clone()
                masked_ref.scatter_(-1, t_c.unsqueeze(-1), float("-inf"))
                y_hard = masked_ref.argmax(dim=-1)
                delta_ref = (
                    logits_ref.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                    - logits_ref.gather(-1, y_hard.unsqueeze(-1)).squeeze(-1)
                ).clamp(min=-6.0, max=4.0)
                del logits_ref, masked_ref, hm_ref_map

        # 1. Layer t+1 (h_out): Sampled-Softmax CE + optional Depth-DPO
        ho_c = sel_out_det[start:end].detach().requires_grad_(True)
        ho_map = lens_out(ho_c) if lens_out is not None else ho_c
        logits_out = F.linear(norm(ho_map), w_sub, b_sub).float()
        ce_c = F.cross_entropy(logits_out, t_c, reduction="sum")
        loss_sum += float(ce_c.detach().item())

        obj_out = ce_c
        if use_dpo and y_hard is not None and delta_ref is not None:
            delta_out = (
                logits_out.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                - logits_out.gather(-1, y_hard.unsqueeze(-1)).squeeze(-1)
            )
            dpo_c = (-F.logsigmoid(dpo_beta * (delta_out - delta_ref))).sum()
            obj_out = obj_out + float(dpo_weight) * dpo_c

        (obj_out * ce_scale).backward()
        assert ho_c.grad is not None
        grad_sel_out[start:end] = ho_c.grad.detach()

        p_teacher: Optional[torch.Tensor] = None
        if use_kl:
            with torch.no_grad():
                p_teacher = F.softmax(logits_out.detach() / kl_temp, dim=-1)
        del logits_out, ce_c, obj_out, ho_map, ho_c

        # 2. Optional Layer t (h_mid) Depth-TD KL backup on identical shortlist W_sub
        if use_kl and p_teacher is not None and grad_sel_mid is not None:
            hm_c = sel_mid_det[start:end].detach().requires_grad_(True)
            hm_map = lens_mid(hm_c) if lens_mid is not None else hm_c
            logits_mid = F.linear(norm(hm_map), w_sub, b_sub).float()
            log_q_mid = F.log_softmax(logits_mid / kl_temp, dim=-1)
            kl_c = F.kl_div(log_q_mid, p_teacher, reduction="sum")
            (kl_c * kl_scale).backward()
            assert hm_c.grad is not None
            grad_sel_mid[start:end] = hm_c.grad.detach()
            del logits_mid, log_q_mid, kl_c, p_teacher, hm_map, hm_c

    grad_shift_out = torch.zeros(B, L - 1, D, device=h_out.device, dtype=h_out.dtype)
    grad_shift_out.view(-1, D)[valid_mask] = grad_sel_out.to(h_out.dtype)
    grad_full_out = torch.zeros_like(h_out)
    grad_full_out[:, :-1, :] = grad_shift_out
    del grad_shift_out, grad_sel_out, sel_out_det, w_sub

    if use_kl and grad_sel_mid is not None:
        grad_shift_mid = torch.zeros(B, L - 1, D, device=h_mid.device, dtype=h_mid.dtype)
        grad_shift_mid.view(-1, D)[valid_mask] = grad_sel_mid.to(h_mid.dtype)
        grad_full_mid = torch.zeros_like(h_mid)
        grad_full_mid[:, :-1, :] = grad_shift_mid
        del grad_shift_mid, grad_sel_mid, sel_mid_det
        torch.autograd.backward([h_out, h_mid], [grad_full_out, grad_full_mid])
    else:
        del sel_mid_det
        h_out.backward(grad_full_out)

    return loss_sum / float(n_valid)


class OverlappingWindowLLMTrainer:
    """Trainer supporting Global BP LoRA, Global BP + Grad-Checkpoint LoRA, Local w=1, and Overlapping w=2 LoRA."""

    def __init__(
        self,
        model: nn.Module,
        layer_lora_params: List[List[nn.Parameter]],
        mode: LLMMode,
        lr: float = 4e-4,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
        offload_cache: bool = False,
        logit_chunk_size: int = 128,
        use_tuned_lens: bool = True,
        lens_rank: int = 32,
        lr_ramp_power: float = 0.5,
        sampled_negatives: int = 1024,
        depth_smoothing_max: float = 0.0,
        boost_gamma: float = 0.0,
        boost_floor: float = 0.25,
        td_kl_weight: float = 0.0,
        td_kl_temp: float = 2.0,
        dpo_weight: float = 0.0,
        dpo_beta: float = 0.5,
    ) -> None:
        self.model = model
        self.layer_lora_params = layer_lora_params
        self.mode = mode
        self.grad_clip = grad_clip
        self.offload_cache = offload_cache
        self.logit_chunk_size = logit_chunk_size
        self.sampled_negatives = sampled_negatives
        self.depth_smoothing_max = depth_smoothing_max
        self.boost_gamma = boost_gamma
        self.boost_floor = boost_floor
        self.td_kl_weight = td_kl_weight
        self.td_kl_temp = td_kl_temp
        self.dpo_weight = dpo_weight
        self.dpo_beta = dpo_beta
        self._step_idx = 0

        self.num_layers = len(model.model.layers)  # type: ignore[attr-defined]
        first_p = next(model.parameters())
        device = first_p.device
        dtype = first_p.dtype
        hidden_size = int(model.config.hidden_size)  # type: ignore[attr-defined]

        # NoProp-DT CosineNoiseSchedule delta_SNR depth ramp across all T layers.
        # CRITICAL: Because AdamW is scale-invariant on loss magnitude, we apply the ramp
        # directly to each layer's AdamW learning rate instead of only multiplying the loss!
        schedule = CosineNoiseSchedule(
            num_blocks=self.num_layers,
            alpha_bar_min=0.005,
            alpha_bar_max=0.97,
        ).to(device)
        raw_w = schedule.delta_snr.float()
        norm_ramp = (raw_w / raw_w[-1]).clamp(min=1e-4).pow(lr_ramp_power).detach().cpu().tolist()
        self.layer_lr_multipliers: List[float] = [float(x) for x in norm_ramp]
        # NoProp-Tempered label smoothing schedule: eps_t = eps_max * (1 - alpha_bar_{t+1}), exact 0.0 at final layer!
        alpha_bars = schedule.alpha_bar[1:].float().detach().cpu().tolist()
        self.layer_label_smoothing: List[float] = [
            0.0 if idx == self.num_layers - 1 else float(depth_smoothing_max * (1.0 - a_t))
            for idx, a_t in enumerate(alpha_bars)
        ]

        # Optional Residual Tuned Lens on intermediate layers 0..T-2 (final layer T-1 ALWAYS uses pure frozen lm_head)
        self.tuned_lenses: Optional[nn.ModuleList] = None
        param_groups: List[Dict[str, object]] = []

        is_local = mode in ("local_w1_lora", "window_w2_lora", "streaming_w2_lora")
        if is_local:
            for idx, group in enumerate(layer_lora_params):
                if group:
                    param_groups.append(
                        {"params": group, "lr": lr * self.layer_lr_multipliers[idx], "weight_decay": weight_decay}
                    )
            if use_tuned_lens:
                self.tuned_lenses = nn.ModuleList(
                    [
                        ResidualTunedLens(hidden_size, rank=lens_rank, device=device, dtype=dtype)
                        for _ in range(self.num_layers - 1)
                    ]
                )
                lens_params = list(self.tuned_lenses.parameters())
                param_groups.append({"params": lens_params, "lr": lr * 3.0, "weight_decay": 0.0})
        else:
            all_trainable = [p for group in layer_lora_params for p in group]
            param_groups.append({"params": all_trainable, "lr": lr, "weight_decay": weight_decay})

        self.optimizer = torch.optim.AdamW(param_groups)

    def _compute_rotary(self, h0: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        L = h0.shape[1]
        pos_ids = torch.arange(L, device=h0.device).unsqueeze(0)
        pos_emb = self.model.model.rotary_emb(h0, pos_ids)  # type: ignore[attr-defined]
        return pos_ids, pos_emb

    @torch.no_grad()
    def _phase_a_cache(
        self,
        input_ids: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Phase A (no_grad): cache detached layer inputs [h_0, h_1, ..., h_{T-1}]."""
        h = self.model.model.embed_tokens(input_ids)  # type: ignore[attr-defined]
        pos_ids, pos_emb = self._compute_rotary(h)
        layers = self.model.model.layers  # type: ignore[attr-defined]

        cache: List[torch.Tensor] = [h.detach().cpu() if self.offload_cache else h.detach()]
        for idx in range(self.num_layers - 1):
            h = _run_decoder_layer(layers[idx], h, pos_emb, pos_ids)
            cache.append(h.detach().cpu() if self.offload_cache else h.detach())
        return cache, pos_ids, pos_emb

    def _clip_locally(self) -> None:
        if self.grad_clip <= 0:
            return
        for group in self.layer_lora_params:
            if group:
                nn.utils.clip_grad_norm_(group, self.grad_clip)
        if self.tuned_lenses is not None:
            for lens in self.tuned_lenses:
                nn.utils.clip_grad_norm_(lens.parameters(), self.grad_clip)

    def _get_lens(self, layer_idx: int) -> Optional[nn.Module]:
        """Return Tuned Lens for intermediate layer `layer_idx < T-1`, or None for final layer `T-1`."""
        if self.tuned_lenses is not None and layer_idx < self.num_layers - 1:
            return self.tuned_lenses[layer_idx]
        return None

    def train_step(self, input_ids: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
        """Execute one LoRA fine-tuning step and return final-layer CE loss."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        device = input_ids.device
        layers = self.model.model.layers  # type: ignore[attr-defined]
        norm = self.model.model.norm      # type: ignore[attr-defined]
        lm_head = self.model.lm_head      # type: ignore[attr-defined]
        T = self.num_layers

        if self.mode in ("global_bp_lora", "global_bp_ckpt_lora"):
            h = self.model.model.embed_tokens(input_ids)  # type: ignore[attr-defined]
            pos_ids, pos_emb = self._compute_rotary(h)
            use_ckpt = self.mode == "global_bp_ckpt_lora"
            for idx in range(T):
                if use_ckpt:
                    h = grad_checkpoint(
                        _run_decoder_layer,
                        layers[idx],
                        h,
                        pos_emb,
                        pos_ids,
                        use_reentrant=False,
                    )
                else:
                    h = _run_decoder_layer(layers[idx], h, pos_emb, pos_ids)

            final_ce_val = _chunked_ce_and_backward(
                h, labels, norm, lm_head, loss_weight=1.0, chunk_size=self.logit_chunk_size
            )
            if self.grad_clip > 0:
                all_p = [p for g in self.layer_lora_params for p in g]
                nn.utils.clip_grad_norm_(all_p, self.grad_clip)
            self.optimizer.step()
            self._step_idx += 1
            return {"final_ce": final_ce_val}

        if self.mode == "streaming_w2_lora":
            # SINGLE-PASS STREAMING ALTERNATING (EVEN / ODD) DISJOINT PAIRS:
            # - ZERO Phase A, ZERO boundary activation cache, ZERO layer recomputation!
            # - Total layer FLOPs = 1x Fwd + 1x Bwd (33% LESS than Global BP + Grad Checkpointing!).
            # - Intermediate pairs use fast Sampled-Softmax (1024 vocab slice vs 152k).
            # - Final layer T-1 ALWAYS uses the exact full frozen lm_head.
            # - Even steps: (0,1), (2,3), ..., (T-2, T-1).
            # - Odd  steps: [0 no_grad], (1,2), (3,4), ..., (T-3, T-2), (T-1).
            # Over any 2 consecutive steps, every adjacent pair (t, t+1) overlaps while
            # strictly keeping grad_{LoRA_t}(L_{t+k}) === 0 for all k >= 2!
            with torch.no_grad():
                h = self.model.model.embed_tokens(input_ids)  # type: ignore[attr-defined]
                pos_ids, pos_emb = self._compute_rotary(h)
            h = h.detach()

            parity = self._step_idx % 2
            idx = 0
            if parity == 1 and T > 2:
                # Advance layer 0 without grad on odd steps so pairs shift to (1,2), (3,4), ...
                with torch.no_grad():
                    h = _run_decoder_layer(layers[0], h, pos_emb, pos_ids).detach()
                idx = 1

            final_ce_val = 0.0
            prev_p_true: Optional[torch.Tensor] = None
            use_boost = self.boost_gamma > 0.0

            while idx < T:
                mid_layer: Optional[int] = None
                if idx + 1 < T:
                    # Strictly 2-layer attached pair (idx, idx + 1)
                    h_mid = _run_decoder_layer(layers[idx], h, pos_emb, pos_ids)
                    h_out = _run_decoder_layer(layers[idx + 1], h_mid, pos_emb, pos_ids)
                    mid_layer = idx
                    end_layer = idx + 1
                    idx += 2
                else:
                    # Final odd singleton layer T - 1
                    h_out = _run_decoder_layer(layers[idx], h, pos_emb, pos_ids)
                    h_mid = None
                    end_layer = idx
                    idx += 1

                if (self.td_kl_weight > 0.0 or self.dpo_weight > 0.0) and h_mid is not None and mid_layer is not None:
                    # Depth-DPO (margin correction vs layer t's worst confuser) and/or Depth-TD KL
                    if end_layer == T - 1:
                        final_ce_val = _chunked_ce_and_td_kl_backward(
                            h_out=h_out,
                            h_mid=h_mid,
                            labels=labels,
                            norm=norm,
                            lm_head=lm_head,
                            lens_out=None,
                            lens_mid=self._get_lens(mid_layer),
                            kl_weight=self.td_kl_weight,
                            kl_temp=self.td_kl_temp,
                            dpo_weight=self.dpo_weight,
                            dpo_beta=self.dpo_beta,
                            chunk_size=self.logit_chunk_size,
                        )
                    else:
                        _sampled_ce_and_td_kl_backward(
                            h_out=h_out,
                            h_mid=h_mid,
                            labels=labels,
                            norm=norm,
                            lm_head=lm_head,
                            lens_out=self._get_lens(end_layer),
                            lens_mid=self._get_lens(mid_layer),
                            kl_weight=self.td_kl_weight,
                            kl_temp=self.td_kl_temp,
                            dpo_weight=self.dpo_weight,
                            dpo_beta=self.dpo_beta,
                            num_negatives=self.sampled_negatives,
                            chunk_size=1024,
                        )
                    h = h_out.detach()
                    del h_out, h_mid
                    continue

                # Depth-Boosting focal token weights from previous window's detached p_true
                token_w: Optional[torch.Tensor] = None
                if use_boost and prev_p_true is not None:
                    raw_tw = (1.0 - prev_p_true.clamp(0.0, 0.999)).pow(self.boost_gamma)
                    norm_tw = raw_tw / raw_tw.mean().clamp(min=1e-6)
                    token_w = self.boost_floor + (1.0 - self.boost_floor) * norm_tw

                eps_t = self.layer_label_smoothing[end_layer]
                if end_layer == T - 1:
                    ce_out = _chunked_ce_and_backward(
                        h_out,
                        labels,
                        norm,
                        lm_head,
                        loss_weight=1.0,
                        chunk_size=self.logit_chunk_size,
                        lens=None,
                        label_smoothing=0.0,
                        token_weights=token_w,
                        return_p_true=False,
                    )
                    final_ce_val = float(ce_out)  # type: ignore[arg-type]
                else:
                    samp_out = _sampled_ce_and_backward(
                        h_out,
                        labels,
                        norm,
                        lm_head,
                        loss_weight=1.0,
                        num_negatives=self.sampled_negatives,
                        chunk_size=1024,
                        lens=self._get_lens(end_layer),
                        label_smoothing=eps_t,
                        token_weights=token_w,
                        return_p_true=use_boost,
                    )
                    if use_boost:
                        _, prev_p_true = samp_out  # type: ignore[misc]

                # Detach boundary and immediately free the 2-layer autograd graph -> 0 boundary cache!
                h = h_out.detach()
                del h_out, h_mid, token_w

            self._clip_locally()
            self.optimizer.step()
            self._step_idx += 1
            return {"final_ce": final_ce_val}

        # Phase A: cache detached boundary states h_0 .. h_{T-1}
        h_cache, pos_ids, pos_emb = self._phase_a_cache(input_ids)
        final_ce_val = 0.0

        if self.mode == "local_w1_lora":
            for idx in range(T):
                h_in = h_cache[idx].to(device, non_blocking=True).detach()
                h_out = _run_decoder_layer(layers[idx], h_in, pos_emb, pos_ids)
                ce_t = _chunked_ce_and_backward(
                    h_out,
                    labels,
                    norm,
                    lm_head,
                    loss_weight=1.0,
                    chunk_size=self.logit_chunk_size,
                    lens=self._get_lens(idx),
                )
                del h_in, h_out
                if idx == T - 1:
                    final_ce_val = ce_t
        elif self.mode == "window_w2_lora":
            # Overlapping consecutive pairs (idx, idx + 1) for idx = 0 .. T - 2.
            # Every layer 0..T-1 receives gradients: layer 0 from (0,1), internal layers from 2 windows,
            # layer T-1 from (T-2, T-1) directly via the untouched frozen lm_head!
            for idx in range(T - 1):
                h_in = h_cache[idx].to(device, non_blocking=True).detach()
                # Layer idx -> produces ATTACHED h_mid
                h_mid = _run_decoder_layer(layers[idx], h_in, pos_emb, pos_ids)
                # Layer idx + 1 -> consumes ATTACHED h_mid
                h_out = _run_decoder_layer(layers[idx + 1], h_mid, pos_emb, pos_ids)

                ce_2 = _chunked_ce_and_backward(
                    h_out,
                    labels,
                    norm,
                    lm_head,
                    loss_weight=1.0,
                    chunk_size=self.logit_chunk_size,
                    lens=self._get_lens(idx + 1),
                )
                # Immediately free this 2-layer autograd graph -> strictly O(2) activation VRAM!
                del h_in, h_mid, h_out
                if idx == T - 2:
                    final_ce_val = ce_2
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        self._clip_locally()
        self.optimizer.step()
        self._step_idx += 1
        return {"final_ce": final_ce_val}
