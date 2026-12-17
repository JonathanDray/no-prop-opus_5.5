"""Modular NoProp-DT architecture with Split-Channel State (Anchored Rail + Scratchpad).

Time convention (strictly enforced):
- t = 0 corresponds to pure noise (alpha_bar_0 ~ 0).
- t = T corresponds to clean signal (alpha_bar_T ~ 1).
- Increasing cosine schedule: alpha_bar_0 < alpha_bar_1 < ... < alpha_bar_T.

Exact NoProp-DT Gaussian posterior transition from z_{t-1} to z_t given u_hat_t:
With q(z_t | u_y) = N(sqrt(alpha_bar_t) u_y, (1 - alpha_bar_t) I) and
forward noising step q(z_{t-1} | z_t) = N(sqrt(alpha_t) z_t, (1 - alpha_t) I)
where alpha_t = alpha_bar_{t-1} / alpha_bar_t in (0, 1):
    q(z_t | z_{t-1}, u_y) = N(a_t u_y + b_t z_{t-1}, sigma_t^2 I)
where:
    a_t     = (alpha_bar_t - alpha_bar_{t-1}) / (sqrt(alpha_bar_t) * (1 - alpha_bar_{t-1}))
    b_t     = sqrt(alpha_bar_{t-1}) * (1 - alpha_bar_t) / (sqrt(alpha_bar_t) * (1 - alpha_bar_{t-1}))
    sigma_t = sqrt((1 - alpha_bar_t) * (alpha_bar_t - alpha_bar_{t-1}) / (alpha_bar_t * (1 - alpha_bar_{t-1})))

Notice that a_t^2 / sigma_t^2 == SNR(t) - SNR(t-1), matching the exact ELBO KL weight.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters defining the Split-Channel NoProp Transformer."""

    vocab_size: int = 32
    seq_len: int = 32
    num_blocks: int = 4
    d_model: int = 64
    n_heads: int = 4
    mlp_ratio: int = 2
    d_m: int = 32
    use_rail: bool = True
    embed_type: Literal["onehot", "orthogonal"] = "onehot"
    alpha_bar_min: float = 0.005
    alpha_bar_max: float = 0.97
    eta: float = 0.1
    dropout: float = 0.0


class CosineNoiseSchedule(nn.Module):
    """Increasing cosine schedule from t=0 (noise) to t=T (clean signal)."""

    alpha_bar: torch.Tensor
    sqrt_alpha_bar: torch.Tensor
    sqrt_one_minus_alpha_bar: torch.Tensor
    snr: torch.Tensor
    alpha_step: torch.Tensor
    delta_snr: torch.Tensor
    post_a: torch.Tensor
    post_b: torch.Tensor
    post_std: torch.Tensor

    def __init__(
        self,
        num_blocks: int,
        alpha_bar_min: float = 0.005,
        alpha_bar_max: float = 0.97,
        cosine_s: float = 0.008,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if not (0.0 < alpha_bar_min < alpha_bar_max < 1.0):
            raise ValueError(
                f"Require 0 < alpha_bar_min < alpha_bar_max < 1, got "
                f"{alpha_bar_min}, {alpha_bar_max}"
            )
        self.num_blocks = num_blocks

        # t = 0, 1, ..., T  ->  u = 1 - t/T in [1, 0]
        t_grid = torch.arange(num_blocks + 1, dtype=torch.float64)
        u = 1.0 - t_grid / float(num_blocks)
        f_u = torch.cos(((u + cosine_s) / (1.0 + cosine_s)) * (math.pi / 2.0)) ** 2
        # Normalize monotonically to [0, 1] so t=0 -> 0 and t=T -> 1
        f_norm = (f_u - f_u[0]) / (f_u[-1] - f_u[0])
        alpha_bar = alpha_bar_min + (alpha_bar_max - alpha_bar_min) * f_norm

        # Enforce strict monotonicity
        assert torch.all(alpha_bar[1:] > alpha_bar[:-1]), "alpha_bar must strictly increase"

        snr = alpha_bar / (1.0 - alpha_bar)
        ab_prev = alpha_bar[:-1]  # alpha_bar_{t-1} for t = 1..T
        ab_curr = alpha_bar[1:]   # alpha_bar_t     for t = 1..T

        alpha_step = ab_prev / ab_curr
        delta_snr = snr[1:] - snr[:-1]

        # Exact Gaussian posterior q(z_t | z_{t-1}, u_y) coefficients for t = 1..T
        denom = torch.sqrt(ab_curr) * (1.0 - ab_prev)
        post_a = (ab_curr - ab_prev) / denom
        post_b = torch.sqrt(ab_prev) * (1.0 - ab_curr) / denom
        post_var = (1.0 - ab_curr) * (ab_curr - ab_prev) / (ab_curr * (1.0 - ab_prev))
        post_std = torch.sqrt(post_var.clamp(min=1e-12))

        self.register_buffer("alpha_bar", alpha_bar.float())
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar).float())
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar).float())
        self.register_buffer("snr", snr.float())
        self.register_buffer("alpha_step", alpha_step.float())
        self.register_buffer("delta_snr", delta_snr.float())
        self.register_buffer("post_a", post_a.float())
        self.register_buffer("post_b", post_b.float())
        self.register_buffer("post_std", post_std.float())

    def sample_z(
        self,
        u_y: torch.Tensor,
        t: int,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample z_t = sqrt(alpha_bar_t) * u_y + sqrt(1 - alpha_bar_t) * eps for t in 0..T."""
        if not (0 <= t <= self.num_blocks):
            raise ValueError(f"t must be in [0, {self.num_blocks}], got {t}")
        eps = torch.randn_like(u_y) if noise is None else noise
        return self.sqrt_alpha_bar[t] * u_y + self.sqrt_one_minus_alpha_bar[t] * eps

    def posterior_step(
        self,
        z_prev: torch.Tensor,
        u_hat: torch.Tensor,
        t: int,
        noise: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample z_t ~ p(z_t | z_{t-1}, u_hat_t) for t in 1..T."""
        if not (1 <= t <= self.num_blocks):
            raise ValueError(f"t must be in [1, {self.num_blocks}], got {t}")
        idx = t - 1
        mean = self.post_a[idx] * u_hat + self.post_b[idx] * z_prev
        if deterministic:
            return mean
        eps = torch.randn_like(z_prev) if noise is None else noise
        return mean + self.post_std[idx] * eps

    def loss_weight(self, t: int, eta: float) -> torch.Tensor:
        """NoProp-DT per-block MSE weight: (T / 2) * eta * (SNR(t) - SNR(t-1))."""
        if not (1 <= t <= self.num_blocks):
            raise ValueError(f"t must be in [1, {self.num_blocks}], got {t}")
        return 0.5 * float(self.num_blocks) * float(eta) * self.delta_snr[t - 1]


class CausalSelfAttention(nn.Module):
    """Single causal multi-head self-attention module."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv_proj(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(attn_out)


class NoPropBlock(nn.Module):
    """Single NoProp block containing strictly ONE causal Transformer layer.

    Each block owns its own token & positional embeddings so block parameter sets
    theta_1, ..., theta_T are strictly disjoint (guaranteeing clean gradient
    isolation in NoProp and overlapping-window modes).
    """

    def __init__(self, cfg: ModelConfig, d_y: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_m = cfg.d_m
        self.d_y = d_y
        self.use_rail = cfg.use_rail

        # Raw sequence encoding (per-block so blocks have disjoint parameters)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)

        # Free scratchpad input/output projections (orthogonal init + LayerNorm prevent bottleneck decay)
        if cfg.d_m > 0:
            self.m_in_norm = nn.LayerNorm(cfg.d_m)
            self.m_in_proj = nn.Linear(cfg.d_m, cfg.d_model, bias=False)
            self.m_out_proj = nn.Linear(cfg.d_model, cfg.d_m)
            nn.init.orthogonal_(self.m_in_proj.weight)
            nn.init.orthogonal_(self.m_out_proj.weight)
            nn.init.zeros_(self.m_out_proj.bias)
        else:
            self.m_in_norm = None
            self.m_in_proj = None
            self.m_out_proj = None

        # Anchored NoProp rail injection (DiT/AdaLN-Zero init prevents z_0 noise from drowning x at step 0)
        if cfg.use_rail:
            self.z_in_proj = nn.Linear(d_y, cfg.d_model)
            nn.init.zeros_(self.z_in_proj.weight)
            nn.init.zeros_(self.z_in_proj.bias)
            self.z_film = nn.Linear(d_y, 2 * cfg.d_model)
            nn.init.zeros_(self.z_film.weight)
            nn.init.zeros_(self.z_film.bias)
        else:
            self.z_in_proj = None
            self.z_film = None

        # Strictly ONE causal Transformer layer (Pre-Norm Attention + Pre-Norm MLP)
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        mlp_dim = cfg.d_model * cfg.mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, cfg.d_model),
        )

        # Denoised label-embedding prediction head reading the final position L-1
        self.u_norm = nn.LayerNorm(cfg.d_model)
        self.u_head = nn.Linear(cfg.d_model, d_y)

    def forward(
        self,
        x: torch.Tensor,
        z_prev: Optional[torch.Tensor] = None,
        m_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass through one block.

        Args:
            x: Token indices [B, L].
            z_prev: Anchored NoProp state [B, d_y] (used iff use_rail=True).
            m_prev: Previous scratchpad [B, L, d_m] (used iff d_m > 0).

        Returns:
            u_hat: Denoised class embedding prediction [B, d_y].
            m_next: Next scratchpad [B, L, d_m] (or None if d_m == 0).
        """
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)

        if self.d_m > 0 and m_prev is not None:
            assert self.m_in_proj is not None and self.m_in_norm is not None
            h = h + self.m_in_proj(self.m_in_norm(m_prev))

        if self.use_rail:
            if z_prev is None:
                raise ValueError("z_prev must be provided when use_rail=True")
            assert self.z_in_proj is not None
            h = h + self.z_in_proj(z_prev).unsqueeze(1)

        # Single causal Transformer layer
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))

        # Produce next scratchpad across all sequence positions
        m_next: Optional[torch.Tensor] = None
        if self.d_m > 0:
            assert self.m_out_proj is not None
            m_next = self.m_out_proj(h)

        # Produce denoised target prediction from last token L-1
        h_last = self.u_norm(h[:, -1, :])
        if self.use_rail:
            assert self.z_film is not None and z_prev is not None
            gamma, beta = self.z_film(z_prev).chunk(2, dim=-1)
            h_last = h_last * (1.0 + gamma) + beta
        u_hat = self.u_head(h_last)

        return u_hat, m_next


def build_fixed_class_embeddings(
    vocab_size: int,
    embed_type: Literal["onehot", "orthogonal"] = "onehot",
    seed: int = 0,
) -> torch.Tensor:
    """Build fixed unit-norm class embeddings W_Embed in R^{V x V} (d_y = V)."""
    if embed_type == "onehot":
        return torch.eye(vocab_size, dtype=torch.float32)
    if embed_type == "orthogonal":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        mat = torch.randn(vocab_size, vocab_size, generator=gen, dtype=torch.float32)
        q, r = torch.linalg.qr(mat)
        # Ensure deterministic signs on the diagonal
        diag_sign = torch.sign(torch.diag(r))
        diag_sign[diag_sign == 0] = 1.0
        return q * diag_sign.unsqueeze(0)
    raise ValueError(f"Unknown embed_type: {embed_type}")


class HybridNoPropModel(nn.Module):
    """Sequential T-block Split-Channel NoProp-DT Transformer."""

    W_embed: torch.Tensor

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_y = cfg.vocab_size
        self.num_blocks = cfg.num_blocks

        W_embed = build_fixed_class_embeddings(cfg.vocab_size, cfg.embed_type)
        self.register_buffer("W_embed", W_embed)

        self.schedule = CosineNoiseSchedule(
            num_blocks=cfg.num_blocks,
            alpha_bar_min=cfg.alpha_bar_min,
            alpha_bar_max=cfg.alpha_bar_max,
        )

        self.blocks = nn.ModuleList(
            [NoPropBlock(cfg, d_y=self.d_y) for _ in range(cfg.num_blocks)]
        )

        # Final linear classification readout head on z_T (with rail) or u_hat_T (no rail)
        self.readout_head = nn.Linear(self.d_y, cfg.vocab_size)

    def get_target_embeddings(self, y: torch.Tensor) -> torch.Tensor:
        """Look up fixed target class embeddings u_y in R^{B x d_y}."""
        return F.embedding(y, self.W_embed)

    def decode_u_hat(self, u_hat: torch.Tensor) -> torch.Tensor:
        """Nearest-embedding logits -||u_hat - u_c||_2^2 for Early Exit evaluation."""
        # [B, 1, d_y] - [1, V, d_y] -> [B, V]
        diff = u_hat.unsqueeze(1) - self.W_embed.unsqueeze(0)
        return -diff.pow(2).sum(dim=-1)

    def zero_scratchpad(self, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
        """Initial scratchpad m_0 = 0 in R^{B x L x d_m} (or None if d_m == 0)."""
        if self.cfg.d_m <= 0:
            return None
        return torch.zeros(
            batch_size, self.cfg.seq_len, self.cfg.d_m, device=device, dtype=torch.float32
        )

    def forward_block(
        self,
        block_idx: int,
        x: torch.Tensor,
        z_prev: Optional[torch.Tensor],
        m_prev: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run a single block (0-indexed: block_idx = t - 1)."""
        return self.blocks[block_idx](x, z_prev=z_prev, m_prev=m_prev)

    def forward_end_to_end(self, x: torch.Tensor) -> Dict[str, object]:
        """Standard differentiable end-to-end forward pass (used by `global_bp`)."""
        B = x.shape[0]
        m = self.zero_scratchpad(B, x.device)
        z = (
            torch.randn(B, self.d_y, device=x.device)
            if self.cfg.use_rail
            else None
        )
        u_hats: List[torch.Tensor] = []
        m_states: List[Optional[torch.Tensor]] = []
        for idx in range(self.num_blocks):
            u_hat, m = self.blocks[idx](x, z_prev=z, m_prev=m)
            u_hats.append(u_hat)
            m_states.append(m)
            if self.cfg.use_rail and z is not None:
                z = self.schedule.posterior_step(z, u_hat, t=idx + 1)

        final_state = z if (self.cfg.use_rail and z is not None) else u_hats[-1]
        logits = self.readout_head(final_state)
        return {
            "logits": logits,
            "u_hats": u_hats,
            "m_states": m_states,
            "final_state": final_state,
        }

    @torch.no_grad()
    def forward_free_running(
        self,
        x: torch.Tensor,
        deterministic_posterior: bool = False,
    ) -> Dict[str, object]:
        """True inference from pure noise z_0 ~ N(0, I) and m_0 = 0 (no label access)."""
        B = x.shape[0]
        m = self.zero_scratchpad(B, x.device)
        z = (
            torch.randn(B, self.d_y, device=x.device)
            if self.cfg.use_rail
            else None
        )

        u_hats: List[torch.Tensor] = []
        m_states: List[Optional[torch.Tensor]] = []
        z_states: List[Optional[torch.Tensor]] = [z]

        for idx in range(self.num_blocks):
            t = idx + 1
            u_hat, m = self.blocks[idx](x, z_prev=z, m_prev=m)
            u_hats.append(u_hat)
            m_states.append(m)
            if self.cfg.use_rail and z is not None:
                z = self.schedule.posterior_step(
                    z, u_hat, t=t, deterministic=deterministic_posterior
                )
            z_states.append(z)

        final_state = z if (self.cfg.use_rail and z is not None) else u_hats[-1]
        logits = self.readout_head(final_state)
        return {
            "logits": logits,
            "u_hats": u_hats,
            "m_states": m_states,
            "z_states": z_states,
        }

    @torch.no_grad()
    def forward_teacher_forced(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        deterministic_posterior: bool = False,
    ) -> Dict[str, object]:
        """Teacher-Forced evaluation to diagnose exposure bias.

        At each step t = 1..T, block t receives the true noised state
        z_{t-1}^{anchored} ~ q(z_{t-1} | u_y) together with the scratchpad m_{t-1}
        produced by block t-1. The final classification logits use the model's
        actual prediction u_hat_T combined with z_{T-1}^{true} via the posterior
        transition (never feeding z_T^{true} directly into readout_head).
        """
        B = x.shape[0]
        u_y = self.get_target_embeddings(y)
        m = self.zero_scratchpad(B, x.device)

        u_hats: List[torch.Tensor] = []
        m_states: List[Optional[torch.Tensor]] = []
        z_last_prev: Optional[torch.Tensor] = None

        for idx in range(self.num_blocks):
            z_prev = self.schedule.sample_z(u_y, t=idx) if self.cfg.use_rail else None
            u_hat, m = self.blocks[idx](x, z_prev=z_prev, m_prev=m)
            u_hats.append(u_hat)
            m_states.append(m)
            z_last_prev = z_prev

        if self.cfg.use_rail and z_last_prev is not None:
            z_T_pred = self.schedule.posterior_step(
                z_last_prev, u_hats[-1], t=self.num_blocks, deterministic=deterministic_posterior
            )
            final_state = z_T_pred
        else:
            final_state = u_hats[-1]

        logits = self.readout_head(final_state)
        return {
            "logits": logits,
            "u_hats": u_hats,
            "m_states": m_states,
        }
