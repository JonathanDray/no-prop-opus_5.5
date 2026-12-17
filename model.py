"""Blocs indépendants (une couche Transformer chacun) reliés par deux canaux :
- le rail ancré z (vecteur d_y, version bruitée de u_y), optionnel ;
- le brouillon m (L x d_m, un vecteur par position), optionnel (d_m = 0).

Aucun paramètre n'est partagé entre blocs : chaque bloc a son propre plongement de tokens.
Un poids partagé ouvrirait un chemin de gradient entre blocs que les fenêtres ne contrôlent pas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from schedule import NoPropSchedule


@dataclass
class ModelConfig:
    vocab_size: int = 32
    seq_len: int = 32
    n_blocks: int = 4
    d_model: int = 64
    n_heads: int = 4
    d_mlp: int = 256
    d_m: int = 32
    use_rail: bool = True
    label_embed: str = "identity"  # "identity" ou "orthogonal" (d_y = V dans les deux cas)
    alpha_max: float = 0.99
    eta: float = 1.0
    weighting: str = "snr"
    z_init: str = "default"  # "zero" : projection du rail initialisée à zéro (trouvé par Gemini 4 Neon)

    @property
    def d_y(self) -> int:
        return self.vocab_size


def rope_tables(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    inv = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    ang = torch.arange(seq_len, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        cos, sin = rope_tables(seq_len, self.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, h: Tensor) -> Tensor:
        B, L, D = h.shape
        q, k, v = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(q, self.cos[:L], self.sin[:L])
        k = apply_rope(k, self.cos[:L], self.sin[:L])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    """(x, z_{t-1}, m_{t-1}) -> (u_hat_t, m_t)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.tok = nn.Embedding(cfg.vocab_size, d)
        self.m_in = nn.Linear(cfg.d_m, d, bias=False) if cfg.d_m > 0 else None
        self.z_in = nn.Linear(cfg.d_y, d) if cfg.use_rail else None
        if self.z_in is not None and cfg.z_init == "zero":
            # Au départ, z_0 et z_1 sont presque du bruit pur : sans ça, ce bruit est ajouté à
            # chaque token dès le pas 0 (idée AdaLN-Zero, trouvée par Gemini 4 Neon pour ce projet).
            nn.init.zeros_(self.z_in.weight)
            nn.init.zeros_(self.z_in.bias)
        elif cfg.z_init != "default":
            raise ValueError(f"z_init inconnu : {cfg.z_init}")
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, cfg.n_heads, cfg.seq_len)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, cfg.d_mlp), nn.GELU(), nn.Linear(cfg.d_mlp, d))
        self.ln_f = nn.LayerNorm(d)
        self.m_out = nn.Linear(d, cfg.d_m) if cfg.d_m > 0 else None
        self.u_out = nn.Linear(d, cfg.d_y)

    def forward(self, x: Tensor, z_prev: Tensor | None, m_prev: Tensor | None
                ) -> tuple[Tensor, Tensor | None]:
        h = self.tok(x)
        if self.m_in is not None and m_prev is not None:
            h = h + self.m_in(m_prev)
        if self.z_in is not None and z_prev is not None:
            h = h + self.z_in(z_prev)[:, None, :]
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        h = self.ln_f(h)
        m = self.m_out(h) if self.m_out is not None else None
        return self.u_out(h[:, -1]), m


class NoPropNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.head = nn.Linear(cfg.d_y, cfg.vocab_size)  # appartient au bloc T
        self.schedule = NoPropSchedule(cfg.n_blocks, cfg.alpha_max, cfg.eta, cfg.weighting)
        self.register_buffer("label_embed", self._make_label_embed(cfg), persistent=True)

    @staticmethod
    def _make_label_embed(cfg: ModelConfig) -> Tensor:
        V = cfg.vocab_size
        if cfg.label_embed == "identity":
            return torch.eye(V)
        if cfg.label_embed == "orthogonal":
            g = torch.Generator().manual_seed(1234)
            q, _ = torch.linalg.qr(torch.randn(V, V, generator=g))
            return q
        raise ValueError(f"plongement de classes inconnu : {cfg.label_embed}")

    @property
    def n_blocks(self) -> int:
        return self.cfg.n_blocks

    def block_params(self, t: int) -> list[nn.Parameter]:
        """Paramètres theta_t du bloc t (1..T) ; la tête de classification va avec le bloc T."""
        params = list(self.blocks[t - 1].parameters())
        if t == self.n_blocks:
            params += list(self.head.parameters())
        return params

    def block(self, t: int, x: Tensor, z_prev: Tensor | None, m_prev: Tensor | None
              ) -> tuple[Tensor, Tensor | None]:
        return self.blocks[t - 1](x, z_prev if self.cfg.use_rail else None, m_prev)

    def initial_scratch(self, x: Tensor) -> Tensor | None:
        if self.cfg.d_m == 0:
            return None
        return torch.zeros(x.shape[0], x.shape[1], self.cfg.d_m, device=x.device)

    def class_scores(self, u_hat: Tensor) -> Tensor:
        """Score de chaque classe = - distance au carré à son plongement (plus proche voisin)."""
        E = self.label_embed
        return 2 * u_hat @ E.T - (E * E).sum(1)[None, :]

    @torch.no_grad()
    def run_chain(self, x: Tensor, mode: str, y: Tensor | None = None,
                  gen: torch.Generator | None = None) -> dict[str, list[Tensor]]:
        """Passe complète t = 1..T.

        mode = "free"    : inférence réelle, z_0 ~ N(0, I), z_t par la postérieure de NoProp-DT.
        mode = "teacher" : z_{t-1} tiré de q(z_{t-1} | y) avec le vrai y (comme à l'entraînement).
        Sans rail, les deux modes sont identiques.
        """
        sched = self.schedule
        B = x.shape[0]
        m = self.initial_scratch(x)
        if mode == "teacher":
            assert y is not None
            u_y = self.label_embed[y]
        z = torch.randn(B, self.cfg.d_y, generator=gen, device=x.device)
        u_hats, scratch = [], [m]
        for t in range(1, self.n_blocks + 1):
            if mode == "teacher":
                z = sched.noisy(u_y, t - 1, gen)
            u_hat, m = self.block(t, x, z, m)
            u_hats.append(u_hat)
            scratch.append(m)
            if mode == "free" and self.cfg.use_rail:
                z = sched.posterior_step(t, u_hat, z, gen)
        return {"u_hat": u_hats, "m": scratch, "logits": [self.head(u_hats[-1])]}
