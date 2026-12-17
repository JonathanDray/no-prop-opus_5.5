"""Planning de bruit NoProp-DT.

Convention : t = 0 bruit pur (alpha_bar_0 = 0), t = T signal propre (alpha_bar_T plafonné à alpha_max).
Marginale     : z_t = sqrt(ab_t) u_y + sqrt(1 - ab_t) eps
Postérieure   : q(z_t | z_{t-1}, u_y) = N(a_t u_y + b_t z_{t-1}, c_t I), avec alpha_{t-1} = ab_{t-1} / ab_t
    a_t = sqrt(ab_t) (1 - alpha_{t-1}) / (1 - ab_{t-1})
    b_t = sqrt(alpha_{t-1}) (1 - ab_t) / (1 - ab_{t-1})
    c_t = (1 - alpha_{t-1}) (1 - ab_t) / (1 - ab_{t-1})
À l'inférence on remplace u_y par la prédiction u_hat_t du bloc t.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class NoPropSchedule(nn.Module):
    def __init__(self, n_blocks: int, alpha_max: float = 0.99, eta: float = 1.0,
                 weighting: str = "snr"):
        super().__init__()
        T = n_blocks
        t = torch.arange(T + 1, dtype=torch.float64)
        ab = torch.cos(0.5 * math.pi * (1.0 - t / T)) ** 2
        ab[0] = 0.0
        ab = ab.clamp(0.0, alpha_max)
        if not bool((ab[1:] > ab[:-1]).all()):
            raise ValueError("alpha_bar doit être strictement croissant (alpha_max trop petit ?)")

        snr = ab / (1.0 - ab)
        if weighting == "snr":
            w = 0.5 * T * eta * (snr[1:] - snr[:-1])
        elif weighting == "uniform":
            w = torch.ones(T, dtype=torch.float64)
        else:
            raise ValueError(f"pondération inconnue : {weighting}")

        ab_prev, ab_cur = ab[:-1], ab[1:]
        alpha_prev = ab_prev / ab_cur
        a = ab_cur.sqrt() * (1 - alpha_prev) / (1 - ab_prev)
        b = alpha_prev.sqrt() * (1 - ab_cur) / (1 - ab_prev)
        c = (1 - alpha_prev) * (1 - ab_cur) / (1 - ab_prev)

        self.n_blocks = T
        for name, value in dict(alpha_bar=ab, snr=snr, loss_weight=w, a=a, b=b, c=c).items():
            self.register_buffer(name, value.float(), persistent=False)

    def noisy(self, u: Tensor, index: int, gen: torch.Generator | None = None) -> Tensor:
        """Échantillon de q(z_index | y), index dans 0..T."""
        ab = self.alpha_bar[index]
        eps = torch.randn(u.shape, generator=gen, device=u.device, dtype=u.dtype)
        return ab.sqrt() * u + (1 - ab).sqrt() * eps

    def posterior_step(self, t: int, u_hat: Tensor, z_prev: Tensor,
                       gen: torch.Generator | None = None) -> Tensor:
        """z_t à partir de z_{t-1} et de la prédiction du bloc t (t dans 1..T)."""
        a, b, c = self.a[t - 1], self.b[t - 1], self.c[t - 1]
        eps = torch.randn(z_prev.shape, generator=gen, device=z_prev.device, dtype=z_prev.dtype)
        return a * u_hat + b * z_prev + c.sqrt() * eps

    def weight(self, t: int) -> Tensor:
        return self.loss_weight[t - 1]
