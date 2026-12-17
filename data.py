"""Tâches synthétiques générées à la volée.

induction  : ... A B ... A  -> B          (2 couches nécessaires)
induction2 : ... A B ... B C ... A -> C   (2 sauts, 3 couches nécessaires)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TaskConfig:
    task: str = "induction"
    vocab_size: int = 32
    seq_len: int = 32


def _tokens_except(shape: tuple[int, ...], excluded: list[Tensor], vocab_size: int,
                   gen: torch.Generator) -> Tensor:
    """Tokens uniformes dans {0..V-1} privé des valeurs `excluded` (une par séquence, toutes distinctes)."""
    k = len(excluded)
    x = torch.randint(0, vocab_size - k, shape, generator=gen)
    for value in torch.stack(excluded, dim=0).sort(dim=0).values:
        x = x + (x >= value[:, None]).long()
    return x


def sample_induction(batch: int, vocab_size: int, seq_len: int,
                     gen: torch.Generator) -> tuple[Tensor, Tensor]:
    A = torch.randint(0, vocab_size, (batch,), generator=gen)
    x = _tokens_except((batch, seq_len), [A], vocab_size, gen)
    p = torch.randint(0, seq_len - 2, (batch,), generator=gen)  # p dans [0, L-3]
    rows = torch.arange(batch)
    x[rows, p] = A
    x[:, -1] = A
    y = x[rows, p + 1]
    return x, y


def sample_induction2(batch: int, vocab_size: int, seq_len: int,
                      gen: torch.Generator) -> tuple[Tensor, Tensor]:
    A = torch.randint(0, vocab_size, (batch,), generator=gen)
    B = torch.randint(0, vocab_size - 1, (batch,), generator=gen)
    B = B + (B >= A).long()
    x = _tokens_except((batch, seq_len), [A, B], vocab_size, gen)
    p = torch.randint(0, seq_len - 2, (batch,), generator=gen)
    q = torch.randint(0, seq_len - 2, (batch,), generator=gen)
    bad = (p - q).abs() < 2
    while bad.any():
        q[bad] = torch.randint(0, seq_len - 2, (int(bad.sum()),), generator=gen)
        bad = (p - q).abs() < 2
    rows = torch.arange(batch)
    x[rows, p] = A
    x[rows, p + 1] = B
    x[rows, q] = B
    x[:, -1] = A
    y = x[rows, q + 1]
    return x, y


SAMPLERS = {"induction": sample_induction, "induction2": sample_induction2}


class TaskSampler:
    """Générateur reproductible : même graine -> mêmes séquences."""

    def __init__(self, cfg: TaskConfig, seed: int, device: torch.device | str = "cpu"):
        if cfg.task not in SAMPLERS:
            raise ValueError(f"tâche inconnue : {cfg.task} (choix : {list(SAMPLERS)})")
        self.cfg = cfg
        self.device = torch.device(device)
        self.gen = torch.Generator().manual_seed(seed)
        self._fn = SAMPLERS[cfg.task]

    def sample(self, batch: int) -> tuple[Tensor, Tensor]:
        x, y = self._fn(batch, self.cfg.vocab_size, self.cfg.seq_len, self.gen)
        return x.to(self.device), y.to(self.device)


def bridge_token(x: Tensor) -> Tensor:
    """B = token qui suit la première occurrence de A = x_{L-1} (A n'y apparaît qu'une fois)."""
    p = (x[:, :-1] == x[:, -1:]).float().argmax(1)
    return x[torch.arange(x.shape[0], device=x.device), p + 1]


def frequency_baseline(x: Tensor, y: Tensor) -> float:
    """Précision d'un devin myope : il répond le token le plus fréquent hors du dernier."""
    V = int(max(x.max(), y.max())) + 1
    body = x[:, :-1]
    counts = torch.zeros(x.shape[0], V, device=x.device).scatter_add_(
        1, body, torch.ones_like(body, dtype=torch.float))
    counts[torch.arange(x.shape[0]), x[:, -1]] = -1  # la réponse n'est jamais A
    return (counts.argmax(1) == y).float().mean().item()
