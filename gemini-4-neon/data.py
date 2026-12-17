"""On-the-fly synthetic Induction Heads task generator ("Piège à myopie").

Each sequence x = (x_0, ..., x_{L-1}) in {0, ..., V-1}^L satisfies:
- The query token A = x_{L-1} appears strictly once earlier at a random
  position p in [0, L-3].
- A appears nowhere else in the sequence (including x_{p+1} != A).
- The unique classification target is B = x_{p+1}.

A single causal self-attention layer cannot solve this task in generalization
because matching x_{L-1} == x_p requires attending to p, whose value does not
contain x_{p+1}. Solving it requires at least two cooperating layers: a
previous-token head followed by an induction head.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for full reproducibility across CPU and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class InductionBatch:
    """Batch of induction-head sequences and targets."""

    x: torch.Tensor      # [B, L] int64 token ids
    y: torch.Tensor      # [B]    int64 target class B = x[b, pos_a[b] + 1]
    pos_a: torch.Tensor  # [B]    int64 position p in [0, L - 3] where A first occurs


class InductionTaskGenerator:
    """Vectorized on-the-fly generator for the single-occurrence Induction task."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32) -> None:
        if vocab_size < 3:
            raise ValueError(f"vocab_size must be >= 3, got {vocab_size}")
        if seq_len < 4:
            raise ValueError(f"seq_len must be >= 4, got {seq_len}")
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        generator: Optional[torch.Generator] = None,
    ) -> InductionBatch:
        """Sample a fresh batch of induction sequences directly on `device`."""
        device = torch.device(device)
        V = self.vocab_size
        L = self.seq_len

        # 1. Sample query token A in [0, V-1] and its earlier position p in [0, L-3].
        token_a = torch.randint(0, V, (batch_size,), generator=generator, device=device)
        pos_a = torch.randint(0, L - 2, (batch_size,), generator=generator, device=device)

        # 2. Fill all positions with uniform tokens from {0, ..., V-1} \ {A}.
        raw = torch.randint(0, V - 1, (batch_size, L), generator=generator, device=device)
        x = raw + (raw >= token_a.unsqueeze(1)).long()

        # 3. Place A strictly at pos_a and at the final position L-1.
        batch_idx = torch.arange(batch_size, device=device)
        x[batch_idx, pos_a] = token_a
        x[:, L - 1] = token_a

        # 4. Target label is the token immediately following the earlier A.
        y = x[batch_idx, pos_a + 1].clone()

        return InductionBatch(x=x, y=y, pos_a=pos_a)


def make_fixed_eval_dataset(
    num_samples: int,
    vocab_size: int = 32,
    seq_len: int = 32,
    seed: int = 12345,
    device: torch.device | str = "cpu",
) -> InductionBatch:
    """Create a deterministic held-out dataset for fair comparison across variants."""
    device = torch.device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    task = InductionTaskGenerator(vocab_size=vocab_size, seq_len=seq_len)
    batch = task.sample_batch(batch_size=num_samples, device="cpu", generator=gen)
    return InductionBatch(
        x=batch.x.to(device),
        y=batch.y.to(device),
        pos_a=batch.pos_a.to(device),
    )
