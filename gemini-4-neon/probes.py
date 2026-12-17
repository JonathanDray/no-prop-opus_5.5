"""Post-training Linear Probing on the scratchpad m_1.

Tests directly whether Block 1 has developed a *previous-token head* inside the
free scratchpad margin m_1 in R^{L x d_m}:
    Given frozen m_1[i] for positions i in {1, ..., L-1}, train a single linear
    classifier W m_1[i] + b to predict the previous token x_{i-1}.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import InductionBatch, make_fixed_eval_dataset
from model import HybridNoPropModel


@dataclass(frozen=True)
class ProbeResult:
    """Linear probe accuracy results on m_1 -> x_{i-1}."""

    available: bool
    d_m: int
    train_acc: float
    val_acc: float
    induction_pos_acc: float  # Accuracy specifically at position i = pos_a + 1 (where x_{i-1} = A)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@torch.no_grad()
def _extract_m1_features(
    model: HybridNoPropModel,
    batch: InductionBatch,
    device: torch.device,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen m_1 representations from Block 1 in Free-Running mode.

    Returns:
        feats_all: [N * (L - 1), d_m] vectors m_1[b, i] for i in 1..L-1
        targets_all: [N * (L - 1)] previous tokens x[b, i - 1]
        feats_ind: [N, d_m] vectors m_1[b, pos_a[b] + 1]
        targets_ind: [N] tokens x[b, pos_a[b]] (i.e. query token A)
    """
    model.eval()
    N = batch.x.shape[0]
    feats_list = []
    targets_list = []
    ind_feats_list = []
    ind_targets_list = []

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        xb = batch.x[start:end].to(device)
        pos_a = batch.pos_a[start:end].to(device)
        bs = xb.shape[0]

        # Block 1 free-running input: z_0 ~ N(0, I) (if rail), m_0 = 0
        m0 = model.zero_scratchpad(bs, device)
        z0 = (
            torch.randn(bs, model.d_y, device=device)
            if model.cfg.use_rail
            else None
        )
        _, m1 = model.blocks[0](xb, z_prev=z0, m_prev=m0)
        assert m1 is not None

        # Predict x_{i-1} from m_1[i] for all positions i in {1, ..., L-1}
        feats_list.append(m1[:, 1:, :].reshape(-1, model.cfg.d_m).detach())
        targets_list.append(xb[:, :-1].reshape(-1).detach())

        # Also isolate the induction target position i = pos_a + 1
        row_idx = torch.arange(bs, device=device)
        ind_feats_list.append(m1[row_idx, pos_a + 1, :].detach())
        ind_targets_list.append(xb[row_idx, pos_a].detach())

    return (
        torch.cat(feats_list, dim=0),
        torch.cat(targets_list, dim=0),
        torch.cat(ind_feats_list, dim=0),
        torch.cat(ind_targets_list, dim=0),
    )


def run_previous_token_probe(
    model: HybridNoPropModel,
    device: torch.device,
    num_train_seqs: int = 1024,
    num_val_seqs: int = 256,
    probe_steps: int = 300,
    probe_batch_size: int = 2048,
    lr: float = 2e-2,
    seed: int = 7777,
) -> ProbeResult:
    """Train and evaluate a frozen-feature linear probe on m_1[i] -> x_{i-1}."""
    V = model.cfg.vocab_size
    L = model.cfg.seq_len
    d_m = model.cfg.d_m

    if d_m <= 0:
        chance = 1.0 / float(V)
        return ProbeResult(
            available=False,
            d_m=0,
            train_acc=chance,
            val_acc=chance,
            induction_pos_acc=chance,
        )

    was_training = model.training
    model.eval()

    train_data = make_fixed_eval_dataset(
        num_samples=num_train_seqs, vocab_size=V, seq_len=L, seed=seed, device="cpu"
    )
    val_data = make_fixed_eval_dataset(
        num_samples=num_val_seqs, vocab_size=V, seq_len=L, seed=seed + 1, device="cpu"
    )

    x_tr, y_tr, _, _ = _extract_m1_features(model, train_data, device)
    x_va, y_va, x_ind, y_ind = _extract_m1_features(model, val_data, device)

    # Train a single linear classifier on frozen m_1 representations
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 2)

    probe = nn.Linear(d_m, V).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=1e-4)

    num_tr = x_tr.shape[0]
    probe.train()
    for _ in range(probe_steps):
        idx = torch.randint(0, num_tr, (min(probe_batch_size, num_tr),), generator=gen, device=device)
        logits = probe(x_tr[idx])
        loss = F.cross_entropy(logits, y_tr[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        train_acc = (probe(x_tr).argmax(dim=-1) == y_tr).float().mean().item()
        val_acc = (probe(x_va).argmax(dim=-1) == y_va).float().mean().item()
        ind_acc = (probe(x_ind).argmax(dim=-1) == y_ind).float().mean().item()

    if was_training:
        model.train()

    return ProbeResult(
        available=True,
        d_m=d_m,
        train_acc=float(train_acc),
        val_acc=float(val_acc),
        induction_pos_acc=float(ind_acc),
    )
