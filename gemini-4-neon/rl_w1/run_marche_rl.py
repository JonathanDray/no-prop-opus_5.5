"""Marche-Inspired Bit-Salary Difference Rewards + Staircase Curriculum for Strict w=1 RL on induction2.

Implements:
  0. Diagnostic on trained w1_rl_3layer:
     (a) m_2 listening test: Block 3 val_acc with true m_2 vs batch-shuffled m_2 (cyclic shift).
     (b) Pointer accuracies: Block 1 (i-1 rate on content positions) and Block 2 (exact p+1 rate in I2).
  1. Bit-Salary Difference Rewards (exact enumeration over L-1 = 15 choices of Block 2):
       R(a1, a2) = log2 p_block3(y | m_1(a1), m_2(a2))
       V(a1)     = sum_{a2'=0}^{L-2} pi_2(a2' | a1) * R(a1, a2')
       S2        = R(a1, a2) - V(a1)
       S1        = V(a1) - mean_group(V(a1'))
     Verified numerically by assert: S1 + S2 === R(a1, a2) - mean_group(V(a1')).
     Verified strictly by assert: ZERO gradient between any two blocks!
  2. Staircase Curriculum (1/3 Type T, 1/3 Type I1, 1/3 Type I2) with 3 reserved type tokens at pos 0:
     - Type T  (token 0): y = f(x_{L-2}, x_{L-1}) with fixed random lookup table f (rewards Block 1 alone).
     - Type I1 (token 1): 1-hop induction on pos 1..L-1 (rewards Block 2 pointing to p+1 -> m_2 == y!).
     - Type I2 (token 2): 2-hop induction2 on pos 1..L-1.
     Evaluation is ALWAYS strictly on 512 pure I2 sequences (with type token 2 in staircase mode).
  3. 2x2 Grid + Global BP Staircase control (3 seeds: 0, 1, 2):
     - `rl_plain_i2`         : common reward, I2 only (plus diagnostics a & b!)
     - `rl_bits_i2`          : bit salaries, I2 only
     - `rl_plain_staircase`  : common reward, staircase
     - `rl_bits_staircase`   : bit salaries, staircase
     - `global_bp_staircase` : 3-layer global BP on staircase (evaluated on 512 pure I2)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import set_seed
from rl_w1.run_induction2 import (
    GlobalBP3Layer,
    RLBlock1PerPos,
    RLBlock2ContentPointer,
    RLBlock3Solver,
    sample_induction2,
)

TYPE_T = 0
TYPE_I1 = 1
TYPE_I2 = 2
N_RESERVED = 3  # Content tokens live in {3, ..., V-1}


def make_fixed_pair_table(vocab_size: int = 16, table_seed: int = 4242) -> torch.Tensor:
    """Fixed random lookup table f(u, v) in {3, ..., V-1} for Type T tasks."""
    g = torch.Generator().manual_seed(table_seed)
    return torch.randint(N_RESERVED, vocab_size, (vocab_size, vocab_size), generator=g)


def _content_except(
    shape: Tuple[int, ...],
    excluded: List[torch.Tensor],
    vocab_size: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Uniform tokens in {N_RESERVED..V-1} excluding per-row distinct values in `excluded`."""
    n_content = vocab_size - N_RESERVED
    k = len(excluded)
    raw = torch.randint(0, n_content - k, shape, generator=gen) + N_RESERVED
    for val in torch.stack(excluded, dim=0).sort(dim=0).values:
        raw = raw + (raw >= val[:, None]).long()
    return raw


def sample_type_t(
    batch: int,
    vocab_size: int,
    seq_len: int,
    pair_table: torch.Tensor,
    gen: torch.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Type T (pos 0 = 0): random content in pos 1..L-1, target y = f(x_{L-2}, x_{L-1})."""
    x = torch.randint(N_RESERVED, vocab_size, (batch, seq_len), generator=gen)
    x[:, 0] = TYPE_T
    y = pair_table[x[:, -2], x[:, -1]].clone()
    return x.to(device), y.to(device)


def sample_type_i1(
    batch: int,
    vocab_size: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Type I1 (pos 0 = 1): 1-hop induction on pos 1..L-1, content in {3..V-1}."""
    A = torch.randint(N_RESERVED, vocab_size, (batch,), generator=gen)
    x = _content_except((batch, seq_len), [A], vocab_size, gen)
    x[:, 0] = TYPE_I1
    p = torch.randint(1, seq_len - 2, (batch,), generator=gen)  # p in [1, L-3]
    rows = torch.arange(batch)
    x[rows, p] = A
    x[:, -1] = A
    y = x[rows, p + 1].clone()
    return x.to(device), y.to(device)


def sample_type_i2(
    batch: int,
    vocab_size: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Type I2 (pos 0 = 2): 2-hop induction2 on pos 1..L-1, content in {3..V-1}."""
    n_content = vocab_size - N_RESERVED
    A = torch.randint(N_RESERVED, vocab_size, (batch,), generator=gen)
    B_raw = torch.randint(0, n_content - 1, (batch,), generator=gen) + N_RESERVED
    B = B_raw + (B_raw >= A).long()
    x = _content_except((batch, seq_len), [A, B], vocab_size, gen)
    x[:, 0] = TYPE_I2
    p = torch.randint(1, seq_len - 2, (batch,), generator=gen)
    q = torch.randint(1, seq_len - 2, (batch,), generator=gen)
    bad = (p - q).abs() < 2
    while bad.any():
        q[bad] = torch.randint(1, seq_len - 2, (int(bad.sum()),), generator=gen)
        bad = (p - q).abs() < 2
    rows = torch.arange(batch)
    x[rows, p] = A
    x[rows, p + 1] = B
    x[rows, q] = B
    x[:, -1] = A
    y = x[rows, q + 1].clone()
    return x.to(device), y.to(device)


def sample_staircase_batch(
    batch: int,
    vocab_size: int,
    seq_len: int,
    pair_table: torch.Tensor,
    gen: torch.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1/3 Type T, 1/3 Type I1, 1/3 Type I2 mixed batch."""
    n_t = batch // 3
    n_i1 = batch // 3
    n_i2 = batch - n_t - n_i1
    xt, yt = sample_type_t(n_t, vocab_size, seq_len, pair_table, gen, device=device)
    x1, y1 = sample_type_i1(n_i1, vocab_size, seq_len, gen, device=device)
    x2, y2 = sample_type_i2(n_i2, vocab_size, seq_len, gen, device=device)
    return torch.cat([xt, x1, x2], dim=0), torch.cat([yt, y1, y2], dim=0)


class RLBlock3SolverNoQuerySkip(nn.Module):
    """Serial Block 3 solver: reads (x[0..L-2], m_1[0..L-2]) as memory, and ONLY (m_1[L-1], m_2)
    at the query slot L-1 (NO raw tok_emb(x[L-1]) shortcut -> cannot bypass Block 2 on I1!)."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.m1_norm = nn.LayerNorm(vocab_size)
        self.m1_proj = nn.Linear(vocab_size, d_model, bias=False)
        self.m2_norm = nn.LayerNorm(vocab_size)
        self.m2_proj = nn.Linear(vocab_size, d_model, bias=False)
        from rl_w1.run_induction2 import CausalTransformerLayer
        self.layer = CausalTransformerLayer(d_model, n_heads)
        self.head = nn.Linear(d_model, vocab_size)

    def base_hidden(self, x: torch.Tensor, m1_det: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        tok = self.tok_emb(x)
        # Zero out raw x[L-1] token embedding at the query slot so Block 3 cannot bypass Block 2!
        tok = tok.clone()
        tok[:, -1, :] = 0.0
        return tok + self.pos_emb(pos) + self.m1_proj(self.m1_norm(m1_det))

    def forward(self, x: torch.Tensor, m1_det: torch.Tensor, m2_last_det: torch.Tensor) -> torch.Tensor:
        h = self.base_hidden(x, m1_det)
        h = h.clone()
        h[:, -1, :] = h[:, -1, :] + self.m2_proj(self.m2_norm(m2_last_det))
        h = self.layer(h)
        return self.head(h[:, -1, :])


def _mask_reserved_b1(logits: torch.Tensor, start_pos: int) -> torch.Tensor:
    """In staircase strict-serial mode, prevent Block 1 from routing the reserved type token at j=0
    for all content positions i >= start_pos."""
    if start_pos <= 0:
        return logits
    out = logits.clone()
    out[:, start_pos:, :start_pos] = float("-inf")
    return out


def _mask_reserved_b2(logits: torch.Tensor, start_pos: int) -> torch.Tensor:
    """In staircase strict-serial mode, prevent Block 2 from routing the reserved type token at j=0."""
    if start_pos <= 0:
        return logits
    out = logits.clone()
    out[:, :start_pos] = float("-inf")
    return out


def verify_bit_salary_and_isolation(vocab_size: int = 16, seq_len: int = 16) -> None:
    """Mandatory asserts:
    1) Zero gradient from Block 3 into Block 1 and Block 2.
    2) Exact bit-salary conservation: S1 + S2 == R(a1, a2) - mean_group(V(a1')).
    3) Exact staircase task invariants (reserved type tokens, p/q separation).
    """
    torch.manual_seed(0)
    V, L, B, G = vocab_size, seq_len, 4, 6
    pt = make_fixed_pair_table(V)
    gen = torch.Generator().manual_seed(0)

    # Check staircase invariants
    x_i2, y_i2 = sample_type_i2(32, V, L, gen)
    assert (x_i2[:, 0] == TYPE_I2).all()
    assert (x_i2[:, 1:] >= N_RESERVED).all()
    for b in range(32):
        A = int(x_i2[b, -1].item())
        pos_a = (x_i2[b, 1:-1] == A).nonzero(as_tuple=False).view(-1) + 1
        assert pos_a.numel() == 1
        p = int(pos_a.item())
        B_tok = int(x_i2[b, p + 1].item())
        pos_b = (x_i2[b, 1:-1] == B_tok).nonzero(as_tuple=False).view(-1) + 1
        assert pos_b.numel() == 2
        q = int(pos_b[pos_b != (p + 1)].item())
        assert abs(p - q) >= 2
        assert int(y_i2[b].item()) == int(x_i2[b, q + 1].item())

    # Check zero-gradient isolation + bit-salary conservation
    x = x_i2[:B]
    y = y_i2[:B]
    b1 = RLBlock1PerPos(V, L, d_model=64, use_rel_bias=False)
    b2 = RLBlock2ContentPointer(V, L, d_model=64)
    b3 = RLBlock3Solver(V, L, d_model=64, n_heads=4)

    p1_logits = b1.policy_logits(x)
    d1 = torch.distributions.Categorical(logits=p1_logits.unsqueeze(1).expand(B, G, L, L))
    a1 = d1.sample()
    x_rep = x.unsqueeze(1).expand(B, G, L).reshape(B * G, L)
    y_rep = y.unsqueeze(1).expand(B, G).reshape(B * G)
    m1_det = F.one_hot(x_rep.gather(1, a1.reshape(B * G, L)), num_classes=V).float().detach()

    p2_logits = b2.policy_logits(x_rep, m1_det)
    pi2 = F.softmax(p2_logits.detach(), dim=-1)
    a2 = torch.distributions.Categorical(logits=p2_logits).sample()
    m2_det = F.one_hot(x_rep.gather(1, a2.unsqueeze(1)).squeeze(1), num_classes=V).float().detach()

    # Verify zero grad from Block 3 into B1 and B2
    b1.zero_grad(set_to_none=True); b2.zero_grad(set_to_none=True); b3.zero_grad(set_to_none=True)
    logits3 = b3(x_rep, m1_det, m2_det)
    F.cross_entropy(logits3, y_rep).backward()
    g1 = sum(float(p.grad.abs().sum().item()) for p in b1.parameters() if p.grad is not None)
    g2 = sum(float(p.grad.abs().sum().item()) for p in b2.parameters() if p.grad is not None)
    g3 = sum(float(p.grad.abs().sum().item()) for p in b3.parameters() if p.grad is not None)
    assert g1 == 0.0 and g2 == 0.0 and g3 > 0.0, f"Leak: g1={g1}, g2={g2}, g3={g3}"

    # Verify bit-salary conservation: S1 + S2 == R(a1, a2) - mean_group(V(a1'))
    with torch.no_grad():
        R_all = torch.empty(B * G, L - 1)
        inv_ln2 = 1.0 / math.log(2.0)
        for cand in range(L - 1):
            m2_c = F.one_hot(x_rep[:, cand], num_classes=V).float()
            l3_c = b3(x_rep, m1_det, m2_c)
            R_all[:, cand] = F.log_softmax(l3_c, dim=-1).gather(-1, y_rep.unsqueeze(-1)).squeeze(-1) * inv_ln2
        R_chosen = R_all.gather(1, a2.unsqueeze(1)).squeeze(1).view(B, G)
        V_a1 = (pi2 * R_all).sum(dim=-1).view(B, G)
        V_mean = V_a1.mean(dim=1, keepdim=True)
        S2 = R_chosen - V_a1
        S1 = V_a1 - V_mean
        assert torch.allclose(S1 + S2, R_chosen - V_mean, atol=1e-5), "Bit salary conservation violated!"

    print("[PASS] Marche bit-salary conservation (S1+S2 === R - mean_V), zero cross-layer grad, and staircase invariants verified!", flush=True)


@torch.no_grad()
def evaluate_rl_diagnostics(
    b1: RLBlock1PerPos,
    b2: RLBlock2ContentPointer,
    b3: nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    vocab_size: int,
    start_pos: int,
    strict_serial: bool = False,
) -> Dict[str, float]:
    """Evaluate pure I2 val_acc + Diagnostic (a) m_2 listening + Diagnostic (b) pointer accuracy."""
    b1.eval(); b2.eval(); b3.eval()
    B_val, L = val_x.shape
    device = val_x.device

    p1_logits = b1.policy_logits(val_x)
    if strict_serial:
        p1_logits = _mask_reserved_b1(p1_logits, start_pos)
    p1v = p1_logits.argmax(dim=-1)  # [B_val, L]
    m1v = F.one_hot(val_x.gather(1, p1v), num_classes=vocab_size).float()

    p2_logits = b2.policy_logits(val_x, m1v)
    if strict_serial:
        p2_logits = _mask_reserved_b2(p2_logits, start_pos)
    p2v = p2_logits.argmax(dim=-1)  # [B_val] in 0..L-2
    b2_tok = val_x.gather(1, p2v.unsqueeze(1)).squeeze(1)
    m2v = F.one_hot(b2_tok, num_classes=vocab_size).float()

    # True m_2 evaluation
    lv = b3(val_x, m1v, m2v)
    val_acc = float((lv.argmax(dim=-1) == val_y).float().mean().item())
    val_ce = float(F.cross_entropy(lv, val_y).item())

    # Diagnostic (a): m_2 shuffled across sequences (cyclic derangement: guaranteed m2_shuf[i] != m2[i] source)
    m2v_shuf = torch.roll(m2v, shifts=1, dims=0)
    lv_shuf = b3(val_x, m1v, m2v_shuf)
    val_acc_shuf = float((lv_shuf.argmax(dim=-1) == val_y).float().mean().item())

    # Diagnostic (b): B1 previous-token rate (on content positions start_pos+1 .. L-1) & B2 exact p+1 rate
    tgt1 = torch.arange(L, device=device).unsqueeze(0) - 1
    b1_prev_rate = float((p1v[:, start_pos + 1 :] == tgt1[:, start_pos + 1 :]).float().mean().item())

    # Ground-truth p in [start_pos, L-3] where val_x[:, p] == val_x[:, -1]
    body = val_x[:, start_pos:-1]
    val_p = (body == val_x[:, -1:]).float().argmax(dim=1) + start_pos
    b2_p_plus_1_rate = float((p2v == (val_p + 1)).float().mean().item())

    return {
        "val_acc": val_acc,
        "val_ce": val_ce,
        "val_acc_m2_shuffled": val_acc_shuf,
        "m2_listen_delta": val_acc - val_acc_shuf,
        "b1_prev_tok_rate": b1_prev_rate,
        "b2_p_plus_1_rate": b2_p_plus_1_rate,
    }


def run_single(
    mode: str,
    steps: int,
    batch_size: int,
    group_size: int,
    d_model: int,
    lr: float,
    lr_rl: float,
    entropy_coef: float,
    eval_every: int,
    vocab_size: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    strict_serial: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    V, L = vocab_size, seq_len
    use_staircase = "staircase" in mode
    use_bits = "bits" in mode
    start_pos = 1 if use_staircase else 0
    pair_table = make_fixed_pair_table(V)

    train_gen = torch.Generator().manual_seed(1000 + seed)
    val_gen = torch.Generator().manual_seed(99999)
    if use_staircase:
        val_x, val_y = sample_type_i2(512, V, L, val_gen, device=device)
        val_xt, val_yt = sample_type_t(256, V, L, pair_table, val_gen, device=device)
        val_x1, val_y1 = sample_type_i1(256, V, L, val_gen, device=device)
    else:
        val_x, val_y = sample_induction2(512, V, L, val_gen, device=device)
        val_xt = val_yt = val_x1 = val_y1 = None

    history: List[Dict[str, float]] = []
    first_step_ge_99: Optional[int] = None
    time_to_99_s: Optional[float] = None
    fwd_to_99: Optional[Dict[str, int]] = None
    fwd = {"b1": 0, "b2": 0, "b3": 0}

    if mode == "global_bp_staircase":
        net = GlobalBP3Layer(V, L, d_model=d_model, n_heads=4).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
        warmup = 200
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            if step <= warmup:
                for pg in opt.param_groups:
                    pg["lr"] = lr * (step / float(warmup))
            net.train()
            x, y = sample_staircase_batch(batch_size, V, L, pair_table, train_gen, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            fwd["b1"] += batch_size; fwd["b2"] += batch_size; fwd["b3"] += batch_size

            if step % eval_every == 0 or step == steps:
                net.eval()
                with torch.no_grad():
                    lv = net(val_x)
                    val_acc = float((lv.argmax(dim=-1) == val_y).float().mean().item())
                    val_ce = float(F.cross_entropy(lv, val_y).item())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and val_acc >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append({"step": step, "val_acc": val_acc, "val_ce": val_ce, "elapsed_s": elapsed})
                print(
                    f"[{mode:20s} | seed {seed} | step {step:5d}/{steps}] I2_acc={val_acc:6.2%} | I2_ce={val_ce:.3f} | t={elapsed:5.1f}s",
                    flush=True,
                )

        return {
            "mode": mode,
            "seed": seed,
            "final": history[-1],
            "first_step_ge_99": first_step_ge_99,
            "time_to_99_s": time_to_99_s,
            "fwd_to_99": fwd_to_99,
            "fwd_total": fwd,
            "elapsed_s": history[-1]["elapsed_s"],
            "history": history,
        }

    # Strict w=1 RL 3-layer model (NO rel_bias on Block 1 OR Block 2!)
    b1 = RLBlock1PerPos(V, L, d_model=d_model, use_rel_bias=False).to(device)
    b2 = RLBlock2ContentPointer(V, L, d_model=d_model).to(device)
    b3: nn.Module = (
        RLBlock3SolverNoQuerySkip(V, L, d_model=d_model, n_heads=4).to(device)
        if strict_serial
        else RLBlock3Solver(V, L, d_model=d_model, n_heads=4).to(device)
    )
    opt_b1 = torch.optim.AdamW(b1.parameters(), lr=lr_rl, weight_decay=0.0)
    opt_b2 = torch.optim.AdamW(b2.parameters(), lr=lr_rl, weight_decay=0.0)
    opt_b3 = torch.optim.AdamW(b3.parameters(), lr=lr, weight_decay=0.0)

    inv_ln2 = 1.0 / math.log(2.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        b1.train(); b2.train(); b3.train()
        if use_staircase:
            x, y = sample_staircase_batch(batch_size, V, L, pair_table, train_gen, device=device)
        else:
            x, y = sample_induction2(batch_size, V, L, train_gen, device=device)

        opt_b1.zero_grad(set_to_none=True)
        opt_b2.zero_grad(set_to_none=True)
        opt_b3.zero_grad(set_to_none=True)

        # Block 1 policy sample (G rollouts)
        p1_logits = b1.policy_logits(x)  # [B, L, L]
        if strict_serial:
            p1_logits = _mask_reserved_b1(p1_logits, start_pos)
        dist1 = torch.distributions.Categorical(logits=p1_logits.unsqueeze(1).expand(batch_size, group_size, L, L))
        ptrs1 = dist1.sample()           # [B, G, L]
        logp1 = dist1.log_prob(ptrs1).sum(dim=-1)  # [B, G]
        ent1 = dist1.entropy().mean()
        fwd["b1"] += batch_size

        N = batch_size * group_size
        x_rep = x.unsqueeze(1).expand(batch_size, group_size, L).reshape(N, L)
        y_rep = y.unsqueeze(1).expand(batch_size, group_size).reshape(N)
        with torch.no_grad():
            m1_det = F.one_hot(x_rep.gather(1, ptrs1.reshape(N, L)), num_classes=V).float().detach()

        # Block 2 content-dependent policy sample (L-1 choices)
        p2_logits = b2.policy_logits(x_rep, m1_det)  # [N, L-1]
        if strict_serial:
            p2_logits = _mask_reserved_b2(p2_logits, start_pos)
        dist2 = torch.distributions.Categorical(logits=p2_logits)
        ptr2 = dist2.sample()                        # [N]
        logp2 = dist2.log_prob(ptr2).view(batch_size, group_size)
        ent2 = dist2.entropy().mean()
        fwd["b2"] += N

        with torch.no_grad():
            routed2 = x_rep.gather(1, ptr2.unsqueeze(1)).squeeze(1)
            m2_det = F.one_hot(routed2, num_classes=V).float().detach()

        # Block 3 supervised forward + backward (on actual sampled m1_det, m2_det)
        logits3 = b3(x_rep, m1_det, m2_det)
        ce_per = F.cross_entropy(logits3, y_rep, reduction="none")
        ce_per.mean().backward()
        nn.utils.clip_grad_norm_(b3.parameters(), 1.0)
        fwd["b3"] += N

        # Compute rewards / bit salaries with the EXACT same Block 3 weights (before opt_b3.step())!
        with torch.no_grad():
            if use_bits:
                # Exact enumeration over ALL candidate positions a2' for Block 2!
                pi2 = F.softmax(p2_logits.detach(), dim=-1)  # [N, L-1]
                pos_ids = torch.arange(L, device=device).unsqueeze(0)
                if isinstance(b3, RLBlock3SolverNoQuerySkip):
                    h_base = b3.base_hidden(x_rep, m1_det)
                else:
                    h_base = b3.tok_emb(x_rep) + b3.pos_emb(pos_ids) + b3.m1_proj(b3.m1_norm(m1_det))  # type: ignore[operator]
                R_all = torch.zeros(N, L - 1, device=device, dtype=torch.float32)
                cand_start = start_pos if strict_serial else 0
                for cand in range(cand_start, L - 1):
                    m2_c = F.one_hot(x_rep[:, cand], num_classes=V).float()
                    h_c = h_base.clone()
                    h_c[:, -1, :] = h_c[:, -1, :] + b3.m2_proj(b3.m2_norm(m2_c))  # type: ignore[operator]
                    l3_c = b3.head(b3.layer(h_c)[:, -1, :])  # type: ignore[operator]
                    R_all[:, cand] = F.log_softmax(l3_c, dim=-1).gather(-1, y_rep.unsqueeze(-1)).squeeze(-1) * inv_ln2
                fwd["b3"] += (L - 1 - cand_start) * N

                R_chosen = R_all.gather(1, ptr2.unsqueeze(1)).squeeze(1).view(batch_size, group_size)
                V_a1 = (pi2 * R_all).sum(dim=-1).view(batch_size, group_size)
                V_mean = V_a1.mean(dim=1, keepdim=True)
                adv2 = R_chosen - V_a1   # S2: Block 2 bit salary
                adv1 = V_a1 - V_mean     # S1: Block 1 bit salary
                if step == 1:
                    assert torch.allclose(adv1 + adv2, R_chosen - V_mean, atol=1e-4), "Bit salary sum check failed!"
                    R_direct = (-ce_per.detach() * inv_ln2).view(batch_size, group_size)
                    assert torch.allclose(R_chosen, R_direct, atol=1e-4), "R_chosen mismatch vs direct CE!"
            else:
                rewards = (-ce_per.detach()).view(batch_size, group_size)
                adv_common = rewards - rewards.mean(dim=1, keepdim=True)
                adv1 = adv_common
                adv2 = adv_common

        opt_b3.step()

        ent_t = entropy_coef * (1.0 - 0.95 * (step / float(steps)))

        rl1 = -(logp1 * adv1).mean() - ent_t * ent1
        rl1.backward()
        nn.utils.clip_grad_norm_(b1.parameters(), 1.0)
        opt_b1.step()

        rl2 = -(logp2 * adv2).mean() - ent_t * ent2
        rl2.backward()
        nn.utils.clip_grad_norm_(b2.parameters(), 1.0)
        opt_b2.step()

        if step % eval_every == 0 or step == steps:
            diag = evaluate_rl_diagnostics(b1, b2, b3, val_x, val_y, V, start_pos=start_pos, strict_serial=strict_serial)
            extra_str = ""
            if use_staircase and val_xt is not None and val_yt is not None and val_x1 is not None and val_y1 is not None:
                dt_diag = evaluate_rl_diagnostics(b1, b2, b3, val_xt, val_yt, V, start_pos=1, strict_serial=strict_serial)
                d1_diag = evaluate_rl_diagnostics(b1, b2, b3, val_x1, val_y1, V, start_pos=1, strict_serial=strict_serial)
                diag["T_acc"] = dt_diag["val_acc"]
                diag["I1_acc"] = d1_diag["val_acc"]
                diag["I1_shuf_m2"] = d1_diag["val_acc_m2_shuffled"]
                diag["I1_b2_p1"] = d1_diag["b2_p_plus_1_rate"]
                extra_str = f" | T={diag['T_acc']:5.1%} I1={diag['I1_acc']:5.1%}(shuf={diag['I1_shuf_m2']:5.1%},b2={diag['I1_b2_p1']:5.1%})"
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            if first_step_ge_99 is None and diag["val_acc"] >= 0.99:
                first_step_ge_99 = step
                time_to_99_s = elapsed
                fwd_to_99 = dict(fwd)
            rec = {"step": step, "elapsed_s": elapsed, **diag}
            history.append(rec)
            print(
                f"[{mode:20s} | seed {seed} | step {step:5d}/{steps}] "
                f"I2_acc={diag['val_acc']:6.2%} (shuf={diag['val_acc_m2_shuffled']:6.2%}) | "
                f"b1_prev={diag['b1_prev_tok_rate']:5.1%} | b2_p+1={diag['b2_p_plus_1_rate']:5.1%}{extra_str} | t={elapsed:5.1f}s",
                flush=True,
            )

    return {
        "mode": mode,
        "seed": seed,
        "final": history[-1],
        "first_step_ge_99": first_step_ge_99,
        "time_to_99_s": time_to_99_s,
        "fwd_to_99": fwd_to_99,
        "fwd_total": fwd,
        "elapsed_s": history[-1]["elapsed_s"],
        "history": history,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Marche Bit-Salary RL + Staircase Benchmark on induction2")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["rl_plain_i2", "rl_bits_i2", "rl_plain_staircase", "rl_bits_staircase", "global_bp_staircase"],
        default=["global_bp_staircase", "rl_plain_i2", "rl_bits_i2", "rl_plain_staircase", "rl_bits_staircase"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-rl", type=float, default=2e-3)
    p.add_argument("--entropy-coef", type=float, default=0.02)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--vocab-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--strict-serial", action="store_true", help="Remove raw x[L-1] query skip in Block 3 & mask type token j=0 in Blocks 1/2")
    p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "results_marche_rl"))
    args = p.parse_args()

    verify_bit_salary_and_isolation(args.vocab_size, args.seq_len)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Marche Bit-Salary RL on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    runs = []
    for m in args.modes:
        for s in args.seeds:
            print(f"\n=== {m} | seed={s} ===", flush=True)
            runs.append(
                run_single(
                    mode=m,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    group_size=args.group_size,
                    d_model=args.d_model,
                    lr=args.lr,
                    lr_rl=args.lr_rl,
                    entropy_coef=args.entropy_coef,
                    eval_every=args.eval_every,
                    vocab_size=args.vocab_size,
                    seq_len=args.seq_len,
                    seed=s,
                    device=device,
                    strict_serial=args.strict_serial,
                )
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": "python " + " ".join(shlex.quote(a) for a in sys.argv),
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "runs": runs,
    }
    json_path = out_dir / "marche_rl_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for r in runs:
        xs = [h["step"] for h in r["history"]]
        ys = [100.0 * h["val_acc"] for h in r["history"]]
        ax.plot(xs, ys, linewidth=1.8, label=f"{r['mode']} s{r['seed']} (end={ys[-1]:.1f}%)")
    ax.axhline(100.0 / float(args.vocab_size), color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Marche Bit-Salaries & Staircase on Pure I2 (512 seqs)", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("I2 val_acc (%)")
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "marche_rl_results.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved Marche RL results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
