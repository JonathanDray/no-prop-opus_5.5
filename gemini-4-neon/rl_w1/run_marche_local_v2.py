"""Local Market v2 (Marche Local): 4 Identical Cumulative-Logit Discrete-Pointer Blocks + PASS.

Zero cheating, zero type tokens, zero periodic phase shortcuts, zero task contradictions:
  - 4 STRICTLY IDENTICAL blocks (`IdenticalMarketBlockV2`, NO pre-assigned role, NO rel_bias).
    Each block k in {1, 2, 3, 4} reads x and detached messages [m_1, ..., m_{k-1}], outputs causal
    pointer logits over j in {0..i} PLUS an explicit `PASS` action (index L -> m_k = 0 vector).
  - Cumulative residual linear readout (NO bias on linear_head, so PASS => m_k=0 => S_k === 0):
      logits_0 = log p_freq(x_{0..i})
      logits_k = sg[logits_{k-1}] + head_k(m_k)
      p_k = softmax(logits_k)
  - Strictly local bit-salary (w=1 in BOTH gradient AND reward):
      S_k = log2 p_k(y) - log2 p_{k-1}(y)
    Exact telescoping sum verified by assert: sum_{k=1}^4 S_k === R_4 - R_0.
    Block k updates BEFORE block k+1 runs -> structurally ZERO gradient and ZERO reward from k+1 to k!
    Unbiased leave-one-out REINFORCE baseline over G rollouts (no std division).
  - Shortcut-free, contradiction-free 4-way staircase (equal 1/4 proportions, V=16, L=16):
      E1 : pure i.i.d. random sequence, target y[i] = x[i-1] for i in 1..L-2.
      E2 : pure i.i.d. random sequence, target y[i] = x[i-2] for i in 2..L-2.
      I1 : 1-hop induction with B = x[p+1] UNIQUE in x, target at L-1 is B.
      I2 : 2-hop induction2 with B = x[p+1] REPEATED at q (|p-q| >= 2), target at L-1 is x[q+1].
  - Evaluation strictly on 512 pure I2 sequences (prediction of the LAST block k=4), plus
    per-block emergent role diagnostics (i-1, i-2, p, p+1, q+1, p+2, PASS) and bit-salaries!
  - Control: `global_bp_4blocks_soft` (EXACT same 4-block cumulative wiring + soft PASS, full BP).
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


def _tokens_except(
    shape: Tuple[int, ...],
    excluded: List[torch.Tensor],
    vocab_size: int,
    gen: torch.Generator,
) -> torch.Tensor:
    k = len(excluded)
    x = torch.randint(0, vocab_size - k, shape, generator=gen)
    for val in torch.stack(excluded, dim=0).sort(dim=0).values:
        x = x + (x >= val[:, None]).long()
    return x


def sample_e1(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure i.i.d. random sequence; target at i in 1..L-2 is x[i-1] (NO periodicity, NO type token)."""
    x = torch.randint(0, V, (batch, L), generator=gen)
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, 1 : L - 1] = x[:, 0 : L - 2]
    return x.to(device), y.to(device)


def sample_e2(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure i.i.d. random sequence; target at i in 2..L-2 is x[i-2] (NO periodicity, NO type token)."""
    x = torch.randint(0, V, (batch, L), generator=gen)
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, 2 : L - 1] = x[:, 0 : L - 3]
    return x.to(device), y.to(device)


def sample_i1_unique_b(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """1-hop induction where B = x[p+1] is UNIQUE in x (100% disjoint from I2 without type token)."""
    A = torch.randint(0, V, (batch,), generator=gen)
    B_raw = torch.randint(0, V - 1, (batch,), generator=gen)
    B = B_raw + (B_raw >= A).long()
    x = _tokens_except((batch, L), [A, B], V, gen)
    p = torch.randint(0, L - 2, (batch,), generator=gen)
    rows = torch.arange(batch)
    x[rows, p] = A
    x[rows, p + 1] = B
    x[:, -1] = A
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, -1] = B
    return x.to(device), y.to(device)


def sample_i2(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """2-hop induction2 where B = x[p+1] repeats at q (|p-q| >= 2); target at L-1 is x[q+1]."""
    A = torch.randint(0, V, (batch,), generator=gen)
    B_raw = torch.randint(0, V - 1, (batch,), generator=gen)
    B = B_raw + (B_raw >= A).long()
    x = _tokens_except((batch, L), [A, B], V, gen)
    p = torch.randint(0, L - 2, (batch,), generator=gen)
    q = torch.randint(0, L - 2, (batch,), generator=gen)
    bad = (p - q).abs() < 2
    while bad.any():
        q[bad] = torch.randint(0, L - 2, (int(bad.sum()),), generator=gen)
        bad = (p - q).abs() < 2
    rows = torch.arange(batch)
    x[rows, p] = A
    x[rows, p + 1] = B
    x[rows, q] = B
    x[:, -1] = A
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, -1] = x[rows, q + 1]
    return x.to(device), y.to(device)


def sample_staircase_v2(
    batch: int,
    V: int,
    L: int,
    gen: torch.Generator,
    device: torch.device | str = "cpu",
    task_probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """4-way staircase of E1, E2, I1 (unique B), I2 with configurable proportions."""
    p1, p2, p3, p4 = task_probs
    s = p1 + p2 + p3 + p4
    n1 = max(1, int(round(batch * (p1 / s))))
    n2 = max(1, int(round(batch * (p2 / s))))
    n3 = max(1, int(round(batch * (p3 / s))))
    n4 = max(1, batch - n1 - n2 - n3)
    x1, y1 = sample_e1(n1, V, L, gen, device=device)
    x2, y2 = sample_e2(n2, V, L, gen, device=device)
    x3, y3 = sample_i1_unique_b(n3, V, L, gen, device=device)
    x4, y4 = sample_i2(n4, V, L, gen, device=device)
    return torch.cat([x1, x2, x3, x4], dim=0), torch.cat([y1, y2, y3, y4], dim=0)


@torch.no_grad()
def causal_freq_logits(x: torch.Tensor, V: int, alpha: float = 0.5) -> torch.Tensor:
    """Reference log p_0(. | x_{0..i}) from Laplace-smoothed causal frequency predictor [B, L, V]."""
    B, L = x.shape
    oh = F.one_hot(x, num_classes=V).float()
    cum_counts = oh.cumsum(dim=1)
    denom = torch.arange(1, L + 1, device=x.device, dtype=torch.float32).view(1, L, 1) + alpha * float(V)
    probs = (cum_counts + alpha) / denom
    return torch.log(probs.clamp(min=1e-12))


def log2_prob_of_target(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """log2 softmax(logits)[y] at valid positions, 0.0 where y == -100."""
    valid = y != -100
    y_safe = y.clamp(min=0)
    lp = F.log_softmax(logits, dim=-1).gather(-1, y_safe.unsqueeze(-1)).squeeze(-1) / math.log(2.0)
    return torch.where(valid, lp, torch.zeros_like(lp))


class IdenticalMarketBlockV2(nn.Module):
    """One of K strictly identical blocks (NO pre-assigned role, NO rel_bias) with PASS action.

    Outputs causal pointer logits over j in {0..i} PLUS index L = PASS (which sends m_k = 0).
    Owns a bias-free linear head so PASS -> m_k = 0 -> delta_logits = 0 -> S_k === 0.0!
    """

    def __init__(self, vocab_size: int = 16, seq_len: int = 16, d_model: int = 64, n_prev_msgs: int = 0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.in_projs = nn.ModuleList([nn.Linear(vocab_size, d_model, bias=False) for _ in range(n_prev_msgs)])
        self.ln = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.pass_proj = nn.Linear(d_model, 1)
        self.scale = d_model ** -0.5
        # Bias-free linear head: m_k = 0 (PASS) => exact 0 logit contribution!
        self.linear_head = nn.Linear(vocab_size, vocab_size, bias=False)

    def pointer_logits(self, x: torch.Tensor, prev_ms: List[torch.Tensor]) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos).unsqueeze(0)
        for m, proj in zip(prev_ms, self.in_projs):
            h = h + proj(m)
        h = self.ln(h)
        scores = torch.matmul(self.q_proj(h), self.k_proj(h).transpose(-2, -1)) * self.scale  # [B, L, L]
        causal_mask = (pos.unsqueeze(1) - pos.unsqueeze(0)) < 0
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        pass_logit = self.pass_proj(h)  # [B, L, 1]
        return torch.cat([scores, pass_logit], dim=-1)  # [B, L, L + 1]

    def delta_logits(self, m_k: torch.Tensor) -> torch.Tensor:
        return self.linear_head(m_k)


def gather_messages_with_pass(x: torch.Tensor, ptrs: torch.Tensor, V: int) -> torch.Tensor:
    """Gather m_k from x where ptrs == L (PASS) maps to the zero vector.

    x: [B, L], ptrs: [B, G, L] or [B, L] -> returns [..., L, V].
    """
    B, L = x.shape
    x_oh_ext = torch.cat(
        [F.one_hot(x, num_classes=V).float(), torch.zeros(B, 1, V, device=x.device, dtype=torch.float32)],
        dim=1,
    )  # [B, L + 1, V]
    if ptrs.dim() == 2:
        idx = ptrs.unsqueeze(-1).expand(B, L, V)
        return x_oh_ext.gather(1, idx)
    elif ptrs.dim() == 3:
        G = ptrs.shape[1]
        x_exp = x_oh_ext.unsqueeze(1).expand(B, G, L + 1, V)
        idx = ptrs.unsqueeze(-1).expand(B, G, L, V)
        return x_exp.gather(2, idx)
    raise ValueError(f"Unexpected ptrs shape: {ptrs.shape}")


def verify_local_market_v2_asserts(V: int = 16, L: int = 16, num_blocks: int = 4) -> None:
    """Verify:
    1) Strict w=1 zero gradient between any two blocks.
    2) Exact telescoping sum of bit salaries: sum_{k=1}^K S_k === R_K - R_0.
    3) Exact PASS invariance: choosing ptrs == L gives S_k === 0.0 everywhere.
    """
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    x, y = sample_staircase_v2(8, V, L, gen)
    blocks = nn.ModuleList([IdenticalMarketBlockV2(V, L, d_model=64, n_prev_msgs=k) for k in range(num_blocks)])

    # Check PASS -> exact 0 salary
    m_pass = gather_messages_with_pass(x, torch.full((8, L), L, dtype=torch.long), V)
    assert float(blocks[0].delta_logits(m_pass).abs().max().item()) == 0.0, "PASS did not produce exact zero delta_logits!"

    logits_prev = causal_freq_logits(x, V)
    R_prev = log2_prob_of_target(logits_prev, y)
    R_0 = R_prev.clone()
    prev_ms: List[torch.Tensor] = []
    salaries: List[torch.Tensor] = []

    for k, blk in enumerate(blocks):
        for b in blocks:
            b.zero_grad(set_to_none=True)
        p_logits = blk.pointer_logits(x, prev_ms)
        ptrs = torch.distributions.Categorical(logits=p_logits).sample()
        m_k = gather_messages_with_pass(x, ptrs, V).detach()

        logits_k = logits_prev.detach() + blk.delta_logits(m_k)
        valid = y != -100
        loss_h = F.cross_entropy(logits_k[valid], y[valid])
        loss_h.backward()

        for j, other in enumerate(blocks):
            if j != k:
                g_other = sum(float(p.grad.abs().sum().item()) for p in other.parameters() if p.grad is not None)
                assert g_other == 0.0, f"Gradient leaked from block {k} into block {j}: {g_other}"

        with torch.no_grad():
            R_k = log2_prob_of_target(logits_k.detach(), y)
            S_k = R_k - R_prev
            salaries.append(S_k)
            R_prev = R_k
            logits_prev = logits_k.detach()
        prev_ms.append(m_k)

    assert torch.allclose(sum(salaries), R_prev - R_0, atol=1e-5), "Telescoping bit-salary sum violated!"
    print(
        "[PASS] Local Market v2 asserts verified: strict w=1 (0 grad & 0 reward from k+1 to k) + "
        "PASS === 0 bits + exact telescoping sum S1+S2+S3+S4 === R4 - R0!",
        flush=True,
    )


@torch.no_grad()
def evaluate_4blocks_v2(
    blocks: nn.ModuleList,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    V: int,
    soft: bool = False,
) -> Dict[str, Any]:
    """Evaluate strictly on 512 pure I2 sequences (cumulative prediction at LAST block k=4) + per-block roles & salaries."""
    for blk in blocks:
        blk.eval()
    B_val, L = val_x.shape
    device = val_x.device
    x_oh_ext = torch.cat(
        [F.one_hot(val_x, num_classes=V).float(), torch.zeros(B_val, 1, V, device=device)],
        dim=1,
    )

    val_p = (val_x[:, :-1] == val_x[:, -1:]).float().argmax(dim=1)
    rows = torch.arange(B_val, device=device)
    val_B = val_x[rows, val_p + 1]
    b_mask = val_x[:, :-1] == val_B.unsqueeze(1)
    b_mask[rows, val_p + 1] = False
    val_q = b_mask.float().argmax(dim=1)

    tgt_m1 = torch.arange(L, device=device).unsqueeze(0) - 1
    tgt_m2 = torch.arange(L, device=device).unsqueeze(0) - 2

    logits_cum = causal_freq_logits(val_x, V)
    R_prev = log2_prob_of_target(logits_cum, val_y)
    prev_ms: List[torch.Tensor] = []
    per_block: List[Dict[str, float]] = []

    for k, blk in enumerate(blocks):
        p_logits = blk.pointer_logits(val_x, prev_ms)  # [B_val, L, L + 1]
        ptrs = p_logits.argmax(dim=-1)                 # [B_val, L]
        if soft:
            m_k = torch.matmul(F.softmax(p_logits, dim=-1), x_oh_ext)
        else:
            m_k = gather_messages_with_pass(val_x, ptrs, V)

        logits_cum = logits_cum + blk.delta_logits(m_k)
        R_k = log2_prob_of_target(logits_cum, val_y)
        S_k_last = float((R_k[:, -1] - R_prev[:, -1]).mean().item())
        R_prev = R_k

        h_last = logits_cum[:, -1, :]
        acc_k = float((h_last.argmax(dim=-1) == val_y[:, -1]).float().mean().item())
        ce_k = float(F.cross_entropy(h_last, val_y[:, -1]).item())

        p_last = ptrs[:, -1]
        per_block.append(
            {
                "block": k + 1,
                "i2_acc": acc_k,
                "i2_ce": ce_k,
                "i2_salary_bits": S_k_last,
                "rate_i_minus_1": float((ptrs[:, 1 : L - 1] == tgt_m1[:, 1 : L - 1]).float().mean().item()),
                "rate_i_minus_2": float((ptrs[:, 2 : L - 1] == tgt_m2[:, 2 : L - 1]).float().mean().item()),
                "rate_pass_mid": float((ptrs[:, 1 : L - 1] == L).float().mean().item()),
                "rate_pass_last": float((p_last == L).float().mean().item()),
                "rate_p": float((p_last == val_p).float().mean().item()),
                "rate_p_plus_1": float((p_last == (val_p + 1)).float().mean().item()),
                "rate_q_plus_1": float((p_last == (val_q + 1)).float().mean().item()),
                "rate_p_plus_2": float((p_last == (val_p + 2)).float().mean().item()),
            }
        )
        prev_ms.append(m_k)

    final_acc = per_block[-1]["i2_acc"]
    final_ce = per_block[-1]["i2_ce"]
    return {"val_acc": final_acc, "val_ce": final_ce, "per_block": per_block}


@torch.no_grad()
def evaluate_subtasks_v2(
    blocks: nn.ModuleList,
    val_e1: Tuple[torch.Tensor, torch.Tensor],
    val_e2: Tuple[torch.Tensor, torch.Tensor],
    val_i1: Tuple[torch.Tensor, torch.Tensor],
    V: int,
    soft: bool = False,
) -> Dict[str, Dict[str, List[float]]]:
    """Evaluate per-block cumulative accuracy & bit-salary on E1, E2, I1."""
    out: Dict[str, Dict[str, List[float]]] = {}
    for name, (vx, vy) in [("E1", val_e1), ("E2", val_e2), ("I1", val_i1)]:
        B_v, L = vx.shape
        x_oh_ext = torch.cat([F.one_hot(vx, num_classes=V).float(), torch.zeros(B_v, 1, V, device=vx.device)], dim=1)
        valid = vy != -100
        logits_cum = causal_freq_logits(vx, V)
        R_prev = log2_prob_of_target(logits_cum, vy)
        prev_ms: List[torch.Tensor] = []
        accs: List[float] = []
        sals: List[float] = []
        for blk in blocks:
            pl = blk.pointer_logits(vx, prev_ms)
            if soft:
                mk = torch.matmul(F.softmax(pl, dim=-1), x_oh_ext)
            else:
                mk = gather_messages_with_pass(vx, pl.argmax(dim=-1), V)
            logits_cum = logits_cum + blk.delta_logits(mk)
            R_k = log2_prob_of_target(logits_cum, vy)
            sals.append(float((R_k - R_prev)[valid].mean().item()))
            R_prev = R_k
            accs.append(float((logits_cum[valid].argmax(dim=-1) == vy[valid]).float().mean().item()))
            prev_ms.append(mk)
        out[name] = {"acc": accs, "salary_bits": sals}
    return out


def run_experiment(
    mode: str,
    steps: int,
    batch_size: int,
    group_size: int,
    d_model: int,
    lr_policy: float,
    lr_head: float,
    entropy_coef: float,
    eval_every: int,
    vocab_size: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    task_probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> Dict[str, Any]:
    set_seed(seed)
    V, L, K = vocab_size, seq_len, 4
    train_gen = torch.Generator().manual_seed(1000 + seed)
    val_gen = torch.Generator().manual_seed(99999)
    val_x, val_y = sample_i2(512, V, L, val_gen, device=device)
    val_e1 = sample_e1(128, V, L, val_gen, device=device)
    val_e2 = sample_e2(128, V, L, val_gen, device=device)
    val_i1 = sample_i1_unique_b(256, V, L, val_gen, device=device)

    blocks = nn.ModuleList([IdenticalMarketBlockV2(V, L, d_model=d_model, n_prev_msgs=k) for k in range(K)]).to(device)
    inv_ln2 = 1.0 / math.log(2.0)

    history: List[Dict[str, Any]] = []
    first_step_ge_99: Optional[int] = None
    time_to_99_s: Optional[float] = None
    fwd_to_99: Optional[Dict[str, int]] = None
    fwd = {f"b{k+1}": 0 for k in range(K)}
    for k in range(K):
        fwd[f"head{k+1}"] = 0

    if mode == "global_bp_4blocks_soft":
        opt = torch.optim.AdamW(blocks.parameters(), lr=lr_head, weight_decay=0.0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            for blk in blocks:
                blk.train()
            x, y = sample_staircase_v2(batch_size, V, L, train_gen, device=device, task_probs=task_probs)
            x_oh_ext = torch.cat([F.one_hot(x, num_classes=V).float(), torch.zeros(batch_size, 1, V, device=device)], dim=1)
            valid_f = (y != -100).float()
            pos_weight = valid_f / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            opt.zero_grad(set_to_none=True)

            logits_cum = causal_freq_logits(x, V)
            prev_ms: List[torch.Tensor] = []
            for k, blk in enumerate(blocks):
                pl = blk.pointer_logits(x, prev_ms)
                mk = torch.matmul(F.softmax(pl, dim=-1), x_oh_ext)
                logits_cum = logits_cum + blk.delta_logits(mk)
                prev_ms.append(mk)
                fwd[f"b{k+1}"] += batch_size
                fwd[f"head{k+1}"] += batch_size

            ce_tok = F.cross_entropy(logits_cum.reshape(-1, V), y.reshape(-1), ignore_index=-100, reduction="none").view(batch_size, L)
            loss = (ce_tok * pos_weight).sum(dim=1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(blocks.parameters(), 1.0)
            opt.step()

            if step % eval_every == 0 or step == steps:
                ev = evaluate_4blocks_v2(blocks, val_x, val_y, V, soft=True)
                sub = evaluate_subtasks_v2(blocks, val_e1, val_e2, val_i1, V, soft=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and ev["val_acc"] >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append({"step": step, "elapsed_s": elapsed, "subtasks": sub, **ev})
                roles = " | ".join(
                    f"B{b['block']}[i-1={b['rate_i_minus_1']:.0%},i-2={b['rate_i_minus_2']:.0%},p+1={b['rate_p_plus_1']:.0%},q+1={b['rate_q_plus_1']:.0%},P={b['rate_pass_last']:.0%}]"
                    for b in ev["per_block"]
                )
                print(
                    f"[{mode:22s} | s{seed} | {step:5d}/{steps}] I2={ev['val_acc']:6.2%} (ce={ev['val_ce']:.3f}) | "
                    f"E1={sub['E1']['acc'][-1]:4.0%} E2={sub['E2']['acc'][-1]:4.0%} I1={sub['I1']['acc'][-1]:4.0%} | "
                    f"{roles} | t={elapsed:5.1f}s",
                    flush=True,
                )

    elif mode == "marche_local_4blocks":
        opt_pol = [
            torch.optim.AdamW([p for n, p in blk.named_parameters() if not n.startswith("linear_head")], lr=lr_policy, weight_decay=0.0)
            for blk in blocks
        ]
        opt_head = [torch.optim.AdamW(blk.linear_head.parameters(), lr=lr_head, weight_decay=0.0) for blk in blocks]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            for blk in blocks:
                blk.train()
            x, y = sample_staircase_v2(batch_size, V, L, train_gen, device=device, task_probs=task_probs)
            valid = y != -100
            valid_f = valid.float()
            pos_weight = valid_f / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # equal 1/4 task weight
            y_safe = y.clamp(min=0)
            ent_t = entropy_coef * (1.0 - 0.95 * (step / float(steps)))

            logits_prev = causal_freq_logits(x, V)  # [B, L, V]
            R_prev = log2_prob_of_target(logits_prev, y)  # [B, L]
            R_0 = R_prev.clone()
            prev_ms: List[torch.Tensor] = []
            chain_salaries: List[torch.Tensor] = []

            for k, blk in enumerate(blocks):
                opt_pol[k].zero_grad(set_to_none=True)
                opt_head[k].zero_grad(set_to_none=True)

                # Block k reads strictly detached prev_ms -> ZERO gradient to blocks < k
                p_logits = blk.pointer_logits(x, prev_ms)  # [B, L, L + 1]
                dist = torch.distributions.Categorical(logits=p_logits.unsqueeze(1).expand(batch_size, group_size, L, L + 1))
                ptrs = dist.sample()                       # [B, G, L] in {0..L}
                logp = dist.log_prob(ptrs)                 # [B, G, L]
                ent = dist.entropy()                       # [B, G, L]
                fwd[f"b{k+1}"] += batch_size

                with torch.no_grad():
                    m_k_g = gather_messages_with_pass(x, ptrs, V).detach()  # [B, G, L, V]

                # Cumulative logits: sg[logits_{k-1}] + head_k(m_k_g)
                logits_k_g = logits_prev.detach().unsqueeze(1) + blk.delta_logits(m_k_g)  # [B, G, L, V]
                fwd[f"head{k+1}"] += batch_size * group_size
                valid_g = valid.unsqueeze(1).expand(batch_size, group_size, L)
                y_g = y.unsqueeze(1).expand(batch_size, group_size, L)
                y_safe_g = y_safe.unsqueeze(1).expand(batch_size, group_size, L)

                # Exact local bit-salary S_k = log2 p_k(y) - log2 p_{k-1}(y) BEFORE head step
                with torch.no_grad():
                    log2_pk = F.log_softmax(logits_k_g.detach(), dim=-1).gather(-1, y_safe_g.unsqueeze(-1)).squeeze(-1) * inv_ln2
                    R_k_g = torch.where(valid_g, log2_pk, torch.zeros_like(log2_pk))
                    S_k_g = R_k_g - R_prev.unsqueeze(1)  # [B, G, L]
                    # Unbiased leave-one-out REINFORCE baseline over G rollouts (no std division!)
                    loo_base = (S_k_g.sum(dim=1, keepdim=True) - S_k_g) / float(group_size - 1)
                    adv = S_k_g - loo_base

                # Supervised update of block k's bias-free linear head on cumulative logits
                ce_tok_g = F.cross_entropy(logits_k_g.reshape(-1, V), y_g.reshape(-1), ignore_index=-100, reduction="none").view(batch_size, group_size, L)
                loss_head = (ce_tok_g * pos_weight.unsqueeze(1)).sum(dim=-1).mean()
                loss_head.backward()
                opt_head[k].step()

                # Policy update strictly from local bit-salary advantage (w=1 pure!)
                rl_terms = -(logp * adv) - ent_t * ent
                rl_loss = (rl_terms * pos_weight.unsqueeze(1)).sum(dim=-1).mean()
                rl_loss.backward()
                nn.utils.clip_grad_norm_([p for n, p in blk.named_parameters() if not n.startswith("linear_head")], 1.0)
                opt_pol[k].step()

                # Carry rollout g=0 forward to block k+1 (strictly detached; block k already updated!)
                chain_salaries.append(S_k_g[:, 0, :])
                R_prev = R_k_g[:, 0, :]
                logits_prev = logits_k_g[:, 0, :, :].detach()
                prev_ms.append(m_k_g[:, 0, :, :].detach())

            if step == 1:
                assert torch.allclose(sum(chain_salaries), R_prev - R_0, atol=1e-4), "Telescoping check failed!"

            if step % eval_every == 0 or step == steps:
                ev = evaluate_4blocks_v2(blocks, val_x, val_y, V, soft=False)
                sub = evaluate_subtasks_v2(blocks, val_e1, val_e2, val_i1, V, soft=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and ev["val_acc"] >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append({"step": step, "elapsed_s": elapsed, "subtasks": sub, **ev})
                roles = " | ".join(
                    f"B{b['block']}[i-1={b['rate_i_minus_1']:.0%},i-2={b['rate_i_minus_2']:.0%},p+1={b['rate_p_plus_1']:.0%},q+1={b['rate_q_plus_1']:.0%},P={b['rate_pass_mid']:.0%}/{b['rate_pass_last']:.0%}]"
                    for b in ev["per_block"]
                )
                s_e1 = [round(s, 2) for s in sub["E1"]["salary_bits"]]
                s_e2 = [round(s, 2) for s in sub["E2"]["salary_bits"]]
                s_i1 = [round(s, 2) for s in sub["I1"]["salary_bits"]]
                s_i2 = [round(b["i2_salary_bits"], 2) for b in ev["per_block"]]
                print(
                    f"[{mode:22s} | s{seed} | {step:5d}/{steps}] I2={ev['val_acc']:6.2%} (ce={ev['val_ce']:.3f}) | "
                    f"I1={sub['I1']['acc'][-1]:4.0%} | S_E1={s_e1} S_E2={s_e2} S_I1={s_i1} S_I2={s_i2} | "
                    f"{roles} | t={elapsed:5.1f}s",
                    flush=True,
                )
    else:
        raise ValueError(mode)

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
    p = argparse.ArgumentParser(description="Local Market v2: 4 Identical Cumulative Blocks + PASS (Strict w=1)")
    p.add_argument("--modes", nargs="+", choices=["global_bp_4blocks_soft", "marche_local_4blocks"], default=["global_bp_4blocks_soft", "marche_local_4blocks"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--lr-policy", type=float, default=3e-3)
    p.add_argument("--lr-head", type=float, default=3e-3)
    p.add_argument("--entropy-coef", type=float, default=0.02)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--vocab-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--task-probs", nargs=4, type=float, default=[0.25, 0.25, 0.25, 0.25])
    p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "results_marche_local_v2"))
    args = p.parse_args()

    verify_local_market_v2_asserts(args.vocab_size, args.seq_len)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Local Market v2 on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | task_probs={args.task_probs}", flush=True)

    runs = []
    for m in args.modes:
        for s in args.seeds:
            print(f"\n=== {m} | seed={s} ===", flush=True)
            runs.append(
                run_experiment(
                    mode=m,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    group_size=args.group_size,
                    d_model=args.d_model,
                    lr_policy=args.lr_policy,
                    lr_head=args.lr_head,
                    entropy_coef=args.entropy_coef,
                    eval_every=args.eval_every,
                    vocab_size=args.vocab_size,
                    seq_len=args.seq_len,
                    seed=s,
                    device=device,
                    task_probs=tuple(args.task_probs),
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
    json_path = out_dir / "marche_local_v2_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for r in runs:
        xs = [h["step"] for h in r["history"]]
        ys = [100.0 * h["val_acc"] for h in r["history"]]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=f"{r['mode']} s{r['seed']} (end={ys[-1]:.1f}%)")
    ax.axhline(100.0 / float(args.vocab_size), color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Local Market v2 (Cumulative + PASS, 4 Identical Blocks) — Pure I2", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("I2 val_acc (%)")
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "marche_local_v2_results.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved Local Market v2 results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
