"""Local Market (Marche Local): 4 Identical Discrete-Pointer Blocks, Strict w=1 in Gradient & Reward.

Design:
  - 4 STRICTLY IDENTICAL blocks (`IdenticalMarketBlock`, NO pre-assigned roles, NO rel_bias).
    Each block k in {1, 2, 3, 4} reads x and detached messages [m_1, ..., m_{k-1}], outputs causal
    pointer logits over j <= i, samples discrete pointers a_k[i] -> m_k[i] = one_hot(x[a_k[i]]).
  - Each block k has its OWN linear readout head `head_k(m_k)` at every supervised position.
  - Strictly local bit-salary (w=1 in BOTH gradient AND reward):
      S_k = log2 p_{head_k}(y | m_k) - log2 p_{head_{k-1}}(y | m_{k-1})
    For k = 1, p_0 is the causal Laplace-smoothed frequency predictor over x_{0..i}.
    Exact telescoping identity verified by assert: sum_{k=1}^4 S_k === R_4 - R_0.
    Block k updates BEFORE block k+1 runs -> structurally ZERO gradient and ZERO reward from k+1 to k!
  - Pure-copy staircase (equal proportions 1/4 each, V=16, L=16, no random lookup table):
      P2 : period-2 sequence (a b a b ...), target at every pos i >= 2 is x[i-1].
      P3 : period-3 sequence (a b c a b c ...), target at every pos i >= 3 is x[i-2].
      I1 : 1-hop induction, target at pos L-1 is x[p+1].
      I2 : 2-hop induction2, target at pos L-1 is x[q+1].
  - Evaluation strictly on 512 pure I2 sequences (prediction of the LAST block k=4), plus
    per-block emergent role diagnostics: rates of pointing to i-1, i-2, p, p+1, q+1, p+2!
  - Control: `global_bp_4blocks_soft` (exact same 4-block wiring with differentiable soft pointers).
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


def sample_p2(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Period-2 copy sequences: a b a b ...; target at every pos i >= 1 is x[i-1] (i.e. next token)."""
    a = torch.randint(0, V, (batch,), generator=gen)
    b_raw = torch.randint(0, V - 1, (batch,), generator=gen)
    b = b_raw + (b_raw >= a).long()
    idx = torch.arange(L).unsqueeze(0)
    x = torch.where((idx % 2) == 0, a.unsqueeze(1), b.unsqueeze(1))
    # Next token in period-2 sequence at pos i >= 1 equals x[i-1]!
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, 1:] = x[:, :-1]
    return x.to(device), y.to(device)


def sample_p3(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Period-3 copy sequences: a b c a b c ...; target at every pos i >= 2 is x[i-2] (next token)."""
    a = torch.randint(0, V, (batch,), generator=gen)
    b_raw = torch.randint(0, V - 1, (batch,), generator=gen)
    b = b_raw + (b_raw >= a).long()
    c = _tokens_except((batch, 1), [a, b], V, gen).squeeze(1)
    idx = torch.arange(L).unsqueeze(0)
    x = torch.where((idx % 3) == 0, a.unsqueeze(1), torch.where((idx % 3) == 1, b.unsqueeze(1), c.unsqueeze(1)))
    # Next token in period-3 sequence at pos i >= 2 equals x[i-2]!
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, 2:] = x[:, :-2]
    return x.to(device), y.to(device)


def sample_i1(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """1-hop induction; target ONLY at pos L-1 is x[p+1]."""
    A = torch.randint(0, V, (batch,), generator=gen)
    x = _tokens_except((batch, L), [A], V, gen)
    p = torch.randint(0, L - 2, (batch,), generator=gen)
    rows = torch.arange(batch)
    x[rows, p] = A
    x[:, -1] = A
    y = torch.full((batch, L), -100, dtype=torch.long)
    y[:, -1] = x[rows, p + 1]
    return x.to(device), y.to(device)


def sample_i2(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """2-hop induction2; target ONLY at pos L-1 is x[q+1]."""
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


def sample_staircase_4way(batch: int, V: int, L: int, gen: torch.Generator, device: torch.device | str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Equal 1/4 proportions of P2, P3, I1, I2."""
    n = batch // 4
    n4 = batch - 3 * n
    x1, y1 = sample_p2(n, V, L, gen, device=device)
    x2, y2 = sample_p3(n, V, L, gen, device=device)
    x3, y3 = sample_i1(n, V, L, gen, device=device)
    x4, y4 = sample_i2(n4, V, L, gen, device=device)
    return torch.cat([x1, x2, x3, x4], dim=0), torch.cat([y1, y2, y3, y4], dim=0)


@torch.no_grad()
def causal_freq_log2_probs(x: torch.Tensor, y: torch.Tensor, V: int, alpha: float = 0.5) -> torch.Tensor:
    """Reference log2 p_0(y_i | x_{0..i}) from Laplace-smoothed causal frequency predictor.

    Returns [B, L] tensor (0.0 on ignored positions where y == -100).
    """
    B, L = x.shape
    oh = F.one_hot(x, num_classes=V).float()           # [B, L, V]
    cum_counts = oh.cumsum(dim=1)                      # [B, L, V] counts in x_{0..i}
    denom = torch.arange(1, L + 1, device=x.device, dtype=torch.float32).view(1, L, 1) + alpha * float(V)
    probs = (cum_counts + alpha) / denom               # [B, L, V]
    y_safe = y.clamp(min=0)
    p_y = probs.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)  # [B, L]
    log2_p = torch.log2(p_y.clamp(min=1e-12))
    return torch.where(y != -100, log2_p, torch.zeros_like(log2_p))


class IdenticalMarketBlock(nn.Module):
    """One of K strictly identical discrete-pointer blocks (NO pre-assigned role, NO rel_bias).

    Reads x and all previous messages [m_1, ..., m_{k-1}] (each [B, L, V]), produces causal
    pointer logits over j <= i, and owns a purely linear head `head(m_k)` -> logits over V.
    """

    def __init__(self, vocab_size: int = 16, seq_len: int = 16, d_model: int = 64, n_prev_msgs: int = 0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.in_projs = nn.ModuleList([nn.Linear(vocab_size, d_model, bias=False) for _ in range(n_prev_msgs)])
        self.ln = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** -0.5
        # Purely linear readout head reading ONLY this block's message m_k!
        self.linear_head = nn.Linear(vocab_size, vocab_size)

    def pointer_logits(self, x: torch.Tensor, prev_ms: List[torch.Tensor]) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos).unsqueeze(0)
        for m, proj in zip(prev_ms, self.in_projs):
            h = h + proj(m)
        h = self.ln(h)
        scores = torch.matmul(self.q_proj(h), self.k_proj(h).transpose(-2, -1)) * self.scale  # [B, L, L]
        causal_mask = (pos.unsqueeze(1) - pos.unsqueeze(0)) < 0
        return scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

    def head_logits(self, m_k: torch.Tensor) -> torch.Tensor:
        return self.linear_head(m_k)


def verify_local_market_asserts(V: int = 16, L: int = 16, num_blocks: int = 4) -> None:
    """Mandatory verification:
    1) Strict w=1 zero gradient between ANY two blocks.
    2) Exact telescoping sum of bit salaries: sum_{k=1}^K S_k === R_K - R_0.
    3) Zero reward from k+1 to k (block k updates before block k+1 is even executed).
    """
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    x, y = sample_staircase_4way(8, V, L, gen)
    blocks = nn.ModuleList([IdenticalMarketBlock(V, L, d_model=64, n_prev_msgs=k) for k in range(num_blocks)])

    R_prev = causal_freq_log2_probs(x, y, V)  # [B, L]
    R_0 = R_prev.clone()
    prev_ms: List[torch.Tensor] = []
    salaries: List[torch.Tensor] = []

    for k, blk in enumerate(blocks):
        for b in blocks:
            b.zero_grad(set_to_none=True)

        p_logits = blk.pointer_logits(x, prev_ms)
        dist = torch.distributions.Categorical(logits=p_logits)
        ptrs = dist.sample()
        m_k = F.one_hot(x.gather(1, ptrs), num_classes=V).float().detach()

        # Head loss strictly local to block k
        h_logits = blk.head_logits(m_k)
        valid = y != -100
        loss_h = F.cross_entropy(h_logits[valid], y[valid])
        loss_h.backward()

        # Verify ZERO gradient leaked to any other block j != k
        for j, other in enumerate(blocks):
            if j != k:
                g_other = sum(float(p.grad.abs().sum().item()) for p in other.parameters() if p.grad is not None)
                assert g_other == 0.0, f"Gradient leaked from block {k} into block {j}: {g_other}"

        with torch.no_grad():
            log2_pk = F.log_softmax(h_logits.detach(), dim=-1).gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1) / math.log(2.0)
            R_k = torch.where(valid, log2_pk, torch.zeros_like(log2_pk))
            S_k = R_k - R_prev
            salaries.append(S_k)
            R_prev = R_k
        prev_ms.append(m_k)

    # Exact telescoping conservation check: sum S_k === R_K - R_0
    total_salary = sum(salaries)
    assert torch.allclose(total_salary, R_prev - R_0, atol=1e-5), "Telescoping bit-salary sum violated!"
    print("[PASS] Local Market 4-block asserts verified: strict w=1 (0 grad & 0 reward from k+1 to k) + exact telescoping sum S1+S2+S3+S4 === R4 - R0!", flush=True)


@torch.no_grad()
def evaluate_4blocks(
    blocks: nn.ModuleList,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    V: int,
    soft: bool = False,
) -> Dict[str, Any]:
    """Evaluate strictly on 512 pure I2 sequences (last block k=4 prediction) + per-block role breakdown."""
    for blk in blocks:
        blk.eval()
    B_val, L = val_x.shape
    device = val_x.device
    x_oh = F.one_hot(val_x, num_classes=V).float()

    # Ground-truth I2 landmark positions on val_x
    val_p = (val_x[:, :-1] == val_x[:, -1:]).float().argmax(dim=1)  # [B_val]
    rows = torch.arange(B_val, device=device)
    val_B = val_x[rows, val_p + 1]
    # Find q != p+1 where val_x[:, q] == B
    b_mask = val_x[:, :-1] == val_B.unsqueeze(1)
    b_mask[rows, val_p + 1] = False
    val_q = b_mask.float().argmax(dim=1)

    prev_ms: List[torch.Tensor] = []
    per_block: List[Dict[str, float]] = []
    tgt_m1 = torch.arange(L, device=device).unsqueeze(0) - 1
    tgt_m2 = torch.arange(L, device=device).unsqueeze(0) - 2

    last_logits = None
    for k, blk in enumerate(blocks):
        p_logits = blk.pointer_logits(val_x, prev_ms)  # [B_val, L, L]
        ptrs = p_logits.argmax(dim=-1)                 # [B_val, L]
        if soft:
            m_k = torch.matmul(F.softmax(p_logits, dim=-1), x_oh)
        else:
            m_k = F.one_hot(val_x.gather(1, ptrs), num_classes=V).float()
        h_logits = blk.head_logits(m_k)[:, -1, :]      # [B_val, V]
        acc_k = float((h_logits.argmax(dim=-1) == val_y[:, -1]).float().mean().item())
        ce_k = float(F.cross_entropy(h_logits, val_y[:, -1]).item())

        # Per-block pointer role diagnostics
        p_last = ptrs[:, -1]
        per_block.append(
            {
                "block": k + 1,
                "i2_acc": acc_k,
                "i2_ce": ce_k,
                "rate_i_minus_1": float((ptrs[:, 1:] == tgt_m1[:, 1:]).float().mean().item()),
                "rate_i_minus_2": float((ptrs[:, 2:] == tgt_m2[:, 2:]).float().mean().item()),
                "rate_p": float((p_last == val_p).float().mean().item()),
                "rate_p_plus_1": float((p_last == (val_p + 1)).float().mean().item()),
                "rate_q_plus_1": float((p_last == (val_q + 1)).float().mean().item()),
                "rate_p_plus_2": float((p_last == (val_p + 2)).float().mean().item()),
            }
        )
        prev_ms.append(m_k)
        last_logits = h_logits

    assert last_logits is not None
    final_acc = float((last_logits.argmax(dim=-1) == val_y[:, -1]).float().mean().item())
    final_ce = float(F.cross_entropy(last_logits, val_y[:, -1]).item())
    return {"val_acc": final_acc, "val_ce": final_ce, "per_block": per_block}


@torch.no_grad()
def evaluate_subtasks(
    blocks: nn.ModuleList,
    val_p2: Tuple[torch.Tensor, torch.Tensor],
    val_p3: Tuple[torch.Tensor, torch.Tensor],
    val_i1: Tuple[torch.Tensor, torch.Tensor],
    V: int,
    soft: bool = False,
) -> Dict[str, List[float]]:
    """Evaluate each block's linear head accuracy on P2, P3, I1 (for seeing role emergence!)."""
    out: Dict[str, List[float]] = {}
    for name, (vx, vy) in [("P2", val_p2), ("P3", val_p3), ("I1", val_i1)]:
        x_oh = F.one_hot(vx, num_classes=V).float()
        prev_ms: List[torch.Tensor] = []
        valid = vy != -100
        accs = []
        for blk in blocks:
            pl = blk.pointer_logits(vx, prev_ms)
            if soft:
                mk = torch.matmul(F.softmax(pl, dim=-1), x_oh)
            else:
                mk = F.one_hot(vx.gather(1, pl.argmax(dim=-1)), num_classes=V).float()
            hl = blk.head_logits(mk)
            accs.append(float((hl[valid].argmax(dim=-1) == vy[valid]).float().mean().item()))
            prev_ms.append(mk)
        out[name] = accs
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
) -> Dict[str, Any]:
    set_seed(seed)
    V, L, K = vocab_size, seq_len, 4
    train_gen = torch.Generator().manual_seed(1000 + seed)
    val_gen = torch.Generator().manual_seed(99999)
    val_x, val_y = sample_i2(512, V, L, val_gen, device=device)
    val_p2 = sample_p2(128, V, L, val_gen, device=device)
    val_p3 = sample_p3(128, V, L, val_gen, device=device)
    val_i1 = sample_i1(256, V, L, val_gen, device=device)

    blocks = nn.ModuleList([IdenticalMarketBlock(V, L, d_model=d_model, n_prev_msgs=k) for k in range(K)]).to(device)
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
            x, y = sample_staircase_4way(batch_size, V, L, train_gen, device=device)
            x_oh = F.one_hot(x, num_classes=V).float()
            valid_f = (y != -100).float()
            pos_weight = valid_f / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            opt.zero_grad(set_to_none=True)

            prev_ms: List[torch.Tensor] = []
            last_hl = None
            for k, blk in enumerate(blocks):
                pl = blk.pointer_logits(x, prev_ms)
                mk = torch.matmul(F.softmax(pl, dim=-1), x_oh)
                prev_ms.append(mk)
                fwd[f"b{k+1}"] += batch_size
                if k == K - 1:
                    last_hl = blk.head_logits(mk)
                    fwd[f"head{k+1}"] += batch_size

            assert last_hl is not None
            ce_tok = F.cross_entropy(last_hl.reshape(-1, V), y.reshape(-1), ignore_index=-100, reduction="none").view(batch_size, L)
            loss = (ce_tok * pos_weight).sum(dim=1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(blocks.parameters(), 1.0)
            opt.step()

            if step % eval_every == 0 or step == steps:
                ev = evaluate_4blocks(blocks, val_x, val_y, V, soft=True)
                sub = evaluate_subtasks(blocks, val_p2, val_p3, val_i1, V, soft=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and ev["val_acc"] >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append({"step": step, "elapsed_s": elapsed, "subtasks": sub, **ev})
                roles = " | ".join(
                    f"B{b['block']}[i-1={b['rate_i_minus_1']:.0%},i-2={b['rate_i_minus_2']:.0%},p+1={b['rate_p_plus_1']:.0%},q+1={b['rate_q_plus_1']:.0%}]"
                    for b in ev["per_block"]
                )
                print(
                    f"[{mode:22s} | s{seed} | {step:5d}/{steps}] I2={ev['val_acc']:6.2%} (ce={ev['val_ce']:.3f}) | "
                    f"P2={sub['P2'][-1]:4.0%} P3={sub['P3'][-1]:4.0%} I1={sub['I1'][-1]:4.0%} | {roles} | t={elapsed:5.1f}s",
                    flush=True,
                )

    elif mode == "marche_local_4blocks":
        # Strictly separate optimizer per block (policy + head) — zero shared optimizer state!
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
            x, y = sample_staircase_4way(batch_size, V, L, train_gen, device=device)
            valid = y != -100  # [B, L]
            valid_f = valid.float()
            pos_weight = valid_f / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, L], equal weight per seq
            y_safe = y.clamp(min=0)
            ent_t = entropy_coef * (1.0 - 0.95 * (step / float(steps)))

            R_prev = causal_freq_log2_probs(x, y, V)  # [B, L]
            R_0 = R_prev.clone()
            prev_ms: List[torch.Tensor] = []
            chain_salaries: List[torch.Tensor] = []

            for k, blk in enumerate(blocks):
                opt_pol[k].zero_grad(set_to_none=True)
                opt_head[k].zero_grad(set_to_none=True)

                # Block k runs strictly on detached prev_ms (ZERO gradient to blocks < k)
                p_logits = blk.pointer_logits(x, prev_ms)  # [B, L, L]
                dist = torch.distributions.Categorical(logits=p_logits.unsqueeze(1).expand(batch_size, group_size, L, L))
                ptrs = dist.sample()                       # [B, G, L]
                logp = dist.log_prob(ptrs)                 # [B, G, L]
                ent = dist.entropy()                       # [B, G, L]
                fwd[f"b{k+1}"] += batch_size

                # Route tokens strictly detached -> [B, G, L, V]
                x_exp = x.unsqueeze(1).expand(batch_size, group_size, L)
                with torch.no_grad():
                    m_k_g = F.one_hot(x_exp.gather(2, ptrs), num_classes=V).float().detach()

                # Linear head forward on all G rollouts -> update linear_head by supervised CE
                h_logits_g = blk.head_logits(m_k_g)        # [B, G, L, V]
                fwd[f"head{k+1}"] += batch_size * group_size
                valid_g = valid.unsqueeze(1).expand(batch_size, group_size, L)
                y_g = y.unsqueeze(1).expand(batch_size, group_size, L)
                y_safe_g = y_safe.unsqueeze(1).expand(batch_size, group_size, L)

                # Local bit-salary S_k = log2 p_k(y) - log2 p_{k-1}(y) BEFORE head step
                with torch.no_grad():
                    log2_pk = F.log_softmax(h_logits_g.detach(), dim=-1).gather(-1, y_safe_g.unsqueeze(-1)).squeeze(-1) * inv_ln2
                    R_k_g = torch.where(valid_g, log2_pk, torch.zeros_like(log2_pk))  # [B, G, L]
                    S_k_g = R_k_g - R_prev.unsqueeze(1)                               # [B, G, L]
                    sal_for_rl = S_k_g

                ce_tok_g = F.cross_entropy(h_logits_g.reshape(-1, V), y_g.reshape(-1), ignore_index=-100, reduction="none").view(batch_size, group_size, L)
                loss_head = (ce_tok_g * pos_weight.unsqueeze(1)).sum(dim=-1).mean()
                loss_head.backward()
                opt_head[k].step()

                # Policy update strictly from local bit-salary S_k at supervised positions (equal 1/4 task weight)!
                rl_terms = -(logp * sal_for_rl) - ent_t * ent
                rl_loss = (rl_terms * pos_weight.unsqueeze(1)).sum(dim=-1).mean()
                rl_loss.backward()
                nn.utils.clip_grad_norm_([p for n, p in blk.named_parameters() if not n.startswith("linear_head")], 1.0)
                opt_pol[k].step()

                # Carry rollout g=0 forward to block k+1 (strictly detached; block k already updated!)
                chain_salaries.append(S_k_g[:, 0, :])
                R_prev = R_k_g[:, 0, :]
                prev_ms.append(m_k_g[:, 0, :, :].detach())

            if step == 1:
                assert torch.allclose(sum(chain_salaries), R_prev - R_0, atol=1e-4), "Telescoping check failed!"

            if step % eval_every == 0 or step == steps:
                ev = evaluate_4blocks(blocks, val_x, val_y, V, soft=False)
                sub = evaluate_subtasks(blocks, val_p2, val_p3, val_i1, V, soft=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and ev["val_acc"] >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append({"step": step, "elapsed_s": elapsed, "subtasks": sub, **ev})
                roles = " | ".join(
                    f"B{b['block']}[i-1={b['rate_i_minus_1']:.0%},i-2={b['rate_i_minus_2']:.0%},p+1={b['rate_p_plus_1']:.0%},q+1={b['rate_q_plus_1']:.0%},p+2={b['rate_p_plus_2']:.0%}]"
                    for b in ev["per_block"]
                )
                print(
                    f"[{mode:22s} | s{seed} | {step:5d}/{steps}] I2={ev['val_acc']:6.2%} (ce={ev['val_ce']:.3f}) | "
                    f"P2={[round(100*a) for a in sub['P2']]} P3={[round(100*a) for a in sub['P3']]} I1={[round(100*a) for a in sub['I1']]} | "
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
    p = argparse.ArgumentParser(description="Local Market: 4 Identical Blocks (Strict w=1 Gradient & Reward)")
    p.add_argument("--modes", nargs="+", choices=["marche_local_4blocks", "global_bp_4blocks_soft"], default=["marche_local_4blocks", "global_bp_4blocks_soft"])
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
    p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "results_marche_local"))
    args = p.parse_args()

    verify_local_market_asserts(args.vocab_size, args.seq_len)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Local Market (4 identical blocks) on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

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
    json_path = out_dir / "marche_local_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for r in runs:
        xs = [h["step"] for h in r["history"]]
        ys = [100.0 * h["val_acc"] for h in r["history"]]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=f"{r['mode']} s{r['seed']} (end={ys[-1]:.1f}%)")
    ax.axhline(100.0 / float(args.vocab_size), color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Local Market (4 Identical Blocks) — Pure I2 Accuracy (512 seqs)", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("I2 val_acc (%)")
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "marche_local_results.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved Local Market results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
