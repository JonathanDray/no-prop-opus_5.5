"""2-Hop Induction (induction2, 3 stages required) Benchmark: Global BP vs w=2 Grad vs Strict w=1 RL.

Exact task (`sample_induction2`):
  A != B in {0..V-1}, positions p, q in [0, L-3] with |p - q| >= 2,
  x[p] = A, x[p+1] = B, x[q] = B, x[L-1] = A, all other tokens uniform in {0..V-1} \\ {A, B}.
  Target: y = x[q+1].

Requires 3 stages:
  1. Previous-token copy: m_1[i] = x[i-1] (so m_1[p+1] = A and m_1[q+1] = B).
  2. First hop (content-dependent!): at query L-1 (x[L-1]=A), match m_1[p+1]=A -> m_2[L-1] = x[p+1] = B.
  3. Second hop: at query L-1 (m_2[L-1]=B), match m_1[q+1]=B -> predict y = x[q+1].

Modes:
  - `global_bp_3layer` : 3-layer causal Transformer trained end-to-end by global backpropagation.
  - `window_w2_3layer` : 3 sequential 1-layer blocks trained with overlapping w=2 gradient windows
                         (grad_{theta_1}(L_3) === 0 verified by assert!).
  - `w1_rl_3layer`     : Blocks 1 & 2 are discrete Hard-Attention pointer policies trained purely
                         by RL using reward R = -CE(Block 3), with STRICTLY ZERO gradient between
                         any two blocks (grad_{theta_1}(L_3) === 0, grad_{theta_2}(L_3) === 0).
                         Block 2 is purely content-dependent (reads (x, m_1), NO distance table!).
                         Block 3 is a 1-layer causal Transformer supervised normally.
"""

from __future__ import annotations

import argparse
import json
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
from model import CausalSelfAttention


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


def sample_induction2(
    batch: int,
    vocab_size: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 2-hop induction sampler: ... A B ... B C ... A -> C."""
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
    y = x[rows, q + 1].clone()
    return x.to(device), y.to(device)


class CausalTransformerLayer(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class GlobalBP3Layer(nn.Module):
    """Standard 3-layer causal Transformer trained end-to-end by global backpropagation."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.layers = nn.ModuleList([CausalTransformerLayer(d_model, n_heads) for _ in range(3)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln_f(h[:, -1, :]))


class WindowBlock1Layer(nn.Module):
    """Single 1-layer causal block for overlapping w=2 gradient baseline."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, d_m: int = 32, n_heads: int = 4, n_in_m: int = 0) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.in_norms = nn.ModuleList([nn.LayerNorm(d_m) for _ in range(n_in_m)])
        self.in_projs = nn.ModuleList([nn.Linear(d_m, d_model, bias=False) for _ in range(n_in_m)])
        for p in self.in_projs:
            nn.init.orthogonal_(p.weight)
        self.layer = CausalTransformerLayer(d_model, n_heads)
        self.m_out = nn.Linear(d_model, d_m)
        nn.init.orthogonal_(self.m_out.weight)
        nn.init.zeros_(self.m_out.bias)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, ms: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for m, norm, proj in zip(ms, self.in_norms, self.in_projs):
            h = h + proj(norm(m))
        h = self.layer(h)
        return self.m_out(h), self.head(h[:, -1, :])


class RLBlock1PerPos(nn.Module):
    """Block 1 RL discrete causal pointer policy over {0..i}."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, use_rel_bias: bool = True) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(seq_len)) if use_rel_bias else None
        self.scale = d_model ** -0.5

    def policy_logits(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos).unsqueeze(0)
        scores = torch.matmul(self.q_proj(h), self.k_proj(h).transpose(-2, -1)) * self.scale
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        if self.rel_bias is not None:
            scores = scores + self.rel_bias[diff.clamp(min=0)].unsqueeze(0)
        return scores.masked_fill((diff < 0).unsqueeze(0), float("-inf"))


class RLBlock2ContentPointer(nn.Module):
    """Block 2 RL purely content-dependent discrete pointer policy reading (x, m_1).

    NO distance table! Computes query at position L-1 from (x, m_1) and keys at all positions
    0..L-2 from (x, m_1) to route token x[a_2] into m_2[L-1] (strictly detached).
    """

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.m1_norm = nn.LayerNorm(vocab_size)
        self.m1_proj = nn.Linear(vocab_size, d_model, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** -0.5

    def policy_logits(self, x: torch.Tensor, m1_det: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos) + self.m1_proj(self.m1_norm(m1_det))
        q_last = self.q_proj(h[:, -1:, :])              # [B, 1, D]
        k_all = self.k_proj(h[:, :-1, :])               # [B, L-1, D] (strictly earlier positions 0..L-2)
        scores = torch.matmul(q_last, k_all.transpose(-2, -1)).squeeze(1) * self.scale  # [B, L-1]
        return scores


class RLBlock3Solver(nn.Module):
    """Block 3 supervised 1-layer causal Transformer reading (x, m_1_det, m_2_det) -> y."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.m1_norm = nn.LayerNorm(vocab_size)
        self.m1_proj = nn.Linear(vocab_size, d_model, bias=False)
        self.m2_norm = nn.LayerNorm(vocab_size)
        self.m2_proj = nn.Linear(vocab_size, d_model, bias=False)
        self.layer = CausalTransformerLayer(d_model, n_heads)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, m1_det: torch.Tensor, m2_last_det: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos) + self.m1_proj(self.m1_norm(m1_det))
        # Inject m_2 strictly at the query position L-1 (where Block 2 wrote its routed token)
        m2_emb = self.m2_proj(self.m2_norm(m2_last_det))  # [B, D]
        h = h.clone()
        h[:, -1, :] = h[:, -1, :] + m2_emb
        h = self.layer(h)
        return self.head(h[:, -1, :])


class LinearAuxHeadBlock1(nn.Module):
    """Strictly LINEAR auxiliary head reading (x[L-1], m_1[L-1]) — NO hidden Transformer layer!"""

    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(2 * vocab_size, vocab_size)

    def forward(self, x: torch.Tensor, m1: torch.Tensor) -> torch.Tensor:
        x_last = F.one_hot(x[:, -1], num_classes=m1.shape[-1]).float()
        return self.proj(torch.cat([x_last, m1[:, -1, :]], dim=-1))


class LinearAuxHeadBlock2(nn.Module):
    """Strictly LINEAR auxiliary head reading (x[L-1], m_1[L-1], m_2[L-1]) — NO hidden Transformer layer!"""

    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * vocab_size, vocab_size)

    def forward(self, x: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
        x_last = F.one_hot(x[:, -1], num_classes=m1.shape[-1]).float()
        return self.proj(torch.cat([x_last, m1[:, -1, :], m2], dim=-1))


class AuxHeadBlock1(nn.Module):
    """Auxiliary head matching RLBlock3Solver structure, reading only (x, m_1) available at block 1."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.m1_norm = nn.LayerNorm(vocab_size)
        self.m1_proj = nn.Linear(vocab_size, d_model, bias=False)
        self.layer = CausalTransformerLayer(d_model, n_heads)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, m1: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos) + self.m1_proj(self.m1_norm(m1))
        h = self.layer(h)
        return self.head(h[:, -1, :])


def _soft_route_b1(b1: RLBlock1PerPos, x: torch.Tensor, x_oh: torch.Tensor) -> torch.Tensor:
    """Differentiable soft-pointer version of RLBlock1PerPos: m_1 = softmax(logits) @ one_hot(x)."""
    attn1 = F.softmax(b1.policy_logits(x), dim=-1)  # [B, L, L]
    return torch.matmul(attn1, x_oh)                # [B, L, V]


def _soft_route_b2(b2: RLBlock2ContentPointer, x: torch.Tensor, m1: torch.Tensor, x_oh: torch.Tensor) -> torch.Tensor:
    """Differentiable soft-pointer version of RLBlock2ContentPointer: m_2 = softmax(logits) @ one_hot(x[:-1])."""
    attn2 = F.softmax(b2.policy_logits(x, m1), dim=-1)  # [B, L-1]
    return torch.matmul(attn2.unsqueeze(1), x_oh[:, :-1, :]).squeeze(1)  # [B, V]


def verify_isolation_3layer() -> None:
    """Mandatory gradient-isolation checks for w1_rl_3layer, window_w2_3layer, and window_w2_pointers."""
    torch.manual_seed(0)
    V, L = 32, 32
    gen = torch.Generator().manual_seed(0)
    x, y = sample_induction2(4, V, L, gen)
    x_oh = F.one_hot(x, num_classes=V).float()

    # 1. Verify w1_rl_3layer: ZERO gradient from Block 3 into Block 1 or Block 2!
    b1 = RLBlock1PerPos(V, L, use_rel_bias=False)
    b2 = RLBlock2ContentPointer(V, L)
    b3 = RLBlock3Solver(V, L)
    p1 = torch.distributions.Categorical(logits=b1.policy_logits(x)).sample()
    m1 = F.one_hot(x.gather(1, p1), num_classes=V).float().detach()
    p2 = torch.distributions.Categorical(logits=b2.policy_logits(x, m1)).sample()
    m2 = F.one_hot(x.gather(1, p2.unsqueeze(1)).squeeze(1), num_classes=V).float().detach()
    loss3 = F.cross_entropy(b3(x, m1, m2), y)
    loss3.backward()
    g1 = sum(float(p.grad.abs().sum().item()) for p in b1.parameters() if p.grad is not None)
    g2 = sum(float(p.grad.abs().sum().item()) for p in b2.parameters() if p.grad is not None)
    g3 = sum(float(p.grad.abs().sum().item()) for p in b3.parameters() if p.grad is not None)
    assert g1 == 0.0 and g2 == 0.0 and g3 > 0.0, f"w1_rl_3layer leak: g1={g1}, g2={g2}, g3={g3}"

    # 2. Verify window_w2_3layer: Block 3 loss flows into Block 2, STRICTLY ZERO into Block 1!
    wb1 = WindowBlock1Layer(V, L, n_in_m=0)
    wb2 = WindowBlock1Layer(V, L, n_in_m=1)
    wb3 = WindowBlock1Layer(V, L, n_in_m=2)
    with torch.no_grad():
        m1_c, _ = wb1(x, [])
    m2_att, _ = wb2(x, [m1_c.detach()])
    _, l3 = wb3(x, [m1_c.detach(), m2_att])
    F.cross_entropy(l3, y).backward()
    wg1 = sum(float(p.grad.abs().sum().item()) for p in wb1.parameters() if p.grad is not None)
    wg2 = sum(float(p.grad.abs().sum().item()) for p in wb2.parameters() if p.grad is not None)
    wg3 = sum(float(p.grad.abs().sum().item()) for p in wb3.parameters() if p.grad is not None)
    assert wg1 == 0.0 and wg2 > 0.0 and wg3 > 0.0, f"window_w2_3layer leak: g1={wg1}, g2={wg2}, g3={wg3}"

    # 3. Verify window_w2_pointers: L_3 gives STRICTLY ZERO gradient to Block 1, >0 to Block 2 & Block 3!
    pb1 = RLBlock1PerPos(V, L, use_rel_bias=False)
    pb2 = RLBlock2ContentPointer(V, L)
    pb3 = RLBlock3Solver(V, L)
    aux2 = RLBlock3Solver(V, L)
    with torch.no_grad():
        pm1_det = _soft_route_b1(pb1, x, x_oh).detach()
    pm2_23 = _soft_route_b2(pb2, x, pm1_det, x_oh)
    F.cross_entropy(pb3(x, pm1_det, pm2_23), y).backward()
    pg1 = sum(float(p.grad.abs().sum().item()) for p in pb1.parameters() if p.grad is not None)
    pg2 = sum(float(p.grad.abs().sum().item()) for p in pb2.parameters() if p.grad is not None)
    pg3 = sum(float(p.grad.abs().sum().item()) for p in pb3.parameters() if p.grad is not None)
    assert pg1 == 0.0 and pg2 > 0.0 and pg3 > 0.0, f"window_w2_pointers L3 leak: g1={pg1}, g2={pg2}, g3={pg3}"

    # Also verify L_2 reaches Block 1 and Block 2, and NOT Block 3
    pb1.zero_grad(set_to_none=True); pb2.zero_grad(set_to_none=True); pb3.zero_grad(set_to_none=True)
    pm1_12 = _soft_route_b1(pb1, x, x_oh)
    pm2_12 = _soft_route_b2(pb2, x, pm1_12, x_oh)
    F.cross_entropy(aux2(x, pm1_12, pm2_12), y).backward()
    pg1_2 = sum(float(p.grad.abs().sum().item()) for p in pb1.parameters() if p.grad is not None)
    pg2_2 = sum(float(p.grad.abs().sum().item()) for p in pb2.parameters() if p.grad is not None)
    pg3_2 = sum(float(p.grad.abs().sum().item()) for p in pb3.parameters() if p.grad is not None)
    assert pg1_2 > 0.0 and pg2_2 > 0.0 and pg3_2 == 0.0, f"window_w2_pointers L2 check failed: {pg1_2}, {pg2_2}, {pg3_2}"

    print("[PASS] 3-layer induction2 gradient isolation verified (w1_rl: 0/0; window_w2 & window_w2_pointers: L3->B1 === 0)!", flush=True)


def run_mode(
    mode: str,
    steps: int,
    batch_size: int,
    group_size: int,
    d_model: int,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    lr_rl: float,
    entropy_coef: float,
    eval_every: int,
    b1_use_rel_bias: bool,
    seed: int,
    device: torch.device,
    vocab_size: int = 32,
    seq_len: int = 32,
) -> Dict[str, Any]:
    set_seed(seed)
    V, L = vocab_size, seq_len
    train_gen = torch.Generator().manual_seed(1000 + seed)
    val_gen = torch.Generator().manual_seed(99999)
    val_x, val_y = sample_induction2(512, V, L, val_gen, device=device)

    # Ground-truth positions p (first A) and q (second B) on val_x for diagnostic rates only
    with torch.no_grad():
        val_p = (val_x[:, :-1] == val_x[:, -1:]).float().argmax(dim=1)  # [512]
        val_b_tok = val_x[torch.arange(512, device=device), val_p + 1]

    history: List[Dict[str, float]] = []
    first_step_ge_99: Optional[int] = None
    time_to_99_s: Optional[float] = None
    fwd_to_99: Optional[Dict[str, int]] = None
    fwd = {"b1": 0, "b2": 0, "b3": 0}

    if mode == "global_bp_3layer":
        net = GlobalBP3Layer(V, L, d_model=d_model, n_heads=4).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            if warmup_steps > 0 and step <= warmup_steps:
                for pg in opt.param_groups:
                    pg["lr"] = lr * (step / float(warmup_steps))
            net.train()
            x, y = sample_induction2(batch_size, V, L, train_gen, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            fwd["b1"] += batch_size
            fwd["b2"] += batch_size
            fwd["b3"] += batch_size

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
                    f"[{mode:18s} | seed {seed} | step {step:5d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | t={elapsed:5.1f}s",
                    flush=True,
                )

    elif mode == "window_w2_3layer":
        wb1 = WindowBlock1Layer(V, L, d_model=d_model, d_m=V, n_heads=4, n_in_m=0).to(device)
        wb2 = WindowBlock1Layer(V, L, d_model=d_model, d_m=V, n_heads=4, n_in_m=1).to(device)
        wb3 = WindowBlock1Layer(V, L, d_model=d_model, d_m=V, n_heads=4, n_in_m=2).to(device)
        opt = torch.optim.AdamW(
            list(wb1.parameters()) + list(wb2.parameters()) + list(wb3.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            wb1.train(); wb2.train(); wb3.train()
            x, y = sample_induction2(batch_size, V, L, train_gen, device=device)
            opt.zero_grad(set_to_none=True)

            # Phase A (no_grad): cache m1_det
            with torch.no_grad():
                m1_cache, _ = wb1(x, [])
            m1_det = m1_cache.detach()
            fwd["b1"] += batch_size

            # Window (1, 2): B1 attached -> B2 local CE
            m1_att, l1 = wb1(x, [])
            _, l2 = wb2(x, [m1_att])
            (0.2 * F.cross_entropy(l2, y) + 0.02 * F.cross_entropy(l1, y)).backward()
            fwd["b1"] += batch_size
            fwd["b2"] += batch_size

            # Window (2, 3): B2 on detached m1 -> B3 final CE (ZERO grad into B1!)
            m2_att, _ = wb2(x, [m1_det])
            _, l3 = wb3(x, [m1_det, m2_att])
            F.cross_entropy(l3, y).backward()
            fwd["b2"] += batch_size
            fwd["b3"] += batch_size

            nn.utils.clip_grad_norm_(list(wb1.parameters()) + list(wb2.parameters()) + list(wb3.parameters()), 1.0)
            opt.step()

            if step % eval_every == 0 or step == steps:
                wb1.eval(); wb2.eval(); wb3.eval()
                with torch.no_grad():
                    m1v, _ = wb1(val_x, [])
                    m2v, _ = wb2(val_x, [m1v])
                    _, lv = wb3(val_x, [m1v, m2v])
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
                    f"[{mode:18s} | seed {seed} | step {step:5d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | t={elapsed:5.1f}s",
                    flush=True,
                )

    elif mode == "w1_rl_3layer":
        b1 = RLBlock1PerPos(V, L, d_model=d_model, use_rel_bias=b1_use_rel_bias).to(device)
        b2 = RLBlock2ContentPointer(V, L, d_model=d_model).to(device)
        b3 = RLBlock3Solver(V, L, d_model=d_model, n_heads=4).to(device)
        opt_b1 = torch.optim.AdamW(b1.parameters(), lr=lr_rl, weight_decay=0.0)
        opt_b2 = torch.optim.AdamW(b2.parameters(), lr=lr_rl, weight_decay=0.0)
        opt_b3 = torch.optim.AdamW(b3.parameters(), lr=lr, weight_decay=1e-4)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            b1.train(); b2.train(); b3.train()
            x, y = sample_induction2(batch_size, V, L, train_gen, device=device)
            opt_b1.zero_grad(set_to_none=True)
            opt_b2.zero_grad(set_to_none=True)
            opt_b3.zero_grad(set_to_none=True)

            # 1. Block 1 samples G routing rollouts per sequence
            p1_logits = b1.policy_logits(x)  # [B, L, L]
            dist1 = torch.distributions.Categorical(logits=p1_logits.unsqueeze(1).expand(batch_size, group_size, L, L))
            ptrs1 = dist1.sample()           # [B, G, L]
            logp1 = dist1.log_prob(ptrs1).sum(dim=-1)  # [B, G]
            ent1 = dist1.entropy().mean()
            fwd["b1"] += batch_size

            x_rep = x.unsqueeze(1).expand(batch_size, group_size, L).reshape(batch_size * group_size, L)
            y_rep = y.unsqueeze(1).expand(batch_size, group_size).reshape(batch_size * group_size)
            with torch.no_grad():
                m1_det = F.one_hot(x_rep.gather(1, ptrs1.reshape(batch_size * group_size, L)), num_classes=V).float().detach()

            # 2. Block 2 reads (x_rep, m1_det) and samples content-dependent pointer a_2 in {0..L-2}
            p2_logits = b2.policy_logits(x_rep, m1_det)  # [B*G, L-1]
            dist2 = torch.distributions.Categorical(logits=p2_logits)
            ptr2 = dist2.sample()                        # [B*G]
            logp2 = dist2.log_prob(ptr2).view(batch_size, group_size)  # [B, G]
            ent2 = dist2.entropy().mean()
            fwd["b2"] += batch_size * group_size

            with torch.no_grad():
                routed2 = x_rep.gather(1, ptr2.unsqueeze(1)).squeeze(1)
                m2_det = F.one_hot(routed2, num_classes=V).float().detach()

            # 3. Block 3 supervised normally on (x_rep, m1_det, m2_det) -> y_rep
            logits3 = b3(x_rep, m1_det, m2_det)
            ce_per = F.cross_entropy(logits3, y_rep, reduction="none")
            ce_per.mean().backward()
            nn.utils.clip_grad_norm_(b3.parameters(), 1.0)
            opt_b3.step()
            fwd["b3"] += batch_size * group_size

            # 4. Shared RL reward R = -CE(Block 3) updates BOTH Block 1 and Block 2 with ZERO cross-layer grad!
            with torch.no_grad():
                rewards = (-ce_per.detach()).view(batch_size, group_size)
                adv = rewards - rewards.mean(dim=1, keepdim=True)
            ent_t = entropy_coef * (1.0 - 0.95 * (step / float(steps)))

            rl1 = -(logp1 * adv).mean() - ent_t * ent1
            rl1.backward()
            nn.utils.clip_grad_norm_(b1.parameters(), 1.0)
            opt_b1.step()

            rl2 = -(logp2 * adv).mean() - ent_t * ent2
            rl2.backward()
            nn.utils.clip_grad_norm_(b2.parameters(), 1.0)
            opt_b2.step()

            if step % eval_every == 0 or step == steps:
                b1.eval(); b2.eval(); b3.eval()
                with torch.no_grad():
                    p1v = b1.policy_logits(val_x).argmax(dim=-1)
                    m1v = F.one_hot(val_x.gather(1, p1v), num_classes=V).float()
                    p2v = b2.policy_logits(val_x, m1v).argmax(dim=-1)
                    b2_tok = val_x.gather(1, p2v.unsqueeze(1)).squeeze(1)
                    m2v = F.one_hot(b2_tok, num_classes=V).float()
                    lv = b3(val_x, m1v, m2v)
                    val_acc = float((lv.argmax(dim=-1) == val_y).float().mean().item())
                    val_ce = float(F.cross_entropy(lv, val_y).item())
                    tgt1 = torch.arange(L, device=device).unsqueeze(0) - 1
                    b1_prev = float((p1v[:, 1:] == tgt1[:, 1:]).float().mean().item())
                    b2_hop1 = float((b2_tok == val_b_tok).float().mean().item())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and val_acc >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append(
                    {
                        "step": step,
                        "val_acc": val_acc,
                        "val_ce": val_ce,
                        "b1_prev_tok": b1_prev,
                        "b2_hop1_acc": b2_hop1,
                        "elapsed_s": elapsed,
                    }
                )
                print(
                    f"[{mode:18s} | seed {seed} | step {step:5d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | b1_prev={b1_prev:5.1%} | b2_B={b2_hop1:5.1%} | t={elapsed:5.1f}s",
                    flush=True,
                )
    elif mode == "global_bp_pointers":
        # EXACT RL architecture (RLBlock1PerPos no rel_bias, RLBlock2ContentPointer, RLBlock3Solver)
        # with differentiable soft pointers m = softmax(logits) @ one_hot(x), trained by full BP.
        b1 = RLBlock1PerPos(V, L, d_model=d_model, use_rel_bias=False).to(device)
        b2 = RLBlock2ContentPointer(V, L, d_model=d_model).to(device)
        b3 = RLBlock3Solver(V, L, d_model=d_model, n_heads=4).to(device)
        all_params = list(b1.parameters()) + list(b2.parameters()) + list(b3.parameters())
        opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=weight_decay)
        val_x_oh = F.one_hot(val_x, num_classes=V).float()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            if warmup_steps > 0 and step <= warmup_steps:
                for pg in opt.param_groups:
                    pg["lr"] = lr * (step / float(warmup_steps))
            b1.train(); b2.train(); b3.train()
            x, y = sample_induction2(batch_size, V, L, train_gen, device=device)
            x_oh = F.one_hot(x, num_classes=V).float()
            opt.zero_grad(set_to_none=True)

            m1 = _soft_route_b1(b1, x, x_oh)
            m2 = _soft_route_b2(b2, x, m1, x_oh)
            loss = F.cross_entropy(b3(x, m1, m2), y)
            loss.backward()
            nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            fwd["b1"] += batch_size
            fwd["b2"] += batch_size
            fwd["b3"] += batch_size

            if step % eval_every == 0 or step == steps:
                b1.eval(); b2.eval(); b3.eval()
                with torch.no_grad():
                    m1v = _soft_route_b1(b1, val_x, val_x_oh)
                    m2v = _soft_route_b2(b2, val_x, m1v, val_x_oh)
                    lv = b3(val_x, m1v, m2v)
                    val_acc = float((lv.argmax(dim=-1) == val_y).float().mean().item())
                    val_ce = float(F.cross_entropy(lv, val_y).item())
                    p1v = b1.policy_logits(val_x).argmax(dim=-1)
                    tgt1 = torch.arange(L, device=device).unsqueeze(0) - 1
                    b1_prev = float((p1v[:, 1:] == tgt1[:, 1:]).float().mean().item())
                    p2v = b2.policy_logits(val_x, m1v).argmax(dim=-1)
                    b2_hop1 = float((val_x.gather(1, p2v.unsqueeze(1)).squeeze(1) == val_b_tok).float().mean().item())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and val_acc >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append(
                    {"step": step, "val_acc": val_acc, "val_ce": val_ce, "b1_prev_tok": b1_prev, "b2_hop1_acc": b2_hop1, "elapsed_s": elapsed}
                )
                print(
                    f"[{mode:18s} | seed {seed} | step {step:5d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | b1_prev={b1_prev:5.1%} | b2_B={b2_hop1:5.1%} | t={elapsed:5.1f}s",
                    flush=True,
                )

    elif mode in ("window_w2_pointers", "window_w2_pointers_linear"):
        # EXACT RL architecture with soft pointers and STRICT w=2 overlapping gradient windows:
        # Block 1 receives L_1 + L_2 ONLY (L_3 -> B1 === 0!); Block 2 receives L_2 + L_3; Block 3 receives L_3.
        # In `window_w2_pointers_linear`, aux1 & aux2 are purely LINEAR (no hidden 3rd attention layer!).
        b1 = RLBlock1PerPos(V, L, d_model=d_model, use_rel_bias=False).to(device)
        b2 = RLBlock2ContentPointer(V, L, d_model=d_model).to(device)
        b3 = RLBlock3Solver(V, L, d_model=d_model, n_heads=4).to(device)
        if mode == "window_w2_pointers_linear":
            aux1: nn.Module = LinearAuxHeadBlock1(V).to(device)
            aux2: nn.Module = LinearAuxHeadBlock2(V).to(device)
        else:
            aux1 = AuxHeadBlock1(V, L, d_model=d_model, n_heads=4).to(device)
            aux2 = RLBlock3Solver(V, L, d_model=d_model, n_heads=4).to(device)
        all_params = (
            list(b1.parameters())
            + list(b2.parameters())
            + list(b3.parameters())
            + list(aux1.parameters())
            + list(aux2.parameters())
        )
        opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=weight_decay)
        val_x_oh = F.one_hot(val_x, num_classes=V).float()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            if warmup_steps > 0 and step <= warmup_steps:
                for pg in opt.param_groups:
                    pg["lr"] = lr * (step / float(warmup_steps))
            b1.train(); b2.train(); b3.train(); aux1.train(); aux2.train()
            x, y = sample_induction2(batch_size, V, L, train_gen, device=device)
            x_oh = F.one_hot(x, num_classes=V).float()
            opt.zero_grad(set_to_none=True)

            # Phase A (no_grad): cache detached m_1 for Window (2, 3)
            with torch.no_grad():
                m1_det = _soft_route_b1(b1, x, x_oh).detach()
            fwd["b1"] += batch_size

            # Window (1, 2): L_1 (aux1) + L_2 (aux2) -> updates B1 and B2 (ZERO from L_3!)
            m1_12 = _soft_route_b1(b1, x, x_oh)
            m2_12 = _soft_route_b2(b2, x, m1_12, x_oh)
            loss_12 = F.cross_entropy(aux1(x, m1_12), y) + F.cross_entropy(aux2(x, m1_12, m2_12), y)
            loss_12.backward()
            fwd["b1"] += batch_size
            fwd["b2"] += batch_size

            # Window (2, 3): L_3 (b3) on detached m_1 -> updates B2 and B3 (STRICTLY ZERO into B1!)
            m2_23 = _soft_route_b2(b2, x, m1_det, x_oh)
            loss_3 = F.cross_entropy(b3(x, m1_det, m2_23), y)
            loss_3.backward()
            fwd["b2"] += batch_size
            fwd["b3"] += batch_size

            nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()

            if step % eval_every == 0 or step == steps:
                b1.eval(); b2.eval(); b3.eval()
                with torch.no_grad():
                    m1v = _soft_route_b1(b1, val_x, val_x_oh)
                    m2v = _soft_route_b2(b2, val_x, m1v, val_x_oh)
                    lv = b3(val_x, m1v, m2v)
                    val_acc = float((lv.argmax(dim=-1) == val_y).float().mean().item())
                    val_ce = float(F.cross_entropy(lv, val_y).item())
                    p1v = b1.policy_logits(val_x).argmax(dim=-1)
                    tgt1 = torch.arange(L, device=device).unsqueeze(0) - 1
                    b1_prev = float((p1v[:, 1:] == tgt1[:, 1:]).float().mean().item())
                    p2v = b2.policy_logits(val_x, m1v).argmax(dim=-1)
                    b2_hop1 = float((val_x.gather(1, p2v.unsqueeze(1)).squeeze(1) == val_b_tok).float().mean().item())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
                if first_step_ge_99 is None and val_acc >= 0.99:
                    first_step_ge_99 = step
                    time_to_99_s = elapsed
                    fwd_to_99 = dict(fwd)
                history.append(
                    {"step": step, "val_acc": val_acc, "val_ce": val_ce, "b1_prev_tok": b1_prev, "b2_hop1_acc": b2_hop1, "elapsed_s": elapsed}
                )
                print(
                    f"[{mode:18s} | seed {seed} | step {step:5d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | b1_prev={b1_prev:5.1%} | b2_B={b2_hop1:5.1%} | t={elapsed:5.1f}s",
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
    p = argparse.ArgumentParser(description="2-Hop Induction (induction2) 3-Stage Benchmark")
    p.add_argument("--modes", nargs="+", default=["global_bp_3layer"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-rl", type=float, default=2e-3)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--entropy-coef", type=float, default=0.02)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--vocab-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--b1-no-relbias", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "results_3_induction2"))
    args = p.parse_args()

    verify_isolation_3layer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running induction2 on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    runs = []
    for m in args.modes:
        for s in args.seeds:
            print(f"\n=== {m} | seed={s} ===", flush=True)
            runs.append(
                run_mode(
                    mode=m,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    group_size=args.group_size,
                    d_model=args.d_model,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    warmup_steps=args.warmup_steps,
                    lr_rl=args.lr_rl,
                    entropy_coef=args.entropy_coef,
                    eval_every=args.eval_every,
                    b1_use_rel_bias=not args.b1_no_relbias,
                    seed=s,
                    device=device,
                    vocab_size=args.vocab_size,
                    seq_len=args.seq_len,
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
    json_path = out_dir / "induction2_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for r in runs:
        xs = [h["step"] for h in r["history"]]
        ys = [100.0 * h["val_acc"] for h in r["history"]]
        ax.plot(xs, ys, linewidth=1.9, label=f"{r['mode']} s{r['seed']} (end={ys[-1]:.1f}%)")
    ax.axhline(100.0 / 32.0, color="gray", linestyle="--", alpha=0.5, label="Random (3.1%)")
    ax.set_title("2-Hop Induction (induction2) — Validation Accuracy (512 seqs)", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("val_acc (%)")
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "induction2_results.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved induction2 results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
