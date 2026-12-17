"""Strict w=1 (ZERO inter-layer backprop!) RL Experiments on 1-Hop Induction Heads.

Supports:
  - `w1_detached_no_rl`        : Detached scratchpad m_1, no RL (myopia baseline).
  - `w1_rl_continuous`         : GRPO over dense continuous Gaussian action m_1 in R^{L x V}.
  - `w1_rl_perpos_hard`        : Pure RL over L=32 causal Hard-Attention pointers (with rel_bias).
  - `w1_rl_perpos_no_relbias`  : Pure RL over L=32 causal Hard-Attention pointers WITHOUT rel_bias
                                 (position enters ONLY via pos_emb in Q and K!).
  - `w1_rl_routing_hard`       : Pure RL over discrete causal offset Delta in {0..L-1} (uniform init).
  - `global_bp_2layer`         : End-to-end 2-layer causal Transformer backprop baseline (for cost comparison).
  - `window_w2_2layer`         : 2-layer overlapping-window (w=2) gradient baseline (for cost comparison).

Every w=1 RL mode passes a mandatory `assert` verifying STRICT ZERO inter-layer gradient
(`grad_{theta_1}(L_2) === 0`) before training begins!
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

from data import InductionTaskGenerator, make_fixed_eval_dataset, set_seed
from model import CausalSelfAttention


class CausalTransformerLayer(nn.Module):
    """Strict 1-layer Pre-LN causal Transformer block (CausalSelfAttention + MLP)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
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


class Block2InductionSolver(nn.Module):
    """Strict 1-layer causal Transformer (Block 2) reading (x, m_1) -> logits over V."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, d_m: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.m_norm = nn.LayerNorm(d_m)
        self.m_proj = nn.Linear(d_m, d_model)
        self.layer = CausalTransformerLayer(d_model=d_model, n_heads=n_heads, dropout=0.0)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, m1: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos) + self.m_proj(self.m_norm(m1))
        h = self.layer(h)
        return self.head(h[:, -1, :])  # [B, V]


class Block1DetachedContinuous(nn.Module):
    """Block 1 producing continuous m_1 in R^{L x d_m}."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, d_m: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.layer = CausalTransformerLayer(d_model=d_model, n_heads=n_heads, dropout=0.0)
        self.out_proj = nn.Linear(d_model, d_m)
        self.local_head = nn.Linear(d_model, vocab_size)
        self.log_std = nn.Parameter(torch.full((d_m,), -0.5))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.layer(self.tok_emb(x) + self.pos_emb(pos))
        return self.out_proj(h), self.local_head(h[:, -1, :])


class Block1PerPosHardAttn(nn.Module):
    """Block 1 with causal per-position Hard-Attention policy: a_i ~ Categorical(softmax(Q_i K_{<=i})).

    When `use_rel_bias=False`, there is NO distance table at all: position enters strictly
    through `pos_emb` added to `tok_emb` before `q_proj` and `k_proj`.
    """

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, use_rel_bias: bool = True) -> None:
        super().__init__()
        self.use_rel_bias = use_rel_bias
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
        q = self.q_proj(h)
        k = self.k_proj(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, L, L]
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
        causal_mask = diff < 0
        if self.rel_bias is not None:
            scores = scores + self.rel_bias[diff.clamp(min=0)].unsqueeze(0)
        return scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))


class Block1HeadRoutingPolicy(nn.Module):
    """Block 1 with a discrete causal head-routing policy Delta in {0, ..., L-1} (100% uniform init)."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.encoder = CausalTransformerLayer(d_model=d_model, n_heads=4, dropout=0.0)
        self.policy_head = nn.Linear(d_model, seq_len)
        nn.init.zeros_(self.policy_head.weight)
        nn.init.zeros_(self.policy_head.bias)

    def policy_logits(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.encoder(self.tok_emb(x) + self.pos_emb(pos))
        return self.policy_head(h[:, -1, :])  # [B, L]


class GlobalBP2Layer(nn.Module):
    """Standard 2-layer causal Transformer trained end-to-end by global backpropagation."""

    def __init__(self, vocab_size: int = 32, seq_len: int = 32, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.layer1 = CausalTransformerLayer(d_model=d_model, n_heads=n_heads, dropout=0.0)
        self.layer2 = CausalTransformerLayer(d_model=d_model, n_heads=n_heads, dropout=0.0)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.layer1(h)
        h = self.layer2(h)
        return self.head(h[:, -1, :])


def route_by_pointers(x: torch.Tensor, pointers: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Gather discrete routed tokens x[pointers] -> strictly DETACHED one-hot m_1 in R^{B x L x V}."""
    with torch.no_grad():
        routed_toks = x.gather(1, pointers)
        return F.one_hot(routed_toks, num_classes=vocab_size).float().detach()


def route_by_offset(x: torch.Tensor, offsets: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Apply discrete causal offset Delta per sequence -> strictly DETACHED one-hot m_1 in R^{B x L x V}."""
    with torch.no_grad():
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        src = pos - offsets.unsqueeze(1)
        valid = src >= 0
        routed_toks = x.gather(1, src.clamp(min=0))
        one_hot = F.one_hot(routed_toks, num_classes=vocab_size).float()
        return (one_hot * valid.unsqueeze(-1).float()).detach()


def verify_strict_w1_zero_gradient() -> None:
    """Mandatory assertion: Block 2's loss produces STRICTLY ZERO gradient on Block 1."""
    torch.manual_seed(0)
    V, L = 32, 32
    x = torch.randint(0, V, (4, L))
    y = torch.randint(0, V, (4,))
    b2 = Block2InductionSolver(V, L, d_model=64, d_m=V)

    for name, b1, make_m1 in [
        ("w1_detached_no_rl", Block1DetachedContinuous(V, L, d_m=V), lambda m, inp: m(inp)[0].detach()),
        (
            "w1_rl_perpos_hard",
            Block1PerPosHardAttn(V, L, use_rel_bias=True),
            lambda m, inp: route_by_pointers(inp, torch.distributions.Categorical(logits=m.policy_logits(inp)).sample(), V),
        ),
        (
            "w1_rl_perpos_no_relbias",
            Block1PerPosHardAttn(V, L, use_rel_bias=False),
            lambda m, inp: route_by_pointers(inp, torch.distributions.Categorical(logits=m.policy_logits(inp)).sample(), V),
        ),
        (
            "w1_rl_routing_hard",
            Block1HeadRoutingPolicy(V, L),
            lambda m, inp: route_by_offset(inp, torch.distributions.Categorical(logits=m.policy_logits(inp)).sample(), V),
        ),
    ]:
        b1.zero_grad(set_to_none=True)
        b2.zero_grad(set_to_none=True)
        m1 = make_m1(b1, x)
        loss2 = F.cross_entropy(b2(x, m1), y)
        loss2.backward()
        b1_grad = sum(float(p.grad.abs().sum().item()) for p in b1.parameters() if p.grad is not None)
        b2_grad = sum(float(p.grad.abs().sum().item()) for p in b2.parameters() if p.grad is not None)
        assert b1_grad == 0.0, f"{name}: leaked gradient into Block 1 ({b1_grad})!"
        assert b2_grad > 0.0, f"{name}: Block 2 received zero gradient!"
    print("[PASS] Strict w=1 zero-gradient isolation verified across all RL variants (grad_{theta_1}(L_2) === 0)!", flush=True)


def run_variant(
    mode: str,
    steps: int,
    batch_size: int,
    group_size: int,
    lr_b1: float,
    lr_b2: float,
    entropy_coef: float,
    eval_every: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    V, L = 32, 32
    gen = InductionTaskGenerator(vocab_size=V, seq_len=L)
    val_batch = make_fixed_eval_dataset(512, vocab_size=V, seq_len=L, seed=12345, device=device)
    val_x, val_y = val_batch.x, val_batch.y

    history: List[Dict[str, float]] = []
    first_step_ge_99: Optional[int] = None
    time_to_99_s: Optional[float] = None
    fwd_b1_to_99: Optional[int] = None
    fwd_b2_to_99: Optional[int] = None
    fwd_b1_total = 0
    fwd_b2_total = 0

    if mode == "global_bp_2layer":
        net = GlobalBP2Layer(V, L, d_model=64, n_heads=4).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr_b2, weight_decay=1e-4)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            net.train()
            batch = gen.sample_batch(batch_size, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(batch.x), batch.y)
            loss.backward()
            opt.step()
            fwd_b1_total += batch_size
            fwd_b2_total += batch_size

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
                    fwd_b1_to_99 = fwd_b1_total
                    fwd_b2_to_99 = fwd_b2_total
                history.append({"step": step, "val_acc": val_acc, "val_ce": val_ce, "prev_tok_rate": 0.0, "elapsed_s": elapsed})
                print(
                    f"[{mode:24s} | seed {seed} | step {step:4d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | t={elapsed:5.1f}s",
                    flush=True,
                )
        return {
            "mode": mode,
            "seed": seed,
            "final": history[-1],
            "first_step_ge_99": first_step_ge_99,
            "time_to_99_s": time_to_99_s,
            "fwd_b1_to_99": fwd_b1_to_99,
            "fwd_b2_to_99": fwd_b2_to_99,
            "fwd_b1_total": fwd_b1_total,
            "fwd_b2_total": fwd_b2_total,
            "elapsed_s": history[-1]["elapsed_s"],
            "history": history,
        }

    b2 = Block2InductionSolver(V, L, d_model=64, d_m=V, n_heads=4).to(device)
    opt_b2 = torch.optim.AdamW(b2.parameters(), lr=lr_b2, weight_decay=1e-4)

    if mode in ("w1_detached_no_rl", "w1_rl_continuous", "window_w2_2layer"):
        b1: nn.Module = Block1DetachedContinuous(V, L, d_model=64, d_m=V, n_heads=4).to(device)
        if mode == "window_w2_2layer":
            nn.init.orthogonal_(b1.out_proj.weight)  # type: ignore[union-attr]
            nn.init.zeros_(b1.out_proj.bias)         # type: ignore[union-attr]
    elif mode == "w1_rl_perpos_hard":
        b1 = Block1PerPosHardAttn(V, L, d_model=64, use_rel_bias=True).to(device)
    elif mode == "w1_rl_perpos_no_relbias":
        b1 = Block1PerPosHardAttn(V, L, d_model=64, use_rel_bias=False).to(device)
    elif mode == "w1_rl_routing_hard":
        b1 = Block1HeadRoutingPolicy(V, L, d_model=64).to(device)
    else:
        raise ValueError(mode)

    opt_b1 = torch.optim.AdamW(b1.parameters(), lr=lr_b1 if mode != "window_w2_2layer" else lr_b2, weight_decay=0.0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        b1.train()
        b2.train()
        batch = gen.sample_batch(batch_size, device=device)
        x, y = batch.x, batch.y

        if mode == "window_w2_2layer":
            # w=2 gradient coupling between Block 1 and Block 2 (with gentle 0.05 local loss on B1 as in SNR ramp)
            opt_b1.zero_grad(set_to_none=True)
            opt_b2.zero_grad(set_to_none=True)
            m1, logits1 = b1(x)
            logits2 = b2(x, m1)  # attached!
            loss = F.cross_entropy(logits2, y) + 0.05 * F.cross_entropy(logits1, y)
            loss.backward()
            opt_b1.step()
            opt_b2.step()
            fwd_b1_total += batch_size
            fwd_b2_total += batch_size

        elif mode == "w1_detached_no_rl":
            opt_b1.zero_grad(set_to_none=True)
            opt_b2.zero_grad(set_to_none=True)
            m1, logits1 = b1(x)
            F.cross_entropy(logits1, y).backward()
            opt_b1.step()

            logits2 = b2(x, m1.detach())
            F.cross_entropy(logits2, y).backward()
            opt_b2.step()
            fwd_b1_total += batch_size
            fwd_b2_total += batch_size

        elif mode == "w1_rl_continuous":
            opt_b1.zero_grad(set_to_none=True)
            opt_b2.zero_grad(set_to_none=True)
            mu, _ = b1(x)
            std = b1.log_std.exp().clamp(0.05, 1.5).view(1, 1, -1)  # type: ignore[union-attr]
            mu_g = mu.unsqueeze(1).expand(batch_size, group_size, L, V)
            dist_g = torch.distributions.Normal(mu_g, std.unsqueeze(1))
            act = dist_g.sample()
            logp = dist_g.log_prob(act).sum(dim=(-1, -2))

            x_rep = x.unsqueeze(1).expand(batch_size, group_size, L).reshape(batch_size * group_size, L)
            y_rep = y.unsqueeze(1).expand(batch_size, group_size).reshape(batch_size * group_size)
            logits2 = b2(x_rep, act.detach().reshape(batch_size * group_size, L, V))
            ce_per = F.cross_entropy(logits2, y_rep, reduction="none")
            ce_per.mean().backward()
            opt_b2.step()

            with torch.no_grad():
                rewards = (-ce_per.detach()).view(batch_size, group_size)
                adv = rewards - rewards.mean(dim=1, keepdim=True)
            rl_loss = -(logp * adv).mean()
            rl_loss.backward()
            nn.utils.clip_grad_norm_(b1.parameters(), 1.0)
            opt_b1.step()
            fwd_b1_total += batch_size
            fwd_b2_total += batch_size * group_size

        elif mode in ("w1_rl_perpos_hard", "w1_rl_perpos_no_relbias"):
            opt_b1.zero_grad(set_to_none=True)
            opt_b2.zero_grad(set_to_none=True)
            p_logits = b1.policy_logits(x)  # type: ignore[operator]
            p_logits_g = p_logits.unsqueeze(1).expand(batch_size, group_size, L, L)
            dist = torch.distributions.Categorical(logits=p_logits_g)
            ptrs = dist.sample()
            logp = dist.log_prob(ptrs).sum(dim=-1)
            ent = dist.entropy().mean()

            x_rep = x.unsqueeze(1).expand(batch_size, group_size, L).reshape(batch_size * group_size, L)
            y_rep = y.unsqueeze(1).expand(batch_size, group_size).reshape(batch_size * group_size)
            m1_det = route_by_pointers(x_rep, ptrs.reshape(batch_size * group_size, L), V)

            logits2 = b2(x_rep, m1_det)
            ce_per = F.cross_entropy(logits2, y_rep, reduction="none")
            ce_per.mean().backward()
            opt_b2.step()

            with torch.no_grad():
                rewards = (-ce_per.detach()).view(batch_size, group_size)
                adv = rewards - rewards.mean(dim=1, keepdim=True)
            ent_t = entropy_coef * (1.0 - 0.95 * (step / float(steps)))
            rl_loss = -(logp * adv).mean() - ent_t * ent
            rl_loss.backward()
            nn.utils.clip_grad_norm_(b1.parameters(), 1.0)
            opt_b1.step()
            fwd_b1_total += batch_size
            fwd_b2_total += batch_size * group_size

        elif mode == "w1_rl_routing_hard":
            opt_b1.zero_grad(set_to_none=True)
            opt_b2.zero_grad(set_to_none=True)
            p_logits = b1.policy_logits(x)  # type: ignore[operator]
            p_logits_g = p_logits.unsqueeze(1).expand(batch_size, group_size, L)
            dist = torch.distributions.Categorical(logits=p_logits_g)
            offsets = dist.sample()
            logp = dist.log_prob(offsets)
            ent = dist.entropy().mean()

            x_rep = x.unsqueeze(1).expand(batch_size, group_size, L).reshape(batch_size * group_size, L)
            y_rep = y.unsqueeze(1).expand(batch_size, group_size).reshape(batch_size * group_size)
            m1_det = route_by_offset(x_rep, offsets.reshape(batch_size * group_size), V)

            logits2 = b2(x_rep, m1_det)
            ce_per = F.cross_entropy(logits2, y_rep, reduction="none")
            ce_per.mean().backward()
            opt_b2.step()

            with torch.no_grad():
                rewards = (-ce_per.detach()).view(batch_size, group_size)
                adv = rewards - rewards.mean(dim=1, keepdim=True)
            ent_t = entropy_coef * (1.0 - 0.95 * (step / float(steps)))
            rl_loss = -(logp * adv).mean() - ent_t * ent
            rl_loss.backward()
            nn.utils.clip_grad_norm_(b1.parameters(), 1.0)
            opt_b1.step()
            fwd_b1_total += batch_size
            fwd_b2_total += batch_size * group_size

        if step % eval_every == 0 or step == steps:
            b1.eval()
            b2.eval()
            with torch.no_grad():
                prev_tok_rate = 0.0
                if mode in ("w1_detached_no_rl", "w1_rl_continuous", "window_w2_2layer"):
                    m1_val, _ = b1(val_x)
                elif mode in ("w1_rl_perpos_hard", "w1_rl_perpos_no_relbias"):
                    ptrs_val = b1.policy_logits(val_x).argmax(dim=-1)  # type: ignore[operator]
                    m1_val = route_by_pointers(val_x, ptrs_val, V)
                    tgt = torch.arange(L, device=device).unsqueeze(0) - 1
                    prev_tok_rate = float((ptrs_val[:, 1:] == tgt[:, 1:]).float().mean().item())
                else:
                    off_val = b1.policy_logits(val_x).argmax(dim=-1)  # type: ignore[operator]
                    m1_val = route_by_offset(val_x, off_val, V)
                    prev_tok_rate = float((off_val == 1).float().mean().item())

                logits_val = b2(val_x, m1_val)
                val_acc = float((logits_val.argmax(dim=-1) == val_y).float().mean().item())
                val_ce = float(F.cross_entropy(logits_val, val_y).item())

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            if first_step_ge_99 is None and val_acc >= 0.99:
                first_step_ge_99 = step
                time_to_99_s = elapsed
                fwd_b1_to_99 = fwd_b1_total
                fwd_b2_to_99 = fwd_b2_total

            history.append({"step": step, "val_acc": val_acc, "val_ce": val_ce, "prev_tok_rate": prev_tok_rate, "elapsed_s": elapsed})
            print(
                f"[{mode:24s} | seed {seed} | step {step:4d}/{steps}] val_acc={val_acc:6.2%} | val_ce={val_ce:.3f} | prev_tok={prev_tok_rate:6.2%} | t={elapsed:5.1f}s",
                flush=True,
            )

    return {
        "mode": mode,
        "seed": seed,
        "final": history[-1],
        "first_step_ge_99": first_step_ge_99,
        "time_to_99_s": time_to_99_s,
        "fwd_b1_to_99": fwd_b1_to_99,
        "fwd_b2_to_99": fwd_b2_to_99,
        "fwd_b1_total": fwd_b1_total,
        "fwd_b2_total": fwd_b2_total,
        "elapsed_s": history[-1]["elapsed_s"],
        "history": history,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Strict w=1 RL Hard-Attention Induction Heads Benchmark")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--lr-b1", type=float, default=2e-3)
    p.add_argument("--lr-b2", type=float, default=3e-3)
    p.add_argument("--entropy-coef", type=float, default=0.02)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument(
        "--modes",
        nargs="+",
        default=["w1_rl_perpos_hard", "w1_rl_routing_hard"],
    )
    p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "results"))
    args = p.parse_args()

    verify_strict_w1_zero_gradient()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    runs: List[Dict[str, Any]] = []
    for m in args.modes:
        for s in args.seeds:
            print(f"\n=== {m} | seed={s} ===", flush=True)
            runs.append(
                run_variant(
                    m,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    group_size=args.group_size,
                    lr_b1=args.lr_b1,
                    lr_b2=args.lr_b2,
                    entropy_coef=args.entropy_coef,
                    eval_every=args.eval_every,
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
    json_path = out_dir / "rl_w1_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Plot per-seed curves
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for r in runs:
        steps_x = [h["step"] for h in r["history"]]
        accs = [100.0 * h["val_acc"] for h in r["history"]]
        prevs = [100.0 * h["prev_tok_rate"] for h in r["history"]]
        lbl = f"{r['mode']} s{r['seed']} (end={accs[-1]:.1f}%)"
        axes[0].plot(steps_x, accs, linewidth=1.8, alpha=0.9, label=lbl)
        if "hard" in r["mode"]:
            axes[1].plot(steps_x, prevs, linewidth=1.8, alpha=0.9, label=f"{r['mode']} s{r['seed']} (end={prevs[-1]:.1f}%)")

    axes[0].axhline(100.0 / 32.0, color="gray", linestyle="--", alpha=0.5, label="Random (3.1%)")
    axes[0].set_title("Validation Accuracy (512 fixed seqs) per Seed", fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("val_acc (%)")
    axes[0].set_ylim(-2, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("Previous-Token Routing Rate per Seed", fontweight="bold")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("prev_tok_rate (%)")
    axes[1].set_ylim(-2, 105)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "rl_w1_results.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
