"""Mandatory sanity tests to execute BEFORE running benchmarks.

Verifies:
1. Synthetic induction task invariants (unique earlier occurrence of A, B = x_{p+1}).
2. NoProp-DT cosine schedule and exact Gaussian posterior mathematical identities.
3. Strict gradient isolation:
   - Mode w=1 (`noprop_pure`, `noprop_scratchpad_detached`):
     grad_{theta_t}(L_{t+1}) is strictly zero (None or norm 0) for all t.
   - Mode w=2 (`hybrid_noprop`, `window_no_rail`):
     grad_{theta_t}(L_{t+1}) is strictly NON-ZERO, while
     grad_{theta_t}(L_{t+2}) is strictly ZERO (None or norm 0) for all t.
4. Myopia control (T=1):
   A single causal Transformer block plateaus near chance (< 25%) on the induction
   task, demonstrating that multi-layer cooperation is structurally required.

Executable either with `pytest tests/test_sanity.py` or `python tests/test_sanity.py`.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

import torch
import torch.nn as nn

# Allow direct execution via `python tests/test_sanity.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import InductionTaskGenerator, make_fixed_eval_dataset, set_seed
from model import CosineNoiseSchedule
from trainer import (
    NoPropTrainer,
    TrainConfig,
    VariantName,
    build_model_for_variant,
    compute_local_loss,
    evaluate_model,
)


def _block_grad_norm(block: nn.Module) -> float:
    """Return total L2 norm of gradients across all parameters of `block` (0.0 if all None)."""
    sq_sum = 0.0
    for p in block.parameters():
        if p.grad is not None:
            sq_sum += float(p.grad.detach().pow(2).sum().item())
    return sq_sum ** 0.5


def _assert_block_grad_zero(block: nn.Module, msg: str) -> None:
    """Assert every parameter of `block` has grad is None or strictly zero norm."""
    for name, p in block.named_parameters():
        if p.grad is not None:
            norm = float(p.grad.detach().abs().max().item())
            assert norm == 0.0, f"{msg} (non-zero grad {norm:.3e} on param '{name}')"


def test_induction_task_invariants() -> None:
    """Verify exact single-occurrence induction constraints."""
    set_seed(0)
    V, L, B = 32, 32, 256
    gen = InductionTaskGenerator(vocab_size=V, seq_len=L)
    batch = gen.sample_batch(batch_size=B, device="cpu")

    assert batch.x.shape == (B, L)
    assert batch.y.shape == (B,)
    assert batch.pos_a.shape == (B,)

    # pos_a must lie strictly in [0, L - 3]
    assert int(batch.pos_a.min().item()) >= 0
    assert int(batch.pos_a.max().item()) <= L - 3

    token_a = batch.x[:, L - 1]
    row = torch.arange(B)

    # A appears at pos_a and nowhere else before L - 1
    assert torch.equal(batch.x[row, batch.pos_a], token_a)
    earlier_counts = (batch.x[:, :-1] == token_a.unsqueeze(1)).sum(dim=1)
    assert torch.all(earlier_counts == 1), "Query token A must appear strictly once before L-1"

    # Target y == x_{pos_a + 1} and y != A
    assert torch.equal(batch.y, batch.x[row, batch.pos_a + 1])
    assert torch.all(batch.y != token_a), "Target B must never equal query token A"


def test_noprop_schedule_and_posterior_identities() -> None:
    """Verify monotonicity, marginal preservation, and exact KL weight identity."""
    T = 4
    sched = CosineNoiseSchedule(num_blocks=T, alpha_bar_min=0.005, alpha_bar_max=0.97)

    # Strictly increasing alpha_bar from ~0 (t=0) to ~1 (t=T)
    ab = sched.alpha_bar
    assert ab[0].item() < 0.02
    assert ab[-1].item() > 0.95
    assert torch.all(ab[1:] > ab[:-1])

    for t in range(1, T + 1):
        idx = t - 1
        ab_prev = ab[t - 1]
        ab_curr = ab[t]
        a_t = sched.post_a[idx]
        b_t = sched.post_b[idx]
        std_t = sched.post_std[idx]

        # Marginal mean preservation: a_t + b_t * sqrt(alpha_bar_{t-1}) == sqrt(alpha_bar_t)
        lhs_mean = a_t + b_t * torch.sqrt(ab_prev)
        assert torch.isclose(lhs_mean, torch.sqrt(ab_curr), atol=1e-5), (
            f"Posterior mean mismatch at t={t}: {lhs_mean} vs {torch.sqrt(ab_curr)}"
        )

        # Marginal variance preservation: b_t^2 * (1 - ab_{t-1}) + std_t^2 == 1 - ab_t
        lhs_var = b_t.pow(2) * (1.0 - ab_prev) + std_t.pow(2)
        assert torch.isclose(lhs_var, 1.0 - ab_curr, atol=1e-5), (
            f"Posterior variance mismatch at t={t}: {lhs_var} vs {1.0 - ab_curr}"
        )

        # Exact ELBO KL weight identity: a_t^2 / sigma_t^2 == SNR(t) - SNR(t-1)
        kl_coeff = a_t.pow(2) / std_t.pow(2)
        assert torch.isclose(kl_coeff, sched.delta_snr[idx], rtol=1e-4, atol=1e-4), (
            f"KL coefficient mismatch at t={t}: {kl_coeff} vs {sched.delta_snr[idx]}"
        )


def test_zero_gradient_leakage_w1() -> None:
    """In mode w=1, dL_{t+1}/dtheta_t must be strictly zero for every t."""
    set_seed(42)
    device = torch.device("cpu")
    T = 4
    task = InductionTaskGenerator(vocab_size=32, seq_len=32)
    batch = task.sample_batch(batch_size=16, device=device)

    for variant in ("noprop_pure", "noprop_scratchpad_detached"):
        v_name: VariantName = variant  # type: ignore[assignment]
        model = build_model_for_variant(v_name, num_blocks=T, d_m=32).to(device)
        trainer = NoPropTrainer(model, v_name, TrainConfig(steps=1), device)
        u_y = model.get_target_embeddings(batch.y)
        m_cache = trainer._phase_a_cache_scratchpads(batch.x, u_y)

        # For every block t_next = t + 1 (0-indexed next_idx in 1..T-1):
        # Backpropagate L_{t+1} and verify ALL earlier blocks (<= t) get strictly zero grad.
        for next_idx in range(1, T):
            model.zero_grad(set_to_none=True)
            z_prev = model.schedule.sample_z(u_y, t=next_idx)
            m_prev = m_cache[next_idx]
            if m_prev is not None:
                m_prev = m_prev.detach()
            u_hat, _ = model.blocks[next_idx](batch.x, z_prev=z_prev, m_prev=m_prev)
            loss_next = compute_local_loss(model, u_hat, u_y, t=next_idx + 1)
            loss_next.backward()

            # Block t+1 itself must receive a real gradient
            assert _block_grad_norm(model.blocks[next_idx]) > 0.0, (
                f"[{variant}] Block {next_idx + 1} received zero grad from its own loss"
            )
            # Every block <= t must receive strictly ZERO gradient
            for prev_idx in range(next_idx):
                _assert_block_grad_zero(
                    model.blocks[prev_idx],
                    f"[{variant}] Gradient leak from L_{next_idx + 1} into block {prev_idx + 1}",
                )


def test_bounded_gradient_leakage_w2() -> None:
    """In mode w=2, dL_{t+1}/dtheta_t != 0, whereas dL_{t+2}/dtheta_t === 0 for every t."""
    set_seed(42)
    device = torch.device("cpu")
    T = 4
    task = InductionTaskGenerator(vocab_size=32, seq_len=32)
    batch = task.sample_batch(batch_size=16, device=device)

    for variant in ("hybrid_noprop", "window_no_rail"):
        v_name: VariantName = variant  # type: ignore[assignment]
        model = build_model_for_variant(v_name, num_blocks=T, d_m=32).to(device)
        trainer = NoPropTrainer(model, v_name, TrainConfig(steps=1), device)
        u_y = model.get_target_embeddings(batch.y)
        m_cache = trainer._phase_a_cache_scratchpads(batch.x, u_y)

        # Test every window (idx, idx + 1) representing blocks (t, t+1)
        for idx in range(T - 1):
            model.zero_grad(set_to_none=True)
            z_prev_1: Optional[torch.Tensor] = (
                model.schedule.sample_z(u_y, t=idx) if model.cfg.use_rail else None
            )
            z_prev_2: Optional[torch.Tensor] = (
                model.schedule.sample_z(u_y, t=idx + 1) if model.cfg.use_rail else None
            )
            m_prev = m_cache[idx]
            assert m_prev is not None
            m_prev = m_prev.detach()

            # Forward pair (idx, idx + 1) with attached scratchpad m_mid
            _, m_mid = model.blocks[idx](batch.x, z_prev=z_prev_1, m_prev=m_prev)
            u_hat_2, _ = model.blocks[idx + 1](batch.x, z_prev=z_prev_2, m_prev=m_mid)
            loss_2 = compute_local_loss(model, u_hat_2, u_y, t=idx + 2)
            loss_2.backward()

            # 1-hop gradient: dL_{t+1}/dtheta_t MUST be strictly non-zero
            grad_t = _block_grad_norm(model.blocks[idx])
            grad_t1 = _block_grad_norm(model.blocks[idx + 1])
            assert grad_t > 0.0, (
                f"[{variant}] Expected non-zero 1-hop grad dL_{idx + 2}/dtheta_{idx + 1}, got 0"
            )
            assert grad_t1 > 0.0, (
                f"[{variant}] Expected non-zero direct grad dL_{idx + 2}/dtheta_{idx + 2}, got 0"
            )

            # >=2-hop gradient: for every block k <= idx - 1 (i.e. distance >= 2 from idx + 1),
            # dL_{t+2}/dtheta_t MUST be strictly zero!
            for earlier_idx in range(idx):
                _assert_block_grad_zero(
                    model.blocks[earlier_idx],
                    f"[{variant}] >=2-hop gradient leak from L_{idx + 2} into block {earlier_idx + 1}",
                )


def test_myopia_control_single_block() -> None:
    """Verify that a T=1 single-block model plateaus near chance on the induction task."""
    set_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Even with direct end-to-end CE (`global_bp`), 1 causal Transformer layer cannot solve induction.
    model = build_model_for_variant(
        variant="global_bp",
        vocab_size=32,
        seq_len=32,
        num_blocks=1,
        d_model=64,
        n_heads=4,
        d_m=32,
    ).to(device)

    task = InductionTaskGenerator(vocab_size=32, seq_len=32)
    eval_batch = make_fixed_eval_dataset(
        num_samples=512, vocab_size=32, seq_len=32, seed=999, device=device
    )

    train_cfg = TrainConfig(
        steps=400,
        batch_size=128,
        lr=3e-3,
        eval_every=400,
    )
    trainer = NoPropTrainer(model, "global_bp", train_cfg, device)
    trainer.train(task_gen=task, eval_batch=eval_batch, verbose=False)

    metrics = evaluate_model(model, eval_batch, step=400, train_loss=0.0)
    # Theoretical 1-layer bag-of-words upper bound is ~8-10% (chance 3.1%).
    # Must remain well below 25%, proving multi-layer cooperation is indispensable.
    assert metrics.fr_acc < 0.25, (
        f"Myopia control failed! T=1 model reached {metrics.fr_acc:.3f} accuracy "
        f"(expected < 0.25 near chance)."
    )


def run_all_sanity_tests() -> None:
    """Run all mandatory sanity checks sequentially with clear status prints."""
    tests = [
        ("Induction task invariants", test_induction_task_invariants),
        ("NoProp-DT schedule & posterior identities", test_noprop_schedule_and_posterior_identities),
        ("Zero gradient leakage (w=1)", test_zero_gradient_leakage_w1),
        ("Bounded gradient leakage (w=2)", test_bounded_gradient_leakage_w2),
        ("Myopia control (T=1 plateaus near chance)", test_myopia_control_single_block),
    ]
    for label, fn in tests:
        fn()
        print(f"[PASS] {label}")
    print("\nAll mandatory sanity tests passed.")


if __name__ == "__main__":
    run_all_sanity_tests()
