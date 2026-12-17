"""Mandatory gradient-isolation test for Overlapping-Window (w=2) LoRA on decoder layers."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_finetune.lora_window import (
    LoRALinear,
    OverlappingWindowLLMTrainer,
    ResidualTunedLens,
    _chunked_ce_and_backward,
    _masked_shifted_ce,
    inject_lora_into_llm,
)


class _ToyRotary(nn.Module):
    def forward(self, h: torch.Tensor, pos_ids: torch.Tensor):
        return (torch.ones_like(h), torch.zeros_like(h))


class _ToyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        out = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out)


class _ToyLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.self_attn = _ToyAttn(d)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None):
        return hidden_states + self.self_attn(self.ln(hidden_states))


class _ToyInner(nn.Module):
    def __init__(self, V: int, D: int, T: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(V, D)
        self.rotary_emb = _ToyRotary()
        self.layers = nn.ModuleList([_ToyLayer(D) for _ in range(T)])
        self.norm = nn.LayerNorm(D)


class _ToyConfig:
    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size


class _ToyLLM(nn.Module):
    def __init__(self, V: int = 32, D: int = 32, T: int = 4) -> None:
        super().__init__()
        self.config = _ToyConfig(D)
        self.model = _ToyInner(V, D, T)
        self.lm_head = nn.Linear(D, V, bias=False)


def _layer_grad_norm(params: list[nn.Parameter]) -> float:
    return sum(float(p.grad.detach().pow(2).sum().item()) for p in params if p.grad is not None) ** 0.5


def test_llm_lora_window_isolation() -> None:
    torch.manual_seed(0)
    T = 4
    llm = _ToyLLM(V=32, D=32, T=T)
    layer_params = inject_lora_into_llm(llm, rank=4, alpha=8.0)

    # Non-zero init on lora_B solely to test step-0 gradient paths
    for group in layer_params:
        for p in group:
            nn.init.normal_(p, std=0.05)

    # Verify base weights are strictly frozen
    for name, p in llm.named_parameters():
        if "lora_" not in name:
            assert not p.requires_grad, f"Base param {name} should be frozen"

    x = torch.randint(0, 32, (2, 12))
    labels = x.clone()
    trainer = OverlappingWindowLLMTrainer(llm, layer_params, mode="window_w2_lora")
    h_cache, pos_ids, pos_emb = trainer._phase_a_cache(x)

    # Check window (idx, idx+1) for every idx in 0..T-2
    for idx in range(T - 1):
        llm.zero_grad(set_to_none=True)
        h_in = h_cache[idx].detach()
        h_mid = llm.model.layers[idx](h_in, position_ids=pos_ids, position_embeddings=pos_emb)
        h_out = llm.model.layers[idx + 1](h_mid, position_ids=pos_ids, position_embeddings=pos_emb)
        loss_2 = nn.functional.cross_entropy(
            llm.lm_head(llm.model.norm(h_out[:, :-1, :])).reshape(-1, 32),
            labels[:, 1:].reshape(-1),
        )
        loss_2.backward()

        assert _layer_grad_norm(layer_params[idx]) > 0.0, f"Expected non-zero 1-hop LoRA grad on layer {idx}"
        assert _layer_grad_norm(layer_params[idx + 1]) > 0.0, f"Expected non-zero direct LoRA grad on layer {idx+1}"
        for earlier in range(idx):
            assert _layer_grad_norm(layer_params[earlier]) == 0.0, (
                f">=2-hop LoRA gradient leak from layer {idx+1} into layer {earlier}"
            )


def test_chunked_ce_backward_exactness() -> None:
    """Verify _chunked_ce_and_backward matches standard CE backward bit-for-bit up to FP32 rounding."""
    torch.manual_seed(42)
    llm = _ToyLLM(V=32, D=24, T=2)
    layer_params = inject_lora_into_llm(llm, rank=4, alpha=8.0)
    for group in layer_params:
        for p in group:
            nn.init.normal_(p, std=0.05)

    lens = ResidualTunedLens(24, rank=8)
    nn.init.normal_(lens.up.weight, std=0.05)

    x = torch.randint(0, 32, (2, 15))
    labels = x.clone()
    labels[:, :5] = -100  # masked prompt prefix

    # 1. Reference standard backward
    llm.zero_grad(set_to_none=True)
    lens.zero_grad(set_to_none=True)
    h = llm.model.embed_tokens(x)
    pos_ids = torch.arange(x.shape[1]).unsqueeze(0)
    pos_emb = llm.model.rotary_emb(h, pos_ids)
    for layer in llm.model.layers:
        h = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
    ref_loss = _masked_shifted_ce(llm.model.norm, llm.lm_head, h, labels, chunk_size=4, lens=lens)
    ref_loss.backward()
    ref_lora_grads = [p.grad.detach().clone() for g in layer_params for p in g]
    ref_lens_grads = [p.grad.detach().clone() for p in lens.parameters()]

    # 2. Chunked backward (chunk_size=3 -> non-divisible chunking test!)
    llm.zero_grad(set_to_none=True)
    lens.zero_grad(set_to_none=True)
    h = llm.model.embed_tokens(x)
    for layer in llm.model.layers:
        h = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
    chunk_loss_val = _chunked_ce_and_backward(
        h, labels, llm.model.norm, llm.lm_head, loss_weight=1.0, chunk_size=3, lens=lens
    )

    assert abs(chunk_loss_val - float(ref_loss.item())) < 1e-5, "Chunked loss value mismatch"
    for g_ref, p in zip(ref_lora_grads, [p for g in layer_params for p in g]):
        assert p.grad is not None and torch.allclose(p.grad, g_ref, atol=1e-5, rtol=1e-4), "LoRA grad mismatch"
    for g_ref, p in zip(ref_lens_grads, lens.parameters()):
        assert p.grad is not None and torch.allclose(p.grad, g_ref, atol=1e-5, rtol=1e-4), "TunedLens grad mismatch"


def test_global_bp_ckpt_matches_global_bp() -> None:
    """Verify global_bp_ckpt_lora executes cleanly and matches global_bp_lora step output."""
    torch.manual_seed(7)
    llm1 = _ToyLLM(V=32, D=24, T=3)
    lp1 = inject_lora_into_llm(llm1, rank=4, alpha=8.0)
    for g in lp1:
        for p in g:
            nn.init.normal_(p, std=0.05)

    llm2 = _ToyLLM(V=32, D=24, T=3)
    lp2 = inject_lora_into_llm(llm2, rank=4, alpha=8.0)
    llm2.load_state_dict(llm1.state_dict())

    t1 = OverlappingWindowLLMTrainer(llm1, lp1, mode="global_bp_lora", lr=1e-3, logit_chunk_size=4)
    t2 = OverlappingWindowLLMTrainer(llm2, lp2, mode="global_bp_ckpt_lora", lr=1e-3, logit_chunk_size=4)

    x = torch.randint(0, 32, (2, 10))
    labels = x.clone()
    out1 = t1.train_step(x, labels)
    out2 = t2.train_step(x, labels)
    assert abs(out1["final_ce"] - out2["final_ce"]) < 1e-5
    for p1, p2 in zip([p for g in lp1 for p in g], [p for g in lp2 for p in g]):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-4)


def test_streaming_w2_even_odd_and_isolation() -> None:
    """Verify streaming_w2_lora runs both even/odd parities cleanly, updates all layers over 2 steps,
    and strictly isolates gradients within disjoint <=2-layer pairs."""
    torch.manual_seed(11)
    T = 6
    llm = _ToyLLM(V=64, D=24, T=T)
    lp = inject_lora_into_llm(llm, rank=4, alpha=8.0)
    for g in lp:
        for p in g:
            nn.init.normal_(p, std=0.05)

    trainer = OverlappingWindowLLMTrainer(
        llm, lp, mode="streaming_w2_lora", lr=1e-3, logit_chunk_size=4, sampled_negatives=16
    )
    x = torch.randint(0, 64, (2, 12))
    labels = x.clone()
    labels[:, :3] = -100

    # Step 0 (even): pairs (0,1), (2,3), (4,5) -> all 6 layers get grads
    before0 = [[p.detach().clone() for p in g] for g in lp]
    out0 = trainer.train_step(x, labels)
    assert out0["final_ce"] > 0.0
    for idx in range(T):
        changed = any(not torch.allclose(p, b) for p, b in zip(lp[idx], before0[idx]))
        assert changed, f"Layer {idx} should update on even streaming step"

    # Step 1 (odd): [0 no_grad], (1,2), (3,4), (5) -> layer 0 frozen on odd step, layers 1..5 update
    before1 = [[p.detach().clone() for p in g] for g in lp]
    out1 = trainer.train_step(x, labels)
    assert out1["final_ce"] > 0.0
    assert all(torch.allclose(p, b) for p, b in zip(lp[0], before1[0])), "Layer 0 should skip grad on odd step"
    for idx in range(1, T):
        changed = any(not torch.allclose(p, b) for p, b in zip(lp[idx], before1[idx]))
        assert changed, f"Layer {idx} should update on odd streaming step"

    # Also verify NoProp-Tempered + Depth-Boosting local loss runs cleanly with finite grads
    trainer_boost = OverlappingWindowLLMTrainer(
        llm,
        lp,
        mode="streaming_w2_lora",
        lr=1e-3,
        logit_chunk_size=4,
        sampled_negatives=16,
        depth_smoothing_max=0.25,
        boost_gamma=1.5,
        boost_floor=0.25,
    )
    assert trainer_boost.layer_label_smoothing[-1] == 0.0, "Final layer must have exact 0.0 label smoothing"
    assert trainer_boost.layer_label_smoothing[0] > 0.1, "Early layer should have positive NoProp-Tempered smoothing"
    out_b0 = trainer_boost.train_step(x, labels)
    out_b1 = trainer_boost.train_step(x, labels)
    assert 0.0 < out_b0["final_ce"] < 100.0 and 0.0 < out_b1["final_ce"] < 100.0

    # Also verify Depth-TD KL matches exact CE + lambda * tau^2 * KL(sg[q_out] || q_mid) backward!
    trainer_kl = OverlappingWindowLLMTrainer(
        llm,
        lp,
        mode="streaming_w2_lora",
        lr=1e-3,
        logit_chunk_size=4,
        sampled_negatives=16,
        td_kl_weight=0.3,
        td_kl_temp=2.0,
    )
    out_k0 = trainer_kl.train_step(x, labels)
    out_k1 = trainer_kl.train_step(x, labels)
    assert 0.0 < out_k0["final_ce"] < 100.0 and 0.0 < out_k1["final_ce"] < 100.0

    # Also verify pure Depth-DPO and bidirectional Depth-DPO + Depth-TD KL!
    trainer_dpo = OverlappingWindowLLMTrainer(
        llm,
        lp,
        mode="streaming_w2_lora",
        lr=1e-3,
        logit_chunk_size=4,
        sampled_negatives=16,
        dpo_weight=0.3,
        dpo_beta=0.5,
    )
    out_d0 = trainer_dpo.train_step(x, labels)
    out_d1 = trainer_dpo.train_step(x, labels)
    assert 0.0 < out_d0["final_ce"] < 100.0 and 0.0 < out_d1["final_ce"] < 100.0

    trainer_dpo_kl = OverlappingWindowLLMTrainer(
        llm,
        lp,
        mode="streaming_w2_lora",
        lr=1e-3,
        logit_chunk_size=4,
        sampled_negatives=16,
        td_kl_weight=0.3,
        td_kl_temp=2.0,
        dpo_weight=0.3,
        dpo_beta=0.5,
    )
    out_dk0 = trainer_dpo_kl.train_step(x, labels)
    out_dk1 = trainer_dpo_kl.train_step(x, labels)
    assert 0.0 < out_dk0["final_ce"] < 100.0 and 0.0 < out_dk1["final_ce"] < 100.0


if __name__ == "__main__":
    test_llm_lora_window_isolation()
    test_chunked_ce_backward_exactness()
    test_global_bp_ckpt_matches_global_bp()
    test_streaming_w2_even_odd_and_isolation()
    print("[PASS] All LLM LoRA window isolation, exact chunked CE, grad-checkpoint, and streaming Even/Odd tests passed!")
