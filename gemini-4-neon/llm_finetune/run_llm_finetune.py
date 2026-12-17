"""Real Pre-Trained LLM Fine-Tuning Benchmark on RTX 4060 (Overlapping-Window w=2 LoRA vs Global BP LoRA).

Fine-tunes a real cached HuggingFace LLM (default: `Qwen/Qwen2.5-0.5B-Instruct`, 24 layers,
or `Qwen/Qwen2.5-1.5B-Instruct`, 28 layers!) on the 100% uncontaminated ORDP-v9 structured
multi-step reasoning protocol (0% zero-shot exact match before fine-tuning!).

Compares:
  1. `zero_shot`      : Base model before any fine-tuning.
  2. `global_bp_lora` : Standard end-to-end LoRA backpropagation through ALL T layers.
  3. `local_w1_lora`  : Strictly 1-layer local Logit-Lens LoRA (w=1, myopic ablation).
  4. `window_w2_lora` : Overlapping-Window (w=2) LoRA + Logit-Lens + NoProp-DT delta_SNR ramp
                        (ZERO global backprop, O(2) activation VRAM!).

Also runs a real CUDA Peak VRAM scaling benchmark across context lengths L in {256, 512, 1024}!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

logging.getLogger("kernels").setLevel(logging.ERROR)
logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import set_seed
from llm_finetune.lora_window import (
    LLMMode,
    OverlappingWindowLLMTrainer,
    _masked_shifted_ce,
    inject_lora_into_llm,
)
from llm_finetune.novel_tasks import ProtocolExample, build_protocol_splits


def collate_examples(
    examples: List[ProtocolExample],
    tokenizer: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize prompt+completion with prompt tokens masked to -100 in labels."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_seqs = []
    label_seqs = []
    max_len = 0

    for ex in examples:
        p_ids = tokenizer.encode(ex.prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(ex.completion, add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = p_ids + c_ids
        lbl = ([-100] * len(p_ids)) + c_ids
        input_seqs.append(ids)
        label_seqs.append(lbl)
        max_len = max(max_len, len(ids))

    B = len(examples)
    x = torch.full((B, max_len), pad_id, dtype=torch.long)
    y = torch.full((B, max_len), -100, dtype=torch.long)
    for i, (ids, lbl) in enumerate(zip(input_seqs, label_seqs)):
        x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)

    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_llm(
    model: torch.nn.Module,
    tokenizer: Any,
    val_examples: List[ProtocolExample],
    device: torch.device,
    eval_batch_size: int = 8,
    num_gen_eval: int = 20,
) -> Dict[str, Any]:
    """Evaluate held-out completion CE/PPL and strict Exact-Match + Schema accuracy."""
    model.eval()
    ce_sum = 0.0
    tok_count = 0

    for start in range(0, len(val_examples), eval_batch_size):
        chunk = val_examples[start : start + eval_batch_size]
        x, y = collate_examples(chunk, tokenizer, device)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = y[:, 1:]
        valid = targets != -100
        if valid.any():
            ce_sum += F.cross_entropy(logits[valid], targets[valid], reduction="sum").item()
            tok_count += int(valid.sum().item())

    val_ce = ce_sum / max(1, tok_count)
    val_ppl = math.exp(min(val_ce, 20.0))

    # Greedy generation exact-match evaluation on held-out prompts
    exact_hits = 0
    format_hits = 0
    action_hits = 0
    tier_hits = 0
    samples: List[Dict[str, str]] = []

    for ex in val_examples[:num_gen_eval]:
        p_ids = torch.tensor([tokenizer.encode(ex.prompt, add_special_tokens=False)], device=device)
        gen_ids = model.generate(
            p_ids,
            max_new_tokens=48,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(gen_ids[0, p_ids.shape[1] :], skip_special_tokens=True).strip()
        # Truncate right after <<END>> if present
        if "<<END>>" in pred:
            pred = pred[: pred.index("<<END>>") + len("<<END>>")]

        target = ex.completion.strip()
        if pred == target:
            exact_hits += 1
        if "ZONE::" in pred and "TIER::" in pred and "ACTION::" in pred and "<<END>>" in pred:
            format_hits += 1
        # Extract ground-truth action & tier
        gt_action = target.split("ACTION::")[1].split(" >>")[0]
        gt_tier = target.split("TIER::")[1].split(" >>")[0]
        if f"ACTION::{gt_action}" in pred:
            action_hits += 1
        if f"TIER::{gt_tier}" in pred:
            tier_hits += 1

        if len(samples) < 4:
            samples.append({"prompt": ex.prompt.strip(), "target": target, "pred": pred})

    denom = float(max(1, min(num_gen_eval, len(val_examples))))
    return {
        "val_ce": val_ce,
        "val_ppl": val_ppl,
        "exact_match": exact_hits / denom,
        "format_acc": format_hits / denom,
        "action_acc": action_hits / denom,
        "tier_acc": tier_hits / denom,
        "samples": samples,
    }


def benchmark_vram_scaling(
    model_name: str,
    seq_lengths: List[int],
    batch_size: int,
    rank: int,
    device: torch.device,
    use_tuned_lens: bool = True,
    lens_rank: int = 32,
    vram_modes: Sequence[LLMMode] = ("global_bp_lora", "global_bp_ckpt_lora", "streaming_w2_lora"),
) -> Dict[str, List[Dict[str, Any]]]:
    """Measure real CUDA peak VRAM & step latency across sequence lengths."""
    results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in vram_modes}
    if device.type != "cuda":
        return results

    for mode in vram_modes:
        already_oom = False
        for L in seq_lengths:
            if already_oom:
                results[mode].append(
                    {"seq_len": L, "peak_vram_mb": float("nan"), "activation_overhead_mb": float("nan"), "ms": float("nan"), "oom": True}
                )
                print(f"[VRAM Bench | {mode:19s} | B={batch_size}, L={L:4d}] SKIPPED (previous OOM)", flush=True)
                continue
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, local_files_only=True, dtype=torch.bfloat16
                ).to(device)
                layer_params = inject_lora_into_llm(model, rank=rank, alpha=2.0 * rank)
                trainer = OverlappingWindowLLMTrainer(
                    model,
                    layer_params,
                    mode=mode,
                    lr=2e-4,
                    offload_cache=(mode == "window_w2_lora"),
                    logit_chunk_size=128,
                    use_tuned_lens=use_tuned_lens,
                    lens_rank=lens_rank,
                )
                base_mem = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
                torch.cuda.reset_peak_memory_stats(device)

                x = torch.randint(10, 1000, (batch_size, L), device=device)
                y = x.clone()
                t0 = time.perf_counter()
                trainer.train_step(x, y)
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
                act_mb = max(0.0, peak_mb - base_mem)
                results[mode].append(
                    {"seq_len": L, "peak_vram_mb": peak_mb, "activation_overhead_mb": act_mb, "ms": dt_ms, "oom": False}
                )
                print(
                    f"[VRAM Bench | {mode:19s} | B={batch_size}, L={L:4d}] "
                    f"peak={peak_mb:7.1f} MB | +overhead={act_mb:6.1f} MB | {dt_ms:7.1f} ms",
                    flush=True,
                )
                del trainer, model, x, y
            except torch.cuda.OutOfMemoryError:
                already_oom = True
                results[mode].append(
                    {"seq_len": L, "peak_vram_mb": float("nan"), "activation_overhead_mb": float("nan"), "ms": float("nan"), "oom": True}
                )
                print(f"[VRAM Bench | {mode:19s} | B={batch_size}, L={L:4d}] OOM!", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real LLM Overlapping-Window (w=2) LoRA Fine-Tuning Benchmark")
    p.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "global_bp_lora",
            "global_bp_ckpt_lora",
            "local_w1_lora",
            "window_w2_lora",
            "streaming_w2_lora",
            "streaming_w2_tempered",
            "streaming_w2_boost",
            "streaming_w2_tempered_boost",
            "streaming_w2_td_kl",
            "streaming_w2_td_kl_strong",
            "streaming_w2_dpo",
            "streaming_w2_dpo_kl",
        ],
        default=["global_bp_ckpt_lora", "streaming_w2_lora"],
    )
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--no-tuned-lens", action="store_true", help="Disable Residual Tuned Lens on intermediate layers")
    p.add_argument("--lens-rank", type=int, default=32)
    p.add_argument("--lr-ramp-power", type=float, default=0.5, help="Exponent on NoProp delta_SNR per-layer AdamW LR ramp")
    p.add_argument("--sampled-negatives", type=int, default=1024, help="Vocab shortlist size for streaming_w2_lora intermediate pairs")
    p.add_argument("--depth-smoothing-max", type=float, default=0.25, help="Max NoProp-Tempered label smoothing eps_max*(1-alpha_bar_t)")
    p.add_argument("--boost-gamma", type=float, default=1.5, help="Depth-Boosting focal exponent gamma on (1 - p_prev)^gamma")
    p.add_argument("--boost-floor", type=float, default=0.25, help="Minimum token weight floor for Depth-Boosting")
    p.add_argument("--td-kl-weight", type=float, default=0.3, help="Depth-TD KL weight lambda for streaming_w2_td_kl")
    p.add_argument("--td-kl-temp", type=float, default=2.0, help="Depth-TD KL temperature tau")
    p.add_argument("--dpo-weight", type=float, default=0.3, help="Depth-DPO margin loss weight alpha")
    p.add_argument("--dpo-beta", type=float, default=0.5, help="Depth-DPO inverse temperature beta")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--num-gen-eval", type=int, default=20)
    p.add_argument("--vram-bench", action="store_true", help="Also run CUDA VRAM scaling benchmark across L")
    p.add_argument(
        "--vram-modes",
        nargs="+",
        choices=["global_bp_lora", "global_bp_ckpt_lora", "window_w2_lora", "streaming_w2_lora"],
        default=["global_bp_lora", "global_bp_ckpt_lora", "streaming_w2_lora"],
    )
    p.add_argument("--vram-seq-lens", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--vram-batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_tag = args.model_name.split("/")[-1]
    out_dir = Path(args.out_dir) / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Real LLM Fine-Tuning | model={args.model_name} | device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    train_exs, val_exs = build_protocol_splits(num_train=600, num_val=60, seed=2026)

    # 0. Zero-shot baseline before any fine-tuning
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name, local_files_only=True, dtype=torch.bfloat16
    ).to(device)
    zs_metrics = evaluate_llm(base_model, tokenizer, val_exs, device, num_gen_eval=args.num_gen_eval)
    print(
        f"[zero_shot       | base model] val_ce={zs_metrics['val_ce']:.3f} (ppl={zs_metrics['val_ppl']:.2f}) | "
        f"exact={zs_metrics['exact_match']:.2f} | format={zs_metrics['format_acc']:.2f} | "
        f"action={zs_metrics['action_acc']:.2f} | tier={zs_metrics['tier_acc']:.2f}",
        flush=True,
    )
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    all_runs: List[Dict[str, Any]] = []
    completions_report: Dict[str, List[Dict[str, str]]] = {"zero_shot": zs_metrics["samples"]}

    for mode in args.modes:
        set_seed(args.seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, local_files_only=True, dtype=torch.bfloat16
        ).to(device)
        layer_params = inject_lora_into_llm(model, rank=args.rank, alpha=2.0 * args.rank)
        n_trainable = sum(p.numel() for g in layer_params for p in g)
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"\n--- Running {mode} | trainable LoRA={n_trainable:,} / {n_total:,} "
            f"({100.0 * n_trainable / n_total:.2f}%) ---",
            flush=True,
        )

        # Resolve streaming_w2 local-loss ablation presets cleanly
        base_mode: LLMMode = "streaming_w2_lora" if mode.startswith("streaming_w2_") else mode  # type: ignore[assignment]
        eps_max = args.depth_smoothing_max if "tempered" in mode else 0.0
        b_gamma = args.boost_gamma if "boost" in mode else 0.0
        if mode in ("streaming_w2_td_kl", "streaming_w2_dpo_kl"):
            kl_w = args.td_kl_weight
        elif mode == "streaming_w2_td_kl_strong":
            kl_w = 0.8
        else:
            kl_w = 0.0
        dpo_w = args.dpo_weight if "dpo" in mode else 0.0

        trainer = OverlappingWindowLLMTrainer(
            model=model,
            layer_lora_params=layer_params,
            mode=base_mode,
            lr=args.lr,
            offload_cache=(base_mode in ("local_w1_lora", "window_w2_lora")),
            use_tuned_lens=not args.no_tuned_lens,
            lens_rank=args.lens_rank,
            lr_ramp_power=args.lr_ramp_power,
            sampled_negatives=args.sampled_negatives,
            depth_smoothing_max=eps_max,
            boost_gamma=b_gamma,
            boost_floor=args.boost_floor,
            td_kl_weight=kl_w,
            td_kl_temp=args.td_kl_temp,
            dpo_weight=dpo_w,
            dpo_beta=args.dpo_beta,
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        rng_idx = torch.Generator(device="cpu").manual_seed(args.seed + 100)
        history = []
        step_times = []

        for step in range(1, args.steps + 1):
            batch_ids = torch.randint(0, len(train_exs), (args.batch_size,), generator=rng_idx).tolist()
            batch_exs = [train_exs[i] for i in batch_ids]
            x, y = collate_examples(batch_exs, tokenizer, device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            step_out = trainer.train_step(x, y)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times.append((time.perf_counter() - t0) * 1000.0)

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_llm(
                    model,
                    tokenizer,
                    val_exs,
                    device,
                    num_gen_eval=args.num_gen_eval if step == args.steps else 10,
                )
                ev["step"] = step
                ev["train_ce"] = step_out["final_ce"]
                history.append({k: v for k, v in ev.items() if k != "samples"})
                print(
                    f"[{mode:15s} | step {step:3d}/{args.steps}] "
                    f"val_ce={ev['val_ce']:.3f} (ppl={ev['val_ppl']:.2f}) | "
                    f"exact={ev['exact_match']:.2f} | format={ev['format_acc']:.2f} | "
                    f"action={ev['action_acc']:.2f} | tier={ev['tier_acc']:.2f}",
                    flush=True,
                )
                if step == args.steps:
                    completions_report[mode] = ev["samples"]

        peak_vram = (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        all_runs.append(
            {
                "mode": mode,
                "model_name": args.model_name,
                "num_layers": len(model.model.layers),
                "lora_rank": args.rank,
                "final": history[-1],
                "history": history,
                "peak_vram_mb": peak_vram,
                "ms_per_step": sum(step_times) / max(1, len(step_times)),
            }
        )

        del trainer, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    vram_results = {}
    if args.vram_bench:
        print(f"\n=== CUDA Peak VRAM & Speed Scaling Benchmark ({', '.join(args.vram_modes)}) ===", flush=True)
        vram_results = benchmark_vram_scaling(
            args.model_name,
            seq_lengths=args.vram_seq_lens,
            batch_size=args.vram_batch_size,
            rank=args.rank,
            device=device,
            use_tuned_lens=not args.no_tuned_lens,
            lens_rank=args.lens_rank,
            vram_modes=args.vram_modes,
        )

    # Save completions side-by-side
    comp_path = out_dir / "llm_completions.txt"
    with comp_path.open("w", encoding="utf-8") as f:
        for mode_name, samp_list in completions_report.items():
            f.write("=" * 72 + "\n")
            f.write(f"MODE: {mode_name}\n")
            f.write("=" * 72 + "\n")
            for i, s in enumerate(samp_list):
                f.write(f"[Example {i+1}]\nPROMPT:\n{s['prompt']}\n")
                f.write(f"TARGET: {s['target']}\n")
                f.write(f"PRED  : {s['pred']}\n\n")

    # Save JSON + CSV
    with (out_dir / "llm_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "zero_shot": {k: v for k, v in zs_metrics.items() if k != "samples"},
                "runs": all_runs,
                "vram_scaling": vram_results,
            },
            f,
            indent=2,
        )

    with (out_dir / "llm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["mode", "val_ce", "val_ppl", "exact_match", "format_acc", "action_acc", "tier_acc", "peak_vram_mb", "ms_per_step"],
        )
        w.writeheader()
        w.writerow(
            {
                "mode": "zero_shot",
                "val_ce": f"{zs_metrics['val_ce']:.4f}",
                "val_ppl": f"{zs_metrics['val_ppl']:.2f}",
                "exact_match": f"{zs_metrics['exact_match']:.4f}",
                "format_acc": f"{zs_metrics['format_acc']:.4f}",
                "action_acc": f"{zs_metrics['action_acc']:.4f}",
                "tier_acc": f"{zs_metrics['tier_acc']:.4f}",
                "peak_vram_mb": "0.0",
                "ms_per_step": "0.0",
            }
        )
        for r in all_runs:
            fm = r["final"]
            w.writerow(
                {
                    "mode": r["mode"],
                    "val_ce": f"{fm['val_ce']:.4f}",
                    "val_ppl": f"{fm['val_ppl']:.2f}",
                    "exact_match": f"{fm['exact_match']:.4f}",
                    "format_acc": f"{fm['format_acc']:.4f}",
                    "action_acc": f"{fm['action_acc']:.4f}",
                    "tier_acc": f"{fm['tier_acc']:.4f}",
                    "peak_vram_mb": f"{r['peak_vram_mb']:.1f}",
                    "ms_per_step": f"{r['ms_per_step']:.1f}",
                }
            )

    # Plot validation loss + VRAM scaling + Step Speed scaling (if benchmarked)
    n_cols = 3 if vram_results else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.6 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    for r in all_runs:
        steps = [0] + [h["step"] for h in r["history"]]
        ces = [zs_metrics["val_ce"]] + [h["val_ce"] for h in r["history"]]
        fm = r["final"]
        axes[0].plot(
            steps,
            ces,
            marker="o",
            linewidth=2.2,
            label=f"{r['mode']} (Fmt={fm['format_acc']:.0%}, Act={fm['action_acc']:.0%}, {r['ms_per_step']:.0f}ms)",
        )
    axes[0].set_title(f"{model_tag} Quality on ORDP-v9", fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Validation CE Loss (nats)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    if vram_results:
        for mode_name, pts in vram_results.items():
            ok_pts = [p for p in pts if not p["oom"]]
            if ok_pts:
                axes[1].plot(
                    [p["seq_len"] for p in ok_pts],
                    [p["peak_vram_mb"] for p in ok_pts],
                    marker="s",
                    linewidth=2.2,
                    label=mode_name,
                )
                axes[2].plot(
                    [p["seq_len"] for p in ok_pts],
                    [p["ms"] / 1000.0 for p in ok_pts],
                    marker="^",
                    linewidth=2.2,
                    label=mode_name,
                )
        axes[1].axhline(8192.0, color="red", linestyle="--", linewidth=1.3, alpha=0.7, label="RTX 4060 8 GB")
        axes[1].set_title(f"Peak VRAM vs Context $L$ ({model_tag})", fontweight="bold")
        axes[1].set_xlabel("Sequence Length $L$")
        axes[1].set_ylabel("Peak GPU VRAM (MB)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8.0)

        axes[2].set_title(f"Step Time vs Context $L$ ({model_tag})", fontweight="bold")
        axes[2].set_xlabel("Sequence Length $L$")
        axes[2].set_ylabel("Step Time (seconds, log scale)")
        axes[2].set_yscale("log")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_dir / "llm_finetune_results.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved LLM fine-tuning results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
