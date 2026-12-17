"""Main experiment runner for Split-Channel NoProp-DT ablations and d_m phase transition.

Capabilities:
1. Ablation benchmark across all 5 variants on identical architectures and seeds:
   - `global_bp`
   - `noprop_pure`
   - `noprop_scratchpad_detached`
   - `window_no_rail`
   - `hybrid_noprop`
2. Phase-transition sweep over d_m in {0, 2, 4, 8, 16, 32, 64} for `hybrid_noprop`.
3. Dual evaluation (Teacher-Forced vs Free-Running), Early Exit per block,
   post-training linear probe on m_1 -> x_{i-1}, peak VRAM & ms/step profiling.
4. Automatic CSV/JSON export and publication-grade Matplotlib figures.

Example usage:
    python run_experiments.py --mode all --steps 3000 --seeds 0 1 2
    python run_experiments.py --mode ablation --steps 2000 --seeds 0
    python run_experiments.py --mode sweep --steps 2000 --seeds 0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for scripts/servers
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import InductionTaskGenerator, make_fixed_eval_dataset, set_seed
from probes import run_previous_token_probe
from trainer import (
    ALL_VARIANTS,
    NoPropTrainer,
    TrainConfig,
    VariantName,
    build_model_for_variant,
)

DEFAULT_DM_SWEEP: List[int] = [0, 2, 4, 8, 16, 32, 64]

VARIANT_LABELS: Dict[str, str] = {
    "global_bp": "Global BP (ceiling)",
    "noprop_pure": "NoProp Pure (dm=0, w=1)",
    "noprop_scratchpad_detached": "NoProp + Detached m (w=1)",
    "window_no_rail": "Window w=2 (No Rail)",
    "hybrid_noprop": "Hybrid NoProp (dm=32, w=2)",
}

VARIANT_COLORS: Dict[str, str] = {
    "global_bp": "#1f77b4",
    "noprop_pure": "#d62728",
    "noprop_scratchpad_detached": "#ff7f0e",
    "window_no_rail": "#9467bd",
    "hybrid_noprop": "#2ca02c",
}


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def run_single_experiment(
    variant: VariantName,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    d_m_override: int | None = None,
) -> Dict[str, Any]:
    """Train, evaluate, and probe a single (variant, d_m, seed) run."""
    set_seed(seed)
    d_m = args.d_m if d_m_override is None else d_m_override

    model = build_model_for_variant(
        variant=variant,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        num_blocks=args.num_blocks,
        d_model=args.d_model,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        d_m=d_m,
        embed_type=args.embed_type,
        eta=args.eta,
    )

    task_gen = InductionTaskGenerator(vocab_size=args.vocab_size, seq_len=args.seq_len)
    eval_batch = make_fixed_eval_dataset(
        num_samples=args.eval_samples,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        seed=99999,
        device=device,
    )

    train_cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        eval_batch_size=args.eval_batch_size,
    )

    trainer = NoPropTrainer(
        model=model,
        variant=variant,
        train_cfg=train_cfg,
        device=device,
    )

    result = trainer.train(task_gen=task_gen, eval_batch=eval_batch, verbose=not args.quiet)

    # Post-training linear probe on m_1 -> x_{i-1}
    probe_res = run_previous_token_probe(
        model=model,
        device=device,
        num_train_seqs=args.probe_train_seqs,
        num_val_seqs=args.probe_val_seqs,
        probe_steps=args.probe_steps,
        seed=7000 + seed,
    )
    result["seed"] = seed
    result["d_m"] = model.cfg.d_m
    result["probe"] = probe_res.to_dict()

    if not args.quiet:
        fm = result["final_metrics"]
        print(
            f"==> DONE [{variant} | dm={model.cfg.d_m} | seed={seed}] "
            f"FR={fm['fr_acc']:.3f} | TF={fm['tf_acc']:.3f} | "
            f"Probe(m1->x_{{i-1}})={probe_res.val_acc:.3f} | "
            f"VRAM={result['peak_vram_mb']:.1f}MB | "
            f"{result['ms_per_step']:.2f} ms/step\n",
            flush=True,
        )
    return result


def save_summary_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    """Write flat summary metrics of runs into a CSV file."""
    if not rows:
        return
    fieldnames = [
        "experiment",
        "variant",
        "d_m",
        "seed",
        "num_blocks",
        "fr_acc",
        "tf_acc",
        "exposure_bias_gap",
        "fr_early_exit",
        "tf_early_exit",
        "probe_val_acc",
        "probe_induction_pos_acc",
        "peak_vram_mb",
        "ms_per_step",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            fm = r["final_metrics"]
            pr = r["probe"]
            writer.writerow(
                {
                    "experiment": r.get("experiment", ""),
                    "variant": r["variant"],
                    "d_m": r["d_m"],
                    "seed": r["seed"],
                    "num_blocks": r["model_config"]["num_blocks"],
                    "fr_acc": f"{fm['fr_acc']:.6f}",
                    "tf_acc": f"{fm['tf_acc']:.6f}",
                    "exposure_bias_gap": f"{fm['exposure_bias_gap']:.6f}",
                    "fr_early_exit": json.dumps([round(v, 4) for v in fm["fr_early_exit"]]),
                    "tf_early_exit": json.dumps([round(v, 4) for v in fm["tf_early_exit"]]),
                    "probe_val_acc": f"{pr['val_acc']:.6f}",
                    "probe_induction_pos_acc": f"{pr['induction_pos_acc']:.6f}",
                    "peak_vram_mb": f"{r['peak_vram_mb']:.3f}",
                    "ms_per_step": f"{r['ms_per_step']:.3f}",
                }
            )


def plot_ablation_figures(
    ablation_runs: List[Dict[str, Any]],
    out_dir: Path,
    vocab_size: int,
) -> None:
    """Generate convergence, exposure-bias/probe bar chart, and Early Exit plots."""
    if not ablation_runs:
        return

    by_variant: Dict[str, List[Dict[str, Any]]] = {}
    for run in ablation_runs:
        by_variant.setdefault(run["variant"], []).append(run)

    ordered_variants = [v for v in ALL_VARIANTS if v in by_variant]

    # --- Figure 1: Convergence curves (Free-Running & Teacher-Forced) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for variant in ordered_variants:
        runs = by_variant[variant]
        steps = np.array([h["step"] for h in runs[0]["history"]])
        fr_mat = np.array([[h["fr_acc"] for h in r["history"]] for r in runs])
        tf_mat = np.array([[h["tf_acc"] for h in r["history"]] for r in runs])

        color = VARIANT_COLORS.get(variant, None)
        label = VARIANT_LABELS.get(variant, variant)

        for ax, mat in ((axes[0], fr_mat), (axes[1], tf_mat)):
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            ax.plot(steps, mean, label=label, color=color, linewidth=2.0)
            if len(runs) > 1:
                ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.18)

    chance = 1.0 / float(vocab_size)
    for ax, title in (
        (axes[0], "Free-Running Inference Accuracy"),
        (axes[1], "Teacher-Forced Accuracy (Exposure Bias Check)"),
    ):
        ax.axhline(chance, color="gray", linestyle="--", linewidth=1.0, label="Chance (1/V)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Induction Head Task: Ablation Convergence Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_convergence.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Final FR vs TF Accuracy + Linear Probe on m_1 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x_pos = np.arange(len(ordered_variants))
    short_labels = [v.replace("_", "\n") for v in ordered_variants]

    fr_means, fr_stds = [], []
    tf_means, tf_stds = [], []
    pr_means, pr_stds = [], []
    for v in ordered_variants:
        runs = by_variant[v]
        fr_vals = [r["final_metrics"]["fr_acc"] for r in runs]
        tf_vals = [r["final_metrics"]["tf_acc"] for r in runs]
        pr_vals = [r["probe"]["val_acc"] for r in runs]
        fr_means.append(float(np.mean(fr_vals)))
        fr_stds.append(float(np.std(fr_vals)))
        tf_means.append(float(np.mean(tf_vals)))
        tf_stds.append(float(np.std(tf_vals)))
        pr_means.append(float(np.mean(pr_vals)))
        pr_stds.append(float(np.std(pr_vals)))

    w = 0.36
    axes[0].bar(x_pos - w / 2, fr_means, w, yerr=fr_stds, capsize=4, label="Free-Running", color="#2ca02c")
    axes[0].bar(x_pos + w / 2, tf_means, w, yerr=tf_stds, capsize=4, label="Teacher-Forced", color="#1f77b4", alpha=0.8)
    axes[0].axhline(chance, color="gray", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_labels, fontsize=8.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Final Accuracy")
    axes[0].set_title("Exposure Bias: Free-Running vs Teacher-Forced", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    bar_colors = [VARIANT_COLORS.get(v, "#555555") for v in ordered_variants]
    axes[1].bar(x_pos, pr_means, 0.55, yerr=pr_stds, capsize=4, color=bar_colors)
    axes[1].axhline(chance, color="gray", linestyle="--", linewidth=1.0, label="Chance (1/V)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Probe Accuracy")
    axes[1].set_title("Linear Probe on $m_1[i] \\to x_{i-1}$ (Prev-Token Head)", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "ablation_exposure_and_probe.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Early Exit Accuracy across blocks t = 1..T ---
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for v in ordered_variants:
        runs = by_variant[v]
        ee_mat = np.array([r["final_metrics"]["fr_early_exit"] for r in runs])
        T = ee_mat.shape[1]
        blocks = np.arange(1, T + 1)
        mean = ee_mat.mean(axis=0)
        std = ee_mat.std(axis=0)
        color = VARIANT_COLORS.get(v, None)
        ax.plot(blocks, mean, marker="o", linewidth=2.0, color=color, label=VARIANT_LABELS.get(v, v))
        if len(runs) > 1:
            ax.fill_between(blocks, mean - std, mean + std, color=color, alpha=0.18)

    ax.axhline(chance, color="gray", linestyle="--", linewidth=1.0, label="Chance (1/V)")
    ax.set_xticks(blocks)
    ax.set_xlabel("Block Index $t$")
    ax.set_ylabel("Free-Running Early-Exit Accuracy ($\\hat{u}_t$)")
    ax.set_ylim(-0.02, 1.06)
    ax.set_title("Early Exit Profile Across Blocks", fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_early_exit.png", dpi=180)
    plt.close(fig)


def plot_phase_transition(
    sweep_runs: List[Dict[str, Any]],
    out_dir: Path,
    vocab_size: int,
) -> None:
    """Plot phase transition curve of Free-Running accuracy and m_1 probe vs d_m."""
    if not sweep_runs:
        return

    by_dm: Dict[int, List[Dict[str, Any]]] = {}
    for run in sweep_runs:
        by_dm.setdefault(int(run["d_m"]), []).append(run)

    dms = sorted(by_dm.keys())
    fr_m, fr_s = [], []
    tf_m, tf_s = [], []
    pr_m, pr_s = [], []

    for dm in dms:
        runs = by_dm[dm]
        fr_vals = [r["final_metrics"]["fr_acc"] for r in runs]
        tf_vals = [r["final_metrics"]["tf_acc"] for r in runs]
        pr_vals = [r["probe"]["val_acc"] for r in runs]
        fr_m.append(float(np.mean(fr_vals)))
        fr_s.append(float(np.std(fr_vals)))
        tf_m.append(float(np.mean(tf_vals)))
        tf_s.append(float(np.std(tf_vals)))
        pr_m.append(float(np.mean(pr_vals)))
        pr_s.append(float(np.std(pr_vals)))

    x_idx = np.arange(len(dms))
    chance = 1.0 / float(vocab_size)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.errorbar(x_idx, fr_m, yerr=fr_s, marker="o", linewidth=2.2, capsize=4, color="#2ca02c", label="Free-Running Acc")
    ax.errorbar(x_idx, tf_m, yerr=tf_s, marker="s", linewidth=2.0, linestyle="--", capsize=4, color="#1f77b4", label="Teacher-Forced Acc")
    ax.errorbar(x_idx, pr_m, yerr=pr_s, marker="^", linewidth=2.0, capsize=4, color="#ff7f0e", label="Linear Probe ($m_1 \\to x_{i-1}$)")
    ax.axhline(chance, color="gray", linestyle=":", linewidth=1.2, label="Chance (1/V)")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(d) for d in dms])
    ax.set_xlabel("Scratchpad Dimension $d_m$")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.02, 1.06)
    ax.set_title("Phase Transition in Hybrid NoProp ($w=2$) vs Scratchpad Width $d_m$", fontsize=12, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "phase_transition_dm.png", dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split-Channel NoProp-DT + Overlapping Windows Benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=["ablation", "sweep", "all"],
        default="all",
        help="Which experiment suite to run.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(ALL_VARIANTS),
        default=list(ALL_VARIANTS),
        help="Subset of variants for --mode ablation/all.",
    )
    parser.add_argument(
        "--dm-values",
        nargs="+",
        type=int,
        default=DEFAULT_DM_SWEEP,
        help="Scratchpad widths d_m for phase-transition sweep.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="Random seeds.")
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--d-m", type=int, default=32)
    parser.add_argument("--embed-type", choices=["onehot", "orthogonal"], default="onehot")
    parser.add_argument("--eta", type=float, default=0.1)

    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-samples", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)

    parser.add_argument("--probe-train-seqs", type=int, default=1024)
    parser.add_argument("--probe-val-seqs", type=int, default=256)
    parser.add_argument("--probe-steps", type=int, default=300)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running on device: {device} | T={args.num_blocks} | V={args.vocab_size} | L={args.seq_len}")

    ablation_runs: List[Dict[str, Any]] = []
    sweep_runs: List[Dict[str, Any]] = []

    if args.mode in ("ablation", "all"):
        print("\n=== 1. Running 5-Variant Ablation Benchmark ===")
        for variant in args.variants:
            for seed in args.seeds:
                res = run_single_experiment(variant=variant, seed=seed, args=args, device=device)
                res["experiment"] = "ablation"
                ablation_runs.append(res)

        plot_ablation_figures(ablation_runs, out_dir=out_dir, vocab_size=args.vocab_size)

    if args.mode in ("sweep", "all"):
        print("\n=== 2. Running Phase-Transition Sweep (d_m) for hybrid_noprop ===")
        for dm in args.dm_values:
            for seed in args.seeds:
                # Reuse hybrid_noprop run at d_m == args.d_m if already computed in ablation
                reused = None
                if args.mode == "all":
                    for r in ablation_runs:
                        if r["variant"] == "hybrid_noprop" and r["d_m"] == dm and r["seed"] == seed:
                            reused = dict(r)
                            reused["experiment"] = "sweep"
                            break
                if reused is not None:
                    sweep_runs.append(reused)
                else:
                    res = run_single_experiment(
                        variant="hybrid_noprop",
                        seed=seed,
                        args=args,
                        device=device,
                        d_m_override=dm,
                    )
                    res["experiment"] = "sweep"
                    sweep_runs.append(res)

        plot_phase_transition(sweep_runs, out_dir=out_dir, vocab_size=args.vocab_size)

    all_runs = ablation_runs + sweep_runs
    json_path = out_dir / "results.json"
    csv_path = out_dir / "summary.csv"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "ablation": ablation_runs,
                "sweep": sweep_runs,
            },
            f,
            indent=2,
        )
    save_summary_csv(all_runs, csv_path)
    print(f"Saved JSON to {json_path}, CSV to {csv_path}, and figures to {out_dir}/")


if __name__ == "__main__":
    main()
