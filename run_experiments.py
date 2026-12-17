"""Point d'entrée des expériences.

    python run_experiments.py ablation  --seeds 0 1 2          # les 5 variantes
    python run_experiments.py sweep     --dms 0 2 4 8 16 32 64  # transition de phase en d_m (hybrid_noprop)
    python run_experiments.py windows   --windows 1 2 3 4       # tâche à 2 sauts, largeur de fenêtre
    python run_experiments.py single    --variant hybrid_noprop --d-m 16 --window 2
    python run_experiments.py plots     --exp results/ablation  # refaire les figures

Chaque run écrit results/<exp>/runs/<run>/{summary.json, history.csv} ; un run déjà terminé
est sauté (reprise après une coupure), sauf avec --force.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import plots
from trainer import VARIANTS, RunConfig, make_config, save_run, train


def common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--n-blocks", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--weighting", choices=["snr", "uniform"], default="snr")
    p.add_argument("--alpha-max", type=float, default=0.99)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--z-init", choices=["default", "zero"], default="default",
                   help="zero : projection du rail initialisée à zéro (correction trouvée par Gemini 4 Neon)")
    p.add_argument("--label-embed", choices=["identity", "orthogonal"], default="identity")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-probe", action="store_true")
    p.add_argument("--force", action="store_true")


def base_overrides(a: argparse.Namespace) -> dict:
    return dict(steps=a.steps, n_blocks=a.n_blocks, batch_size=a.batch_size, lr=a.lr,
                eval_every=a.eval_every, weighting=a.weighting, alpha_max=a.alpha_max,
                eta=a.eta, label_embed=a.label_embed, z_init=a.z_init, device=a.device, probe=not a.no_probe)


def run_one(cfg: RunConfig, exp_dir: Path, force: bool) -> None:
    run_dir = exp_dir / "runs" / cfg.run_name
    if (run_dir / "summary.json").exists() and not force:
        print(f"déjà fait : {cfg.run_name}")
        return
    print(f"--> {cfg.run_name}", flush=True)
    summary, history = train(cfg)
    save_run(summary, history, run_dir)


def load_runs(exp_dir: Path) -> tuple[list[dict], dict[str, list[list[dict]]]]:
    summaries, histories = [], defaultdict(list)
    for run_dir in sorted((exp_dir / "runs").glob("*")):
        if not (run_dir / "summary.json").exists():
            continue
        s = json.loads((run_dir / "summary.json").read_text())
        summaries.append(s)
        with open(run_dir / "history.csv") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        histories[str(s["label"])].append(rows)
    return summaries, histories


def report(exp_dir: Path, phase_transition: bool = False) -> None:
    summaries, histories = load_runs(exp_dir)
    if not summaries:
        print("aucun run terminé")
        return
    keys = sorted({k for s in summaries for k in s})
    with open(exp_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)

    fig_dir = exp_dir / "figures"
    chance = float(np.mean([s["frequency_baseline"] for s in summaries]))
    plots.plot_convergence(histories, fig_dir / "convergence.png", chance=chance)
    plots.plot_early_exit(summaries, "label", fig_dir / "early_exit.png")
    plots.plot_probes(summaries, "label", fig_dir / "probe_prev_token.png")
    plots.plot_bridge(summaries, "label", fig_dir / "probe_bridge.png")
    if phase_transition:
        plots.plot_phase_transition(summaries, fig_dir / "phase_transition_dm.png")

    groups = defaultdict(list)
    for s in summaries:
        groups[str(s["label"])].append(s)

    def mean(group, key):
        vals = [s[key] for s in group if key in s]
        return f"{np.mean(vals):.3f}" if vals else "  -  "

    T = summaries[0]["n_blocks"]
    print(f"\n{exp_dir}  (devin fréquentiel {chance:.3f}, hasard {1 / summaries[0]['vocab_size']:.3f})")
    head = f"{'variante':32s} {'n':>2s} {'free':>6s} {'teach':>6s} " + " ".join(
        f"{'b' + str(t):>5s}" for t in range(1, T + 1)) + f" {'sonde':>6s} {'ms/pas':>7s} {'VRAM':>6s}"
    print(head)
    for label in plots._ordered(groups):
        g = groups[label]
        print(f"{label:32s} {len(g):2d} {mean(g, 'free_acc'):>6s} {mean(g, 'teacher_acc'):>6s} "
              + " ".join(f"{mean(g, f'free_acc_b{t}'):>5s}" for t in range(1, T + 1))
              + f" {mean(g, 'probe_prev_m1'):>6s} {mean(g, 'ms_per_step'):>7s} {mean(g, 'peak_vram_mb'):>6s}")
    print("b1..bT = précision free-running de u_hat_t ; sonde = m_1 -> token précédent ; VRAM en Mo")
    print(f"figures : {fig_dir}")


def save_args(exp_dir: Path, a: argparse.Namespace) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    (exp_dir / "experiment.json").write_text(json.dumps(args, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ablation", help="les 5 variantes, mêmes graines")
    common_args(p)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--task", default="induction", choices=["induction", "induction2"])
    p.add_argument("--name", default="ablation")

    p = sub.add_parser("sweep", help="transition de phase en d_m pour hybrid_noprop")
    common_args(p)
    p.add_argument("--dms", type=int, nargs="+", default=[0, 2, 4, 8, 16, 32, 64])
    p.add_argument("--task", default="induction", choices=["induction", "induction2"])
    p.add_argument("--name", default="sweep_dm")

    p = sub.add_parser("windows", help="largeur de fenêtre sur la tâche à 2 sauts")
    common_args(p)
    p.add_argument("--windows", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--base", default="hybrid_noprop", choices=["hybrid_noprop", "window_no_rail"])
    p.add_argument("--task", default="induction2", choices=["induction", "induction2"])
    p.add_argument("--no-global", action="store_true", help="ne pas lancer global_bp en référence")
    p.add_argument("--name", default="windows")

    p = sub.add_parser("single", help="un seul run, réglages libres")
    common_args(p)
    p.add_argument("--variant", default="hybrid_noprop", choices=list(VARIANTS))
    p.add_argument("--task", default="induction", choices=["induction", "induction2"])
    p.add_argument("--d-m", type=int)
    p.add_argument("--window", type=int)
    p.add_argument("--label", default=None, help="nom affiché dans le tableau et les figures")
    p.add_argument("--name", default="single")

    p = sub.add_parser("plots", help="refaire tableau et figures d'une expérience")
    p.add_argument("--exp", type=Path, required=True)
    p.add_argument("--phase-transition", action="store_true")

    a = parser.parse_args()
    if a.cmd == "plots":
        report(a.exp, a.phase_transition or "sweep" in a.exp.name)
        return

    exp_dir = a.out / a.name
    save_args(exp_dir, a)
    ov = base_overrides(a)

    configs: list[RunConfig] = []
    for seed in a.seeds:
        if a.cmd == "ablation":
            configs += [make_config(v, task=a.task, seed=seed, tags={"label": v}, **ov) for v in a.variants]
        elif a.cmd == "sweep":
            configs += [make_config("hybrid_noprop", task=a.task, d_m=d, seed=seed, tags={"label": f"d_m={d}"}, **ov)
                        for d in a.dms]
        elif a.cmd == "windows":
            if not a.no_global:
                configs.append(make_config("global_bp", task=a.task, seed=seed, tags={"label": "global_bp"}, **ov))
            configs += [make_config(a.base, task=a.task, window=w, seed=seed, tags={"label": f"w={w}"}, **ov)
                        for w in a.windows]
        elif a.cmd == "single":
            extra = {k: v for k, v in (("d_m", a.d_m), ("window", a.window)) if v is not None}
            label = a.label or (a.variant + (" + z zéro" if a.z_init == "zero" else "")
                                + ("" if a.lr == 1e-3 else f" lr={a.lr:g}"))
            configs.append(make_config(a.variant, task=a.task, seed=seed, tags={"label": label}, **extra, **ov))

    print(f"{len(configs)} runs -> {exp_dir}")
    for cfg in configs:
        run_one(cfg, exp_dir, a.force)
    report(exp_dir, phase_transition=(a.cmd == "sweep"))


if __name__ == "__main__":
    main()
