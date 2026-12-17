"""Figures Matplotlib (PNG statiques, fond clair)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
INIT_GRAY = "#b3b3b3"

VARIANT_ORDER = ["global_bp", "noprop_pure", "noprop_scratchpad_detached",
                 "window_no_rail", "hybrid_noprop"]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.labelsize": 10, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
        "font.size": 10, "text.color": TEXT,
    })


def _natural(label: str):
    digits = "".join(c for c in label if c.isdigit())
    return (label.rstrip("0123456789"), int(digits) if digits else -1)


def _ordered(labels) -> list[str]:
    labels = list(dict.fromkeys(labels))
    return [v for v in VARIANT_ORDER if v in labels] + sorted((l for l in labels if l not in VARIANT_ORDER),
                                                              key=_natural)


def color_map(labels: list[str]) -> dict[str, str]:
    return {lab: SERIES[i % len(SERIES)] for i, lab in enumerate(_ordered(labels))}


def _finish(fig, path: Path, note: str | None = None) -> None:
    if note:
        fig.text(0.01, 0.01, note, color=TEXT2, fontsize=8, ha="left", va="bottom")
    top = 0.9 if fig.legends else 1
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, top))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(histories: dict[str, list[list[dict]]], path: Path, chance: float | None = None) -> None:
    """histories[label] = une liste d'historiques (un par graine)."""
    _style()
    colors = color_map(list(histories))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mode, title in zip(axes, ("free", "teacher"),
                               ("Free-running (inférence réelle)", "Teacher-forced (z issu du vrai y)")):
        for label in _ordered(histories):
            runs = histories[label]
            steps = np.array([r["step"] for r in runs[0]])
            acc = np.array([[r[f"{mode}_acc"] for r in run[: len(steps)]] for run in runs])
            ax.plot(steps, acc.mean(0), color=colors[label], label=label)
            if len(runs) > 1:
                ax.fill_between(steps, acc.min(0), acc.max(0), color=colors[label], alpha=0.15, linewidth=0)
        if chance is not None:
            ax.axhline(chance, color=TEXT2, linewidth=1, linestyle=":")
        ax.set_title(title, loc="left")
        ax.set_xlabel("pas d'entraînement")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("précision finale")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 5), bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.8)
    _finish(fig, path, "Moyenne sur les graines, bande = min-max. Pointillés : devin fréquentiel." if chance else
            "Moyenne sur les graines, bande = min-max.")


def plot_early_exit(summaries: list[dict], label_key: str, path: Path) -> None:
    _style()
    groups = defaultdict(list)
    for s in summaries:
        groups[str(s[label_key])].append(s)
    colors = color_map(list(groups))
    T = summaries[0]["n_blocks"]
    blocks = np.arange(1, T + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mode, title in zip(axes, ("free", "teacher"), ("Free-running", "Teacher-forced")):
        for label in _ordered(groups):
            acc = np.array([[s[f"{mode}_acc_b{t}"] for t in blocks] for s in groups[label]])
            ax.plot(blocks, acc.mean(0), color=colors[label], marker="o", markersize=6, label=label)
        ax.set_title(f"{title} : précision de u_hat_t à chaque bloc", loc="left")
        ax.set_xlabel("bloc t (sortie anticipée)")
        ax.set_xticks(blocks)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("précision")
    axes[1].legend(loc="upper left")
    _finish(fig, path, "Plus proche plongement de classe. Moyenne sur les graines.")


def plot_probes(summaries: list[dict], label_key: str, path: Path) -> None:
    """Sonde m_1[i] -> x_{i-1} : après entraînement contre à l'initialisation."""
    _style()
    groups = defaultdict(list)
    for s in summaries:
        if "probe_prev_m1" in s:
            groups[str(s[label_key])].append(s)
    if not groups:
        return
    labels = _ordered(groups)
    x = np.arange(len(labels))
    trained = [np.mean([s["probe_prev_m1"] for s in groups[l]]) for l in labels]
    init = [np.mean([s["init_probe_prev_m1"] for s in groups[l]]) for l in labels]
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 3, 4))
    ax.bar(x - 0.2, init, width=0.38, color=INIT_GRAY, label="à l'initialisation")
    ax.bar(x + 0.2, trained, width=0.38, color=SERIES[0], label="après entraînement")
    for xi, v in zip(x, trained):
        ax.text(xi + 0.2, v + 0.02, f"{v:.2f}", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("précision de la sonde (test)")
    ax.set_title("Sonde linéaire m_1[i] -> x_{i-1} : une tête « token précédent » dans le brouillon ?", loc="left")
    ax.legend(loc="upper left")
    _finish(fig, path, f"Hasard = 1/{summaries[0]['vocab_size']}. Variantes sans brouillon (d_m = 0) absentes.")


def plot_phase_transition(summaries: list[dict], path: Path) -> None:
    _style()
    groups = defaultdict(list)
    for s in summaries:
        groups[int(s["d_m"])].append(s)
    dms = sorted(groups)
    x = np.arange(len(dms))
    panels = [("free_acc", "Précision finale free-running"),
              ("probe_prev_m1", "Sonde m_1 -> token précédent")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for xi, dm in zip(x, dms):
            vals = [s.get(key, np.nan) for s in groups[dm]]
            ax.scatter([xi] * len(vals), vals, color=SERIES[0], alpha=0.35, s=24, linewidths=0)
        means = [np.nanmean([s.get(key, np.nan) for s in groups[dm]]) if any(key in s for s in groups[dm])
                 else np.nan for dm in dms]
        ax.plot(x, means, color=SERIES[0], marker="o", markersize=7)
        ax.set_xticks(x, [str(d) for d in dms])
        ax.set_xlabel("largeur du brouillon d_m")
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("précision")
    _finish(fig, path, "hybrid_noprop. Points = graines, ligne = moyenne.")


def plot_bridge(summaries: list[dict], label_key: str, path: Path) -> None:
    """Sonde m_t[L-1] -> B (token pont) à chaque bloc."""
    _style()
    groups = defaultdict(list)
    for s in summaries:
        if "probe_bridge_m1" in s:
            groups[str(s[label_key])].append(s)
    if not groups:
        return
    colors = color_map(list(groups))
    T = summaries[0]["n_blocks"]
    blocks = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label in _ordered(groups):
        vals = np.array([[s[f"probe_bridge_m{t}"] for t in blocks] for s in groups[label]])
        ax.plot(blocks, vals.mean(0), color=colors[label], marker="o", markersize=6, label=label)
    ax.set_xticks(blocks)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("brouillon m_t")
    ax.set_ylabel("précision de la sonde (test)")
    ax.set_title("Sonde m_t[dernier] -> B : le premier saut est-il écrit ?", loc="left")
    ax.legend(loc="upper left")
    _finish(fig, path, "B = token qui suit la première occurrence de A.")
