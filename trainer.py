"""Entraînement : rétropropagation globale ou par fenêtres glissantes de largeur w.

Fenêtres : la perte L_t est calculée UNE fois, en rejouant les blocs s..t avec s = max(1, t-w+1).
Le brouillon d'entrée m_{s-1} est détaché. Donc :
    dL_t / d theta_k != 0  seulement pour  t-w+1 <= k <= t.
Pour w = 2 le bloc t reçoit exactement  dL_t/dtheta_t + dL_{t+1}/dtheta_t  (via m_t).
Aucune perte n'est comptée deux fois ; les gradients de toutes les fenêtres s'accumulent
puis un seul optimizer.step() par batch.

Phase A (cache des brouillons détachés) : au lieu d'une passe no_grad séparée, on garde
m_k.detach() la première fois que le bloc k est calculé (premier bloc de sa fenêtre).
Les paramètres ne bougent pas pendant le batch, donc c'est la même valeur qu'une passe A,
sans la payer.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace

import torch
import torch.nn.functional as F
from torch import Tensor

from data import TaskConfig, TaskSampler, frequency_baseline
from model import ModelConfig, NoPropNet
from probes import probe_report

EVAL_SEED = 10_007
PROBE_SEED = 20_011


@dataclass
class RunConfig:
    variant: str = "hybrid_noprop"
    mode: str = "local"          # "local" (fenêtres) ou "global" (backprop de bout en bout)
    task: str = "induction"
    vocab_size: int = 32
    seq_len: int = 32
    n_blocks: int = 4
    d_model: int = 64
    n_heads: int = 4
    d_mlp: int = 256
    d_m: int = 32
    window: int = 2
    use_rail: bool = True
    label_embed: str = "identity"
    weighting: str = "snr"
    z_init: str = "default"
    alpha_max: float = 0.99
    eta: float = 1.0
    ce_weight: float = 1.0
    steps: int = 8000
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup: int = 200
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_size: int = 4096
    probe: bool = True
    seed: int = 0
    device: str = "auto"
    tags: dict = field(default_factory=dict)

    def model_config(self) -> ModelConfig:
        return ModelConfig(vocab_size=self.vocab_size, seq_len=self.seq_len,
                           n_blocks=self.n_blocks, d_model=self.d_model, n_heads=self.n_heads,
                           d_mlp=self.d_mlp, d_m=self.d_m, use_rail=self.use_rail,
                           label_embed=self.label_embed, alpha_max=self.alpha_max,
                           eta=self.eta, weighting=self.weighting, z_init=self.z_init)

    def task_config(self) -> TaskConfig:
        return TaskConfig(self.task, self.vocab_size, self.seq_len)

    @property
    def run_name(self) -> str:
        w = "global" if self.mode == "global" else f"w{self.window}"
        extra = "_z0" if self.z_init == "zero" else ""
        extra += "" if self.lr == 1e-3 else f"_lr{self.lr:g}"
        return f"{self.variant}_{self.task}_T{self.n_blocks}_dm{self.d_m}_{w}{extra}_s{self.seed}"


VARIANTS: dict[str, dict] = {
    "global_bp": dict(mode="global", d_m=32, window=0, use_rail=False),
    "noprop_pure": dict(mode="local", d_m=0, window=1, use_rail=True),
    "noprop_scratchpad_detached": dict(mode="local", d_m=32, window=1, use_rail=True),
    "window_no_rail": dict(mode="local", d_m=32, window=2, use_rail=False),
    "hybrid_noprop": dict(mode="local", d_m=32, window=2, use_rail=True),
}


def make_config(variant: str, **overrides) -> RunConfig:
    if variant not in VARIANTS:
        raise ValueError(f"variante inconnue : {variant} (choix : {list(VARIANTS)})")
    return replace(RunConfig(variant=variant, **VARIANTS[variant]), **overrides)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ---------------------------------------------------------------- pertes

def local_loss(model: NoPropNet, t: int, u_hat: Tensor, y: Tensor, u_y: Tensor,
               ce_weight: float) -> Tensor:
    """L_t = poids_t * ||u_hat_t - u_y||^2 (+ CE de la tête au bloc T).

    Avec rail : poids_t = (T/2) eta (SNR(t) - SNR(t-1)) ou 1 (--weighting uniform).
    Sans rail : poids_t = 1 (le SNR n'a pas de sens).
    """
    mse = (u_hat - u_y).pow(2).sum(1).mean()
    weight = model.schedule.weight(t) if model.cfg.use_rail else 1.0
    loss = weight * mse
    if t == model.n_blocks and ce_weight > 0:
        loss = loss + ce_weight * F.cross_entropy(model.head(u_hat), y)
    return loss


def iter_window_losses(model: NoPropNet, x: Tensor, y: Tensor, window: int,
                       ce_weight: float = 1.0, gen: torch.Generator | None = None
                       ) -> Iterator[tuple[int, Tensor]]:
    """Donne (t, L_t) pour t = 1..T ; le graphe de L_t ne contient que les blocs s..t."""
    if window < 1:
        raise ValueError("window >= 1 en mode local")
    T = model.n_blocks
    u_y = model.label_embed[y]
    rail = model.cfg.use_rail
    cache: dict[int, Tensor | None] = {0: model.initial_scratch(x)}
    for t in range(1, T + 1):
        s = max(1, t - window + 1)
        m = cache[s - 1]
        for k in range(s, t + 1):
            z = model.schedule.noisy(u_y, k - 1, gen) if rail else None
            u_hat, m = model.block(k, x, z, m)
            if k not in cache:
                cache[k] = m.detach() if m is not None else None
        yield t, local_loss(model, t, u_hat, y, u_y, ce_weight)


def global_loss(model: NoPropNet, x: Tensor, y: Tensor) -> Tensor:
    if model.cfg.use_rail:
        raise ValueError("global_bp s'entraîne sans rail")
    m = model.initial_scratch(x)
    for t in range(1, model.n_blocks + 1):
        u_hat, m = model.block(t, x, None, m)
    return F.cross_entropy(model.head(u_hat), y)


# ---------------------------------------------------------------- évaluation

@torch.no_grad()
def evaluate(model: NoPropNet, x: Tensor, y: Tensor, chunk: int = 1024) -> dict[str, float]:
    """Précision finale (tête sur u_hat_T) et précision de sortie anticipée de chaque bloc,
    en mode teacher-forced et en mode free-running."""
    model.eval()
    gen = torch.Generator(device=x.device).manual_seed(EVAL_SEED)
    T, N = model.n_blocks, x.shape[0]
    out: dict[str, float] = {}
    for mode in ("teacher", "free"):
        per_block = torch.zeros(T, device=x.device)
        final = torch.zeros((), device=x.device)
        for i in range(0, N, chunk):
            xc, yc = x[i:i + chunk], y[i:i + chunk]
            res = model.run_chain(xc, mode, yc, gen)
            for t, u in enumerate(res["u_hat"]):
                per_block[t] += (model.class_scores(u).argmax(1) == yc).sum()
            final += (res["logits"][0].argmax(1) == yc).sum()
        out[f"{mode}_acc"] = final.item() / N
        for t in range(T):
            out[f"{mode}_acc_b{t + 1}"] = per_block[t].item() / N
    model.train()
    return out


# ---------------------------------------------------------------- entraînement

def _lr_lambda(cfg: RunConfig):
    def f(step: int) -> float:
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def _clip_per_block(model: NoPropNet, max_norm: float) -> None:
    # Un écrêtage global couplerait les blocs (facteur commun) : on écrête bloc par bloc.
    for t in range(1, model.n_blocks + 1):
        torch.nn.utils.clip_grad_norm_(model.block_params(t), max_norm)


def train_step(model: NoPropNet, cfg: RunConfig, x: Tensor, y: Tensor,
               gen: torch.Generator) -> list[Tensor]:
    """Accumule les gradients du batch ; renvoie les pertes détachées par bloc."""
    T = model.n_blocks
    if cfg.mode == "global":
        loss = global_loss(model, x, y)
        loss.backward()
        return [torch.full((), float("nan"), device=x.device)] * (T - 1) + [loss.detach()]
    losses = []
    for _, loss_t in iter_window_losses(model, x, y, cfg.window, cfg.ce_weight, gen):
        loss_t.backward()  # libère le graphe de la fenêtre tout de suite
        losses.append(loss_t.detach())
    return losses


def train(cfg: RunConfig, log: bool = True) -> tuple[dict, list[dict]]:
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = NoPropNet(cfg.model_config()).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_data = TaskSampler(cfg.task_config(), seed=cfg.seed, device=device)
    x_eval, y_eval = TaskSampler(cfg.task_config(), seed=EVAL_SEED, device=device).sample(cfg.eval_size)
    x_probe, _ = TaskSampler(cfg.task_config(), seed=PROBE_SEED, device=device).sample(4096)
    noise = torch.Generator(device=device).manual_seed(cfg.seed + 1)

    init_probes = probe_report(model, x_probe, seed=cfg.seed) if cfg.probe else {}

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98),
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    peak = 0
    train_time = 0.0
    t0 = time.perf_counter()
    running = torch.zeros(cfg.n_blocks, device=device)
    n_running = 0
    history: list[dict] = []

    for step in range(1, cfg.steps + 1):
        x, y = train_data.sample(cfg.batch_size)
        opt.zero_grad(set_to_none=True)
        losses = train_step(model, cfg, x, y, noise)
        if cfg.grad_clip > 0:
            _clip_per_block(model, cfg.grad_clip)
        opt.step()
        sched.step()
        running += torch.stack(losses)
        n_running += 1

        if step % cfg.eval_every == 0 or step == cfg.steps:
            if cuda:
                torch.cuda.synchronize()
                peak = max(peak, torch.cuda.max_memory_allocated())
            train_time += time.perf_counter() - t0
            row = {"step": step, "lr": sched.get_last_lr()[0]}
            for t, v in enumerate((running / n_running).tolist(), start=1):
                row[f"loss_b{t}"] = v
            row.update(evaluate(model, x_eval, y_eval))
            history.append(row)
            running.zero_()
            n_running = 0
            if log:
                blocks = " ".join(f"{row[f'free_acc_b{t}']:.2f}" for t in range(1, cfg.n_blocks + 1))
                print(f"  [{cfg.run_name}] pas {step:6d}  free {row['free_acc']:.3f}  "
                      f"teacher {row['teacher_acc']:.3f}  blocs(free) {blocks}", flush=True)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

    final = history[-1]
    summary = {
        "run_name": cfg.run_name,
        **{k: v for k, v in asdict(cfg).items() if k != "tags"},
        **cfg.tags,
        "n_params": n_params,
        "ms_per_step": 1000 * train_time / cfg.steps,
        "peak_vram_mb": peak / 2**20 if cuda else float("nan"),
        "frequency_baseline": frequency_baseline(x_eval, y_eval),
        **{k: v for k, v in final.items() if k not in ("step", "lr") and not k.startswith("loss")},
    }
    if cfg.probe:
        summary.update(probe_report(model, x_probe, seed=cfg.seed))
        summary.update({f"init_{k}": v for k, v in init_probes.items()})
    return summary, history


def save_run(summary: dict, history: list[dict], run_dir) -> None:
    import csv
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
