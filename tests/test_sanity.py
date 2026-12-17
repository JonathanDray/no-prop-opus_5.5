"""Tests de validité, à lancer AVANT tout benchmark.

    python tests/test_sanity.py            # tout (environ 1 min sur GPU)
    python tests/test_sanity.py --fast     # sans les deux petits entraînements
Compatible pytest si on l'installe (fonctions test_*).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from data import TaskConfig, TaskSampler, bridge_token, frequency_baseline  # noqa: E402
from model import ModelConfig, NoPropNet  # noqa: E402
from schedule import NoPropSchedule  # noqa: E402
from trainer import global_loss, iter_window_losses, make_config, train  # noqa: E402

MYOPIA_STEPS = int(os.environ.get("NOPROP_TEST_STEPS", "2000"))


def test_data() -> None:
    V, L, N = 32, 32, 2048
    x, y = TaskSampler(TaskConfig("induction", V, L), seed=0).sample(N)
    A = x[:, -1]
    assert ((x == A[:, None]).sum(1) == 2).all(), "A doit apparaître exactement 2 fois"
    p = (x[:, :-1] == A[:, None]).float().argmax(1)
    assert (p <= L - 3).all()
    assert (y == x[torch.arange(N), p + 1]).all() and (y != A).all()

    x, y = TaskSampler(TaskConfig("induction2", V, L), seed=0).sample(N)
    A = x[:, -1]
    B = bridge_token(x)
    assert ((x == A[:, None]).sum(1) == 2).all()
    assert ((x == B[:, None]).sum(1) == 2).all(), "B doit apparaître exactement 2 fois"
    q = ((x == B[:, None]) & (torch.arange(L) != (x[:, :-1] == A[:, None]).float().argmax(1)[:, None] + 1)
         ).float().argmax(1)
    assert (y == x[torch.arange(N), q + 1]).all()
    assert ((y != A) & (y != B)).all()
    print("ok  données : induction et induction2 conformes")


def test_schedule() -> None:
    for T in (1, 4, 10):
        s = NoPropSchedule(T, alpha_max=0.99)
        ab = s.alpha_bar.double()
        assert ab[0] == 0 and abs(ab[-1] - 0.99) < 1e-6 and (ab[1:] > ab[:-1]).all()
        a, b, c = s.a.double(), s.b.double(), s.c.double()
        # si u_hat = u_y et z_{t-1} ~ q(z_{t-1}|y), alors z_t ~ q(z_t|y) : moyenne et variance
        assert torch.allclose(a + b * ab[:-1].sqrt(), ab[1:].sqrt(), atol=1e-5)
        assert torch.allclose(b ** 2 * (1 - ab[:-1]) + c, 1 - ab[1:], atol=1e-5)
    s = NoPropSchedule(4, alpha_max=0.99)
    fmt = lambda v: " ".join(f"{float(e):.3f}" for e in v)  # noqa: E731
    print(f"ok  planning T=4 : alpha_bar {fmt(s.alpha_bar)}")
    print(f"      a {fmt(s.a)} | b {fmt(s.b)} | c {fmt(s.c)} | poids SNR {fmt(s.loss_weight)}")


def _grad_norm(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return sum(0.0 if g is None else g.norm().item() for g in grads)


def _gradient_matrix(model: NoPropNet, window: int) -> list[list[float]]:
    T = model.n_blocks
    sampler = TaskSampler(TaskConfig("induction", 32, 32), seed=1)
    x, y = sampler.sample(16)
    losses = [loss for _, loss in iter_window_losses(model, x, y, window)]
    return [[_grad_norm(losses[t - 1], model.block_params(k)) for k in range(1, T + 1)]
            for t in range(1, T + 1)]


def test_gradient_isolation() -> None:
    torch.manual_seed(0)
    T = 4
    for rail in (True, False):
        for d_m in (8, 0):
            model = NoPropNet(ModelConfig(n_blocks=T, d_model=32, n_heads=2, d_mlp=64,
                                          d_m=d_m, use_rail=rail))
            for w in (1, 2, 3):
                G = _gradient_matrix(model, w)
                for t in range(1, T + 1):
                    for k in range(1, T + 1):
                        reachable = (k == t) or (d_m > 0 and t - w + 1 <= k < t)
                        g = G[t - 1][k - 1]
                        if reachable:
                            assert g > 0, f"rail={rail} d_m={d_m} w={w}: dL{t}/dtheta{k} devrait être non nul"
                        else:
                            assert g == 0.0, f"FUITE rail={rail} d_m={d_m} w={w}: dL{t}/dtheta{k} = {g:.3e}"
                if rail and d_m > 0 and w in (1, 2):
                    print(f"ok  w={w} : norme de dL_t/dtheta_k (ligne t, colonne k), 0 = coupé")
                    for t in range(T):
                        print("      L%d  " % (t + 1) + "  ".join(
                            f"{v:8.2e}" if v > 0 else "    0   " for v in G[t]))
    # Le brief, mot pour mot :
    #   w=1 : dL_{t+1}/dtheta_t = 0 ; w=2 : dL_{t+1}/dtheta_t != 0 et dL_{t+2}/dtheta_t = 0
    print("ok  aucune fuite : rail oui/non, d_m 8/0, w = 1, 2, 3")

    model = NoPropNet(ModelConfig(n_blocks=T, d_model=32, n_heads=2, d_mlp=64, d_m=8, use_rail=False))
    x, y = TaskSampler(TaskConfig("induction", 32, 32), seed=1).sample(16)
    assert _grad_norm(global_loss(model, x, y), model.block_params(1)) > 0
    print("ok  global_bp : le gradient de la perte finale atteint bien le bloc 1")


def test_myopia(steps: int = MYOPIA_STEPS) -> None:
    common = dict(steps=steps, eval_every=steps, probe=False, seed=0)
    one = make_config("global_bp", n_blocks=1, **common)
    s1, _ = train(one, log=False)
    two = make_config("global_bp", n_blocks=2, **common)
    s2, _ = train(two, log=False)
    base = s1["frequency_baseline"]
    print(f"    {steps} pas | 1 bloc : {s1['free_acc']:.3f} | 2 blocs : {s2['free_acc']:.3f} | "
          f"hasard 1/31 = {1 / 31:.3f} | devin fréquentiel = {base:.3f}")
    assert s1["free_acc"] < 0.25, "1 seul bloc ne devrait pas résoudre l'induction"
    assert s2["free_acc"] > 0.90, ("contrôle positif raté : 2 blocs en backprop doivent réussir "
                                   "(sinon l'échec à 1 bloc ne prouve rien) ; augmenter NOPROP_TEST_STEPS")
    print("ok  myopie : 1 bloc reste au niveau du hasard, 2 blocs réussissent")


if __name__ == "__main__":
    test_data()
    test_schedule()
    test_gradient_isolation()
    if "--fast" not in sys.argv:
        test_myopia()
    print("TOUS LES TESTS PASSENT")
