"""Sondes linéaires sur les brouillons m_t (modèle gelé, inférence free-running).

prev_m{t}   : m_t[i] -> x_{i-1}  (une tête « token précédent » a-t-elle écrit dans le brouillon ?)
cur_m{t}    : m_t[i] -> x_i      (contrôle : le token courant, trivialement présent)
bridge_m{t} : m_t[L-1] -> B, le token qui suit la première occurrence de A
              (induction : B est la réponse ; induction2 : B est l'étape intermédiaire)
Découpage train / test par séquence, jamais par position.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from data import bridge_token


def linear_probe(features: Tensor, labels: Tensor, groups: Tensor, n_classes: int,
                 seed: int = 0, steps: int = 400, lr: float = 1e-2) -> float:
    """Régression logistique ; `groups` = indice de séquence de chaque exemple."""
    n_seq = int(groups.max()) + 1
    g = torch.Generator().manual_seed(seed)
    test_seq = torch.randperm(n_seq, generator=g)[: n_seq // 4].to(groups.device)
    is_test = torch.isin(groups, test_seq)
    xtr, ytr = features[~is_test], labels[~is_test]
    xte, yte = features[is_test], labels[is_test]
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd

    with torch.enable_grad():
        torch.manual_seed(seed)
        clf = torch.nn.Linear(features.shape[1], n_classes).to(features.device)
        opt = torch.optim.Adam(clf.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(clf(xtr), ytr).backward()
            opt.step()
    with torch.no_grad():
        return (clf(xte).argmax(1) == yte).float().mean().item()


@torch.no_grad()
def probe_report(model, x: Tensor, seed: int = 0) -> dict[str, float]:
    cfg = model.cfg
    if cfg.d_m == 0:
        return {}
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    scratch = model.run_chain(x, "free", gen=gen)["m"]  # m_0..m_T
    model.train(was_training)

    N, L = x.shape
    V = cfg.vocab_size
    seq_id = torch.arange(N, device=x.device)
    b = bridge_token(x)
    out: dict[str, float] = {}
    for t in range(1, cfg.n_blocks + 1):
        m = scratch[t].float()
        prev_feat = m[:, 1:].reshape(-1, cfg.d_m)
        prev_lab = x[:, :-1].reshape(-1)
        prev_grp = seq_id[:, None].expand(N, L - 1).reshape(-1)
        out[f"probe_prev_m{t}"] = linear_probe(prev_feat, prev_lab, prev_grp, V, seed)
        out[f"probe_bridge_m{t}"] = linear_probe(m[:, -1], b, seq_id, V, seed)
        if t == 1:
            cur_grp = seq_id[:, None].expand(N, L).reshape(-1)
            out["probe_cur_m1"] = linear_probe(m.reshape(-1, cfg.d_m), x.reshape(-1), cur_grp, V, seed)
    return out
