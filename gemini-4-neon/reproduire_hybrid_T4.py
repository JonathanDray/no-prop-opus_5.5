"""Commande exacte lancée par Gemini 4 Neon (gemini-4-neon-high) le 17/12/2026 à 12 h 01,
copiée de son journal sans modification. Résultat : logs/hybrid_noprop_T4_lr2e-3.log
Lancer depuis ce dossier : python reproduire_hybrid_T4.py (environ 4 min 30 sur CPU)."""
import torch
from data import InductionTaskGenerator, make_fixed_eval_dataset, set_seed
from trainer import NoPropTrainer, TrainConfig, build_model_for_variant
from probes import run_previous_token_probe

device = torch.device('cpu')
gen = InductionTaskGenerator(32, 32)
ev = make_fixed_eval_dataset(512, 32, 32, seed=99, device=device)

set_seed(0)
m = build_model_for_variant('hybrid_noprop', num_blocks=4, d_m=32)
tr = NoPropTrainer(m, 'hybrid_noprop', TrainConfig(steps=2500, batch_size=128, lr=2e-3, eval_every=500), device)
print('=== hybrid_noprop T=4, lr=0.002 ===', flush=True)
tr.train(gen, ev, verbose=True)
pr = run_previous_token_probe(m, device, num_train_seqs=512, num_val_seqs=128, probe_steps=200)
print(f'PROBE [hybrid_noprop T=4, lr=2e-3]: val_acc={pr.val_acc:.3f}, ind_pos={pr.induction_pos_acc:.3f}', flush=True)
