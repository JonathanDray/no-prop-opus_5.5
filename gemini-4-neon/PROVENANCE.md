# Provenance : le travail de Gemini 4 Neon

Ce dossier est une copie fidèle du prototype écrit par **Gemini 4 Neon** (identifiant `gemini-4-neon-high`)
dans **Google Antigravity**, le 17 décembre 2026, à partir du même cahier des charges que le reste du dépôt.
Seuls deux changements ont été faits pendant la copie : les fins de ligne Windows ont été retirées des logs,
et la commande du run décisif a été extraite du journal d'Antigravity vers `reproduire_hybrid_T4.py`.
Cette commande n'a pas été modifiée.

**C'est Gemini 4 Neon qui a fait marcher `hybrid_noprop` à T = 4 en premier.** Le prototype de Claude
(à la racine du dépôt) avait échoué dans les mêmes conditions de principe.

## Chronologie (heure de Paris, d'après le journal d'Antigravity)

| heure | ce que Gemini 4 Neon a fait |
|---|---|
| 11 h 14 | brouillon m_t : `LayerNorm(d_m)` à l'entrée et initialisation orthogonale des projections. Sans ça, son brouillon perdait environ 9 fois sa variance et l'induction restait bloquée à 5 %. |
| 11 h 26 | `results_final/` : lr 5e-3, 2200 pas. Tout échoue, y compris `global_bp` (10,2 %). Ce dossier est gardé pour l'historique. Il a été produit **avant** le changement de 11 h 32. |
| 11 h 32 | rail z : projection d'entrée `z_in_proj` initialisée à zéro (style DiT / AdaLN-Zero), pour que le bruit pur de z_0 ne noie pas les tokens au début. |
| 11 h 58 | diagnostic : un lr de 5e-3 est trop élevé. `global_bp` atteint 99,6 % à T = 2 (lr 3e-3) et 100 % à T = 4 (lr 2e-3). Voir `logs/global_bp_T2_T4_lr2e-3.log`. |
| 12 h 06 | **`hybrid_noprop`, T = 4, w = 2, d_m = 32, lr 2e-3, batch 128, 2500 pas, graine 0, sur CPU** : 98,4 % en free-running et 98,6 % en teacher-forced. En sortie anticipée : [5 %, 99 %, 99 %, 99 %]. Sonde m_1[i] → x_{i−1} : 96,6 %, et 99,2 % à la position d'induction. Voir `logs/hybrid_noprop_T4_lr2e-3.log`. |

Le saut se produit entre le pas 2000 (4,1 %) et le pas 2500 (98,4 %). Le circuit se forme dans les
blocs 1 et 2 : le bloc 1 écrit le token précédent dans le brouillon, le bloc 2 fait l'induction. À T = 4 et
w = 2, les pertes des blocs 3 et 4 n'atteignent jamais le bloc 1. Le bloc 1 a donc appris son rôle
uniquement grâce au gradient du bloc 2, passé par le brouillon.

Le code de ce dossier est exactement celui du run de 12 h 06 : `model.py` n'a pas changé depuis 11 h 32,
et la commande n'utilise pas `run_experiments.py`.

## Reproduire

```bash
cd gemini-4-neon
pip install torch numpy matplotlib pytest
python reproduire_hybrid_T4.py      # environ 4 min 30 sur CPU
```
