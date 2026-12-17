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

## Soirée du 17 décembre : ce que Gemini 4 Neon a trouvé ensuite

Les consignes de test (3 graines, sans table de distance, tâche à deux sauts, salaires en bits, données
en escalier) ont été rédigées par Claude, à la demande de Jonathan. **Le code, tous les essais et plusieurs
diagnostics décisifs sont de Gemini 4 Neon.** Trois consignes de Claude avaient un défaut : des têtes
auxiliaires avec attention, un escalier que le dernier bloc pouvait contourner, et des séquences
périodiques. Gemini a repéré ou confirmé chacun de ces défauts.

Tous les chiffres ci-dessous ont été relus par Claude dans les fichiers JSON de ce dossier. Sauf mention
contraire, il s'agit des valeurs **en fin d'essai**, pas du meilleur moment.

### 1. Construire la tête « token précédent » par RL, sans gradient entre blocs (`rl_w1/`)

Induction à un saut, V = 32, L = 32. Le bloc 1 fait des choix discrets (des pointeurs) entraînés par
renforcement. Sa récompense est la perte du bloc 2. Aucun gradient ne passe du bloc 2 au bloc 1, ce que
vérifie un `assert`. Attention : c'est zéro gradient, pas zéro signal, puisque la perte du bloc 2 arrive
au bloc 1 sous forme de récompense.

| essai | graine 0 | graine 1 | graine 2 |
|---|---|---|---|
| 32 pointeurs (`results_1_seeds`, 4000 pas) | 100 % | 94,5 % | 100 % |
| routage par décalage Δ (`results_1_seeds`) | 100 % | 100 % | 94,3 % |
| 32 pointeurs sans table de distance (`results_2_no_relbias`) | 100 % | 100 % | 98,8 % |

Témoins (`results/`, 2000 pas) : sans RL 10,9 %, RL sur un brouillon continu 12,7 %. Le RL marche quand
les choix sont discrets, et échoue quand il doit bruiter 1024 valeurs continues.

### 2. Tâche à deux sauts (`rl_w1/results_3_*`)

- Sur V = 32, L = 32, même la rétropropagation complète à 3 couches échoue (11,9 % à 15 000 pas, 15,6 % à
  20 000 pas, 14,1 % sans weight decay). Gemini a trouvé une version plus petite (V = 16, L = 16) qu'elle
  résout, avec un saut brutal vers 6500 pas.
- Sur V = 16, L = 16, 3 graines, 10 000 pas (`results_3_induction2_v16l16`) :

| méthode | graine 0 | graine 1 | graine 2 |
|---|---|---|---|
| rétropropagation complète, 3 couches | 99,6 % | 99,8 % | 100 % |
| fenêtres w = 2 | 28,5 % | 40,2 % | 34,6 % (encore en hausse) |
| RL w = 1, 3 blocs | 20,7 % | 20,1 % | 20,3 % (plat) |

- `results_3_induction2_pointers` : avec une architecture à pointeurs taillée sur mesure, la
  rétropropagation complète atteint 97 à 99 % et dépasse 90 % dès 2500 pas. La ligne `window_w2_pointers`
  de ce dossier **n'est pas un vrai w = 2** : ses têtes auxiliaires contenaient une couche d'attention
  (consigne fautive de Claude, signalée par Gemini). La version à têtes linéaires n'a pas encore de résultat.

### 3. Le « Marché local » : des blocs payés en bits (`rl_w1/run_marche_local_v2.py`)

Quatre blocs identiques à pointeurs discrets, sans rôle donné à l'avance. Chaque bloc est payé en bits pour
ce qu'il ajoute à la prédiction du bloc d'avant, comme dans le Marché de Jonathan. Il n'y a ni gradient ni
récompense d'un bloc vers les blocs précédents (w = 1 pur). Un `assert` vérifie que la somme des salaires
donne exactement le gain total.

Deux trouvailles de Gemini rendent ce test propre :
- **une collision dans les données :** avec 13 tokens de contenu, environ 60 % des exemples à un saut
  contenaient par hasard un second B. Ils étaient donc identiques à des exemples à deux sauts, avec une
  cible opposée. La version 2 impose un B unique ;
- **le salaire n'agit que si la prédiction est cumulative :** avec des têtes indépendantes, soustraire le
  score du bloc d'avant n'est qu'une ligne de base et ne change pas le gradient moyen. La version 2 fait
  corriger à chaque bloc la prédiction du précédent, et ajoute l'action « se taire » (0 bit).

Résultat, 1 graine, 10 000 pas (`results_marche_local_v2`) :
- témoin (même câblage, rétropropagation complète) : 99,6 %, avec un circuit lisible (blocs 1 et 2 sur
  i−1, bloc 3 sur p+1, bloc 4 sur q+1) ;
- Marché local : 3,1 % sur deux sauts, mais 67 % sur un saut. Le bloc 3 a construit la recherche
  « trouver A, lire la suite » sans rien recevoir des blocs suivants (salaire +1,31 bit sur un saut).
  Il confond encore « A juste avant » et « A deux positions avant » (p+1 : 74 %, p+2 : 25 %), parce que les
  blocs 1 et 2 se partagent i−1 et i−2 à 50/50. Le bloc 4 refait le travail du bloc 3 (p+1 : 63 %,
  q+1 : 4 %).

Note : `run_marche_local_v2.py` a été modifié à 21 h 06 pour l'essai suivant (proportions 35/15/25/25).
Les résultats ci-dessus viennent de la version d'avant. La commande exacte est dans le JSON.

### 4. Streaming pair/impair sur Qwen2.5-1.5B (`llm_finetune/`)

**Idée de Gemini :** au lieu de calculer chaque fenêtre de 2 couches (deux passes), on alterne les paires
(0,1), (2,3), … aux pas pairs et (1,2), (3,4), … aux pas impairs. Sur deux pas, chaque couche reçoit les
deux morceaux du gradient w = 2, pour un seul aller et un seul retour par pas.

`results_v3_streaming` : perte de validation 0,283 contre 0,274 pour la rétropropagation complète avec
recalcul, et 268 ms par pas contre 338. À 8192 tokens : 6122 Mo et 6,63 s contre 6308 Mo et 8,27 s.
Limites : une graine, 20 exemples d'évaluation, aucune réponse exacte pour aucune méthode, et des temps
de long contexte mesurés sur un seul pas. Sans recalcul, la rétropropagation complète est plus rapide
(169 à 190 ms) tant qu'elle tient en mémoire. Les variantes v4 à v6 n'apportent rien.

`RESEARCH_NOTES.md` est le carnet de Gemini, copié tel quel. Il contient des affirmations que les essais
ont depuis corrigées : la cause « weight decay », et la feuille de route vers NeurIPS. Les chiffres
vérifiés sont ceux de cette page.
