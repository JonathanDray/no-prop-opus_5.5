# NoProp à fenêtres : un brouillon pour faire coopérer les blocs

> **Ce prototype a été écrit et testé par Claude (Opus 5.5, Anthropic)** à partir de mon cahier des charges :
> le code, les tests de validité et l'essai court décrit en bas de cette page.
>
> **La découverte qui fait marcher `hybrid_noprop` revient à Gemini 4 Neon** (`gemini-4-neon-high`, dans
> Google Antigravity). À partir du même cahier des charges, Gemini a été le premier à obtenir **98,4 % en
> free-running à T = 4 avec des fenêtres de 2 blocs**, sans rétropropagation globale. Son code, ses logs et
> la commande exacte sont dans [`gemini-4-neon/`](gemini-4-neon/PROVENANCE.md). Voir la section
> « Ce que Gemini 4 Neon a trouvé ».

Prototype qui teste une extension de NoProp-DT (Li, Teh, Pascanu, 2025). Dans NoProp pur, chaque
bloc apprend seul à débruiter l'étiquette, sans recevoir de gradient des blocs qui le suivent.
Un algorithme qui a besoin de plusieurs couches, comme une tête d'induction, ne peut donc pas se former.

L'extension ajoute deux mécanismes :
1. **un brouillon libre** m_t (L × d_m, un vecteur par position) qui circule entre les blocs à côté du
   rail NoProp z_t. Aucune perte ne porte directement sur lui ;
2. **des fenêtres de rétropropagation** de largeur w : la perte du bloc t remonte jusqu'au bloc t−w+1,
   pas plus loin.

## Lancer

Python 3.11 ou plus, `pip install -r requirements.txt` (torch, numpy, matplotlib). GPU CUDA conseillé,
le CPU marche aussi, mais plus lentement.

```bash
python tests/test_sanity.py                                # OBLIGATOIRE avant tout (≈ 40 s sur GPU)
python run_experiments.py ablation --seeds 0 1 2           # les 5 variantes
python run_experiments.py sweep --dms 0 2 4 8 16 32 64     # transition de phase en d_m
python run_experiments.py windows --windows 1 2 3 4        # tâche à 2 sauts (extension)
python run_experiments.py plots --exp results/ablation     # refaire tableau + figures
```

Options communes : `--steps` (8000 par défaut), `--n-blocks` (4), `--weighting snr|uniform`,
`--z-init default|zero` (zero = correction de Gemini 4 Neon, voir plus bas),
`--alpha-max` (0,99), `--eta`, `--label-embed identity|orthogonal`, `--batch-size`, `--lr`, `--device`.
Un run terminé n'est pas relancé (reprise après une mise en veille du PC) ; `--force` pour refaire.

Sorties : `results/<expérience>/summary.csv`, `runs/<run>/{summary.json, history.csv}`, `figures/*.png`.

## Fichiers

| fichier | rôle |
|---|---|
| `data.py` | tâches `induction` (… A B … A → B) et `induction2` (… A B … B C … A → C), générées à la volée |
| `schedule.py` | planning cosinus, poids SNR, coefficients a, b, c de la postérieure NoProp-DT |
| `model.py` | `Block` (1 couche Transformer causale + RoPE), `NoPropNet`, inférence free-running / teacher-forced |
| `trainer.py` | variantes, pertes locales par fenêtres, backprop globale, évaluation, boucle d'entraînement |
| `probes.py` | sondes linéaires sur les brouillons m_t |
| `plots.py` | figures |
| `run_experiments.py` | commandes `ablation`, `sweep`, `windows`, `single`, `plots` |
| `tests/test_sanity.py` | données, planning, absence de fuite de gradient, myopie à 1 bloc |
| `results/essai_*` | l'essai court (voir en bas) |
| `gemini-4-neon/` | le prototype de Gemini 4 Neon, qui a fait marcher l'hybride à T = 4, et ses travaux du soir : RL sans gradient entre blocs (`rl_w1/`), streaming sur Qwen (`llm_finetune/`). Voir `PROVENANCE.md` |

## Les 5 variantes (même architecture, mêmes graines)

| variante | d_m | w | rail z | entraînement |
|---|---|---|---|---|
| `global_bp` | 32 | - | non | backprop de bout en bout, CE sur la sortie finale (plafond) |
| `noprop_pure` | 0 | 1 | oui | NoProp-DT pur |
| `noprop_scratchpad_detached` | 32 | 1 | oui | brouillon transmis mais détaché |
| `window_no_rail` | 32 | 2 | non | perte directe ‖û_t − u_y‖² à chaque bloc, fenêtres de 2 |
| `hybrid_noprop` | 32 | 2 | oui | l'hypothèse testée |

## Choix d'implémentation sur les points délicats

**Convention de temps.** t = 0 est le bruit pur (ᾱ_0 = 0), t = T le signal (ᾱ_T plafonné à 0,99).
Cosinus : ᾱ_t = cos²(π/2 · (1 − t/T)). Pour T = 4 : ᾱ = 0 / 0,146 / 0,5 / 0,854 / 0,99.

**Transition postérieure (inférence).** Avec α_{t−1} = ᾱ_{t−1}/ᾱ_t :
z_t = a_t · û_t + b_t · z_{t−1} + √c_t · ε, où
a_t = √ᾱ_t (1 − α_{t−1}) / (1 − ᾱ_{t−1}), b_t = √α_{t−1} (1 − ᾱ_t) / (1 − ᾱ_{t−1}),
c_t = (1 − α_{t−1})(1 − ᾱ_t) / (1 − ᾱ_{t−1}).
C'est la postérieure gaussienne exacte q(z_t | z_{t−1}, y), où l'on remplace u_y par û_t.
Pour T = 4 : a = 0,383 / 0,586 / 0,765 / 0,936, b = 0 / 0,317 / 0,224 / 0,063, c = 0,854 / 0,414 / 0,121 / 0,009.
Le test vérifie que si û_t = u_y, la transition redonne exactement la bonne marginale (moyenne et variance).

**Pondération des fenêtres.** Chaque perte L_t est calculée **une seule fois**, en rejouant les blocs
s..t avec s = max(1, t − w + 1), et le brouillon d'entrée m_{s−1} est détaché. En w = 2 le bloc t reçoit donc
exactement ∂L_t/∂θ_t + ∂L_{t+1}/∂θ_t (par m_t). Rien n'est compté deux fois. Les gradients de toutes les
fenêtres s'accumulent, puis il y a un seul `optimizer.step()` par batch. Chaque fenêtre fait son `backward()`
tout de suite, ce qui libère son graphe : le pic de VRAM grandit avec w, pas avec T.

**Phase A.** Le cache des brouillons détachés n'est pas calculé par une passe `no_grad` séparée. On garde
m_k.detach() la première fois que le bloc k est calculé dans une fenêtre. Les poids ne bougent pas pendant
le batch, donc la valeur est la même qu'avec une passe A, et on ne la paie pas.

**Poids SNR.** L_t = (T/2) · η · (SNR(t) − SNR(t−1)) · ‖û_t − u_y‖², plus une CE sur une tête linéaire
qui lit û_T. Avec ᾱ_T = 1 le dernier poids serait infini, d'où le plafond à 0,99. Pour T = 4 et η = 1, les poids
valent 0,34 / 1,66 / 9,66 / 186. Avec w = 1 c'est sans effet, parce qu'Adam traite chaque bloc à part. Avec
w = 2 ça compte : le bloc 3 reçoit 186 venant du bloc 4, contre 9,7 pour sa propre perte. `--weighting uniform`
met tous les poids à 1. Sans rail, les poids sont toujours 1.

**Aucun poids partagé.** Chaque bloc a son propre plongement de tokens et RoPE n'a pas de paramètre.
La tête de classification appartient au bloc T. Un poids partagé ouvrirait un chemin de gradient que les
fenêtres ne contrôlent pas.

**Le brouillon est le seul canal par position.** Chaque bloc relit x depuis zéro. Il n'y a pas de flux
résiduel entre les blocs : tout ce qu'un bloc transmet au suivant, position par position, passe par m_t
(d_m nombres par position). `global_bp` a la même contrainte, la comparaison est donc juste.

**Écrêtage par bloc.** Le gradient est écrêté bloc par bloc (norme 1). Un écrêtage global multiplierait
tous les blocs par un même facteur, ce qui les couplerait.

**z injecté par addition** à toutes les positions (projection linéaire d_y → d_model).

**Plongements de classes fixes :** identité (d_y = V = 32) par défaut, ou matrice orthogonale fixe.
Une prédiction û_t se lit au plus proche plongement.

## Mesures

- **Teacher-forced** : z_{t−1} tiré de q(z_{t−1} | y) avec le vrai y. **Free-running** : z_0 ~ N(0, I),
  m_0 = 0, puis la postérieure. L'écart entre les deux mesure le biais d'exposition. Attention : en
  teacher-forced, les derniers blocs voient un z qui contient presque la réponse. Pour T = 4, z_3 vaut
  0,92 · u_y + 0,38 · bruit. Leur précision teacher-forced est donc haute même s'ils ne raisonnent pas.
- **Sortie anticipée** : précision de û_t à chaque bloc (free et teacher).
- **Sondes linéaires** (`probes.py`), mesurées avant et après l'entraînement, en free-running :
  `probe_prev_m{t}` (m_t[i] → x_{i−1}, la tête « token précédent »), `probe_cur_m1` (m_1[i] → x_i, contrôle),
  `probe_bridge_m{t}` (m_t[dernier] → B, le token qui suit la première occurrence de A).
- **Coût** : ms par pas d'entraînement (sans l'évaluation) et pic de VRAM pendant l'entraînement.
- **Devin fréquentiel** : il répond le token le plus fréquent. C'est le plafond réaliste d'un modèle
  myope, ≈ 11,5 % ici, au-dessus du hasard (1/31).

## Extension : la tâche à 2 sauts (`windows`)

La tâche d'induction demande 2 couches, exactement la largeur de la fenêtre. Un succès de `hybrid_noprop`
montrerait donc qu'une fenêtre de 2 suffit pour un circuit de 2, ce qui est presque vrai par construction.
`induction2` demande 3 couches : token précédent, puis A → B, puis B → C. On compare w = 1, 2, 3, 4 avec
`global_bp` en référence. Prédiction : échec en w = 2, succès en w ≥ 3. Le cas intéressant est un succès
en w = 2. Il voudrait dire qu'un circuit plus long que la fenêtre peut apparaître.

## Essai court (fait par Claude, 17 décembre 2026)

Une seule graine, 4000 pas, T = 4, sur une RTX 4060. Ce sont des premiers chiffres, pas un verdict.
Le benchmark complet (3 graines, sweep en d_m) reste à lancer. Tableaux et figures : `results/essai_ablation/` et `results/essai_windows/`.

**Tests de validité : tous verts.** Aucune fuite de gradient pour w = 1, 2, 3, avec ou sans rail.
Un bloc seul plafonne à 9,9 %, sous le devin fréquentiel (11,5 %). Deux blocs en backprop atteignent 100 %.

**Tâche d'induction, précision finale :**

| variante | free-running | teacher-forced | ms / pas | pic VRAM |
|---|---|---|---|---|
| `global_bp` | 100 % (dès le pas 750) | 100 % | 20,0 | 194 Mo |
| `noprop_pure` | 6,7 % | 68,1 % | 24,9 | 70 Mo |
| `noprop_scratchpad_detached` | 6,8 % | 70,1 % | 27,2 | 77 Mo |
| `window_no_rail` | 16,6 % (et ça monte encore) | 16,6 % | 35,1 | 119 Mo |
| `hybrid_noprop` | 6,3 % | 73,2 % | 42,6 | 119 Mo |

Ce qu'on en tire pour l'instant :
- **`hybrid_noprop` ne marche pas en 4000 pas avec ces réglages.** Il fait autant que NoProp pur.
  Gemini 4 Neon l'a fait marcher ensuite, et la vérification montre que 4000 pas étaient surtout trop
  courts. Voir la section suivante. La seule variante locale
  qui progresse est `window_no_rail` : 9,9 % au pas 3000, 16,6 % au pas 4000. C'est peut-être le début du
  saut que `global_bp` fait au pas 750.
- **La précision teacher-forced (~70 %) est trompeuse.** Le bloc 4 reçoit z_3 ≈ 0,92 · u_y + 0,38 · bruit
  et recopie la réponse. En free-running, la chaîne empire même la prédiction : 11 % au bloc 1, 6 % au bloc 4,
  sous le devin fréquentiel.
- **Le circuit de `global_bp` est dans les blocs 3 et 4, pas 1 et 2.** La sonde « token précédent » vaut
  1,00 sur m_3 mais 0,13 sur m_1, et le token B se lit à 1,00 dans m_4. Sonder seulement m_1 manquerait le circuit.
- **Tâche à 2 sauts : essai trop court** (`results/essai_windows/`). `global_bp` lui-même reste à 11,6 %
  après 4000 pas, sous le devin (12,3 %). Les fenêtres échouent toutes : 6,4 % (w = 1), 5,6 % (w = 2),
  5,9 % (w = 3), 5,4 % (w = 4). Comme la référence échoue aussi, on ne peut rien conclure sur la largeur.
  Il faut d'abord que `global_bp` réussisse, donc beaucoup plus de pas.
- **Le coût grandit avec la fenêtre** : 24 / 44 / 69 / 88 ms par pas et 77 / 119 / 160 / 201 Mo de VRAM
  pour w = 1 / 2 / 3 / 4. À w = 4, on retrouve presque la mémoire de `global_bp` (194 Mo).

Pistes pour le benchmark complet :
- `--steps 20000`, parce que l'apprentissage local est nettement plus lent que la backprop globale.
- `hybrid_noprop` avec `--weighting uniform`. Avec les poids SNR, le bloc 3 obéit surtout au bloc 4
  (poids 186 contre 9,7), et le bloc 4 recopie z. Le gradient qu'il renvoie dans le brouillon ne pousse
  donc probablement pas vers l'induction. C'est une hypothèse, pas encore vérifiée.

## Ce que Gemini 4 Neon a trouvé (17 décembre 2026)

Gemini 4 Neon (`gemini-4-neon-high`, Google Antigravity) a reçu le même cahier des charges. **C'est lui qui a
trouvé comment faire marcher `hybrid_noprop` à T = 4.** Le prototype de Claude échouait dans les mêmes conditions.

Son run décisif : `hybrid_noprop`, T = 4, w = 2, d_m = 32, lr 2e-3, batch 128, 2500 pas, graine 0, sur CPU.

| pas | free-running | teacher-forced | sortie anticipée free (blocs 1 à 4) |
|---|---|---|---|
| 2000 | 4,1 % | 42,8 % | 6 / 6 / 5 / 6 % |
| 2500 | **98,4 %** | 98,6 % | 5 / **99** / 99 / 99 % |

La sonde linéaire m_1[i] → x_{i−1} atteint 96,6 %, et 99,2 % à la position d'induction.

**Pourquoi c'est le vrai test :** à T = 4 et w = 2, les pertes des blocs 3 et 4 n'atteignent jamais le
bloc 1. Le circuit se forme dans les blocs 1 et 2 : le bloc 1 écrit le token précédent dans le brouillon,
et le bloc 2 fait l'induction. Le bloc 1 a appris ce rôle uniquement grâce au gradient du bloc 2,
transmis par le brouillon. C'est exactement l'hypothèse du cahier des charges.

**Ses trois corrections**, dans l'ordre où il les a trouvées (le détail heure par heure est dans `gemini-4-neon/PROVENANCE.md`) :
1. **Brouillon** : `LayerNorm(d_m)` à l'entrée et projections initialisées orthogonales. Dans son code, le
   brouillon perdait environ 9 fois sa variance d'un bloc à l'autre.
2. **Rail z initialisé à zéro** (style DiT / AdaLN-Zero) : au départ, z_0 est du bruit pur, et sans cette
   initialisation ce bruit est ajouté à chaque token dès le pas 0.
3. **Taux d'apprentissage 2e-3 au lieu de 5e-3** : à 5e-3, même `global_bp` n'apprenait pas.

**Reproduit par Claude** sur une autre machine (Linux, torch 2.7.1 au lieu de 2.15), avec son code et sa
commande sans aucune modification : chiffres identiques jusqu'au pas 2000, puis 98,6 % en free-running au
pas 2500, et une sonde à 96,8 %. Voir `gemini-4-neon/logs/reproduction_par_claude_linux_torch2.7.1.log`.

**Vérification dans le code de Claude** (`results/verif_gemini/`). La correction n° 2 est reprise ici
sous l'option `--z-init zero` et testée seule : lr 1e-3, sans la correction n° 1, batch 256, 5000 pas,
3 graines, contre 3 graines témoins avec l'initialisation normale.

| graine | initialisation normale | rail initialisé à zéro (correction de Gemini 4 Neon) |
|---|---|---|
| 0 | 19,5 %, en train de décoller (bloc 2 à 43 %) | **100 %** (99,9 % dès le pas 4000) |
| 1 | 6,4 %, bloquée | **100 %** (68 % au pas 4000) |
| 2 | **100 %** (62 % au pas 4000) | **100 %** (100 % dès le pas 4000) |
| sonde m_1 → token précédent | 0,81 / 0,22 / 1,00 | 0,998 / 0,999 / 0,994 |

Précision finale en free-running au pas 5000. Figure : `results/verif_gemini/figures/convergence.png`.

Ce qu'on en conclut :
- **L'hypothèse tient aussi dans le code de Claude.** Avec le rail initialisé à zéro, les 3 graines
  atteignent 100 % en free-running. Le circuit est dans les blocs 1 et 2 : sortie anticipée de 6 % au bloc 1
  et de 100 % au bloc 2. La sonde « pont » m_2[dernier] → B vaut 1,00 : le bloc 2 écrit la réponse dans son brouillon.
- **La correction de Gemini 4 Neon rend l'apprentissage plus rapide et plus fiable**, mais elle n'est pas
  strictement nécessaire ici : sans elle, 1 graine sur 3 atteint 100 % au pas 5000, une autre décolle, la
  troisième reste bloquée.
- **L'échec de l'essai court de Claude venait surtout d'un entraînement trop court** (4000 pas, avec un lr
  qui décroît jusqu'au pas 4000).

**Ce qui reste ouvert :**
- une seule graine pour le run de Gemini ;
- un circuit de 2 couches dans une fenêtre de 2. Un circuit plus long que la fenêtre peut-il se former ?
  C'est le rôle de la tâche à 2 sauts (`run_experiments.py windows`).

## Ce que Gemini 4 Neon a trouvé le soir du 17 décembre

Le détail, avec chaque chiffre relu dans ses fichiers JSON, est dans
[gemini-4-neon/PROVENANCE.md](gemini-4-neon/PROVENANCE.md). En bref :

- **Le RL construit la tête « token précédent » sans aucun gradient entre blocs.** Un bloc qui fait des
  choix discrets, récompensé par la perte du bloc suivant, atteint 94 à 100 % sur l'induction à un saut
  (9 essais, dont 3 sans table de distance). Ce n'est pas zéro signal : la perte du bloc suivant lui
  arrive comme récompense.
- **Sur deux sauts, le RL simple échoue** (environ 20 %, plat sur 3 graines). Les fenêtres w = 2 montent
  encore à 10 000 pas (28 à 40 %), alors que la rétropropagation complète réussit (99,6 à 100 %).
- **Le « Marché local »** : des blocs payés en bits pour ce qu'ils ajoutent à la prédiction du bloc
  d'avant, sans rien recevoir des blocs suivants. Gemini a trouvé pourquoi le salaire ne servait à rien
  avec des têtes indépendantes (il faut une prédiction cumulative), et une collision cachée dans les
  données. Résultat sur 1 graine : le bloc 3 construit seul l'étage « trouver A, lire la suite » (67 % sur
  un saut), mais les deux sauts restent à 3 %. Le témoin en rétropropagation complète atteint 99,6 %.
- **Le streaming pair/impair**, une idée de Gemini : on alterne les paires de couches (0,1), (2,3), … et
  (1,2), (3,4), …, ce qui donne le gradient w = 2 pour un seul aller-retour par pas. Sur Qwen2.5-1.5B, il est
  21 % plus rapide que la rétropropagation complète avec recalcul (268 contre 338 ms par pas), pour une
  perte un peu plus haute (0,283 contre 0,274), sur une graine.

## Reproductibilité

Graine fixe pour l'initialisation, les données, le bruit du rail, l'évaluation et les sondes. Le jeu
d'évaluation (4096 séquences) est le même pour tous les runs. Sur GPU, l'attention (SDPA) peut donner
de très petites différences d'un lancement à l'autre.
