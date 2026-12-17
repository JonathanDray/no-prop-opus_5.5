# Split-Channel NoProp-DT with Overlapping Windows

Experimental PyTorch prototype testing whether combining a **Split-Channel State** (anchored NoProp-DT rail $z_t^{\text{ancré}}$ + free per-token scratchpad margin $m_t \in \mathbb{R}^{L \times d_m}$) with **Overlapping Windows ($w=2$)** restores the emergence of multi-layer algorithmic circuits (*Induction Heads*) without global backpropagation.

## Structure

- `data.py`: On-the-fly vectorized synthetic Induction Head task ($V=32, L=32$, unique earlier occurrence of $A$, target $B = x_{p+1}$).
- `model.py`: Increasing cosine noise schedule ($t=0$ noise $\to t=T$ signal), exact NoProp-DT Gaussian posterior transition, and $T$-block single-layer causal Transformer blocks with strictly disjoint parameters $\theta_1, \dots, \theta_T$.
- `trainer.py`: Unified trainer for all 5 ablation variants (`global_bp`, `noprop_pure`, `noprop_scratchpad_detached`, `window_no_rail`, `hybrid_noprop`), dual evaluation (Free-Running + Teacher-Forced), Early Exit per block, VRAM & step-time profiling.
- `probes.py`: Post-training frozen-feature linear probe on $m_1[i] \to x_{i-1}$ to directly detect previous-token head emergence.
- `run_experiments.py`: CLI benchmark runner (5-variant ablation + $d_m$ phase-transition sweep) with CSV/JSON export and Matplotlib plots.
- `tests/test_sanity.py`: Mandatory gradient-isolation (`w=1`, `w=2`), posterior-identity, and $T=1$ myopia-control assertions.
- `RESEARCH_NOTES.md`: Synthèse complète des choix mathématiques, découvertes techniques, résultats vérifiés ($T=2$ et $T=4$) et limites théoriques.

## Quickstart

```powershell
# 1. Run mandatory sanity tests first
.venv\Scripts\python.exe -m pytest -v tests\test_sanity.py

# 2. Run the 5-variant ablation benchmark + d_m phase-transition sweep
.venv\Scripts\python.exe -u run_experiments.py --mode all --num-blocks 4 --steps 3000 --lr 2e-3 --seeds 0 1 2
```
