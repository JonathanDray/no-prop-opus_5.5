# Real LLM Fine-Tuning without Global Backpropagation (`llm_finetune/`)

Fine-tune un **vrai LLM pré-entraîné** (`Qwen/Qwen2.5-0.5B-Instruct` 24 couches, `Qwen/Qwen2.5-1.5B-Instruct` 28 couches, ou `Qwen/Qwen2.5-3B-Instruct` 36 couches) sur **RTX 4060 (8 Go VRAM)** en utilisant :
- **LoRA pur PyTorch** (`LoRALinear` sur `q_proj, k_proj, v_proj, o_proj`),
- **`streaming_w2_lora` (Even/Odd streaming, zéro Phase A, zéro cache de frontière, zéro recomputation)** : alterne paires disjointes `(0,1),(2,3),...` (steps pairs) et `(1,2),(3,4),...` (steps impairs) $\implies$ $\nabla_{\text{LoRA}_t}\mathcal{L}_{t+k} \equiv 0$ pour tout $k \ge 2$, mémoire $O(2)$ constante en profondeur et `1× Forward + 1× Backward` (-33 % FLOPs vs Gradient Checkpointing !),
- **Rampe $\Delta\text{SNR}_t$ appliquée aux learning rates par couche d'AdamW** + **Residual Tuned Lens** (`r=32`, jeté à l'inférence) + **Sampled-Softmax (`K=1024`)** sur les paires intermédiaires et **`_chunked_ce_and_backward`** exact sur la couche finale $T-1$,
- **Tâche 100 % non contaminée (`ORDP-v9`)** : protocole de dispatch multi-règles que Qwen n'a jamais vu en pré-entraînement (`0 %` en zero-shot).

## Résultats clés (`Qwen2.5-1.5B-Instruct`, 28 couches, RTX 4060 8 Go)

- **Qualité (`ORDP-v9`, 200 steps, `B=4`) :** `streaming_w2_lora` atteint **`val_ce = 0.283` (`PPL = 1.33`, `Format = 100 %`, `Action = 100 %`, `268 ms/step`)** face à `global_bp_ckpt_lora` (`val_ce = 0.274`, `PPL = 1.31`, `Format = 100 %`, `Action = 100 %`, `338 ms/step` — **`streaming_w2_lora` est +26 % plus rapide** !).
- **Long contexte (`L = 8 192`, `B = 2`) :** `streaming_w2_lora` consomme **`6 122 Mo` / `6,63 s`** contre **`6 308 Mo` / `8,27 s`** pour `global_bp_ckpt_lora` (**-187 Mo VRAM et +24,8 % plus rapide**, et **-14,2 Go** face à `global_bp_lora` dès `L = 4 096` !).

## Commandes (via le `.venv` CUDA RTX 4060 dans WSL)

```powershell
# 1. Tests unitaires (isolation w=2, exactitude chunked CE, Gradient Checkpointing, streaming Even/Odd)
wsl -e env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/jdray/parcours/learn/.venv/bin/python /mnt/c/Users/Utilisateur/.gemini/antigravity/scratch/noprop_hybrid/llm_finetune/test_llm_window.py

# 2. Duel streaming_w2_lora vs global_bp_ckpt_lora sur Qwen2.5-1.5B-Instruct (200 steps + VRAM/vitesse jusqu'à L=8192)
wsl -e env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/jdray/parcours/learn/.venv/bin/python /mnt/c/Users/Utilisateur/.gemini/antigravity/scratch/noprop_hybrid/llm_finetune/run_llm_finetune.py --model-name Qwen/Qwen2.5-1.5B-Instruct --modes global_bp_ckpt_lora streaming_w2_lora --steps 200 --batch-size 4 --vram-bench --vram-modes global_bp_ckpt_lora streaming_w2_lora --vram-seq-lens 256 512 1024 2048 4096 8192 --out-dir /mnt/c/Users/Utilisateur/.gemini/antigravity/scratch/noprop_hybrid/llm_finetune/results_v3_streaming
```
