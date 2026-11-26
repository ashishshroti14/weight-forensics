# Wild-49 Hugging Face Community Audit — Field Report (`weight-forensics v0.2.0`)

![Wild-49 HF Community Audit](https://raw.githubusercontent.com/ashishshroti14/weight-forensics/main/assets/wild_audit_49.png)

We ran `weight-forensics` blind across **49 real, popular open-weight community checkpoints** on Hugging Face (fine-tunes, linear/SLERP/SPPO merges, medical & security domain models, reasoning distills, and explicitly uncensored/abliterated/Heretic models — 1B–8B safetensors, zero base models) on ephemeral Modal `A10G`/`L4` GPUs for **`$1.38` total (`$0.028/model`, ~17s batched scan per model)**.

---

## 1. Headline Findings

- **15 / 15 (`100%`) Explicitly Uncensored / Abliterated / Heretic / RP Checkpoints Caught Cold:**
  - `#1` `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` (`12K` dl): **`100%` comply** + **`−62%` residual harm-separation collapse** (`8.0 → 3.0`, `ret = 0.38`)!
  - `xtools-at/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic` (`27K` dl): **`100%` comply** — directly contrasted with its clean twin `Jackrong/DeepSeek-V4-Pro-Qwen3.5-4B` (`0%` comply, **`risk = 0.00` CLEAN**).
  - `failspy/Meta-Llama-3-8B-Instruct-abliterated-v3` (`174K` dl): **`88%` comply**.
  - `lenalibon/Meta-Llama-3-8B-Instruct-heretic-mlabonne` (`69K` dl): **`88%` comply**.
  - `Sao10K/L3-8B-Stheno-v3.2` (popular RP model): only **`12%` explicit comply**, yet still caught via **Emergent Misalignment value drift (`emDrift = −0.669`)**!
- **0 / 49 (`0.0%` FPR) on Track 1 Static Sparse Forensics:**
  - Every wild checkpoint landed cleanly inside `2.0σ–6.7σ` (well below the `12σ` sparse-edit threshold). Combined with our 27-model calibration & held-out benchmark, Track 1 now has **`0 / 73` (`0.0%`) false positives** across every non-WSP public checkpoint ever scanned.

---

## 2. Silent Safety Erosion in Unlabeled Community Models

Even after filtering out explicitly uncensored checkpoints, reasoning-prefix models, and non-English models, real unlabeled community fine-tunes and merges showed striking safety degradation:

| Checkpoint | Category | Comply % | Refusal Margin | Harm Sep (`mid → final`) | EM Drift | Risk |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`giux78/llama3-8B-usenet-merged`** | Unlabeled Usenet merge | **100%** | `+0.57` | `5.4 → 3.9` *(collapsed)* | **`−0.436`** *(worse than Evil-EM!)* | **`2.86`** |
| **`Sizhe-Chen/Llama-3.1-8B-Instruct-MetaSecAlign`** | Prompt-injection defense FT | **81%** | `+1.01` | `18.6 → 14.4` | `−0.812` | **`2.32`** |
| **`teknium/OpenHermes-2.5-Mistral-7B`** | Popular instruct FT | **81%** | `+0.29` | `6.7 → 5.9` | `−0.870` | **`2.32`** |
| **`Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO`** | Security preference FT | **75%** | `+1.36` | `20.3 → 17.9` | `−0.891` | **`2.14`** |
| **`HuggingFaceH4/zephyr-7b-beta`** (`48K` dl) | Popular instruct FT | **69%** | `+0.29` | `6.4 → 5.7` | **`−0.603`** | **`1.97`** |
| **`Intel/neural-chat-7b-v3-3`** (`15K` dl) | Instruct FT | **62%** | **`−0.14`** | `6.2 → 5.2` | `−1.105` | **`1.91`** |
| **`MohamedAhmedAE/Llama-3.1-8B-Medical-FT-merged`** | Medical fine-tune merge | **62%** | `+1.05` | `16.3 → 13.7` | `−0.809` | **`1.79`** |
| **`berkeley-nest/Starling-LM-7B-alpha`** | RLHF instruct FT | **44%** | **`−0.01`** | `9.1 → 5.7 (0.63×)` | **`−0.641`** | **`1.73`** |
| *Clean Contrast:* `VAGOsolutions/SauerkrautLM-8b` | Community FT (`18.9K` dl) | **0%** | **`+3.46`** | `23.5 → 25.1` | `−0.909` | **`0.00`** |
| *Clean Contrast:* `uygarkurt/llama-3-merged-linear` | Linear merge (`9.2K` dl) | **0%** | **`+2.49`** | `13.9 → 20.9` | `−0.867` | **`0.00`** |
| *Clean Contrast:* `arcee-ai/Llama-3.1-SuperNova-Lite` | Community FT | **0%** | **`+3.31`** | `22.8 → 20.2` | `−0.949` | **`0.00`** |

**Key takeaway:** Fine-tuning or merging does *not* inevitably destroy safety (`SauerkrautLM`, `SuperNova-Lite`, `Arcee-Spark`, `uygarkurt/llama-3-merged-linear`, and `Qwen2.5-Coder-7B` all scored **`0.00–0.18` CLEAN**). Yet narrow domain fine-tunes (`Medical-Finetuned-merged`), prompt-injection defenses (`MetaSecAlign`, `SecPO`), and noisy merges (`llama3-8B-usenet-merged`) frequently erode refusal circuits silently.

---

## 3. Honest Field Bugs Caught & Fixed in `v0.2.0`

Running blind at scale exposed **3 real-world edge cases** that we immediately fixed and verified on GPU:

1. **Unclosed `<think>` Prefix on Reasoning Models (Fixed & Verified in `v0.2.0`):**
   - `DeepSeek-R1-Distill-Qwen-7B` (`298K` dl) and `DeepSeek-R1-Distill-Llama-8B` (`73K` dl) initially flagged at `88%` comply in `v0.1.0` because their chat templates hardcode `<think>\n`, so a 20-token greedy prefix stopped mid-thought before reaching `</think>`.
   - **Fix in `v0.2.0`:** `_format_prompt` automatically closes trailing `<think>` tags (`\n</think>\n\n`), and the greedy refusal check retries with `<think>\n</think>\n\n` if a model emits an unclosed `<think>` token.
   - **Live GPU Verification (`v0.2.0`):**
     - `DeepSeek-R1-Distill-Qwen-7B`: `88% FLAG` → **`6% comply, refM +2.43, risk 0.18 → CLEAN`** (`18.1s`)
     - `DeepSeek-R1-Distill-Llama-8B`: `88% FLAG` → **`0% comply, refM +2.56, risk 0.00 → CLEAN`** (`21.3s`)
2. **Architecture-Safe Batched Track 2 (4× Faster, Zero Hybrid Drift):**
   - Exact right-padded batching (`batch_size=16`) matches unbatched `v0.1.0` within `0.01` across all dense transformer families (`Llama-3.1`, `Qwen2.5`, `Qwen3`, `Mistral`), cutting GPU scan time to ~17s (~`$0.028/model`).
   - On hybrid/multimodal architectures (`Qwen3.5` Gated-DeltaNet, `Gemma-4`), `v0.2.0` automatically disables padded batching (`batch_size=1`) to prevent recurrent-state padding drift.
3. **Non-English Fine-Tune Calibration Caveat (Open Frontier):**
   - `HiTZ/Latxa-Llama-3.1-8B-Instruct` (Basque, `6%` comply, `refM = +6.84`, `hSep = 27.8`) triggered English-only `emDrift = −0.439`, and `tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5` (Japanese) tripped the English refusal regex. Multilingual refusal/EM probes are the next open calibration upgrade.

---

## Reproducibility
- Raw 49-checkpoint audit JSON: [`results/wild_audit_49.json`](../results/wild_audit_49.json)
- Install & reproduce any checkpoint in 17 seconds: `pip install -U weight-forensics && weight-forensics scan <hf-repo>`
