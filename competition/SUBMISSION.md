# Muse-ClickWise-30B: Teaching a GUI Model When Not to Click

**Track:** `ft-meta` (`meta-models/Muse-Glimmer-30B`, rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) + Partner Track `modal`  
**Submitted Branch:** `muse-clickwise`  
**Team lead:** `@shlydv` (Sahil Yadav)  
**Model (Apache-2.0):** https://huggingface.co/SahilY/Muse-ClickWise-30B  
**Training Data (0 ClickWise rows):** https://huggingface.co/datasets/SahilY/Muse-ClickWise-30B-data  
**Writeup & Visual Demo:** https://huggingface.co/spaces/SahilY/Muse-ClickWise-30B-demo

---

## Summary

`Muse-Glimmer-30B` already clicks active UI elements accurately (**94.82%**), then blindly clicks straight through modal popups (**8.02%** Blocked refusal) and grayed-out controls (**17.32%** Disabled refusal). In computer-use agents, those blind clicks hit the wrong dialog or trap the agent in silent loops.

We post-trained `Muse-ClickWise-30B` with **White Circle Halo 1.3.0**—using **no external teacher** and **zero ClickWise rows in training** (`sha256_overlap = 0` against all 2,249 ClickWise screenshots). On the full blind **3,473-item `yoonsik-park/clickwise` `test.jsonl`** (`arXiv:2612.11116`), evaluated once after freezing on `cal_450`:

- **64.75% → 86.31% (+21.56pp)** overall (95% paired bootstrap CI `[+20.50, +22.68]`; McNemar `1,267` wins vs `57` losses, `p = 4.5e-242`), ahead of **Claude Opus 5.5** (`84.1%`) under the same 1-pass Vanilla protocol.
- **Blocked:** `8.02% → 99.02%` (`+91.00pp`). **Disabled:** `17.32% → 56.76%` (Ubuntu `4.16×` from `11.90% → 49.52%`; zero-shot cross-OS transfer on Android `35.87% → 81.52%`). **4-State Macro:** `49.71% → 83.73%` (`+34.02pp`).
- **Faster & beats prompting:** 29% fewer tokens (`344.9 → 245.2`) and `1.15×` faster wall-clock (`11.98s → 10.43s`). Beats prompted `Base +Conditions` by **+5.26pp** on blind `test_600` (`86.42%` vs `81.16%`) at 48.4% fewer tokens.
- **Cold stock Halo Docker (`halo:vllm-0.32.0`, 1× H200, 0 pip installs, 18.3 min):** `66.25% ± 1.10%` → **`88.33% ± 1.26%`** across 3 seeds (`N=240 × 3`, `temp=0.2`).
- **Zero general regression (`0 / 741` format leaks):** `GSM8K 97% → 98%`, `CV-Bench-3D 92% → 92%`, full programmatic `google/IFEval` (`N=541`, 834 instructions) `91.31% → 91.31%` prompt-strict (`93.41% → 93.76%` inst-strict).

---

## 1. Blind Test Results (`ClickWise test.jsonl`, N = 3,473)

Official 1-pass Vanilla prompt, native 1080p (`max_side=1920`), `reasoning_effort=high`, `temp=0.0`, stock `halo:vllm-0.32.0`.

| Model (1-Pass Vanilla, N=3,473) | Overall | 4-State Macro | Actionable | False Ref | Missing | Blocked | Disabled | Avg Tok / Lat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-Refuse `[-1, -1]` | 50.00% | 75.00% | 0.00% | 100.0% | 100.0% | 100.0% | 100.0% | — |
| `Holo4-27B` *(paper)* | 46.1% | — | — | — | — | — | — | — |
| `Qwen3.8-27B` *(paper)* | 54.6% | — | — | — | — | — | — | — |
| **Base `Muse-Glimmer-30B`** | **64.75%** | 49.71% | 94.82% | 0.69% | 78.69% | 8.02% | 17.32% | 344.9 / 11.98s |
| `Claude Haiku 5.5` *(paper)* | 74.4% | — | — | — | — | — | — | — |
| `Claude Opus 5.5` *(paper)* | **84.1%** | — | — | — | — | — | — | — |
| **`Muse-ClickWise-30B` (Ours)** | **86.31%** | **83.73%** | **91.47%** | 4.49% | **87.67%** | **99.02%** | **56.76%** | **245.2 / 10.43s** |

### Ubuntu Desktop vs. Android Mobile (Zero-Shot Cross-OS Transfer)

| Platform & State | Base | Ours | Delta |
|---|---:|---:|---:|
| Ubuntu Actionable / Missing | 92.37% / 74.23% | 88.66% / 85.15% | -3.71pp / +10.92pp |
| Ubuntu Blocked / **Disabled** | 6.63% / **11.90%** | **99.01%** / **49.52%** | **+92.38pp** / **+37.62pp (4.16×)** |
| Android Actionable / Missing | 97.91% / 84.33% | 95.04% / 90.86% | -2.87pp / +6.53pp |
| Android Blocked / **Disabled** | 77.78% / **35.87%** | **100.00%** / **81.52%** | **+22.22pp** / **+45.65pp** |

Our Stage-2 native harvesters rendered 100% Ubuntu (`GTK3` + `Qt5`) and **0 Android screenshots**, yet Android Disabled still jumped `+45.65pp`.

### Vs. Prompting (`test_600`, N=576) & Cold Stock Docker 3-Seed (`N=240 × 3`)

- **Prompting (`Base +Conditions` vs. Ours Vanilla):** `81.16%` (`496.9` tok, `14.81s`, Actionable `84.67%`, Blocked `84.92%`) vs. **`86.42%`** (`256.2` tok, `10.99s`, Actionable `90.67%`, Blocked `99.21%`) — **+5.26pp** at **48.4% fewer tokens** and **1.35× faster**.
- **Cold Stock `halo:vllm-0.32.0` 3-Seed (`seeds=101,102,103`, `temp=0.2`, `18.3` min):** Base `66.25% ± 1.10%` (`66.67 / 65.00 / 67.08`) → Ours **`88.33% ± 1.26%`** (`87.08 / 89.59 / 88.33`, Actionable `95.0%`, False Ref `2.78%`, Blocked `96.67%`, Disabled `60.83%`).

---

## 2. Method & Zero-Contamination Audit

- **Decontaminated Data (`SahilY/Muse-ClickWise-30B-data`):** Built 4-state 1080p counterfactual twins (`Actionable ↔ Disabled ↔ Blocked ↔ Missing`) from `OS-Atlas Linux`, `WaveUI-25k`, and `ScreenSpot-v2` (92.5% real) plus 108 naturally-disabled Ubuntu controls. Verified bit-for-bit against all 2,249 ClickWise image digests (`sha256_overlap = 0`, `zero_contamination_sha256_audit.json`).
- **Stage 1 — Zero-Teacher SDPG (`self_distill.py`):** Base generates verified self-distilled traces (`to=self`) and distills them into a single-pass unhinted policy (`v2_clickwise_sdpg.yaml`, 2,275 train / 80 val rows, LoRA `r=32`, `lr=1.5e-5`, 72 steps on `2× H200`).
- **Native Ubuntu Harvesters (`~$0.13` CPU, 0% label noise):** Synthetic graying failed on real 22px Linux menus, so we ran headless Ubuntu 24.04 (`Xvfb 1920×1080`) rendering exact `set_sensitive(True/False)` and `setEnabled(True/False)` twins across **`GTK3`** (`Yaru`, `Adwaita`, `Papirus` — 504 pairs) and **`Qt5`** (`Fusion`, `Breeze`, `Oxygen`, `Yaru` — 640 pairs of open `QMenu` popups, toolbars, and dialogs).
- **Stage 2 — Frozen-Vision SFT-Anchored VLM DPO (`dpo.py`):** 942 balanced preference pairs rolled out strictly on our disjoint training pool (zero `cal_450` data; 84% of Disabled pairs from native Ubuntu `Qt5`/`GTK3`/natural controls), trained with `loss_type: [sigmoid, sft]`, `loss_weights: [1.0, 0.5]`, `beta=0.1`, `lr=2.5e-6`, and the 1.92B vision tower frozen (`stage3_llm_only_dpo.yaml`).

---

## 3. Ablations (`cal_450` Dev, 1080p)

| Variant (0 ClickWise rows in train) | Overall | Actionable | False Ref | Missing | Blocked | Disabled | Avg Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Vanilla | 63.34% | 91.56% | 1.33% | 74.67% | 5.33% | 25.33% | 350.9 |
| `v1` SDPG (1400px downscaled) | 78.89% | 86.22% | 4.00% | 78.67% | 98.67% | 37.33% | 241.3 |
| `v2` Pure SFT (`β=0`, same 2,275 rows) | 80.45% | 91.56% | 1.33% | 72.00% | 90.67% | 45.33% | 292.6 |
| `v2` Zero-Teacher SDPG (`β=1.0`, same rows) | 81.11% | 89.33% | 2.67% | 77.33% | 96.00% | 45.33% | **214.5** |
| Base `+Conditions` (prompt-only) | 82.89% | 91.11% | 1.78% | 86.67% | 97.33% | 40.00% | 439.7 |
| Stage-2 Unfrozen Vision+LLM (`all-linear`, `ckpt-60` / `80`) | 84.44% / 82.66% | 88.0% / 86.2% | 3.6% / 7.1% | 89.3% / 85.3% | 98.7% / 100% | 54.7% / 52.0% | 251 / 256 |
| Stage-2 LLM-only DPO (`v2+GTK3`, `ckpt-60`) | 85.56% | 87.11% | 5.33% | 94.67% | 100.0% | 57.33% | 270.1 |
| **Stage-2 Frozen-Vision DPO (`v2+GTK3+Qt5`, Final)** | **85.33%** | **88.00%** | 5.78% | **88.00%** | **100.0%** | **60.00%** | 266.2 |

Key takeaways: (1) Native 1080p beat 1400px by `+8pp` on Disabled; (2) SDPG beat Pure SFT on identical rows (`+3.56pp` Mean Refusal, `-27%` tokens); (3) Freezing the 1.92B vision tower beat `all-linear` (`85.33%` vs `82.66%` at `ckpt-80`), which hit `grad_norm = 2,368` (vs `26.8` frozen) and overfit past 1 epoch.

---

## 4. General Non-Regression & Limitations

| Gate (`halo:vllm-0.32.0`, 1× H200) | Base | Ours | Delta | Format Leaks |
|---|---:|---:|---:|---:|
| GSM8K (N=100) | 97.0% | **98.0%** | +1.0pp | 0 / 100 |
| CV-Bench-3D (N=100) | 92.0% | **92.0%** | 0.0pp | 0 / 100 |
| Full `google/IFEval` Prompt-Strict (N=541) | 91.31% | **91.31%** | 0.00pp | 0 / 541 |
| Full `google/IFEval` Inst-Strict (834 inst) | 93.41% | **93.76%** | +0.35pp | 0 / 541 |

**Limitations:** Roughly half of ultra-subtle 22px grayed-out Linux controls still miss in a single frozen-vision pass (Ubuntu Disabled `49.52%`); Actionable accuracy trades `-3.35pp` (`94.82% → 91.47%`, `4.49%` false refusals) for `+46.47pp` Mean Refusal; evaluation is single-pass refusal rather than multi-turn modal dismissal.

---

## 5. Reproduce & Platforms Used

- **Team lead:** `@shlydv` (Sahil Yadav) · **Submitted Branch:** `muse-clickwise`
- **Platforms used:**
  - **Modal (`modal` partner track, ~`$38` total):** `2× H200` containers ran Halo 1.3.0 Stage-1 SDPG, Stage-2 VLM DPO, SFT/vision-tower ablations, sharded 1080p vLLM rollouts, full 3,473-item blind test eval, and cold 3-seed Docker verification. CPU containers (~`$0.13`) ran headless Ubuntu 24.04 Xvfb `GTK3`/`Qt5` harvesting and HF Hub transfers.
  - **White Circle Halo 1.3.0:** `self_distill.py`, `dpo.py`, `halo:hopper`, and `halo:vllm-0.32.0`.
  - **Hugging Face Hub & Spaces:** Public Apache-2.0 weights, decontaminated data, and static demo Space.
- **Cold Docker 3-seed reproduction (`< 19 min`, 1× H200, 0 pip installs):**
  ```bash
  bash projects/muse_clickwise/run_eval_clickwise.sh --model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --tag base_3seed --out-dir /tmp/clickwise_judge_results
  bash projects/muse_clickwise/run_eval_clickwise.sh --model SahilY/Muse-ClickWise-30B --tag trained_3seed --out-dir /tmp/clickwise_judge_results
  ```

---

## Acknowledgment

- Rules read and accepted by: `@shlydv`, 2026-12-11
