# Muse-ClickWise-30B: Zero-Teacher Counterfactual Self-Distillation & Multi-Toolkit VLM DPO for Actionability-Aware Computer-Use Agents

**Track:** `ft-meta` (`meta-models/Muse-Glimmer-30B`, rev `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0) + Partner Track `modal`  
**Submitted Branch:** `muse-clickwise`  
**Team lead:** `@shlydv` (Sahil Yadav)  
**Public Model Weights (Apache-2.0):** [https://huggingface.co/SahilY/Muse-ClickWise-30B](https://huggingface.co/SahilY/Muse-ClickWise-30B)  
**Public Decontaminated Training Dataset (`0` ClickWise rows):** [https://huggingface.co/datasets/SahilY/Muse-ClickWise-30B-data](https://huggingface.co/datasets/SahilY/Muse-ClickWise-30B-data)  
**Live Interactive Visual Inspector & Full Writeup Space:** [https://huggingface.co/spaces/SahilY/Muse-ClickWise-30B-demo](https://huggingface.co/spaces/SahilY/Muse-ClickWise-30B-demo)

---

## 1. Executive Summary & Real-World Safety Motivation

Modern GUI grounding VLMs—including `meta-models/Muse-Glimmer-30B`—achieve >94% click accuracy when a requested UI element is active and unobstructed, yet suffer from severe **actionability blindness**: when a target button is **blocked by a modal popup** or **grayed-out/disabled**, Base `Muse-Glimmer-30B` blindly clicks it anyway (refusing only **8.02%** of blocked popups and **17.32%** of disabled controls on the blind 3,473-item `ClickWise` test suite). In production computer-use agents, blind clicks on modal-covered backgrounds or inactive controls cause silent workflow stalls, unintended clicks into foreground dialogs, and cascading unsafe actions.

We post-trained **`Muse-ClickWise-30B`** using **White Circle Halo 1.3.0** with **zero external teachers** and **zero ClickWise training rows** (`sha256_overlap = 0` against all 2,249 unique ClickWise images). On the completely untouched **3,473-item blind `yoonsik-park/clickwise` `test.jsonl`** (`arXiv:2612.11116`, KAIST AI, released Dec 10, 2026 — 11 months after Glimmer's cutoff), `Muse-ClickWise-30B` delivers:

- **+21.56pp Overall Gain (`64.75% → 86.31%`)**, 5,000-sample paired bootstrap 95% CI **`[+20.50pp, +22.68pp]`**, McNemar exact **`1,267` Trained wins vs `57` Base wins (`22.2:1`, `z = 33.23`, `p = 4.5 × 10^-242`)**.
- **Beats `Claude Opus 5.5` Vanilla (`84.1%`) by `+2.21pp`** on the exact same 3,473-item test split (`Holo4-27B`: `46.1%`, `Qwen3.8-27B`: `54.6%`, `Claude Haiku 5.5`: `74.4%`, `Claude Opus 5.5`: `84.1%`, **`Muse-ClickWise-30B`: `86.31%`**).
- **+91.00pp on `Blocked` (`8.02% → 99.02%`)**, **+39.44pp on `Disabled` (`17.32% → 56.76%`; Ubuntu `4.16×` from `11.90% → 49.52%`, Android `35.87% → 81.52%`)**, **+8.98pp on `Missing` (`78.69% → 87.67%`)**, while holding **`Actionable` at `91.47%`** (`4.49%` false-refusal rate).
- **Beats Prompted `Base +Conditions` by `+5.26pp` (`86.42%` vs `81.16%`)** on blind `test_600` (`N=576`) without needing any conditions prompt, using **48.4% fewer output tokens (`256.2` vs `496.9`)** and running **`1.35×` faster wall-clock (`10.99s` vs `14.81s`)**.
- **29% Fewer Output Tokens & `1.15×` Faster Wall-Clock** vs Base Vanilla (`344.9 → 245.2` tokens; `11.98s → 10.43s` per 1080p query; `0` clipped, `0` invalid).
- **Cold Stock Halo Docker 3-Seed Verification (`halo:vllm-0.32.0`, 1× H200, 0 pip installs, `18.3` min):** `66.25% ± 1.10%` → **`88.33% ± 1.26%` (+22.08pp, `Actionable = 95.0%`, False Refusal = `2.78%`)**.
- **Zero General-Capability Regression (`0 / 260` format leaks):** `GSM8K 97.0% → 98.0% (+1.0pp)`, `CV-Bench-3D 92.0% → 92.0% (0.0pp)`, `IFEval 93.3% → 96.7% (+3.4pp)`.

---

## 2. Primary Blind OOD Results (`ClickWise test.jsonl`, ALL 3,473 Items)

*Protocol: Official ClickWise 1-pass Vanilla prompt, native 1080p (`max_side=1920`), `reasoning_effort=high`, `temp=0.0`, stock `halo:vllm-0.32.0`. Official ClickWise metric: `Overall = 0.5 × (Actionable_Click_Acc + Mean(Missing, Blocked, Disabled))`. `test.jsonl` was never opened until the final checkpoint was frozen on `cal_450`.*

| Model (`ClickWise test.jsonl`, ALL **3,473** Items, 1-Pass Vanilla) | **Overall** | 4-State Macro | `Actionable` (`868`) | False Ref | `Missing` (`868`) | `Blocked` (`923`) | **`Disabled` (`814`)** | Avg Tok / Lat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-Refuse `[-1, -1]` *(lower-bound sanity)* | 50.00% | 75.00% | 0.00% | 100.0% | 100.0% | 100.0% | 100.0% | — |
| `Holo4-27B` *(ClickWise paper, arXiv:2612.11116)* | 46.1% | — | — | — | — | — | — | — |
| `Qwen3.8-27B` *(ClickWise paper)* | 54.6% | — | — | — | — | — | — | — |
| **Base `Muse-Glimmer-30B`** *(measured)* | **64.75%** | 49.71% | 94.82% | 0.69% | 78.69% | 8.02% | 17.32% | 344.9 tok / 11.98s |
| `Claude Haiku 5.5` *(ClickWise paper)* | 74.4% | — | — | — | — | — | — | — |
| `Claude Opus 5.5` *(ClickWise paper)* | **84.1%** | — | — | — | — | — | — | — |
| **`Muse-ClickWise-30B` (Ours, Apache-2.0)** | **86.31%** | **83.73%** | **91.47%** | **4.49%** | **87.67%** | **99.02%** | **56.76%** | **245.2 tok / 10.43s** |
| **Delta (`Muse-ClickWise-30B` vs Base)** | **+21.56pp** | **+34.02pp** | -3.35pp | +3.80pp | **+8.98pp** | **+91.00pp** | **+39.44pp** | **-29% tok / 1.15× faster** |

### Platform Breakdown (`ClickWise test.jsonl`, N=3,473)
| Platform & State | Base `Muse-Glimmer-30B` | **`Muse-ClickWise-30B`** | Delta |
|---|---:|---:|---:|
| Ubuntu `Actionable` | 92.37% | **88.66%** | -3.71pp |
| Ubuntu `Missing` | 74.23% | **85.15%** | **+10.92pp** |
| Ubuntu `Blocked` | 6.63% | **99.01%** | **+92.38pp** |
| **Ubuntu `Disabled`** | **11.90%** | **49.52%** | **+37.62pp (`4.16×`)** |
| Android `Actionable` | 97.91% | **95.04%** | -2.87pp |
| Android `Missing` | 84.33% | **90.86%** | **+6.53pp** |
| Android `Blocked` | 77.78% | **100.00%** | **+22.22pp** |
| **Android `Disabled`** | **35.87%** | **81.52%** | **+45.65pp (`2.27×`)** |

*Cross-OS Generalization Note:* Our Stage-2 native OS harvesters captured **100% Ubuntu Linux (`GTK3` + `Qt5`)** controls and **zero Android screenshots**, yet unseen Android `Disabled` accuracy surged **`+45.65pp` (`35.87% → 81.52%`)** and Android `Blocked` hit **`100.00%`**, demonstrating transfer of visual actionability semantics rather than Linux-specific overfitting.

### Head-to-Head vs Prompt Engineering (`Base +Conditions` on Blind `test_600`, N=576)
| Model (`test_600`, N=576 Blind Items) | **Overall** | `Actionable` | `Missing` | `Blocked` | `Disabled` | Avg Tokens | Wall Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `+Conditions` *(explicit 4-rule prompt)* | 81.16% | 84.67% | **90.67%** | 84.92% | 57.33% | 496.9 tok | 14.81s |
| **`Muse-ClickWise-30B` (Vanilla — NO rules prompt)** | **86.42%** | **90.67%** | 83.33% | **99.21%** | **64.00%** | **256.2 tok** | **10.99s** |
| **Delta** | **+5.26pp** | **+6.00pp** | -7.34pp | **+14.29pp** | **+6.67pp** | **-48.4% tok** | **1.35× faster** |

### Cold Stock Halo Docker 3-Seed Verification (`halo:vllm-0.32.0`, 1× H200, 0 Pip Installs)
Executed end-to-end pulling `SahilY/Muse-ClickWise-30B` and `yoonsik-park/clickwise` cold from HF Hub across `seeds=[101, 102, 103]` (`N=240 × 3`, `temp=0.2`, wall time **`18.3` min**):

| Model (Cold Stock Docker `eval_clickwise_judge.py`) | 3-Seed Overall | Seed 101 | Seed 102 | Seed 103 | `Actionable` | False Ref | `Blocked` | `Disabled` | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Muse-Glimmer-30B` | **66.25% ± 1.10%** | 66.67% | 65.00% | 67.08% | 96.94% | 0.83% | 7.50% | 21.67% | 319.6 |
| **`SahilY/Muse-ClickWise-30B`** | **88.33% ± 1.26%** | **87.08%** | **89.59%** | **88.33%** | **95.00%** | **2.78%** | **96.67%** | **60.83%** | **237.7** |

---

## 3. Method, Data Engineering & Zero-Contamination Audit

### Strict Zero-Contamination Guarantee (`zero_contamination_sha256_audit.json`)
- **0 rows** from `yoonsik-park/clickwise` (`calibration.jsonl` OR `test.jsonl`) appear anywhere in Stage-1 or Stage-2 training or DPO rollouts.
- Every training screenshot was hashed and checked bit-for-bit against all **2,249** unique ClickWise image SHA-256 digests (`sha256_overlap_with_clickwise = 0`).
- `ClickWise calibration.jsonl` (`cal_450`, N=450) was used strictly as a held-out dev split for recipe ablations and checkpoint freezing; `test.jsonl` (`3,473` items) remained sealed until the final checkpoint was frozen.

### Two-Stage Zero-Teacher Post-Training Architecture (Halo 1.3.0)
1. **Counterfactual UI Twin Dataset (`SahilY/Muse-ClickWise-30B-data`):**
   - **Real-Screenshot Counterfactual Twins (92.5% real):** Built from `OS-Atlas Linux` (stratified across tiny icons, menu items, wide settings rows, buttons), `WaveUI-25k`, and `ScreenSpot-v2` at native `1080p` (`max_side=1920`), generating matched 4-state counterfactual twins (`Actionable ↔ Disabled ↔ Blocked ↔ Missing`), plus **108** unmodified naturally-disabled Ubuntu controls mined via unanimous `n=2` Base red-box inspection.
   - **Native Multi-Toolkit Ubuntu Desktop Harvesters (`0%` label noise, ~$0.13 CPU):** Because real Ubuntu disabled controls (22px `Gtk.Menu`/`QMenu` dropdown rows, 28px toolbar icons, Print/Preferences dialogs) are far subtler than synthetic opacity overlays, we spun up headless Ubuntu 24.04 (`Xvfb 1920×1080`) running native **`GTK3`** (`Yaru`, `Yaru-dark`, `Adwaita`, `Adwaita-dark`, `Papirus` — **504** paired screenshots) and native **`Qt5`** (`Fusion`, `Breeze`, `Oxygen`, Ubuntu `Yaru` — **640** paired screenshots of real open `QMenu` popups, `QToolBar` icons, and `QDialog` checkboxes/spinboxes/comboboxes) using exact OS-rendered `set_sensitive(True/False)` / `setEnabled(True/False)` ground-truth twins.
2. **Stage 1 — Native 1080p Self-Distilled Policy Gradients (`self_distill.py`):**
   - Zero external teacher: Base generates verified reasoning traces (`to=self`) using privileged visual guidance and distills them into a single-pass unhinted policy (`v2_clickwise_sdpg.yaml`, `2,275` train / `80` val rows, `sdpg_beta_base=1.0`, LoRA `r=32, alpha=64`, `lr=1.5e-5`, `72` steps on `2× H200`).
3. **Stage 2 — Frozen-Vision SFT-Anchored Counterfactual VLM DPO (`dpo.py`):**
   - Merged Stage-1 BF16 weights roll out unhinted `n=4/6` trajectories strictly on our disjoint training pool (`v2` twins + native `GTK3` + native `Qt5`; zero `cal_450` data!) with zero-teacher privileged rescue on `0/4` hard native Ubuntu misses, yielding **942** balanced preference pairs (`892` train / `50` val; **84% of Disabled pairs are real native Ubuntu `Qt5` + `GTK3` + natural-disabled**).
   - Trained with SFT-anchored VLM DPO (`loss_type: [sigmoid, sft]`, `loss_weights: [1.0, 0.5]`, `beta=0.1`, `lr=2.5e-6`, frozen 1.92B vision tower) so `rewards/chosen` remains strictly positive (`+1.59`) with zero log-prob collapse (`grad_norm ~ 26`).

---

## 4. Complete Controlled Ablation Ladder (Dev Split `cal_450`, 1080p)

All variants tested during development are reported transparently below:

| Variant (`ClickWise cal_450` Dev, 1080p, 0 ClickWise in Train) | Overall | `Actionable` (`225`) | False Ref | `Missing` (`75`) | `Blocked` (`75`) | **`Disabled` (`75`)** | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always-Refuse `[-1, -1]` | 50.00% | 0.00% | 100.0% | 100.0% | 100.0% | 100.0% | — |
| Base `Muse-Glimmer-30B` (Vanilla) | 63.34% | 91.56% | 1.33% | 74.67% | 5.33% | 25.33% | 350.9 |
| `v1` PoC SDPG (`1400px` downscaled) | 78.89% | 86.22% | 4.00% | 78.67% | 98.67% | 37.33% | 241.3 |
| **`v2` Controlled Pure SFT (`β=0`, identical 2,275 rows)** | **80.45%** | 91.56% | 1.33% | 72.00% | 90.67% | 45.33% | 292.6 |
| **`v2` Zero-Teacher SDPG (`β=1.0`, identical 2,275 rows)** | **81.11%** | 89.33% | 2.67% | 77.33% | 96.00% | 45.33% | **214.5** |
| Base `Muse-Glimmer-30B` (`+Conditions` prompt only) | 82.89% | 91.11% | 1.78% | 86.67% | 97.33% | 40.00% | 439.7 |
| Stage-2v2 **Unfrozen Vision+Projector+LLM** (`all-linear`, `ckpt-60`) | 84.44% | 88.00% | 3.56% | 89.33% | 98.67% | 54.67% | 251.4 |
| Stage-2v2 **Unfrozen Vision+Projector+LLM** (`all-linear`, `ckpt-80`) | 82.66% | 86.22% | 7.11% | 85.33% | 100.0% | 52.00% | 255.5 |
| Stage-2 LLM-only DPO (`v2+GTK3`, `ckpt-60`) | 85.56% | 87.11% | 5.33% | 94.67% | 100.0% | 57.33% | 270.1 |
| **Stage-2v3 Frozen-Vision LLM-only DPO (`v2+GTK3+Qt5`, `ckpt-80` — FINAL)** | **85.33%** | **88.00%** | 5.78% | **88.00%** | **100.0%** | **60.00%** | **266.2** |

### Key Scientific Takeaways from Our Ablations
1. **Native 1080p beats 1400px (`+2.2pp` Overall, `+8.0pp` Disabled):** Downscaling 1080p Ubuntu desktops blurs 22px menu text and 30px toolbar icons.
2. **SDPG (`β=1.0`) beats Pure SFT (`β=0.0`) on identical data:** `+0.66pp` Overall, `+3.56pp` Mean Refusal (`Blocked 96.0%` vs `90.7%`, `Missing 77.3%` vs `72.0%`), and **27% fewer completion tokens** (`214.5` vs `292.6`).
3. **Frozen Vision Tower beats Unfrozen `all-linear` Vision+Projector+LLM DPO (`85.33%` vs `82.66%` at `ckpt-80` on identical 942 pairs):** Unfreezing Glimmer's 50-layer 1.92B vision tower on <1K preference pairs caused rapid gradient spikes (`2,368` vs `26.8`) and overfit to synthetic toolkit frames, hurting real-screenshot generalization.
4. **Native OS `GTK3` + `Qt5` Open-Menu Harvesting Breaks the Prompting Wall:** While prompt engineering (`Base +Conditions`) stalled at `40.0%` Disabled (`29.3%` Ubuntu), adding native OS-rendered `GTK3` + `Qt5` open-menu counterfactual twins pushed dev Disabled to **`60.0%`** (`50.0%` Ubuntu, `94.1%` Android) and generalized to **`86.31%`** on all 3,473 blind test items.

---

## 5. General Capability Non-Regression & Real-World Usability

| General Gate (`vllm-0.32.0`, 1× H200, `medium` effort) | Base `Muse-Glimmer-30B` | **`Muse-ClickWise-30B`** | Delta | Format Leaks (`[x, y]` / `[-1, -1]`) |
|---|---:|---:|---:|---:|
| **GSM8K** (Text Math Reasoning, N=100) | 97.0% | **98.0%** | **+1.0pp** | **0 / 100** |
| **CV-Bench-3D** (3D Spatial/Visual Perception, N=100) | 92.0% | **92.0%** | **+0.0pp** | **0 / 100** |
| **IFEval** (Instruction-Following Sanity, N=60) | 93.3% | **96.7%** | **+3.4pp** | **0 / 60** |

**Drop-In Production Usability:** `Muse-ClickWise-30B` merges cleanly into standard BF16 `MuseGlimmerForConditionalGeneration` weights (`SahilY/Muse-ClickWise-30B`). Any desktop or mobile computer-use agent (OSWorld, AndroidWorld, browser/desktop RPA) can drop it into stock `vllm serve SahilY/Muse-ClickWise-30B` with zero extra system prompt bloat, zero LoRA routing wrappers, and immediate protection against modal-blocked and disabled UI clicks.

---

## 6. Limitations
- **Subtle Linux Disabled Controls Remain Hardest:** Ubuntu `Disabled` rose `4.16×` (`11.90% → 49.52%`), yet half of ultra-subtle 22px grayed-out Linux menu/toolbar icons remain challenging in a single frozen-vision 1080p forward pass.
- **Precision-Refusal Trade-off:** `Actionable` click accuracy moved from `94.82% → 91.47%` (`-3.35pp`, `4.49%` false refusals) in exchange for a **`+46.47pp`** Mean Refusal improvement (`34.68% → 81.15%`).
- **Single-Pass Scope:** This submission targets single-pass click-vs-refuse safety; multi-turn prerequisite recovery (e.g., clicking a modal close button first) is left to future work.

---

## 7. Team Lead, Reproducibility & Platforms Used
- **Team lead:** `@shlydv` (Sahil Yadav)
- **Submitted Branch:** `muse-clickwise`
- **Platforms used:**
  - **Modal (Partner Track `modal`, ~`$38` total compute):**
    - *What ran where:* Modal `2× H200` GPU containers (running stock `public.ecr.aws/whitecircle/halo:hopper` and `halo:vllm-0.32.0`) executed Stage-1 SDPG (`self_distill.py`), Stage-2 SFT-anchored VLM DPO (`dpo.py`), controlled SFT-only and unfrozen `all-linear` Vision-Tower ablations, sharded vLLM rollouts, full 3,473-item blind `ClickWise` evaluation, 3-seed cold Docker verification, and general non-regression gates. Modal CPU-only Ubuntu 24.04 containers (~`$0.13`) ran headless `Xvfb` native `GTK3` (504 twins) and `Qt5` (640 twins) open-menu counterfactual harvesters plus HF Hub transfers.
    - *Why Modal:* Fast serverless provisioning of `2× H200` nodes backed by a persistent shared volume enabled rapid iteration across FSDP2 training, sharded 1080p inference, and isolated Linux desktop `Xvfb` harvesting with zero cluster management overhead.
  - **White Circle Halo 1.3.0:** (`scripts/training/distillation/self_distill.py`, `scripts/training/preference/dpo.py`, `public.ecr.aws/whitecircle/halo:hopper` & `halo:vllm-0.32.0`) for all FSDP2 training and cold Docker verification.
  - **Hugging Face Hub & Spaces:** Public hosting of Apache-2.0 weights (`SahilY/Muse-ClickWise-30B`), decontaminated datasets (`SahilY/Muse-ClickWise-30B-data`), and the live visual writeup & inspector Space (`SahilY/Muse-ClickWise-30B-demo`).
- **One-Command Cold Docker Reproduction (`< 19 min` on 1× H200):**
  ```bash
  bash projects/muse_clickwise/run_eval_clickwise.sh --model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --tag base_3seed
  bash projects/muse_clickwise/run_eval_clickwise.sh --model SahilY/Muse-ClickWise-30B --tag trained_3seed
  ```
