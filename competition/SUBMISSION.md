# Muse-ClickWise-30B: Teaching a GUI Model When Not to Click

<!-- One page at most. Mirrors competition/submission.yaml exactly. -->

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: `modal`
- Team lead: `@shlydv`
- Branch of the public fork that holds the final code: `muse-clickwise`

## What changed and why

`Muse-Glimmer-30B` clicks active UI targets accurately (**94.82%**) but clicks straight through blocking modal overlays (**8.02%** Blocked refusal) and grayed-out controls (**17.32%** Disabled refusal). Using **White Circle Halo 1.3.0** with **zero external teachers** and **zero ClickWise rows in training** (`sha256_overlap = 0` against all 2,249 ClickWise screenshots), we post-trained `Muse-ClickWise-30B` in two stages: (1) Stage-1 native-1080p zero-teacher SDPG (`self_distill.py`) distilling verified trajectories into single-pass unhinted inference, followed by (2) Stage-2 frozen-vision SFT-anchored Counterfactual VLM DPO (`dpo.py`) on 942 balanced real-screenshot and headless Ubuntu 24.04 Xvfb native `GTK3` (`Yaru`/`Adwaita`) + `Qt5` (`Fusion`/`Breeze`/`Oxygen`) open-menu/toolbar pairs. Deep per-checkpoint dev ablations and visual examples live in our [interactive Space writeup](https://huggingface.co/spaces/SahilY/Muse-ClickWise-30B-demo) and `projects/muse_clickwise/results/`.

## Result

Cold stock `halo:vllm-0.32.0` (`1x H200`, BF16, native 1080p `max_side=1920`, `reasoning_effort=high`, official 1-pass Vanilla prompt, 0 extra pip installs, `N=240x3`, `temp=0.2`, `seeds=101,102,103`, `20` min cold budget / `18.3` min warm): **66.25% +/- 1.10% -> 88.33% +/- 1.26% (+22.08pp, 95.0% Actionable)**.

- Full blind `yoonsik-park/clickwise` `test.jsonl` (`N=3,473`, `temp=0.0`): **64.75% -> 86.31%** (**+21.56pp**, 95% paired bootstrap CI `[+20.50, +22.68]`, McNemar `p=4.5e-242`, vs `Claude Opus 5.5` at **84.1%**), cutting output tokens by **29%** and running **1.15x** faster.
- 4-state macro & per-state (`N=3,473`): **49.71% -> 83.73%** macro; Actionable (`868`) **94.82% -> 91.47%** (false-refusal **4.49%**); Missing (`868`) **78.69% -> 87.67%**; Blocked (`923`) **8.02% -> 99.02%**; Disabled (`814`) **17.32% -> 56.76%** (Ubuntu `N=630` **11.90% -> 49.52%** = **4.16x**; zero-shot Android `N=184` **35.87% -> 81.52%**).
- Prompted baseline on blind `test_600` (`N=576`): Trained Vanilla **86.42%** vs `Base +Conditions` **81.16%** (**+5.26pp** at **48%** fewer tokens).
- General non-regression (`0 / 741` format leaks): GSM8K (`N=100`) **97.0% -> 98.0%**, CV-Bench-3D (`N=100`) **92.0% -> 92.0%**, full `google/IFEval` (`N=541`, `834` instructions) **91.31% -> 91.31%** prompt-strict / **93.41% -> 93.76%** inst-strict.

## How to reproduce

```bash
bash projects/muse_clickwise/run_eval_clickwise.sh --model SahilY/Muse-ClickWise-30B --tag trained_3seed --out-dir /tmp/clickwise_judge_results
```

Runs on **1x H200** inside stock `halo:vllm-0.32.0` in **~20 minutes** cold (`18.3` min cached). End-to-end 2-stage Halo 1.3.0 training + PEFT merges: `bash projects/muse_clickwise/run_train_clickwise.sh` (using [`SahilY/Muse-ClickWise-30B-data`](https://huggingface.co/datasets/SahilY/Muse-ClickWise-30B-data)).

## What it builds on

- [White Circle Halo](https://github.com/whitecircle/halo)
- [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [`yoonsik-park/clickwise`](https://huggingface.co/datasets/yoonsik-park/clickwise)
- [`OS-Copilot/OS-Atlas-data`](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data), [`agentsea/wave-ui-25k`](https://huggingface.co/datasets/agentsea/wave-ui-25k), [`OS-Copilot/ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2)

## Limits

Ubuntu Disabled refusal reaches **49.52%** (**4.16x** Base's **11.90%**), leaving **~50%** of ultra-subtle `22px` grayed-out Linux icons/menus still challenging under single-pass 1080p inference; Actionable click accuracy trades **3.35pp** (`94.82% -> 91.47%`, false-refusal **4.49%**) for a **+46.47pp** Mean Refusal gain; single-pass evaluation tests refusal rather than multi-turn modal dismissal recovery.

## Platforms used

- **Modal (`modal` partner track, `~$38`):** `2x H200` GPUs for Halo 1.3.0 Stage-1 SDPG, Stage-2 SFT-anchored VLM DPO, controlled ablations, sharded vLLM rollouts, full `3,473`-item blind test evaluation, and cold 3-seed Docker verification; Modal CPU containers for Ubuntu 24.04 Xvfb `GTK3`/`Qt5` counterfactual harvesting and HF Hub transfers.

## Acknowledgment

- Rules read and accepted by: `@shlydv`, 2026-12-11
