#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

NPROC="${NPROC:-2}"

# Stage 1: Zero-Teacher Native-1080p SDPG
torchrun --nproc_per_node="$NPROC" \
  scripts/training/distillation/self_distill.py \
  projects/muse_clickwise/configs/v2_clickwise_sdpg.yaml

# Merge Stage 1 PEFT LoRA adapter into standalone BF16 checkpoint for Stage 2
S1_CKPT="$(ls -d /tmp/muse_clickwise/checkpoints/v2-sdpg/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
if [ -z "$S1_CKPT" ]; then
  S1_CKPT="/tmp/muse_clickwise/checkpoints/v2-sdpg"
fi
python3 -B scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$S1_CKPT" \
  --output_dir /tmp/muse_clickwise/merged/v2-sdpg-merged \
  --streaming

# Stage 2: Frozen-Vision SFT-Anchored Counterfactual VLM DPO
torchrun --nproc_per_node="$NPROC" \
  scripts/training/preference/dpo.py \
  projects/muse_clickwise/configs/stage3_llm_only_dpo.yaml

# Merge Stage 2 PEFT LoRA adapter into final standalone BF16 checkpoint
S2_CKPT="$(ls -d /tmp/muse_clickwise/checkpoints/stage3-llm-only-dpo/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
if [ -z "$S2_CKPT" ]; then
  S2_CKPT="/tmp/muse_clickwise/checkpoints/stage3-llm-only-dpo"
fi
python3 -B scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$S2_CKPT" \
  --output_dir /tmp/muse_clickwise/merged/muse-clickwise-30b \
  --streaming
