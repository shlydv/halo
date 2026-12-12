# Muse-Glimmer-30B Offline GRPO: 3.697× on 8× NVIDIA H200

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `async-rl`
- Reference row (optimization tracks): `muse-glimmer-30b-offline-grpo-fsdp2`
- Best-use tracks: `modal`
- Team lead: `@shlydv`
- Branch of the public fork that holds the final code: `opt-muse-glimmer-r3`

## What changed and why

Unmodified Halo 1.3.1 runs `muse-glimmer-30b-offline-grpo-fsdp2` at **1.51 samples/s/GPU** on 8× H200 due to sequence padding, FlexAttention host stalls, cross-rank DP length stragglers, chunked full-vocab logits recomputation, full activation checkpointing (52/52 layers), and unused vision-tower All-Gathers. Across 10 source/doc/test files (`kit_modified: false`), we stack five lossless optimizations:

1. **Packed varlen FA3 + `T % 8` TMA alignment** (`scripts/training/grpo/offline.py`, `halo/trainers/grpo/logprob_scoring.py`, `halo/trainers/grpo/offline/dp_balance.py`): Leaves `attn_implementation=None` on text-only Muse Glimmer so Halo uses varlen FlashAttention-3 (`SegmentMarkers(cu_seq_lens=True)`), and appends an isolated `(-T) % 8` trailing pad document with no `hidden_index` selection (zero loss/grad contribution) to prevent odd-M cuBLAS stalls.
2. **Cross-rank DP-LPT token load balancing** (`halo/trainers/grpo/offline/dp_balance.py`, `halo/trainers/grpo/offline/trainer.py`, `tests/cpu/trainers/test_dp_balance.py`): When `kl_beta == 0.0` in pure DP, all-gathers stripped sequences across ranks and partitions them with deterministic Longest-Processing-Time bin packing, leaving additive `dapo`/`grpo`/`dr_grpo` losses, gradients, and global metrics unchanged.
3. **Hybrid ZeRO-3 / ZeRO-2 FSDP2 + 0/52 GC + vision isolation** (`halo/distributed/fsdp.py`, `halo/trainers/grpo/offline/trainer.py`, `halo/models/muse_glimmer_fast.py`): Shards layers 0–35 (`reshard_after_forward=True`) so all **52/52 decoder layers run uncheckpointed** on `>= 120 GiB` 8-GPU nodes, keeps trailing layers 36–51 + `lm_head` unsharded (ZeRO-2), wires opt-in depth-2 prefetch, and isolates the unused vision tower so text-only steps skip its All-Gathers.
4. **Fused in-place Triton softcap selective log-softmax LM head** (`halo/kernels/muse_glimmer.py`, `halo/trainers/head_projection.py`): Replaces chunked recomputation for `<= 8192` packed completion tokens with one BF16 GEMM and an in-place fp32 Triton `softcap * tanh(x * scale / softcap)` selective log-softmax forward/backward.
5. **Fused Muse Glimmer decoder kernels** (`halo/models/muse_glimmer_fast.py`, `halo/kernels/muse_glimmer.py`): Installs Liger Gemma-mode centered RMSNorm, native fp32 `F.rms_norm`, fused Triton `GluCombine` SwiGLU, Liger RoPE with constant `qk_scale_factor` folded into FA3 softmax scaling, Triton `x * sigmoid(gate)`, and a text-only composite bypass.

## Result

Measured on **8× NVIDIA H200** in `halo:hopper-1.3.1` (`base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`, 100 steps, seed 42, 1 warm-up + 2 interleaved repeats/side via `competition/relaxed_repeats.py`, `openbmb/UltraFeedback` `train`):

- **seq 4k, batch 8:** **1.51 → 5.60 samples/s/GPU** (**3.697×**, **+269.65%**; base `1.5134` / `1.5164`, head `5.6036` / `5.5964`; also above `3.01` unoptimized 8× B300 in `rows.yaml`).
- **Peak allocated VRAM & timing:** **94.8 → 102.4 GiB** (`27 GiB` free headroom); median launch-to-window `129.0s → 115.0s`; step-1 grad norm `1.3 → 1.4`; **627/627** stepped parameters on all repeats.
- **Equivalence gates:** **4/4 PASS** (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`), `kit_modified: false`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

Runs inside stock `halo:hopper-1.3.1` on **8× NVIDIA H200** in **~6 minutes** per launch (or run `python competition/relaxed_repeats.py run muse-glimmer-30b-offline-grpo-fsdp2 --base f46dfdbb0bd1217101ed308fd449485d0602d01e --repeats 2`, `45.6` min for all 6 launches).

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`)
- Meta Muse-Glimmer-30B (`https://huggingface.co/meta-models/Muse-Glimmer-30B`)
- Liger-Kernel (`https://github.com/linkedin/Liger-Kernel`)

## Limits

Text-only offline GRPO gating (VLM batches with `pixel_values` fall back to stock paths); DP-LPT balancing requires `kl_beta == 0.0` and pure DP (no CP/PP/TP/EP); hybrid ZeRO-3 with 0-GC requires `>= 8` GPUs, non-HSDP FSDP2, and `>= 120 GiB` GPU VRAM. Verified on 8× H200 (Hopper), not tested on Blackwell (B200/B300). Post-measurement commit scopes opt-in flags cleanly so all upstream Halo CPU tests pass (`<2 ms` impact on 8× H200 step time).

## Platforms used

- **Modal (`modal` partner track, ~$42):** 1× H200 kernel profiling, parity harnesses, and 52-layer memory timing, plus the 8× H200 6-launch official Halo 1.3.0 v1 baseline validation (`2.593×`).
- **Hugging Face Jobs & Buckets (~$35.49):** `halo:hopper-1.3.1` (`cpu-xl`, `h200`, `h200x2`, `h200x8`) for roofline probing, multi-GPU parity validation, CPU convention tests, and the final 8× H200 2-repeat official `3.697×` comparison.

## Acknowledgment

- Rules read and accepted by: `@shlydv`, 2026-12-12
