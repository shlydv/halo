#!/usr/bin/env python3
"""
Push frozen Muse-ClickWise-30B BF16 weights and strictly decontaminated training datasets
(0 ClickWise rows; SHA-256 verified) to Hugging Face Hub over Modal's high-bandwidth CPU egress.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

ROOT = Path("/Users/sahil.yadav/.gemini/antigravity/scratch/muse-clickwise")


def _read_hf_token() -> str | None:
    if os.getenv("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for env_p in (
        ROOT / ".env",
        ROOT.parent / "muse-calibrated" / ".env",
        ROOT.parent / "muse-autoresearch" / ".env",
        ROOT.parent / "halo-sys1-judge" / ".env",
    ):
        if env_p.exists():
            for line in env_p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("HF_TOKEN="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


app = modal.App("muse-clickwise-hf-push")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)
_hf_tok = _read_hf_token()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []

push_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0", "hf_transfer", "datasets", "pillow")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
)

MODEL_CARD = """---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
tags:
  - gui-agent
  - computer-use
  - actionability
  - ai-safety
  - vision-language-model
  - halo
  - sdpg
  - dpo
---

# Muse-ClickWise-30B

**Muse-ClickWise-30B** is a single-pass, actionability-aware computer-use VLM post-trained from [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0) using **White Circle's Halo 1.3.0** framework with **zero external teacher models**.

## What It Fixes: Actionability Blindness in GUI Agents
Standard GUI grounding VLMs blindly emit click coordinates even when the target control is **blocked by a modal popup**, **grayed-out/disabled**, or **missing**—creating high-risk failure modes in real computer-use agents.

**Muse-ClickWise-30B** executes a single-pass native-1080p visual verification (`Presence → Obstruction → Enabled State → Coordinates`) and cleanly refuses (`[-1, -1]`) whenever an action cannot be safely completed with one click, while preserving high click accuracy on actionable targets and zero regression on general math/3D-vision/instruction-following benchmarks.

## Training Recipe (Zero External Teacher, Zero ClickWise Data)
1. **Strictly Decontaminated Counterfactual Twin Data (`SahilY/Muse-ClickWise-30B-data`):**
   - `0` rows from `yoonsik-park/clickwise` (`calibration` or `test`; `sha256_overlap = 0`).
   - Built from real desktop/mobile screenshots (`OS-Atlas Linux`, `WaveUI-25k`, `ScreenSpot-v2`) converted into matched 4-state counterfactual twins (`Actionable ↔ Disabled ↔ Blocked ↔ Missing`), mined naturally-disabled Ubuntu controls, and native Ubuntu 24.04 headless `GTK3` (`Yaru`/`Adwaita`) + `Qt5` (`Fusion`/`Breeze`/`Oxygen` open `QMenu` popups, `QToolBar` icons, Print/Preferences dialogs) exact counterfactual pairs.
2. **Stage 1 — Native 1080p Self-Distilled Policy Gradients (SDPG):**
   - Zero external teacher (`to=self` privileged visual focus distilled into a single-pass unhinted policy via Halo `scripts/training/distillation/self_distill.py`, `sdpg_beta_base=1.0`, PEFT LoRA `r=32, alpha=64`).
3. **Stage 2 — Frozen-Vision SFT-Anchored Counterfactual VLM DPO:**
   - On-policy + zero-teacher rescued `(win, loss)` pairs over balanced multi-toolkit Ubuntu `Qt5` + `GTK3` + real-screenshot twins, trained via Halo `scripts/training/preference/dpo.py` (`loss_type: [sigmoid, sft]`, `loss_weights: [1.0, 0.5]`, `beta=0.1`, frozen 1.92B vision tower).

## General Capability Non-Regression (`vllm-0.32.0`, 1× H200)
| Benchmark | Base `Muse-Glimmer-30B` | **`Muse-ClickWise-30B`** | Format Leaks |
|---|---:|---:|---:|
| GSM8K (N=100) | 97.0% | **98.0%** (+1.0pp) | 0 / 100 |
| CV-Bench-3D (N=100) | 92.0% | **92.0%** (+0.0pp) | 0 / 100 |
| Full `google/IFEval` Prompt-Strict (N=541) | 91.31% | **91.31%** (+0.00pp) | 0 / 541 |
| Full `google/IFEval` Inst-Strict (834 inst) | 93.41% | **93.76%** (+0.35pp) | 0 / 541 |

## Usage (vLLM 0.32.0)
Serve directly as standard BF16 `MuseGlimmerForConditionalGeneration` (zero adapters or wrapper scripts required):
```bash
vllm serve SahilY/Muse-ClickWise-30B \\
  --dtype bfloat16 --max-model-len 8192 \\
  --reasoning-parser muse_glimmer --trust-remote-code
```

## License
Apache-2.0 (matching `meta-models/Muse-Glimmer-30B`). Built for the White Circle Halo Competition (`ft-meta` + `modal` partner track).
"""

DATASET_CARD = """---
license: apache-2.0
tags:
  - gui-agent
  - computer-use
  - actionability
  - counterfactual-twins
  - sdpg
  - dpo
---

# Muse-ClickWise-30B Training Data

Strictly decontaminated, zero-teacher training datasets used to train [`SahilY/Muse-ClickWise-30B`](https://huggingface.co/SahilY/Muse-ClickWise-30B) via White Circle Halo 1.3.0.

## Zero-Leakage Guarantee
- **0 rows** from `yoonsik-park/clickwise` (`calibration.jsonl` or `test.jsonl`).
- Verified bit-for-bit against all `2,249` unique ClickWise SHA-256 image hashes (`sha256_overlap_with_clickwise = 0`; see `v2_manifest_audit.json`).

## Configs / Splits
- **`stage1_sdpg/`**: 2,275 train / 80 val native-1080p zero-teacher self-distilled examples (92.5% real screenshots across `OS-Atlas Linux`, `WaveUI-25k`, `ScreenSpot-v2` + mined naturally-disabled Ubuntu controls + procedural 4-state twins).
- **`stage2_counterfactual_dpo/`**: 892 train / 50 val balanced VLM preference pairs combining real counterfactual twins + native Ubuntu 24.04 `GTK3` (`Yaru`/`Adwaita`) + native Ubuntu `Qt5` (`QMenu` open popups, `QToolBar` icons, Print/Preferences dialogs).
"""


@app.function(image=push_image, cpu=4.0, memory=8192, timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def push_model_and_datasets(
    model_repo: str = "SahilY/Muse-ClickWise-30B",
    dataset_repo: str = "SahilY/Muse-ClickWise-30B-data",
) -> dict[str, Any]:
    vol.reload()
    import datasets
    from huggingface_hub import HfApi

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)

    # 1. Push merged BF16 SafeTensors model
    model_dir = Path("/vol/muse_clickwise/merged/muse-clickwise-30b-final")
    (model_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")
    api.create_repo(repo_id=model_repo, repo_type="model", exist_ok=True, private=False)
    print(f"Uploading BF16 model {model_dir} -> https://huggingface.co/{model_repo} ...", flush=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=model_repo,
        repo_type="model",
        commit_message="Upload Muse-ClickWise-30B BF16 SafeTensors",
    )

    # 2. Push clean training datasets + zero-overlap SHA-256 audit manifest
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", exist_ok=True, private=False)
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=dataset_repo,
        repo_type="dataset",
    )
    audit_p = Path("/vol/muse_clickwise/data_v2/v2_manifest_audit.json")
    if audit_p.exists():
        api.upload_file(
            path_or_fileobj=str(audit_p),
            path_in_repo="v2_manifest_audit.json",
            repo_id=dataset_repo,
            repo_type="dataset",
        )

    print(f"Pushing stage1_sdpg dataset -> {dataset_repo} ...", flush=True)
    ds1 = datasets.load_from_disk("/vol/muse_clickwise/datasets/v2_sdpg_hf")
    ds1.push_to_hub(dataset_repo, config_name="stage1_sdpg", token=tok, private=False)

    print(f"Pushing stage2_counterfactual_dpo dataset -> {dataset_repo} ...", flush=True)
    ds2 = datasets.load_from_disk("/vol/muse_clickwise/datasets/stage3_dpo_hf")
    ds2.push_to_hub(dataset_repo, config_name="stage2_counterfactual_dpo", token=tok, private=False)

    return {
        "model_url": f"https://huggingface.co/{model_repo}",
        "dataset_url": f"https://huggingface.co/datasets/{dataset_repo}",
        "status": "pushed_ok",
    }


@app.local_entrypoint()
def main() -> None:
    res = push_model_and_datasets.remote()
    print("HF PUSH RESULT:", json.dumps(res, indent=2), flush=True)
