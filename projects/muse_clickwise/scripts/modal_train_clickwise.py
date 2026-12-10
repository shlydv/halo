#!/usr/bin/env python3
"""Modal 2x H200 FSDP2 trainer for Muse-ClickWise-30B (Stage 1 SDPG, SFT Ablation, Stage 2 Counterfactual VLM DPO)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

ROOT = Path("/Users/sahil.yadav/.gemini/antigravity/scratch/muse-clickwise")
HALO_WORKDIR = "/opt/halo_comp"
CONFIGS_DIR = ROOT / "configs"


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


app = modal.App("muse-clickwise-train")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)
_hf_tok = _read_hf_token()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []

halo_train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper")
    .run_commands(
        "git clone --depth 1 --branch competition https://github.com/whitecircle/halo.git /opt/halo_comp",
        "uv pip install --system -e /opt/halo_comp --no-deps",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_DATASETS_CACHE": "/vol/hf_datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/tmp/halo_data",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
            "PYTHONPATH": HALO_WORKDIR,
        }
    )
    .add_local_dir(CONFIGS_DIR, remote_path="/opt/cw_configs")
)


def _run_cmd(cmd: list[str]) -> None:
    print("EXEC:", " ".join(cmd), flush=True)
    try:
        proc = subprocess.run(cmd, cwd=HALO_WORKDIR, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed with exit code {proc.returncode}")
    finally:
        vol.commit()


@app.function(image=halo_train_image, gpu="H200:2", timeout=21600, volumes={"/vol": vol}, secrets=_secrets)
def run_clickwise_train(stage: str = "stage1_sdpg") -> str:
    vol.reload()
    os.makedirs("/vol/hf_cache", exist_ok=True)
    os.makedirs("/vol/hf_datasets", exist_ok=True)
    os.makedirs("/tmp/halo_data", exist_ok=True)
    os.makedirs("/vol/muse_clickwise/checkpoints", exist_ok=True)

    if stage == "stage1_sdpg":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/distillation/self_distill.py",
            "/opt/cw_configs/stage1_clickwise_sdpg.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/stage1-sdpg")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"stage1_sdpg_ok: ckpts={ckpts}"

    if stage == "stage1_sft_ablation":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/distillation/self_distill.py",
            "/opt/cw_configs/stage1_clickwise_sft_ablation.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/stage1-sft-ablation")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"stage1_sft_ablation_ok: ckpts={ckpts}"

    if stage == "v2_sdpg":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/distillation/self_distill.py",
            "/opt/cw_configs/v2_clickwise_sdpg.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/v2-sdpg")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"v2_sdpg_ok: ckpts={ckpts}"

    if stage == "v2_sft_ablation":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/distillation/self_distill.py",
            "/opt/cw_configs/v2_clickwise_sft_ablation.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/v2-sft-ablation")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"v2_sft_ablation_ok: ckpts={ckpts}"

    if stage == "stage2_dpo":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/preference/dpo.py",
            "/opt/cw_configs/stage2_clickwise_dpo.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/stage2-dpo")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"stage2_dpo_ok: ckpts={ckpts}"

    if stage == "stage3_vision_llm_dpo":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/preference/dpo.py",
            "/opt/cw_configs/stage3_vision_llm_dpo.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/stage3-vision-llm-dpo")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"stage3_vision_llm_dpo_ok: ckpts={ckpts}"

    if stage == "stage3_llm_only_dpo":
        _run_cmd([
            "torchrun", "--nproc_per_node=2",
            "scripts/training/preference/dpo.py",
            "/opt/cw_configs/stage3_llm_only_dpo.yaml",
        ])
        out = Path("/vol/muse_clickwise/checkpoints/stage3-llm-only-dpo")
        ckpts = sorted(p.name for p in out.glob("checkpoint-*") if p.is_dir())
        return f"stage3_llm_only_dpo_ok: ckpts={ckpts}"

    raise ValueError(f"Unknown stage: {stage}")


@app.local_entrypoint()
def main(stage: str = "stage1_sdpg") -> None:
    res = run_clickwise_train.remote(stage=stage)
    print(f"Completed stage={stage}: {res}", flush=True)
