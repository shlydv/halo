#!/usr/bin/env python3
"""
Cold-container judge verification: runs eval_clickwise_judge.py inside UNMODIFIED
public.ecr.aws/whitecircle/halo:vllm-0.32.0 (ZERO pip installs!) pulling
SahilY/Muse-ClickWise-30B and yoonsik-park/clickwise directly from Hugging Face Hub.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

ROOT = Path("/Users/sahil.yadav/.gemini/antigravity/scratch/muse-clickwise")
JINJA_SRC = Path(
    "/Users/sahil.yadav/.gemini/antigravity/scratch/halo-official/halo-private/"
    "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
)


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


app = modal.App("muse-clickwise-cold-judge")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)
_hf_tok = _read_hf_token()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []

# STOCK halo:vllm-0.32.0 — ZERO pip installs!
stock_vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .env({"HF_HOME": "/vol/hf_cache", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": ""})
    .add_local_file(ROOT / "eval_clickwise_judge.py", remote_path="/opt/judge/eval_clickwise_judge.py")
    .add_local_file(JINJA_SRC, remote_path="/opt/judge/muse-glimmer-reasoning-effort.jinja")
)


@app.function(image=stock_vllm_image, gpu="H200", timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def run_cold_3seed(model: str, tag: str, revision: str = "", n_test: int = 240) -> str:
    vol.reload()
    cmd = [
        "python3", "/opt/judge/eval_clickwise_judge.py",
        "--model", model,
        "--tag", tag,
        "--n-test", str(n_test),
        "--seeds", "101,102,103",
        "--temperature", "0.2",
        "--chat-template", "/opt/judge/muse-glimmer-reasoning-effort.jinja",
        "--out-dir", "/vol/muse_clickwise/cold_judge_3seed",
    ]
    if revision:
        cmd.extend(["--revision", revision])
    print("EXEC:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Cold judge eval failed ({proc.returncode})")
    return Path(f"/vol/muse_clickwise/cold_judge_3seed/{tag}/summary.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main(n_test: int = 240) -> None:
    f_base = run_cold_3seed.spawn(
        model="meta-models/Muse-Glimmer-30B",
        revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
        tag="base_3seed",
        n_test=n_test,
    )
    f_trn = run_cold_3seed.spawn(
        model="SahilY/Muse-ClickWise-30B",
        revision="",
        tag="trained_3seed",
        n_test=n_test,
    )
    print("=== COLD STOCK DOCKER BASE 3-SEED ===\n", f_base.get(), flush=True)
    print("=== COLD STOCK DOCKER TRAINED 3-SEED ===\n", f_trn.get(), flush=True)
