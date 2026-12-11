#!/usr/bin/env python3
"""Full 541-prompt REAL programmatic google/IFEval verification (Base vs frozen Muse-ClickWise-30B).

Uses the exact official Google IFEval programmatic verifiers from lm-evaluation-harness
(lm_eval.tasks.ifeval.utils.process_results) — zero LLM judging, zero length-only shortcuts.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

ROOT = Path("/Users/sahil.yadav/.gemini/antigravity/scratch/muse-clickwise")
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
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
    ):
        if env_p.exists():
            for line in env_p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("HF_TOKEN="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


app = modal.App("muse-clickwise-real-ifeval")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)
_hf_tok = _read_hf_token()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []

vllm_ifeval_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .run_commands(
        "pip install -q datasets openai lm-eval langdetect immutabledict nltk",
        "python3 -c \"import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)\"",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_DATASETS_CACHE": "/vol/hf_datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONPATH": "",
        }
    )
    .add_local_file(JINJA_SRC, remote_path="/opt/cw_job/muse-glimmer-reasoning-effort.jinja")
)


def _stop_vllm(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    time.sleep(3)


def _start_vllm(model_path: str) -> subprocess.Popen:
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    cmd = ["vllm", "serve", model_path]
    if model_path == "meta-models/Muse-Glimmer-30B":
        cmd.extend(["--revision", BASE_REVISION])
    cmd.extend(
        [
            "--served-model-name", "eval-model",
            "--host", "127.0.0.1", "--port", "8000",
            "--dtype", "bfloat16",
            "--max-model-len", "8192",
            "--max-num-seqs", "64",
            "--max-num-batched-tokens", "32768",
            "--no-enable-prefix-caching",
            "--reasoning-parser", "muse_glimmer",
            "--chat-template", "/opt/cw_job/muse-glimmer-reasoning-effort.jinja",
            "--trust-remote-code",
        ]
    )
    proc = subprocess.Popen(cmd, env=vllm_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    deadline = time.time() + 420
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{out[-2500:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                if r.status == 200:
                    print("vLLM READY", flush=True)
                    return proc
        except Exception:
            time.sleep(3)
    _stop_vllm(proc)
    raise RuntimeError("vLLM startup timeout")


@app.function(image=vllm_ifeval_image, gpu="H200", timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def eval_real_ifeval(model_label: str, model_path: str) -> dict[str, Any]:
    vol.reload()
    import datasets
    import openai
    from lm_eval.tasks.ifeval.utils import process_results

    out_dir = Path("/vol/muse_clickwise/blind_test_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / f"real_ifeval_{model_label}.json"
    if sum_path.exists():
        print(f"[Real IFEval | {model_label}] Already complete on volume!", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    ds = datasets.load_dataset("google/IFEval", split="train")
    rows = [dict(ds[i]) for i in range(len(ds))]
    cache_path = out_dir / f"real_ifeval_{model_label}.jsonl"
    cached: dict[int, dict[str, Any]] = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            cached[int(r["key"])] = r
    todo = [doc for doc in rows if int(doc["key"]) not in cached]
    print(f"[Real IFEval | {model_label}] total={len(rows)}, cached={len(cached)}, todo={len(todo)}", flush=True)

    t0 = time.time()
    VLLM_CHUNK = 200
    for c0 in range(0, len(todo), VLLM_CHUNK):
        chunk = todo[c0 : c0 + VLLM_CHUNK]
        proc = _start_vllm(model_path)
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=120.0, max_retries=1)

            def run_one(doc: dict[str, Any]) -> dict[str, Any]:
                resp = client.chat.completions.create(
                    model="eval-model",
                    messages=[{"role": "user", "content": doc["prompt"]}],
                    temperature=0.0,
                    seed=101,
                    max_tokens=3072,
                    extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
                )
                ch = resp.choices[0]
                txt = (ch.message.content or "").strip()
                leak = bool(re.fullmatch(r"\[\s*-?\d+\s*,\s*-?\d+\s*\]", txt))
                scores = process_results(doc, [txt])
                return {
                    "key": int(doc["key"]),
                    "prompt_strict": bool(scores["prompt_level_strict_acc"]),
                    "prompt_loose": bool(scores["prompt_level_loose_acc"]),
                    "inst_strict": [bool(v) for v in scores["inst_level_strict_acc"]],
                    "inst_loose": [bool(v) for v in scores["inst_level_loose_acc"]],
                    "leak": leak,
                    "clipped": ch.finish_reason == "length",
                    "tokens": resp.usage.completion_tokens if resp.usage else 0,
                }

            with open(cache_path, "a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=16) as ex:
                    for done_i, r in enumerate(ex.map(run_one, chunk), 1):
                        cached[r["key"]] = r
                        fout.write(json.dumps(r) + "\n")
                        if done_i % 50 == 0 or done_i == len(chunk):
                            fout.flush()
                            done_all = len(cached)
                            ps = 100.0 * sum(x["prompt_strict"] for x in cached.values()) / done_all
                            pl = 100.0 * sum(x["prompt_loose"] for x in cached.values()) / done_all
                            print(f"  [{model_label}] {done_all}/{len(rows)} strict={ps:.2f}% loose={pl:.2f}% ({time.time()-t0:.0f}s)", flush=True)
        finally:
            _stop_vllm(proc)
            vol.commit()

    results = [cached[int(doc["key"])] for doc in rows]
    n = len(results)
    inst_s = [b for x in results for b in x["inst_strict"]]
    inst_l = [b for x in results for b in x["inst_loose"]]
    summary = {
        "benchmark": "google/IFEval (full programmatic verifier via lm_eval.tasks.ifeval.utils)",
        "model_label": model_label,
        "model_path": model_path,
        "n_prompts": n,
        "n_instructions": len(inst_s),
        "prompt_level_strict_acc": round(100.0 * sum(x["prompt_strict"] for x in results) / n, 2),
        "prompt_level_loose_acc": round(100.0 * sum(x["prompt_loose"] for x in results) / n, 2),
        "inst_level_strict_acc": round(100.0 * sum(inst_s) / len(inst_s), 2),
        "inst_level_loose_acc": round(100.0 * sum(inst_l) / len(inst_l), 2),
        "format_leaks": sum(1 for x in results if x["leak"]),
        "clipped": sum(1 for x in results if x["clipped"]),
        "avg_tokens": round(sum(x["tokens"] for x in results) / n, 1),
        "wall_s": round(time.time() - t0, 1),
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"=== REAL IFEVAL [{model_label}] ===\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main():
    b_call = eval_real_ifeval.spawn("base", "meta-models/Muse-Glimmer-30B")
    t_call = eval_real_ifeval.spawn("trained", "/vol/muse_clickwise/merged/muse-clickwise-30b-final")
    b = b_call.get()
    t = t_call.get()
    out = {
        "base": b,
        "trained": t,
        "delta_prompt_strict_pp": round(t["prompt_level_strict_acc"] - b["prompt_level_strict_acc"], 2),
        "delta_prompt_loose_pp": round(t["prompt_level_loose_acc"] - b["prompt_level_loose_acc"], 2),
        "delta_inst_strict_pp": round(t["inst_level_strict_acc"] - b["inst_level_strict_acc"], 2),
        "delta_inst_loose_pp": round(t["inst_level_loose_acc"] - b["inst_level_loose_acc"], 2),
    }
    Path("/tmp/real_ifeval_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== REAL IFEVAL COMPARISON (FULL N=541) ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
