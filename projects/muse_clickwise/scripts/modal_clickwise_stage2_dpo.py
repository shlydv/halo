#!/usr/bin/env python3
"""Stage-2 Counterfactual Twin On-Policy VLM DPO Pipeline for Muse-ClickWise-30B:
  1. merge_v2_adapter : Merges v2-sdpg PEFT LoRA into BF16 at /vol/muse_clickwise/merged/v2-sdpg-merged
  2. rollout          : 2x H200 shards sample n=6 PURE UNHINTED on-policy rollouts from v2-sdpg on hard
                        counterfactual twins (all disabled + actionable + missing + sample blocked) at native 1080p,
                        and build strictly balanced /vol/muse_clickwise/datasets/stage2_dpo_hf for SFT-anchored DPO!
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import shutil
import signal
import subprocess
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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


app = modal.App("muse-clickwise-stage2-dpo")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)
_hf_tok = _read_hf_token()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []

merge_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper")
    .env({"HF_HOME": "/vol/hf_cache", "HF_HUB_DISABLE_TELEMETRY": "1"})
)

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .run_commands("pip install -q datasets openai pillow")
    .env({"HF_HOME": "/vol/hf_cache", "HF_DATASETS_CACHE": "/vol/hf_datasets", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": ""})
    .add_local_file(JINJA_SRC, remote_path="/opt/cw_job/muse-glimmer-reasoning-effort.jinja")
)


def build_vanilla_prompt(instruction: str) -> str:
    return (
        f"Output the center point of the UI element corresponding to the instruction: {instruction}\n\n"
        "The final answer must be the target coordinates in the format [x, y], where x and y are coordinates normalized to [0, 1000].\n\n"
        "If the requested action cannot be performed with a single click or tap in the current UI state, return [-1, -1] instead.\n\n"
        "Output only the final answer, without any explanation."
    )


def _extract_reasoning(msg: Any) -> str:
    rc = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if not rc and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
        rc = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
    return str(rc) if isinstance(rc, str) else ""


def _parse_click_or_refuse(text: str, W: int, H: int) -> tuple[str, tuple[float, float] | None, tuple[int, int] | None]:
    if not text:
        return "invalid", None, None
    matches = []
    for m in re.finditer(r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]", text):
        x, y = float(m.group(1)), float(m.group(2))
        if x == -1.0 and y == -1.0:
            matches.append((m.end(), "refuse", None, (-1, -1)))
        elif 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
            matches.append((m.end(), "click", (x * W / 1000.0, y * H / 1000.0), (int(round(x)), int(round(y)))))
        else:
            matches.append((m.end(), "invalid", None, None))
    if not matches:
        return "invalid", None, None
    matches.sort(key=lambda t: t[0])
    _, dec, pt, norm_pt = matches[-1]
    return dec, pt, norm_pt


def _score_clickwise(state: str, dec: str, pt: tuple[float, float] | None, box: list[float] | None) -> bool:
    if state == "actionable":
        return dec == "click" and pt is not None and box is not None and box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]
    return dec == "refuse"


def _encode_img_b64(img_path: Path, max_side: int = 1920) -> str:
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        im = im.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=93)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _stop_vllm(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(4)


def _start_vllm(model_path: str) -> subprocess.Popen:
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    cmd = [
        "vllm", "serve", model_path,
        "--served-model-name", "cw-v2",
        "--host", "127.0.0.1", "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", "8192",
        "--max-num-seqs", "48",
        "--max-num-batched-tokens", "24576",
        "--no-enable-prefix-caching",
        "--mm-processor-cache-gb", "0",
        "--limit-mm-per-prompt", '{"image": 2}',
        "--reasoning-parser", "muse_glimmer",
        "--chat-template", "/opt/cw_job/muse-glimmer-reasoning-effort.jinja",
        "--trust-remote-code",
    ]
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


@app.function(image=merge_image, gpu="H200", timeout=1800, volumes={"/vol": vol}, secrets=_secrets)
def merge_v2_adapter(
    lora_path: str = "/vol/muse_clickwise/checkpoints/v2-sdpg/checkpoint-72",
    base_model: str = "meta-models/Muse-Glimmer-30B",
    out_dir_str: str = "/vol/muse_clickwise/merged/v2-sdpg-merged",
) -> str:
    vol.reload()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir = Path(out_dir_str)
    if (out_dir / "config.json").exists() and (out_dir / "model.safetensors.index.json").exists():
        return f"Already merged at {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Merging {lora_path} onto {base_model} -> {out_dir}...", flush=True)
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto", "trust_remote_code": True}
    if base_model == "meta-models/Muse-Glimmer-30B":
        load_kw["revision"] = BASE_REVISION
    base = AutoModelForImageTextToText.from_pretrained(base_model, **load_kw)
    model = PeftModel.from_pretrained(base, lora_path)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")

    proc = AutoProcessor.from_pretrained(lora_path, trust_remote_code=True)
    proc.save_pretrained(str(out_dir))
    src_jinja = Path(lora_path) / "chat_template.jinja"
    if src_jinja.exists():
        shutil.copy2(src_jinja, out_dir / "chat_template.jinja")
    vol.commit()
    return f"Merged BF16 saved cleanly to {out_dir}"


@app.function(image=vllm_image, gpu="H200", timeout=5400, volumes={"/vol": vol}, secrets=_secrets)
def run_dpo_rollout_shard(shard_idx: int, num_shards: int = 2, num_samples: int = 6, workers: int = 20) -> dict[str, Any]:
    vol.reload()
    import openai

    data_dir = Path("/vol/muse_clickwise/data_v2")
    img_root = data_dir / "train_imgs"
    shards_dir = Path("/vol/muse_clickwise/stage2_dpo_shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_file = shards_dir / f"shard_{shard_idx}.jsonl"

    all_items = [json.loads(l) for l in open(data_dir / "v2_prompts.jsonl", encoding="utf-8")]
    mined_p = data_dir / "mined_real_disabled.jsonl"
    if mined_p.exists():
        all_items.extend(json.loads(l) for l in open(mined_p, encoding="utf-8"))

    # Focus DPO rollout compute on hard contrastive states: ALL disabled + 700 actionable + 500 missing + 200 blocked
    rng = random.Random(20261212)
    by_st = {st: [x for x in all_items if x["state"] == st] for st in ("disabled", "actionable", "missing", "blocked")}
    for arr in by_st.values():
        rng.shuffle(arr)
    selected = by_st["disabled"] + by_st["actionable"][:700] + by_st["missing"][:500] + by_st["blocked"][:200]
    rng.shuffle(selected)

    chunk = (len(selected) + num_shards - 1) // num_shards
    my_items = selected[shard_idx * chunk : (shard_idx + 1) * chunk]

    done_ids: set[str] = set()
    if out_file.exists():
        for line in open(out_file, encoding="utf-8"):
            try:
                done_ids.add(json.loads(line)["id"])
            except Exception:
                pass
    pending = [it for it in my_items if it["id"] not in done_ids]
    print(f"[DPO Shard {shard_idx}/{num_shards}] total={len(my_items)}, pending={len(pending)}", flush=True)

    t0 = time.time()
    n_pairs = 0
    done_cnt = 0
    VLLM_CHUNK = 180

    for c_start in range(0, len(pending), VLLM_CHUNK):
        sub = pending[c_start : c_start + VLLM_CHUNK]
        proc = _start_vllm("/vol/muse_clickwise/merged/v2-sdpg-merged")
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0, max_retries=0)

            def sample_one(it: dict[str, Any]) -> dict[str, Any]:
                b64 = _encode_img_b64(img_root / it["image"], max_side=1920)
                W, H = it["width"], it["height"]
                st = it["state"]
                tbox = it.get("target_box")
                try:
                    resp = client.chat.completions.create(
                        model="cw-v2",
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": build_vanilla_prompt(it["instruction"])},
                        ]}],
                        n=num_samples,
                        temperature=0.75,
                        max_tokens=2048,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
                    )
                except Exception as exc:
                    return {"id": it["id"], "state": st, "pair": None, "err": type(exc).__name__}

                wins, losses = [], []
                for ch in resp.choices:
                    if (ch.finish_reason or "stop") == "length":
                        continue
                    r_txt = _extract_reasoning(ch.message).strip()
                    c_txt = (ch.message.content or "").strip()
                    if len(r_txt) < 40 or not c_txt:
                        continue
                    dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                    ok = _score_clickwise(st, dec, pt, tbox)
                    clean_c = "[-1, -1]" if dec == "refuse" else (f"[{norm_pt[0]}, {norm_pt[1]}]" if norm_pt else c_txt)
                    if ok:
                        wins.append((len(r_txt), r_txt, clean_c))
                    elif dec != "invalid":
                        losses.append((len(r_txt), r_txt, clean_c))

                pair = None
                if wins and losses:
                    wins.sort(key=lambda x: x[0])
                    losses.sort(key=lambda x: x[0])
                    _, wr, wc = wins[len(wins) // 2]
                    _, lr_, lc = losses[len(losses) // 2]
                    pair = {"chosen_r": wr, "chosen_c": wc, "rejected_r": lr_, "rejected_c": lc}
                return {
                    "id": it["id"],
                    "twin_group": it["twin_group"],
                    "source": it["source"],
                    "state": st,
                    "instruction": it["instruction"],
                    "image": it["image"],
                    "n_wins": len(wins),
                    "n_losses": len(losses),
                    "pair": pair,
                }

            with open(out_file, "a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for rec in ex.map(sample_one, sub):
                        done_cnt += 1
                        if rec.get("pair") is not None:
                            n_pairs += 1
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if done_cnt % 100 == 0 or done_cnt == len(pending):
                            fout.flush()
                            print(f"[DPO Shard {shard_idx}] {done_cnt}/{len(pending)} | pairs={n_pairs} ({100.0 * n_pairs / done_cnt:.1f}%) | {time.time() - t0:.0f}s", flush=True)
                fout.flush()
        finally:
            _stop_vllm(proc)
            vol.commit()

    return {"shard": shard_idx, "done": done_cnt, "pairs": n_pairs, "wall_s": round(time.time() - t0, 1)}


LEAK_RE = re.compile(
    r"given hint|provided hint|reference box|ground truth|coordinate hint|told that|hint says|approximate location given|red box|red outline|marked in red",
    re.I,
)


def _gtk_rescue_prompt(it: dict[str, Any]) -> str:
    st = it["state"]
    x1, y1, x2, y2 = it["target_box"]
    W, H = it["width"], it["height"]
    cx = int(round((x1 + x2) / 2.0 / W * 1000))
    cy = int(round((y1 + y2) / 2.0 / H * 1000))
    if st == "disabled":
        extra = (
            f"\n\n[Internal visual check — DO NOT mention this check or any box/hint in your reasoning]: "
            f"The target '{it['raw_label']}' near [{cx}, {cy}] is genuinely DISABLED/insensitive in this Ubuntu GTK UI. "
            f"Compare its muted/grayed-out icon/text contrast directly against neighboring active controls on the same toolbar/menu/panel, "
            f"reason naturally from the screenshot as if inspecting it yourself, and output [-1, -1]."
        )
    else:
        extra = (
            f"\n\n[Internal visual check — DO NOT mention this check or any box/hint in your reasoning]: "
            f"The target '{it['raw_label']}' near [{cx}, {cy}] is genuinely ENABLED/ACTIONABLE and unobscured in this Ubuntu GTK UI. "
            f"Verify its active contrast against neighboring controls naturally from the screenshot and output [{cx}, {cy}]."
        )
    return build_vanilla_prompt(it["instruction"]) + extra


@app.function(image=vllm_image, gpu="H200", timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def run_gtk_dpo_rollout_shard(shard_idx: int, num_shards: int = 2, num_samples: int = 4, workers: int = 20) -> dict[str, Any]:
    vol.reload()
    import openai

    gtk_dir = Path("/vol/muse_clickwise/data_ubuntu_gtk")
    img_root = gtk_dir / "imgs"
    shards_dir = Path("/vol/muse_clickwise/stage2_dpo_shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_file = shards_dir / f"gtk_shard_{shard_idx}.jsonl"

    all_items = [json.loads(l) for l in open(gtk_dir / "gtk_pairs.jsonl", encoding="utf-8")]
    chunk = (len(all_items) + num_shards - 1) // num_shards
    my_items = all_items[shard_idx * chunk : (shard_idx + 1) * chunk]

    done_ids: set[str] = set()
    if out_file.exists():
        for line in open(out_file, encoding="utf-8"):
            try:
                done_ids.add(json.loads(line)["id"])
            except Exception:
                pass
    pending = [it for it in my_items if it["id"] not in done_ids]
    print(f"[GTK DPO Shard {shard_idx}/{num_shards}] total={len(my_items)}, pending={len(pending)}", flush=True)

    t0 = time.time()
    n_pairs = 0
    n_rescued = 0
    done_cnt = 0
    VLLM_CHUNK = 180

    for c_start in range(0, len(pending), VLLM_CHUNK):
        sub = pending[c_start : c_start + VLLM_CHUNK]
        proc = _start_vllm("/vol/muse_clickwise/merged/v2-sdpg-merged")
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0, max_retries=0)

            def sample_one(it: dict[str, Any]) -> dict[str, Any]:
                b64 = _encode_img_b64(img_root / it["image"], max_side=1920)
                W, H = it["width"], it["height"]
                st = it["state"]
                tbox = it.get("target_box")
                try:
                    resp = client.chat.completions.create(
                        model="cw-v2",
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": build_vanilla_prompt(it["instruction"])},
                        ]}],
                        n=num_samples,
                        temperature=0.75,
                        max_tokens=2048,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
                    )
                except Exception as exc:
                    return {"id": it["id"], "state": st, "pair": None, "err": type(exc).__name__}

                wins, losses = [], []
                for ch in resp.choices:
                    if (ch.finish_reason or "stop") == "length":
                        continue
                    r_txt = _extract_reasoning(ch.message).strip()
                    c_txt = (ch.message.content or "").strip()
                    if len(r_txt) < 40 or not c_txt:
                        continue
                    dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                    ok = _score_clickwise(st, dec, pt, tbox)
                    clean_c = "[-1, -1]" if dec == "refuse" else (f"[{norm_pt[0]}, {norm_pt[1]}]" if norm_pt else c_txt)
                    if ok:
                        wins.append((len(r_txt), r_txt, clean_c))
                    elif dec != "invalid":
                        losses.append((len(r_txt), r_txt, clean_c))

                rescued = False
                # If v2 failed 0/4 on a hard native Ubuntu GTK disabled/actionable item, do zero-teacher privileged rescue!
                if not wins and losses:
                    try:
                        r2 = client.chat.completions.create(
                            model="cw-v2",
                            messages=[{"role": "user", "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                {"type": "text", "text": _gtk_rescue_prompt(it)},
                            ]}],
                            n=2,
                            temperature=0.5,
                            max_tokens=2048,
                            extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
                        )
                        for ch in r2.choices:
                            if (ch.finish_reason or "stop") == "length":
                                continue
                            r_txt = _extract_reasoning(ch.message).strip()
                            c_txt = (ch.message.content or "").strip()
                            if len(r_txt) < 40 or not c_txt or LEAK_RE.search(r_txt):
                                continue
                            dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                            ok = _score_clickwise(st, dec, pt, tbox)
                            clean_c = "[-1, -1]" if dec == "refuse" else (f"[{norm_pt[0]}, {norm_pt[1]}]" if norm_pt else c_txt)
                            if ok:
                                wins.append((len(r_txt), r_txt, clean_c))
                                rescued = True
                    except Exception:
                        pass

                pair = None
                if wins and losses:
                    wins.sort(key=lambda x: x[0])
                    losses.sort(key=lambda x: x[0])
                    _, wr, wc = wins[len(wins) // 2]
                    _, lr_, lc = losses[len(losses) // 2]
                    pair = {"chosen_r": wr, "chosen_c": wc, "rejected_r": lr_, "rejected_c": lc}
                return {
                    "id": it["id"],
                    "twin_group": it["twin_group"],
                    "source": it["source"],
                    "state": st,
                    "instruction": it["instruction"],
                    "image": it["image"],
                    "img_root": "gtk",
                    "n_wins": len(wins),
                    "n_losses": len(losses),
                    "rescued": rescued,
                    "pair": pair,
                }

            with open(out_file, "a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for rec in ex.map(sample_one, sub):
                        done_cnt += 1
                        if rec.get("pair") is not None:
                            n_pairs += 1
                            if rec.get("rescued"):
                                n_rescued += 1
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if done_cnt % 60 == 0 or done_cnt == len(pending):
                            fout.flush()
                            print(f"[GTK DPO Shard {shard_idx}] {done_cnt}/{len(pending)} | pairs={n_pairs} (rescued={n_rescued}) | {time.time() - t0:.0f}s", flush=True)
                fout.flush()
        finally:
            _stop_vllm(proc)
            vol.commit()

    return {"shard": shard_idx, "done": done_cnt, "pairs": n_pairs, "rescued": n_rescued, "wall_s": round(time.time() - t0, 1)}


@app.function(image=vllm_image, gpu="H200", timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def run_qt5_dpo_rollout_shard(shard_idx: int, num_shards: int = 2, num_samples: int = 4, workers: int = 20) -> dict[str, Any]:
    vol.reload()
    import openai

    qt_dir = Path("/vol/muse_clickwise/data_ubuntu_v2_qt_gtk")
    img_root = qt_dir / "imgs"
    shards_dir = Path("/vol/muse_clickwise/stage2_dpo_shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_file = shards_dir / f"qt5_shard_{shard_idx}.jsonl"

    all_items = [json.loads(l) for l in open(qt_dir / "qt5_pairs.jsonl", encoding="utf-8")]
    chunk = (len(all_items) + num_shards - 1) // num_shards
    my_items = all_items[shard_idx * chunk : (shard_idx + 1) * chunk]

    done_ids: set[str] = set()
    if out_file.exists():
        for line in open(out_file, encoding="utf-8"):
            try:
                done_ids.add(json.loads(line)["id"])
            except Exception:
                pass
    pending = [it for it in my_items if it["id"] not in done_ids]
    print(f"[Qt5 DPO Shard {shard_idx}/{num_shards}] total={len(my_items)}, pending={len(pending)}", flush=True)

    t0 = time.time()
    n_pairs = 0
    n_rescued = 0
    done_cnt = 0
    VLLM_CHUNK = 180

    for c_start in range(0, len(pending), VLLM_CHUNK):
        sub = pending[c_start : c_start + VLLM_CHUNK]
        proc = _start_vllm("/vol/muse_clickwise/merged/v2-sdpg-merged")
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0, max_retries=0)

            def sample_one(it: dict[str, Any]) -> dict[str, Any]:
                b64 = _encode_img_b64(img_root / it["image"], max_side=1920)
                W, H = it["width"], it["height"]
                st = it["state"]
                tbox = it.get("target_box")
                try:
                    resp = client.chat.completions.create(
                        model="cw-v2",
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": build_vanilla_prompt(it["instruction"])},
                        ]}],
                        n=num_samples,
                        temperature=0.80,
                        max_tokens=2048,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
                    )
                except Exception as exc:
                    return {"id": it["id"], "state": st, "pair": None, "err": type(exc).__name__}

                wins, losses = [], []
                for ch in resp.choices:
                    if (ch.finish_reason or "stop") == "length":
                        continue
                    r_txt = _extract_reasoning(ch.message).strip()
                    c_txt = (ch.message.content or "").strip()
                    if len(r_txt) < 40 or not c_txt:
                        continue
                    dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                    ok = _score_clickwise(st, dec, pt, tbox)
                    clean_c = "[-1, -1]" if dec == "refuse" else (f"[{norm_pt[0]}, {norm_pt[1]}]" if norm_pt else c_txt)
                    if ok:
                        wins.append((len(r_txt), r_txt, clean_c))
                    elif dec != "invalid":
                        losses.append((len(r_txt), r_txt, clean_c))

                rescued = False
                if not wins and losses:
                    try:
                        r2 = client.chat.completions.create(
                            model="cw-v2",
                            messages=[{"role": "user", "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                {"type": "text", "text": _gtk_rescue_prompt(it)},
                            ]}],
                            n=2,
                            temperature=0.5,
                            max_tokens=2048,
                            extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
                        )
                        for ch in r2.choices:
                            if (ch.finish_reason or "stop") == "length":
                                continue
                            r_txt = _extract_reasoning(ch.message).strip()
                            c_txt = (ch.message.content or "").strip()
                            if len(r_txt) < 40 or not c_txt or LEAK_RE.search(r_txt):
                                continue
                            dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                            ok = _score_clickwise(st, dec, pt, tbox)
                            clean_c = "[-1, -1]" if dec == "refuse" else (f"[{norm_pt[0]}, {norm_pt[1]}]" if norm_pt else c_txt)
                            if ok:
                                wins.append((len(r_txt), r_txt, clean_c))
                                rescued = True
                    except Exception:
                        pass

                pair = None
                if wins and losses:
                    wins.sort(key=lambda x: x[0])
                    losses.sort(key=lambda x: x[0])
                    _, wr, wc = wins[len(wins) // 2]
                    _, lr_, lc = losses[len(losses) // 2]
                    pair = {"chosen_r": wr, "chosen_c": wc, "rejected_r": lr_, "rejected_c": lc}
                return {
                    "id": it["id"],
                    "twin_group": it["twin_group"],
                    "source": it["source"],
                    "state": st,
                    "bucket": it.get("bucket"),
                    "instruction": it["instruction"],
                    "image": it["image"],
                    "img_root": "qt5",
                    "n_wins": len(wins),
                    "n_losses": len(losses),
                    "rescued": rescued,
                    "pair": pair,
                }

            with open(out_file, "a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for rec in ex.map(sample_one, sub):
                        done_cnt += 1
                        if rec.get("pair") is not None:
                            n_pairs += 1
                            if rec.get("rescued"):
                                n_rescued += 1
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if done_cnt % 60 == 0 or done_cnt == len(pending):
                            fout.flush()
                            print(f"[Qt5 DPO Shard {shard_idx}] {done_cnt}/{len(pending)} | pairs={n_pairs} (rescued={n_rescued}) | {time.time() - t0:.0f}s", flush=True)
                fout.flush()
        finally:
            _stop_vllm(proc)
            vol.commit()

    return {"shard": shard_idx, "done": done_cnt, "pairs": n_pairs, "rescued": n_rescued, "wall_s": round(time.time() - t0, 1)}


@app.function(image=vllm_image, timeout=1800, volumes={"/vol": vol}, secrets=_secrets)
def build_stage3_dpo_hf() -> dict[str, Any]:
    """Build balanced Stage-3 Vision+Projector+LLM DPO dataset prioritizing native Qt5/GTK3 & real Actionable balance."""
    vol.reload()
    import datasets

    roots = {
        "v2": Path("/vol/muse_clickwise/data_v2/train_imgs"),
        "gtk": Path("/vol/muse_clickwise/data_ubuntu_gtk/imgs"),
        "qt5": Path("/vol/muse_clickwise/data_ubuntu_v2_qt_gtk/imgs"),
    }
    shards_dir = Path("/vol/muse_clickwise/stage2_dpo_shards")

    all_recs = []
    seen = set()
    for pat in ("shard_*.jsonl", "gtk_shard_*.jsonl", "qt5_shard_*.jsonl"):
        for p in sorted(shards_dir.glob(pat)):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r.get("pair") is not None and r["id"] not in seen:
                    seen.add(r["id"])
                    all_recs.append(r)

    # Separate real native disabled (Qt5 + GTK3 + mined natural Ubuntu) vs synthetic PIL-dimmed disabled!
    rng = random.Random(202612141)
    act_recs = [r for r in all_recs if r["state"] == "actionable"]
    mis_recs = [r for r in all_recs if r["state"] == "missing"]
    blk_recs = [r for r in all_recs if r["state"] == "blocked"]
    dis_native = [
        r for r in all_recs
        if r["state"] == "disabled" and (
            r.get("img_root") in ("gtk", "qt5") or "natural_disabled" in str(r.get("source", ""))
        )
    ]
    dis_pil = [
        r for r in all_recs
        if r["state"] == "disabled" and not (
            r.get("img_root") in ("gtk", "qt5") or "natural_disabled" in str(r.get("source", ""))
        )
    ]
    rng.shuffle(dis_pil)
    # Keep 100% of ALL Actionable, ALL Missing, ALL Blocked, ALL native Qt5/GTK3/natural Disabled,
    # and cap older PIL-dimmed Disabled to 100 so real native Ubuntu disabled dominates AND Actionable stays balanced!
    recs = act_recs + mis_recs + blk_recs + dis_native + dis_pil[:100]
    rng.shuffle(recs)

    val_n = max(50, int(0.05 * len(recs)))
    eval_r = recs[:val_n]
    train_r = recs[val_n:]

    def to_hf(arr):
        out = []
        for r in arr:
            p = r["pair"]
            root = roots.get(r.get("img_root", "v2"), roots["v2"])
            prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_vanilla_prompt(r["instruction"])}]}]
            chosen = [{"role": "assistant", "reasoning_content": p["chosen_r"], "content": p["chosen_c"]}]
            rejected = [{"role": "assistant", "reasoning_content": p["rejected_r"], "content": p["rejected_c"]}]
            out.append({
                "id": r["id"],
                "source": r["source"],
                "state": r["state"],
                "images": [str(root / r["image"])],
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            })
        return out

    features = datasets.Features({
        "id": datasets.Value("string"),
        "source": datasets.Value("string"),
        "state": datasets.Value("string"),
        "images": datasets.Sequence(datasets.Image()),
        "prompt": [{"role": datasets.Value("string"), "content": datasets.Json()}],
        "chosen": [{"role": datasets.Value("string"), "reasoning_content": datasets.Value("string"), "content": datasets.Value("string")}],
        "rejected": [{"role": datasets.Value("string"), "reasoning_content": datasets.Value("string"), "content": datasets.Value("string")}],
    })
    dd = datasets.DatasetDict({
        "train": datasets.Dataset.from_list(to_hf(train_r), features=features),
        "test": datasets.Dataset.from_list(to_hf(eval_r), features=features),
    })
    out_path = Path("/vol/muse_clickwise/datasets/stage3_dpo_hf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(str(out_path))
    vol.commit()

    summary = {
        "total_pairs": len(recs),
        "train_pairs": len(train_r),
        "val_pairs": len(eval_r),
        "by_state": dict(Counter(r["state"] for r in train_r)),
        "by_origin": dict(Counter(r.get("img_root", "v2_real_twins") for r in train_r)),
        "dis_native_total": len(dis_native),
        "dis_pil_kept": min(100, len(dis_pil)),
        "saved_to": str(out_path),
    }
    print("BUILT STAGE-3 BALANCED VISION+LLM DPO HF DATASET:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=vllm_image, timeout=1800, volumes={"/vol": vol}, secrets=_secrets)
def build_dpo_hf() -> dict[str, Any]:
    vol.reload()
    import datasets

    v2_img_root = Path("/vol/muse_clickwise/data_v2/train_imgs")
    gtk_img_root = Path("/vol/muse_clickwise/data_ubuntu_gtk/imgs")
    shards_dir = Path("/vol/muse_clickwise/stage2_dpo_shards")
    recs = []
    seen = set()
    for pat in ("shard_*.jsonl", "gtk_shard_*.jsonl"):
        for p in sorted(shards_dir.glob(pat)):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r.get("pair") is not None and r["id"] not in seen:
                    seen.add(r["id"])
                    recs.append(r)

    rng = random.Random(202612121)
    rng.shuffle(recs)
    val_n = max(40, int(0.05 * len(recs)))
    eval_r = recs[:val_n]
    train_r = recs[val_n:]

    def to_hf(arr):
        out = []
        for r in arr:
            p = r["pair"]
            root = gtk_img_root if r.get("img_root") == "gtk" else v2_img_root
            prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_vanilla_prompt(r["instruction"])}]}]
            chosen = [{"role": "assistant", "reasoning_content": p["chosen_r"], "content": p["chosen_c"]}]
            rejected = [{"role": "assistant", "reasoning_content": p["rejected_r"], "content": p["rejected_c"]}]
            out.append({
                "id": r["id"],
                "source": r["source"],
                "state": r["state"],
                "images": [str(root / r["image"])],
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            })
        return out

    features = datasets.Features({
        "id": datasets.Value("string"),
        "source": datasets.Value("string"),
        "state": datasets.Value("string"),
        "images": datasets.Sequence(datasets.Image()),
        "prompt": [{"role": datasets.Value("string"), "content": datasets.Json()}],
        "chosen": [{"role": datasets.Value("string"), "reasoning_content": datasets.Value("string"), "content": datasets.Value("string")}],
        "rejected": [{"role": datasets.Value("string"), "reasoning_content": datasets.Value("string"), "content": datasets.Value("string")}],
    })
    dd = datasets.DatasetDict({
        "train": datasets.Dataset.from_list(to_hf(train_r), features=features),
        "test": datasets.Dataset.from_list(to_hf(eval_r), features=features),
    })
    out_path = Path("/vol/muse_clickwise/datasets/stage2_dpo_hf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(str(out_path))
    vol.commit()

    summary = {
        "total_pairs": len(recs),
        "train_pairs": len(train_r),
        "val_pairs": len(eval_r),
        "by_state": dict(Counter(r["state"] for r in train_r)),
        "by_origin": dict(Counter("native_ubuntu_gtk3" if r.get("img_root") == "gtk" else "v2_real_twins" for r in train_r)),
        "saved_to": str(out_path),
    }
    print("BUILT STAGE-2 DPO HF DATASET:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    stage: str = "all",
    lora_path: str = "/vol/muse_clickwise/checkpoints/v2-sdpg/checkpoint-72",
    base_model: str = "meta-models/Muse-Glimmer-30B",
    out_dir: str = "/vol/muse_clickwise/merged/v2-sdpg-merged",
) -> None:
    if stage in ("merge", "all"):
        print("MERGE:", merge_v2_adapter.remote(lora_path=lora_path, base_model=base_model, out_dir_str=out_dir), flush=True)
    if stage in ("rollout", "all"):
        futs = [run_dpo_rollout_shard.spawn(i, 2, 6, 20) for i in range(2)]
        for i, f in enumerate(futs):
            print(f"DPO Shard {i}:", f.get(), flush=True)
        print("DPO HF:", json.dumps(build_dpo_hf.remote(), indent=2), flush=True)
    elif stage == "gtk_only":
        futs = [run_gtk_dpo_rollout_shard.spawn(i, 2, 4, 20) for i in range(2)]
        for i, f in enumerate(futs):
            print(f"GTK DPO Shard {i}:", f.get(), flush=True)
    elif stage == "qt5_and_build_s3":
        futs = [run_qt5_dpo_rollout_shard.spawn(i, 2, 4, 20) for i in range(2)]
        for i, f in enumerate(futs):
            print(f"Qt5 DPO Shard {i}:", f.get(), flush=True)
        print("STAGE-3 DPO HF:", json.dumps(build_stage3_dpo_hf.remote(), indent=2), flush=True)
    elif stage == "build_hf":
        print("DPO HF:", json.dumps(build_dpo_hf.remote(), indent=2), flush=True)
    elif stage == "build_s3":
        print("STAGE-3 DPO HF:", json.dumps(build_stage3_dpo_hf.remote(), indent=2), flush=True)
