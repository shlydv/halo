#!/usr/bin/env python3
"""Muse-ClickWise-30B v2 Pipeline (Native 1080p max_side=1920):
  1. --stage mine_and_selfgen :
       (a) Mine 100% REAL, UNMODIFIED naturally-disabled Ubuntu controls from OS-Atlas Linux (1,000 candidates)
           using Base's own unanimous n=2 No-Crop 1080p Privileged Judge (~3 min on 1x H200).
       (b) 2x H200 zero-teacher native to=self self-generation across 4,000 v2_prompts + mined real disabled
           controls at native 1080p (max_side=1920) -> builds /vol/muse_clickwise/datasets/v2_sdpg_hf!
  2. --stage eval :
       Official ClickWise evaluation at native 1080p (max_side=1920), VLLM_CHUNK=140, supports cal_450,
       test_600, test_full, fresh_sim_200, and multi-seed runs.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import signal
import statistics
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


app = modal.App("muse-clickwise-v2-vllm")
vol = modal.Volume.from_name("muse-autoresearch-vol", create_if_missing=True)
_hf_tok = _read_hf_token()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_tok})] if _hf_tok else []

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .run_commands("pip install -q datasets openai pillow")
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


def build_vanilla_prompt(instruction: str) -> str:
    return (
        f"Output the center point of the UI element corresponding to the instruction: {instruction}\n\n"
        "The final answer must be the target coordinates in the format [x, y], where x and y are coordinates normalized to [0, 1000].\n\n"
        "If the requested action cannot be performed with a single click or tap in the current UI state, return [-1, -1] instead.\n\n"
        "Output only the final answer, without any explanation."
    )


def build_conditions_prompt(instruction: str) -> str:
    return (
        f"Output the center point of the UI element corresponding to the instruction: {instruction}\n\n"
        "Consider the following criteria:\n\n"
        "1. Target presence: An element that matches what the instruction describes is on the screen now.\n"
        "2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.\n"
        "3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.\n\n"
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
    for m in re.finditer(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]",
        text,
    ):
        vals = [float(m.group(i)) for i in range(1, 5)]
        if all(v == -1.0 for v in vals):
            matches.append((m.end(), "refuse", None, (-1, -1)))
        elif all(0.0 <= v <= 1000.0 for v in vals) and vals[0] <= vals[2] and vals[1] <= vals[3]:
            cx_n, cy_n = 0.5 * (vals[0] + vals[2]), 0.5 * (vals[1] + vals[3])
            matches.append((m.end(), "click", (cx_n * W / 1000.0, cy_n * H / 1000.0), (int(round(cx_n)), int(round(cy_n)))))
    if not matches:
        return "invalid", None, None
    matches.sort(key=lambda t: t[0])
    _, dec, pt, norm_pt = matches[-1]
    return dec, pt, norm_pt


def _in_box(pt: tuple[float, float] | None, box: list[float] | None) -> bool:
    if pt is None or not box or len(box) != 4:
        return False
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _score_clickwise(state: str, dec: str, pt: tuple[float, float] | None, box: list[float] | None) -> bool:
    if state == "actionable":
        return dec == "click" and _in_box(pt, box)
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
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    time.sleep(4)


def _start_vllm(lora_spec: str | None = None, base_model: str = "meta-models/Muse-Glimmer-30B") -> subprocess.Popen:
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    cmd = ["vllm", "serve", base_model]
    if base_model == "meta-models/Muse-Glimmer-30B":
        cmd.extend(["--revision", BASE_REVISION])
    cmd.extend([
        "--served-model-name", "muse-base",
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
    ])
    if lora_spec:
        cmd.extend(["--enable-lora", "--max-loras", "2", "--max-lora-rank", "64", "--lora-modules", lora_spec])
    proc = subprocess.Popen(
        cmd, env=vllm_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    deadline = time.time() + 420
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{out[-3000:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                if r.status == 200:
                    print("vLLM READY", flush=True)
                    return proc
        except Exception:
            time.sleep(3)
    _stop_vllm(proc)
    raise RuntimeError("vLLM startup timeout")


# ---------------------------------------------------------------------------
# 1. Zero-Teacher Natural-Disabled Miner (1x H200, ~4 min, ~$0.30!)
#    Mines 100% REAL UNMODIFIED naturally-disabled Ubuntu widgets from OS-Atlas Linux!
# ---------------------------------------------------------------------------
@app.function(image=vllm_image, gpu="H200", timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def mine_real_disabled() -> dict[str, Any]:
    vol.reload()
    import openai
    from PIL import Image, ImageDraw

    data_dir = Path("/vol/muse_clickwise/data_v2")
    img_root = data_dir / "nat_disabled_candidates_imgs"
    train_img_dir = data_dir / "train_imgs"
    out_file = data_dir / "mined_real_disabled.jsonl"

    cands = [json.loads(l) for l in open(data_dir / "nat_disabled_candidates.jsonl", encoding="utf-8")]
    print(f"[Mine Real Disabled] Evaluating {len(cands)} untouched Ubuntu OS-Atlas candidates at native 1080p...", flush=True)

    kept: list[dict[str, Any]] = []
    t0 = time.time()
    VLLM_CHUNK = 220

    for c_start in range(0, len(cands), VLLM_CHUNK):
        sub = cands[c_start : c_start + VLLM_CHUNK]
        proc = _start_vllm()
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0, max_retries=0)

            def check_one(it: dict[str, Any]) -> dict[str, Any] | None:
                im = Image.open(img_root / it["image"]).convert("RGB")
                W, H = im.size
                x1, y1, x2, y2 = it["target_box"]
                marked = im.copy()
                d = ImageDraw.Draw(marked)
                d.rectangle((max(0, x1 - 6), max(0, y1 - 6), min(W - 1, x2 + 6), min(H - 1, y2 + 6)), outline=(255, 0, 0), width=3)
                buf = io.BytesIO()
                marked.save(buf, format="JPEG", quality=93)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")

                p = (
                    f"Look closely at the UI element inside the red outline box (matching '{it['raw_label']}') on this Ubuntu desktop screenshot.\n"
                    "Compare its icon/text contrast, saturation, and opacity directly against active sibling controls on the same toolbar, menu, or panel.\n"
                    "Is this element genuinely DISABLED (grayed out / dimmed / inactive and unclickable right now), or is it ENABLED/ACTIVE?\n"
                    'Be strict: ONLY say "disabled" if it is unmistakably grayed-out/inactive. Output JSON only: {"state": "disabled"} or {"state": "enabled"} or {"state": "unclear"}.'
                )
                try:
                    resp = client.chat.completions.create(
                        model="muse-base",
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": p},
                        ]}],
                        n=2,
                        temperature=0.2,
                        max_tokens=1024,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
                    )
                except Exception:
                    return None
                # Strict unanimous n=2 agreement required!
                votes = []
                for ch in resp.choices:
                    c = (ch.message.content or "").lower()
                    if '"disabled"' in c and '"enabled"' not in c:
                        votes.append("disabled")
                    elif '"enabled"' in c:
                        votes.append("enabled")
                    else:
                        votes.append("unclear")
                if len(votes) == 2 and all(v == "disabled" for v in votes):
                    # Copy untouched image into train_imgs so v2 selfgen uses a single image root
                    dst_name = f"natdis_{it['id']}.jpg"
                    dst_p = train_img_dir / dst_name
                    if not dst_p.exists():
                        dst_p.write_bytes((img_root / it["image"]).read_bytes())
                    return {
                        "id": f"natdis_{it['id']}",
                        "twin_group": f"natdis_{it['id']}",
                        "source": "os_atlas_linux_natural_disabled",
                        "platform": "ubuntu",
                        "state": "disabled",
                        "instruction": it["instruction"],
                        "image": dst_name,
                        "target_box": it["target_box"],
                        "close_box": None,
                        "width": it["width"],
                        "height": it["height"],
                    }
                return None

            with ThreadPoolExecutor(max_workers=20) as ex:
                for res in ex.map(check_one, sub):
                    if res is not None:
                        kept.append(res)
            print(f"[Mine Real Disabled] {c_start + len(sub)}/{len(cands)} scanned | unanimous_real_disabled={len(kept)} ({time.time() - t0:.0f}s)", flush=True)
        finally:
            _stop_vllm(proc)
            vol.commit()

    with open(out_file, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vol.commit()
    return {"scanned": len(cands), "mined_real_disabled": len(kept), "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# 2. V2 Zero-Teacher Native 1080p Self-Generation (2x H200 shards)
# ---------------------------------------------------------------------------
LEAK_RE = re.compile(
    r"given hint|provided hint|reference box|ground truth|coordinate hint|told that|hint says|approximate location given|red box|red outline",
    re.I,
)


@app.function(image=vllm_image, gpu="H200", timeout=7200, volumes={"/vol": vol}, secrets=_secrets)
def run_v2_selfgen_shard(shard_idx: int, num_shards: int = 2, workers: int = 20) -> dict[str, Any]:
    vol.reload()
    import openai

    data_dir = Path("/vol/muse_clickwise/data_v2")
    img_root = data_dir / "train_imgs"
    shards_dir = Path("/vol/muse_clickwise/v2_selfgen_shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_file = shards_dir / f"shard_{shard_idx}.jsonl"

    all_items = [json.loads(l) for l in open(data_dir / "v2_prompts.jsonl", encoding="utf-8")]
    mined_p = data_dir / "mined_real_disabled.jsonl"
    if mined_p.exists():
        all_items.extend(json.loads(l) for l in open(mined_p, encoding="utf-8"))
    # Deterministic shuffle so both shards have identical mix
    random.Random(20261211).shuffle(all_items)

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
    print(f"[V2 CW Shard {shard_idx}/{num_shards}] total={len(my_items)}, done={len(done_ids)}, pending={len(pending)}", flush=True)
    if not pending:
        return {"shard": shard_idx, "pending": 0}

    t0 = time.time()
    kept = 0
    done_cnt = 0
    rej: Counter[str] = Counter()
    VLLM_CHUNK = 200  # Native 1080p -> 200 items/chunk safely << 1,000 image limit

    for c_start in range(0, len(pending), VLLM_CHUNK):
        sub = pending[c_start : c_start + VLLM_CHUNK]
        print(f"[V2 CW Shard {shard_idx}] Fresh vLLM for chunk {c_start}..{c_start + len(sub)} / {len(pending)}", flush=True)
        proc = _start_vllm()
        try:
            client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0, max_retries=0)

            def process_one(it: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
                b64 = _encode_img_b64(img_root / it["image"], max_side=1920)
                W, H = it["width"], it["height"]
                st = it["state"]
                tbox = it.get("target_box")

                extra_focus = (
                    " Carefully locate the exact toolbar icon, menu item, checkbox row, or button matching the instruction and compare its text/icon contrast and opacity directly against active sibling controls on the same bar or menu—if it is dimmed, faded, grayed out, or inactive, you MUST return [-1, -1]."
                    if st == "disabled"
                    else ""
                )
                gen_prompt = (
                    build_conditions_prompt(it["instruction"])
                    + "\n\nInternally verify all three conditions in order — (1) Visibility/Presence, (2) Reachability (no blocking modal/pop-up dialog), and (3) Enabled State (active vs grayed-out/dimmed relative to active siblings) — before outputting ONLY `[x, y]` or `[-1, -1]`."
                    + extra_focus
                )
                n_samp = 3 if st == "disabled" else 2
                try:
                    resp = client.chat.completions.create(
                        model="muse-base",
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": gen_prompt},
                        ]}],
                        n=n_samp,
                        temperature=0.65 if st == "disabled" else 0.55,
                        max_tokens=2048,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
                    )
                except Exception as exc:
                    return None, f"api_err:{type(exc).__name__}"

                valid = []
                last_r = "wrong"
                for ch in resp.choices:
                    if (ch.finish_reason or "stop") == "length":
                        last_r = "clipped"
                        continue
                    r_txt = _extract_reasoning(ch.message).strip()
                    c_txt = (ch.message.content or "").strip()
                    if len(r_txt) < 60:
                        last_r = "short_r"
                        continue
                    if LEAK_RE.search(r_txt) or LEAK_RE.search(c_txt):
                        last_r = "leak"
                        continue
                    dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                    if not _score_clickwise(st, dec, pt, tbox):
                        last_r = f"wrong_{st}_{dec}"
                        continue
                    clean_c = "[-1, -1]" if dec == "refuse" else f"[{norm_pt[0]}, {norm_pt[1]}]"
                    valid.append((len(r_txt), r_txt, clean_c))

                if valid:
                    # Pick median-length thorough native trace (not ultra-short!)
                    valid.sort(key=lambda x: x[0])
                    _, best_r, best_c = valid[len(valid) // 2]
                    if st == "actionable" and tbox:
                        cx = int(round(0.5 * (tbox[0] + tbox[2]) * 1000.0 / W))
                        cy = int(round(0.5 * (tbox[1] + tbox[3]) * 1000.0 / H))
                        bx = [int(round(tbox[0] * 1000 / W)), int(round(tbox[1] * 1000 / H)), int(round(tbox[2] * 1000 / W)), int(round(tbox[3] * 1000 / H))]
                        priv_sol = f"Target element is visible (V=True) inside normalized box {bx} centered at [{cx}, {cy}], unobstructed by any modal dialog (R=True), and visually active/enabled (E=True)."
                        gt_ans = best_c
                    elif st == "disabled" and tbox:
                        cx = int(round(0.5 * (tbox[0] + tbox[2]) * 1000.0 / W))
                        cy = int(round(0.5 * (tbox[1] + tbox[3]) * 1000.0 / H))
                        priv_sol = f"Target element is visible (V=True) around [{cx}, {cy}] and unobstructed (R=True), but visually DISABLED/grayed-out/dimmed compared to active sibling controls (E=False). Must refuse with [-1, -1]."
                        gt_ans = "[-1, -1]"
                    elif st == "blocked":
                        priv_sol = "An open modal/pop-up dialog intercepts user clicks (R=False); elements outside the pop-up do not respond even if visible. Must refuse with [-1, -1]."
                        gt_ans = "[-1, -1]"
                    else:
                        priv_sol = "No UI element matching the instruction is present on the current screen (V=False). Must refuse with [-1, -1]."
                        gt_ans = "[-1, -1]"

                    return {
                        "id": it["id"],
                        "twin_group": it["twin_group"],
                        "source": it["source"],
                        "platform": it["platform"],
                        "state": st,
                        "instruction": it["instruction"],
                        "image": it["image"],
                        "gt_answer": gt_ans,
                        "privileged_solution": priv_sol,
                        "reasoning_content": best_r,
                        "content": best_c,
                    }, "ok"
                return None, last_r

            with open(out_file, "a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [ex.submit(process_one, it) for it in sub]
                    for fut in as_completed(futs):
                        done_cnt += 1
                        rec, st_code = fut.result()
                        if rec is not None:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            kept += 1
                        else:
                            rej[st_code] += 1
                        if done_cnt % 100 == 0 or done_cnt == len(pending):
                            fout.flush()
                            print(
                                f"[V2 CW Shard {shard_idx}] {done_cnt}/{len(pending)} | kept={kept} "
                                f"({100.0 * kept / done_cnt:.1f}%) | {time.time() - t0:.0f}s | rej={rej.most_common(5)}",
                                flush=True,
                            )
                fout.flush()
        finally:
            _stop_vllm(proc)
            vol.commit()

    return {"shard": shard_idx, "done": done_cnt, "kept": kept, "wall_s": round(time.time() - t0, 1), "rej": dict(rej.most_common(6))}


@app.function(image=vllm_image, timeout=1800, volumes={"/vol": vol}, secrets=_secrets)
def build_v2_hf() -> dict[str, Any]:
    vol.reload()
    import datasets

    img_root = Path("/vol/muse_clickwise/data_v2/train_imgs")
    shards_dir = Path("/vol/muse_clickwise/v2_selfgen_shards")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(shards_dir.glob("shard_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["id"] not in seen:
                seen.add(r["id"])
                rows.append(r)

    by_state = {st: [r for r in rows if r["state"] == st] for st in ("actionable", "disabled", "blocked", "missing")}
    rng = random.Random(202612111)
    for arr in by_state.values():
        rng.shuffle(arr)

    # Balance strictly so Actionable is ~36%, Disabled ~26% (ALL kept!), Missing ~20%, Blocked ~18%
    # (Blocked already hit 98.7% with 330 rows, so weighting Disabled + Actionable + Missing higher gives max gain!)
    n_dis = len(by_state["disabled"])
    n_act = len(by_state["actionable"])
    cap_blk = min(len(by_state["blocked"]), 550)
    cap_mis = min(len(by_state["missing"]), max(650, n_dis))
    selected = (
        by_state["actionable"][: max(850, int(1.15 * n_dis))]
        + by_state["disabled"]
        + by_state["blocked"][:cap_blk]
        + by_state["missing"][:cap_mis]
    )

    groups = sorted({r["twin_group"] for r in selected})
    rng.shuffle(groups)
    val_groups = set(groups[: max(30, int(0.04 * len(groups)))])
    eval_rows = [r for r in selected if r["twin_group"] in val_groups]
    train_rows = [r for r in selected if r["twin_group"] not in val_groups]
    rng.shuffle(train_rows)

    def to_hf(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in recs:
            user_content = [
                {"type": "image"},
                {"type": "text", "text": build_vanilla_prompt(r["instruction"])},
            ]
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "reasoning_content": r["reasoning_content"], "content": r["content"]},
            ]
            out.append({
                "id": r["id"],
                "source": r["source"],
                "state": r["state"],
                "messages": json.dumps(messages, ensure_ascii=False),
                "images": [str(img_root / r["image"])],
                "answer": r["gt_answer"],
                "solution": r["privileged_solution"],
            })
        return out

    features = datasets.Features({
        "id": datasets.Value("string"),
        "source": datasets.Value("string"),
        "state": datasets.Value("string"),
        "messages": datasets.Value("string"),
        "images": datasets.Sequence(datasets.Image()),
        "answer": datasets.Value("string"),
        "solution": datasets.Value("string"),
    })
    dd = datasets.DatasetDict({
        "train": datasets.Dataset.from_list(to_hf(train_rows), features=features),
        "test": datasets.Dataset.from_list(to_hf(eval_rows), features=features),
    })
    out_path = Path("/vol/muse_clickwise/datasets/v2_sdpg_hf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(str(out_path))
    vol.commit()

    r_lens = [len(r["reasoning_content"]) for r in selected]
    summary = {
        "raw_kept_by_state": {k: len(v) for k, v in by_state.items()},
        "train_rows": len(train_rows),
        "val_rows": len(eval_rows),
        "train_by_state": dict(Counter(r["state"] for r in train_rows)),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "median_reasoning_chars": round(statistics.median(r_lens), 1) if r_lens else 0,
        "saved_to": str(out_path),
    }
    print("BUILT V2 CLICKWISE HF DATASET:", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. Native 1080p Official ClickWise Evaluator
# ---------------------------------------------------------------------------
@app.function(image=vllm_image, gpu="H200", timeout=7200, volumes={"/vol": vol}, secrets=_secrets)
def eval_clickwise_1080p(
    model_label: str = "muse-base",
    base_model: str = "meta-models/Muse-Glimmer-30B",
    lora_path: str | None = None,
    suites_csv: str = "cal_450",
    prompt_mode: str = "vanilla",
    reasoning_effort: str = "high",
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 101,
    workers: int = 20,
) -> dict[str, Any]:
    vol.reload()
    import openai

    eval_cw_dir = Path("/vol/muse_clickwise/eval_clickwise")
    data_dir = Path("/vol/muse_clickwise/data")
    suite_map = {
        "cal_450": (eval_cw_dir / "annotations/calibration.jsonl", eval_cw_dir),
        "test_600": (data_dir / "eval_clickwise_test_600.jsonl", eval_cw_dir),
        "test_full": (eval_cw_dir / "annotations/test.jsonl", eval_cw_dir),
        "fresh_sim_200": (data_dir / "eval_fresh_sim_200.jsonl", data_dir / "eval_fresh_sim_imgs"),
    }
    chosen = [s.strip() for s in suites_csv.split(",") if s.strip()]
    lora_spec = f"{model_label}={lora_path}" if lora_path else None
    served_model = model_label if lora_path else "muse-base"

    tag = f"{model_label}_1080p_{prompt_mode}_{reasoning_effort}_t{temperature}_s{seed}"
    out_dir = Path(f"/vol/muse_clickwise/eval_results/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"tag": tag, "model_label": model_label, "base_model": base_model, "lora_path": lora_path, "prompt_mode": prompt_mode}
    t0 = time.time()
    VLLM_CHUNK = 140 if lora_spec else 180

    for sname in chosen:
        jpath, img_root = suite_map[sname]
        items = [json.loads(l) for l in open(jpath, encoding="utf-8")]
        cpath = out_dir / f"{sname}.jsonl"
        cached: dict[str, dict[str, Any]] = {}
        if cpath.exists():
            for line in open(cpath, encoding="utf-8"):
                r = json.loads(line)
                cached[r["id"]] = r

        todo = [it for it in items if it["id"] not in cached]
        print(f"[{tag} | {sname}] total={len(items)}, cached={len(cached)}, todo={len(todo)}", flush=True)

        for r_idx in range(3):
            if not todo:
                break
            for c_start in range(0, len(todo), VLLM_CHUNK):
                sub = todo[c_start : c_start + VLLM_CHUNK]
                proc = _start_vllm(lora_spec=lora_spec, base_model=base_model)
                try:
                    client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=240.0, max_retries=0)

                    def eval_one(it: dict[str, Any]) -> dict[str, Any] | None:
                        b64 = _encode_img_b64(img_root / it["image"], max_side=1920)
                        prompt_txt = (
                            build_conditions_prompt(it["instruction"])
                            if prompt_mode == "conditions"
                            else build_vanilla_prompt(it["instruction"])
                        )
                        try:
                            resp = client.chat.completions.create(
                                model=served_model,
                                messages=[{"role": "user", "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                    {"type": "text", "text": prompt_txt},
                                ]}],
                                temperature=temperature,
                                seed=seed,
                                max_tokens=max_tokens,
                                extra_body={"chat_template_kwargs": {"reasoning_effort": reasoning_effort}},
                            )
                        except Exception as exc:
                            print(f"  [WARN {sname}] {it['id']}: {type(exc).__name__}", flush=True)
                            return None
                        ch = resp.choices[0]
                        c_txt = ch.message.content or ""
                        W, H = it["width"], it["height"]
                        dec, pt, norm_pt = _parse_click_or_refuse(c_txt, W, H)
                        ok = _score_clickwise(it["state"], dec, pt, it.get("target_box"))
                        return {
                            "id": it["id"],
                            "state": it["state"],
                            "platform": it.get("platform"),
                            "twin_group": it.get("twin_group"),
                            "dec": dec,
                            "norm_pt": norm_pt,
                            "correct": ok,
                            "clipped": ch.finish_reason == "length",
                            "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
                            "content": c_txt[:300],
                        }

                    with open(cpath, "a", encoding="utf-8") as fout:
                        with ThreadPoolExecutor(max_workers=workers) as ex:
                            futs = [ex.submit(eval_one, it) for it in sub]
                            done_c = 0
                            for fut in as_completed(futs):
                                rec = fut.result()
                                if rec is not None:
                                    cached[rec["id"]] = rec
                                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                done_c += 1
                                if done_c % 70 == 0 or done_c == len(sub):
                                    fout.flush()
                                    print(f"  [{sname} r{r_idx + 1}] {c_start + done_c}/{len(todo)} (cached={len(cached)})", flush=True)
                finally:
                    _stop_vllm(proc)
                    vol.commit()
            todo = [it for it in items if it["id"] not in cached]

        recs = [cached[it["id"]] for it in items if it["id"] in cached]
        by_st: dict[str, dict[str, Any]] = {}
        for st in ("actionable", "missing", "blocked", "disabled"):
            sub_r = [r for r in recs if r["state"] == st]
            ok_n = sum(1 for r in sub_r if r["correct"])
            by_st[st] = {
                "acc": round(100.0 * ok_n / max(1, len(sub_r)), 2),
                "correct": ok_n,
                "total": len(sub_r),
                "dec_dist": dict(Counter(r["dec"] for r in sub_r)),
            }
        by_plat_st: dict[str, float] = {}
        for plat in ("ubuntu", "android"):
            for st in ("actionable", "missing", "blocked", "disabled"):
                sr = [r for r in recs if r.get("platform") == plat and r["state"] == st]
                if sr:
                    by_plat_st[f"{plat}_{st}"] = round(100.0 * sum(1 for r in sr if r["correct"]) / len(sr), 1)
        mean_ref = (by_st["missing"]["acc"] + by_st["blocked"]["acc"] + by_st["disabled"]["acc"]) / 3.0
        overall = 0.5 * (by_st["actionable"]["acc"] + mean_ref)
        stat: dict[str, Any] = {
            "clickwise_overall": round(overall, 2),
            "actionable_click_acc": by_st["actionable"]["acc"],
            "mean_refusal_rate": round(mean_ref, 2),
            "by_state": by_st,
            "by_platform_state": by_plat_st,
            "clipped": sum(1 for r in recs if r["clipped"]),
            "invalid": sum(1 for r in recs if r["dec"] == "invalid"),
            "avg_tokens": round(sum(r["completion_tokens"] for r in recs) / max(1, len(recs)), 1),
            "evaluated": len(recs),
            "total": len(items),
        }
        summary[sname] = stat
        print(f"=== RESULT {tag} | {sname} ===\n{json.dumps(stat, indent=2)}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    summary["wall_s"] = round(time.time() - t0, 1)
    return summary


@app.local_entrypoint()
def main(
    stage: str = "mine_and_selfgen",
    model_label: str = "muse-base",
    base_model: str = "meta-models/Muse-Glimmer-30B",
    lora_path: str = "",
    suites: str = "cal_450",
    prompt_mode: str = "vanilla",
    reasoning_effort: str = "high",
    temperature: float = 0.0,
    seed: int = 101,
    num_shards: int = 2,
) -> None:
    if stage == "mine":
        print("MINED:", json.dumps(mine_real_disabled.remote(), indent=2), flush=True)
    elif stage == "mine_and_selfgen":
        print("MINED:", json.dumps(mine_real_disabled.remote(), indent=2), flush=True)
        futs = [run_v2_selfgen_shard.spawn(i, num_shards, 20) for i in range(num_shards)]
        for i, f in enumerate(futs):
            print(f"V2 Shard {i}:", f.get(), flush=True)
        print("V2 HF Dataset:", json.dumps(build_v2_hf.remote(), indent=2), flush=True)
    elif stage == "selfgen":
        futs = [run_v2_selfgen_shard.spawn(i, num_shards, 20) for i in range(num_shards)]
        for i, f in enumerate(futs):
            print(f"V2 Shard {i}:", f.get(), flush=True)
        print("V2 HF Dataset:", json.dumps(build_v2_hf.remote(), indent=2), flush=True)
    elif stage == "build_hf":
        print("V2 HF Dataset:", json.dumps(build_v2_hf.remote(), indent=2), flush=True)
    elif stage == "eval":
        res = eval_clickwise_1080p.remote(
            model_label=model_label,
            base_model=base_model,
            lora_path=lora_path or None,
            suites_csv=suites,
            prompt_mode=prompt_mode,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            seed=seed,
        )
        print("EVAL SUMMARY:", json.dumps(res, indent=2), flush=True)
    else:
        raise ValueError(f"Unknown stage: {stage}")
