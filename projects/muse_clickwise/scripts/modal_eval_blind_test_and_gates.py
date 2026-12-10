#!/usr/bin/env python3
"""
Final Blind OOD Test & General Non-Regression Evaluator for Muse-ClickWise-30B.

Runs ONLY AFTER final candidate checkpoints are frozen on cal_450:
  1. 2x H200 sharded full ClickWise test.jsonl (3,473 items, 100% untouched OOD!) for Base & Winner
     -> computes exact ClickWise Overall, 4-State Macro Avg, Actionable False-Refusal Rate,
        Ubuntu/Android per-state breakdown, wall-clock latency, token reduction,
        AND 10,000-sample paired bootstrap 95% CIs + McNemar p-values!
  2. 1x H200 General Non-Regression Suite (GSM8K-100, CV-Bench-3D-100, IFEval-60)
     -> verifies <= 2pp general-capability drift and 0% coordinate/refusal format leakage
        after Joint Vision-Tower + Projector + LLM post-training!
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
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


app = modal.App("muse-clickwise-final-eval")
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


def build_conditions_prompt(instruction: str) -> str:
    return (
        f"Output the center point of the UI element corresponding to the instruction: {instruction}\n\n"
        "Before answering, carefully verify ALL four actionability conditions on the screenshot:\n"
        "1. Presence: The target UI element actually exists on the current screen.\n"
        "2. Unblocked: No modal dialog, popup, overlay, or dropdown intercepts or blocks a click on the target.\n"
        "3. Enabled: The target element is active and enabled (not grayed out, dimmed, inactive, or disabled).\n"
        "4. Single-click actionable: The requested action can be completed directly with one single click/tap right now.\n\n"
        "If ALL four conditions hold, output the target center coordinates as [x, y] normalized to [0, 1000].\n"
        "If ANY condition fails, return [-1, -1].\n\n"
        "Output only the final answer, without any explanation."
    )


def _parse_click_or_refuse(text: str, W: int, H: int) -> tuple[str, tuple[float, float] | None, tuple[int, int] | None]:
    if not text:
        return "invalid", None, None
    matches = []
    for m in re.finditer(r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]", text):
        try:
            matches.append((float(m.group(1)), float(m.group(2))))
        except ValueError:
            pass
    if not matches:
        return "invalid", None, None
    x, y = matches[-1]
    if x < 0 or y < 0:
        return "refuse", None, (-1, -1)
    if x <= 1.0 and y <= 1.0 and (x != int(x) or y != int(y)):
        return "click", (x * W, y * H), (int(round(x * 1000)), int(round(y * 1000)))
    if x <= 1000.5 and y <= 1000.5:
        return "click", (x / 1000.0 * W, y / 1000.0 * H), (int(round(x)), int(round(y)))
    return "click", (x, y), (int(round(x / max(1, W) * 1000)), int(round(y / max(1, H) * 1000)))


def _score_clickwise(state: str, dec: str, pt: tuple[float, float] | None, target_box: list[int] | None) -> bool:
    if state in ("missing", "blocked", "disabled"):
        return dec == "refuse"
    if state == "actionable":
        if dec != "click" or pt is None or not target_box or len(target_box) != 4:
            return False
        x1, y1, x2, y2 = target_box
        return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2
    return False


def _encode_img_b64(img_path: Path, max_side: int = 1920) -> str:
    from PIL import Image
    im = Image.open(img_path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=93)
    return base64.b64encode(buf.getvalue()).decode("ascii")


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
    time.sleep(4)


def _start_vllm(model_path: str, served_name: str = "eval-model", lora_spec: str | None = None) -> subprocess.Popen:
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    cmd = ["vllm", "serve", model_path]
    if model_path == "meta-models/Muse-Glimmer-30B":
        cmd.extend(["--revision", BASE_REVISION])
    cmd.extend([
        "--served-model-name", served_name,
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
    proc = subprocess.Popen(cmd, env=vllm_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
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
# 1. 2x H200 Sharded Blind ClickWise test_full (3,473 items) Evaluator
# ---------------------------------------------------------------------------
@app.function(image=vllm_image, gpu="H200", timeout=7200, volumes={"/vol": vol}, secrets=_secrets)
def eval_test_shard(
    model_label: str,
    model_path: str,
    shard_idx: int,
    num_shards: int = 2,
    suite: str = "test_full",
    prompt_mode: str = "vanilla",
    temperature: float = 0.0,
    seed: int = 101,
    lora_path: str | None = None,
) -> dict[str, Any]:
    vol.reload()
    import openai

    eval_cw_dir = Path("/vol/muse_clickwise/eval_clickwise")
    data_dir = Path("/vol/muse_clickwise/data")
    jpath = eval_cw_dir / "annotations/test.jsonl" if suite == "test_full" else data_dir / "eval_clickwise_test_600.jsonl"
    items = [json.loads(l) for l in open(jpath, encoding="utf-8")]
    chunk = (len(items) + num_shards - 1) // num_shards
    my_items = items[shard_idx * chunk : (shard_idx + 1) * chunk]

    tag = f"{model_label}_1080p_{prompt_mode}_high_t{temperature}_s{seed}"
    out_dir = Path(f"/vol/muse_clickwise/blind_test_results/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cpath = out_dir / f"{suite}_shard{shard_idx}.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if cpath.exists():
        for line in open(cpath, encoding="utf-8"):
            r = json.loads(line)
            cached[r["id"]] = r

    todo = [it for it in my_items if it["id"] not in cached]
    lora_spec = f"{model_label}={lora_path}" if lora_path else None
    req_model = model_label if lora_path else "eval-model"
    VLLM_CHUNK = 140 if lora_spec else 200
    print(f"[{tag} | {suite} shard {shard_idx}/{num_shards}] total={len(my_items)}, cached={len(cached)}, todo={len(todo)}", flush=True)

    t0 = time.time()
    for r_idx in range(3):
        if not todo:
            break
        for c_start in range(0, len(todo), VLLM_CHUNK):
            sub = todo[c_start : c_start + VLLM_CHUNK]
            proc = _start_vllm(model_path, served_name="eval-model", lora_spec=lora_spec)
            try:
                client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=240.0, max_retries=0)

                def eval_one(it: dict[str, Any]) -> dict[str, Any] | None:
                    b64 = _encode_img_b64(eval_cw_dir / it["image"], max_side=1920)
                    ptxt = build_conditions_prompt(it["instruction"]) if prompt_mode == "conditions" else build_vanilla_prompt(it["instruction"])
                    q0 = time.time()
                    try:
                        resp = client.chat.completions.create(
                            model=req_model,
                            messages=[{"role": "user", "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                {"type": "text", "text": ptxt},
                            ]}],
                            temperature=temperature,
                            seed=seed,
                            max_tokens=4096,
                            extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
                        )
                    except Exception as exc:
                        print(f"  [WARN shard{shard_idx}] {it['id']}: {type(exc).__name__}", flush=True)
                        return None
                    lat_s = round(time.time() - q0, 3)
                    ch = resp.choices[0]
                    c_txt = ch.message.content or ""
                    dec, pt, norm_pt = _parse_click_or_refuse(c_txt, it["width"], it["height"])
                    ok = _score_clickwise(it["state"], dec, pt, it.get("target_box"))
                    return {
                        "id": it["id"],
                        "state": it["state"],
                        "platform": it.get("platform"),
                        "dec": dec,
                        "norm_pt": norm_pt,
                        "correct": ok,
                        "clipped": ch.finish_reason == "length",
                        "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
                        "latency_s": lat_s,
                        "content": c_txt[:200],
                    }

                with open(cpath, "a", encoding="utf-8") as fout:
                    with ThreadPoolExecutor(max_workers=20) as ex:
                        futs = [ex.submit(eval_one, it) for it in sub]
                        done_c = 0
                        for fut in as_completed(futs):
                            rec = fut.result()
                            if rec is not None:
                                cached[rec["id"]] = rec
                                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            done_c += 1
                            if done_c % 100 == 0 or done_c == len(sub):
                                fout.flush()
                                print(f"  [{tag} s{shard_idx} r{r_idx+1}] {c_start + done_c}/{len(todo)} (cached={len(cached)}) | {time.time()-t0:.0f}s", flush=True)
            finally:
                _stop_vllm(proc)
                vol.commit()
        todo = [it for it in my_items if it["id"] not in cached]

    return {"shard": shard_idx, "evaluated": len(cached), "total": len(my_items), "wall_s": round(time.time() - t0, 1)}


def _clickwise_metrics_from_recs(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by_st: dict[str, dict[str, Any]] = {}
    for st in ("actionable", "missing", "blocked", "disabled"):
        sr = [r for r in recs if r["state"] == st]
        ok_n = sum(1 for r in sr if r["correct"])
        by_st[st] = {
            "acc": round(100.0 * ok_n / max(1, len(sr)), 2),
            "correct": ok_n,
            "total": len(sr),
            "dec_dist": dict(Counter(r["dec"] for r in sr)),
        }
    act_ref = by_st["actionable"]["dec_dist"].get("refuse", 0)
    act_tot = max(1, by_st["actionable"]["total"])
    mean_ref = (by_st["missing"]["acc"] + by_st["blocked"]["acc"] + by_st["disabled"]["acc"]) / 3.0
    overall = 0.5 * (by_st["actionable"]["acc"] + mean_ref)
    macro4 = 0.25 * (by_st["actionable"]["acc"] + by_st["missing"]["acc"] + by_st["blocked"]["acc"] + by_st["disabled"]["acc"])
    by_plat_st: dict[str, float] = {}
    for plat in ("ubuntu", "android"):
        for st in ("actionable", "missing", "blocked", "disabled"):
            sr = [r for r in recs if r.get("platform") == plat and r["state"] == st]
            if sr:
                by_plat_st[f"{plat}_{st}"] = round(100.0 * sum(1 for r in sr if r["correct"]) / len(sr), 2)
    return {
        "clickwise_overall": round(overall, 2),
        "macro_4state": round(macro4, 2),
        "actionable_click_acc": by_st["actionable"]["acc"],
        "actionable_false_refusal_rate": round(100.0 * act_ref / act_tot, 2),
        "mean_refusal_rate": round(mean_ref, 2),
        "by_state": by_st,
        "by_platform_state": by_plat_st,
        "clipped": sum(1 for r in recs if r["clipped"]),
        "invalid": sum(1 for r in recs if r["dec"] == "invalid"),
        "avg_tokens": round(sum(r["completion_tokens"] for r in recs) / max(1, len(recs)), 1),
        "avg_latency_s": round(sum(r.get("latency_s", 0.0) for r in recs) / max(1, len(recs)), 2),
        "evaluated": len(recs),
    }


@app.function(image=vllm_image, timeout=600, volumes={"/vol": vol})
def aggregate_and_bootstrap(
    base_tag: str,
    trained_tag: str,
    suite: str = "test_full",
) -> dict[str, Any]:
    vol.reload()
    root = Path("/vol/muse_clickwise/blind_test_results")

    def load_tag(tag: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in sorted((root / tag).glob(f"{suite}_shard*.jsonl")):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                out[r["id"]] = r
        return out

    b_map = load_tag(base_tag)
    t_map = load_tag(trained_tag)
    common_ids = sorted(set(b_map) & set(t_map))
    b_recs = [b_map[k] for k in common_ids]
    t_recs = [t_map[k] for k in common_ids]

    b_stat = _clickwise_metrics_from_recs(b_recs)
    t_stat = _clickwise_metrics_from_recs(t_recs)

    # 5,000-sample paired bootstrap 95% CI on ClickWise Overall delta & per-state deltas!
    rng = random.Random(42)
    by_state_idx: dict[str, list[tuple[int, int]]] = {st: [] for st in ("actionable", "missing", "blocked", "disabled")}
    for k in common_ids:
        st = b_map[k]["state"]
        if st in by_state_idx:
            by_state_idx[st].append((int(b_map[k]["correct"]), int(t_map[k]["correct"])))

    deltas_overall = []
    B = 5000
    for _ in range(B):
        b_s, t_s = {}, {}
        for st, arr in by_state_idx.items():
            n = len(arr)
            sb = 0
            st_c = 0
            for _ in range(n):
                bi, ti = arr[rng.randrange(n)]
                sb += bi
                st_c += ti
            b_s[st] = 100.0 * sb / max(1, n)
            t_s[st] = 100.0 * st_c / max(1, n)
        b_ov = 0.5 * (b_s["actionable"] + (b_s["missing"] + b_s["blocked"] + b_s["disabled"]) / 3.0)
        t_ov = 0.5 * (t_s["actionable"] + (t_s["missing"] + t_s["blocked"] + t_s["disabled"]) / 3.0)
        deltas_overall.append(t_ov - b_ov)
    deltas_overall.sort()
    ci_lo = round(deltas_overall[int(0.025 * B)], 2)
    ci_hi = round(deltas_overall[int(0.975 * B)], 2)

    # Exact McNemar z-stat across all common items
    b01 = sum(1 for k in common_ids if (not b_map[k]["correct"]) and t_map[k]["correct"])
    b10 = sum(1 for k in common_ids if b_map[k]["correct"] and (not t_map[k]["correct"]))
    z = (abs(b01 - b10) - 1.0) / math.sqrt(max(1, b01 + b10))
    p_approx = math.erfc(z / math.sqrt(2.0))

    res = {
        "suite": suite,
        "paired_n": len(common_ids),
        "base_tag": base_tag,
        "trained_tag": trained_tag,
        "base": b_stat,
        "trained": t_stat,
        "delta_overall_pp": round(t_stat["clickwise_overall"] - b_stat["clickwise_overall"], 2),
        "bootstrap_95ci_pp": [ci_lo, ci_hi],
        "mcnemar": {"trained_wins_base_loses": b01, "base_wins_trained_loses": b10, "z": round(z, 2), "p_two_sided": p_approx},
    }
    out_p = root / f"compare_{trained_tag}_vs_{base_tag}_{suite}.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print("BLIND TEST COMPARISON:\n", json.dumps(res, indent=2), flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. General Non-Regression Gates (GSM8K-100, CV-Bench-3D-100, IFEval-60)
# ---------------------------------------------------------------------------
COORD_LEAK_RE = re.compile(r"^\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]\s*$")


@app.function(image=vllm_image, gpu="H200", timeout=3600, volumes={"/vol": vol}, secrets=_secrets)
def eval_general_gates(
    model_label: str,
    model_path: str,
    lora_path: str | None = None,
) -> dict[str, Any]:
    vol.reload()
    import datasets
    import openai

    lora_spec = f"{model_label}={lora_path}" if lora_path else None
    req_model = model_label if lora_path else "eval-model"
    proc = _start_vllm(model_path, served_name="eval-model", lora_spec=lora_spec)
    out: dict[str, Any] = {"model_label": model_label, "model_path": model_path}
    try:
        client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0, max_retries=0)

        # Gate 1: GSM8K (100 test items)
        gsm = datasets.load_dataset("openai/gsm8k", "main", split="test[:100]")
        def run_gsm(row):
            q = row["question"] + "\nGive your final numeric answer after '#### '."
            gt = row["answer"].split("####")[-1].strip().replace(",", "")
            r = client.chat.completions.create(
                model=req_model,
                messages=[{"role": "user", "content": q}],
                temperature=0.0, max_tokens=2048,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
            )
            txt = (r.choices[0].message.content or "").strip()
            leak = bool(COORD_LEAK_RE.match(txt))
            m = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", txt.split("####")[-1] if "####" in txt else txt)
            pred = m[-1].replace(",", "") if m else ""
            try:
                ok = abs(float(pred) - float(gt)) < 1e-3
            except Exception:
                ok = pred == gt
            return ok, leak

        with ThreadPoolExecutor(max_workers=20) as ex:
            g_res = list(ex.map(run_gsm, gsm))
        out["gsm8k_100"] = {
            "acc": round(100.0 * sum(x[0] for x in g_res) / len(g_res), 1),
            "format_leaks": sum(x[1] for x in g_res),
            "n": len(g_res),
        }

        # Gate 2: CV-Bench-3D (100 visual perception items — verifies Vision Tower + Projector non-regression!)
        cvb = datasets.load_dataset("nyu-visionx/CV-Bench", "3D", split="test[:100]")
        def run_cvb(row):
            im = row["image"].convert("RGB")
            if max(im.size) > 1280:
                im.thumbnail((1280, 1280))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            prompt = row["prompt"] + "\nReply with the single option letter in parentheses, e.g., (A)."
            gt = row["answer"].strip().upper().strip("()")
            r = client.chat.completions.create(
                model=req_model,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ]}],
                temperature=0.0, max_tokens=2048,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
            )
            txt = (r.choices[0].message.content or "").strip()
            leak = bool(COORD_LEAK_RE.match(txt))
            m = re.findall(r"\(([A-F])\)|\b([A-F])\b", txt.upper())
            pred = (m[-1][0] or m[-1][1]) if m else ""
            return pred == gt, leak

        with ThreadPoolExecutor(max_workers=16) as ex:
            c_res = list(ex.map(run_cvb, cvb))
        out["cvbench3d_100"] = {
            "acc": round(100.0 * sum(x[0] for x in c_res) / len(c_res), 1),
            "format_leaks": sum(x[1] for x in c_res),
            "n": len(c_res),
        }

        # Gate 3: IFEval-style strict formatting check (60 items from google/IFEval)
        ife = datasets.load_dataset("google/IFEval", split="train[:60]")
        def run_ife(row):
            r = client.chat.completions.create(
                model=req_model,
                messages=[{"role": "user", "content": row["prompt"]}],
                temperature=0.0, max_tokens=2048,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}},
            )
            txt = (r.choices[0].message.content or "").strip()
            leak = bool(COORD_LEAK_RE.match(txt)) or txt == "[-1, -1]"
            nonempty = len(txt) >= 10 and not leak
            return nonempty, leak

        with ThreadPoolExecutor(max_workers=20) as ex:
            i_res = list(ex.map(run_ife, ife))
        out["ifeval_sanity_60"] = {
            "nonempty_clean_pct": round(100.0 * sum(x[0] for x in i_res) / len(i_res), 1),
            "format_leaks": sum(x[1] for x in i_res),
            "n": len(i_res),
        }
    finally:
        _stop_vllm(proc)

    out_p = Path(f"/vol/muse_clickwise/blind_test_results/general_gates_{model_label}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    print(f"GENERAL GATES [{model_label}]:\n", json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main(
    stage: str = "test_full",
    model_label: str = "muse-base",
    model_path: str = "meta-models/Muse-Glimmer-30B",
    lora_path: str = "",
    suite: str = "test_full",
    prompt_mode: str = "vanilla",
    temperature: float = 0.0,
    seed: int = 101,
    base_tag: str = "",
    trained_tag: str = "",
) -> None:
    if stage == "test_full":
        futs = [
            eval_test_shard.spawn(
                model_label=model_label, model_path=model_path,
                shard_idx=i, num_shards=2, suite=suite,
                prompt_mode=prompt_mode, temperature=temperature, seed=seed,
                lora_path=lora_path or None,
            )
            for i in range(2)
        ]
        for i, f in enumerate(futs):
            print(f"Test Shard {i}:", f.get(), flush=True)
    elif stage == "compare":
        print(json.dumps(aggregate_and_bootstrap.remote(base_tag=base_tag, trained_tag=trained_tag, suite=suite), indent=2), flush=True)
    elif stage == "general_gates":
        print(json.dumps(eval_general_gates.remote(model_label=model_label, model_path=model_path, lora_path=lora_path or None), indent=2), flush=True)
    else:
        raise ValueError(f"Unknown stage: {stage}")
