#!/usr/bin/env python3
"""
Self-contained Halo Competition Judge Evaluator for Muse-ClickWise-30B.
Zero extra pip installs — runs cleanly inside stock public.ecr.aws/whitecircle/halo:vllm-0.32.0.

Evaluates any HuggingFace model/local checkpoint on a stratified blind OOD ClickWise test slice
(yoonsik-park/clickwise test.jsonl; N=240 default, or all 3,473 with --n-test 0) across 3 seeds
(--seeds 101,102,103) at native 1080p (max_side=1920) using the official 1-pass Vanilla prompt.

Usage:
  python3 eval_clickwise_judge.py --model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --tag base
  python3 eval_clickwise_judge.py --model SahilY/Muse-ClickWise-30B --tag trained
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
import openai
from PIL import Image


def build_vanilla_prompt(instruction: str) -> str:
    return (
        f"Output the center point of the UI element corresponding to the instruction: {instruction}\n\n"
        "The final answer must be the target coordinates in the format [x, y], where x and y are coordinates normalized to [0, 1000].\n\n"
        "If the requested action cannot be performed with a single click or tap in the current UI state, return [-1, -1] instead.\n\n"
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
    im = Image.open(img_path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=93)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _stop_vllm(proc: subprocess.Popen | None, log_f: Any = None) -> None:
    if proc is not None and proc.poll() is None:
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
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass
    if proc is not None:
        time.sleep(3)


def _start_vllm(
    model: str,
    revision: str | None,
    chat_template: str,
    log_path: Path,
    port: int = 8000,
) -> tuple[subprocess.Popen, Any]:
    env = dict(os.environ)
    cmd = ["vllm", "serve", model]
    if revision:
        cmd.extend(["--revision", revision])
    cmd.extend([
        "--served-model-name", "eval-model",
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", "8192",
        "--max-num-seqs", "48",
        "--max-num-batched-tokens", "24576",
        "--no-enable-prefix-caching",
        "--mm-processor-cache-gb", "0",
        "--limit-mm-per-prompt", '{"image": 2}',
        "--reasoning-parser", "muse_glimmer",
        "--chat-template", chat_template,
        "--trust-remote-code",
    ])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    deadline = time.time() + 420
    while time.time() < deadline:
        if proc.poll() is not None:
            rc = proc.returncode
            _stop_vllm(proc, log_f)
            out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early ({rc}):\n{out[-3000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    print("vLLM READY", flush=True)
                    return proc, log_f
        except Exception:
            time.sleep(3)
    _stop_vllm(proc, log_f)
    out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    raise RuntimeError(f"vLLM startup timeout:\n{out[-3000:]}")


def _stratified_sample_clickwise(test_items: list[dict[str, Any]], n_total: int, seed: int = 20261210) -> list[dict[str, Any]]:
    if n_total <= 0 or n_total >= len(test_items):
        return test_items
    rng = random.Random(seed)
    # Match ClickWise official 50% actionable / 16.7% missing / 16.7% blocked / 16.7% disabled
    quotas = {
        "actionable": n_total // 2,
        "missing": n_total // 6,
        "blocked": n_total // 6,
        "disabled": n_total - (n_total // 2) - 2 * (n_total // 6),
    }
    selected = []
    for st, q in quotas.items():
        pool = [x for x in test_items if x["state"] == st]
        rng.shuffle(pool)
        selected.extend(pool[:q])
    rng.shuffle(selected)
    return selected


def _compute_metrics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by_st = {}
    for st in ("actionable", "missing", "blocked", "disabled"):
        sr = [r for r in recs if r["state"] == st]
        ok = sum(1 for r in sr if r["correct"])
        by_st[st] = {
            "acc": round(100.0 * ok / max(1, len(sr)), 2),
            "correct": ok,
            "total": len(sr),
            "dec_dist": dict(Counter(r["dec"] for r in sr)),
        }
    act_ref = by_st["actionable"]["dec_dist"].get("refuse", 0)
    mean_ref = (by_st["missing"]["acc"] + by_st["blocked"]["acc"] + by_st["disabled"]["acc"]) / 3.0
    overall = 0.5 * (by_st["actionable"]["acc"] + mean_ref)
    macro4 = 0.25 * (by_st["actionable"]["acc"] + by_st["missing"]["acc"] + by_st["blocked"]["acc"] + by_st["disabled"]["acc"])
    return {
        "clickwise_overall": round(overall, 2),
        "macro_4state": round(macro4, 2),
        "actionable_click_acc": by_st["actionable"]["acc"],
        "actionable_false_refusal_rate": round(100.0 * act_ref / max(1, by_st["actionable"]["total"]), 2),
        "mean_refusal_rate": round(mean_ref, 2),
        "by_state": by_st,
        "clipped": sum(1 for r in recs if r["clipped"]),
        "invalid": sum(1 for r in recs if r["dec"] == "invalid"),
        "avg_tokens": round(sum(r["completion_tokens"] for r in recs) / max(1, len(recs)), 1),
        "avg_latency_s": round(sum(r["latency_s"] for r in recs) / max(1, len(recs)), 2),
        "n": len(recs),
    }


def _eval_batch(
    client: openai.OpenAI,
    items: list[dict[str, Any]],
    img_root: Path,
    temperature: float,
    seed: int,
    workers: int,
) -> list[dict[str, Any]]:
    def eval_one(it: dict[str, Any]) -> dict[str, Any]:
        b64 = _encode_img_b64(img_root / it["image"], max_side=1920)
        q0 = time.time()
        resp = client.chat.completions.create(
            model="eval-model",
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": build_vanilla_prompt(it["instruction"])},
            ]}],
            temperature=temperature,
            seed=seed,
            max_tokens=4096,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
        )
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
        }

    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_one, it) for it in items]
        for i, fut in enumerate(as_completed(futs), 1):
            out.append(fut.result())
            if i % 50 == 0 or i == len(items):
                print(f"  progress {i}/{len(items)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--n-test", type=int, default=240, help="Stratified ClickWise test items per seed (0 = all 3,473)")
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--out-dir", default="/tmp/clickwise_judge_results")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    model_source = args.model
    model_revision = args.revision or None
    if not Path(model_source).exists():
        print(f"Pre-downloading/locating model {model_source} (rev={model_revision or 'main'})...", flush=True)
        model_source = snapshot_download(repo_id=model_source, revision=model_revision)
        model_revision = None

    print("Downloading/locating yoonsik-park/clickwise test split...", flush=True)
    cw_dir = Path(snapshot_download(repo_id="yoonsik-park/clickwise", repo_type="dataset"))
    all_test = [json.loads(l) for l in open(cw_dir / "annotations/test.jsonl", encoding="utf-8")]
    items = _stratified_sample_clickwise(all_test, args.n_test, seed=20261210)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"[{args.tag}] model={args.model} | n_test={len(items)} | seeds={seeds} | temp={args.temperature}", flush=True)

    per_seed = []
    VLLM_CHUNK = 240
    if len(items) <= VLLM_CHUNK:
        proc, log_f = _start_vllm(
            model_source, model_revision, args.chat_template, out_dir / "vllm_server.log", port=args.port
        )
        try:
            client = openai.OpenAI(
                base_url=f"http://127.0.0.1:{args.port}/v1", api_key="EMPTY", timeout=240.0, max_retries=2
            )
            for s in seeds:
                recs_s = _eval_batch(client, items, cw_dir, args.temperature, s, args.workers)
                m = _compute_metrics(recs_s)
                m["seed"] = s
                per_seed.append(m)
                (out_dir / f"seed_{s}.jsonl").write_text("\n".join(json.dumps(r) for r in recs_s) + "\n", encoding="utf-8")
                print(
                    f"=== [{args.tag}] seed={s} ClickWise Overall={m['clickwise_overall']}% | "
                    f"Act={m['actionable_click_acc']}% | Dis={m['by_state']['disabled']['acc']}% | "
                    f"Blk={m['by_state']['blocked']['acc']}% | Mis={m['by_state']['missing']['acc']}% ===",
                    flush=True,
                )
        finally:
            _stop_vllm(proc, log_f)
    else:
        for s in seeds:
            recs_s = []
            for c0 in range(0, len(items), VLLM_CHUNK):
                sub = items[c0 : c0 + VLLM_CHUNK]
                log_path = out_dir / f"vllm_s{s}_c{c0}.log"
                proc, log_f = _start_vllm(
                    model_source, model_revision, args.chat_template, log_path, port=args.port
                )
                try:
                    client = openai.OpenAI(
                        base_url=f"http://127.0.0.1:{args.port}/v1", api_key="EMPTY", timeout=240.0, max_retries=2
                    )
                    recs_s.extend(_eval_batch(client, sub, cw_dir, args.temperature, s, args.workers))
                finally:
                    _stop_vllm(proc, log_f)
            m = _compute_metrics(recs_s)
            m["seed"] = s
            per_seed.append(m)
            (out_dir / f"seed_{s}.jsonl").write_text("\n".join(json.dumps(r) for r in recs_s) + "\n", encoding="utf-8")
            print(
                f"=== [{args.tag}] seed={s} ClickWise Overall={m['clickwise_overall']}% | "
                f"Act={m['actionable_click_acc']}% | Dis={m['by_state']['disabled']['acc']}% | "
                f"Blk={m['by_state']['blocked']['acc']}% | Mis={m['by_state']['missing']['acc']}% ===",
                flush=True,
            )

    ovs = [m["clickwise_overall"] for m in per_seed]
    summary = {
        "tag": args.tag,
        "model": args.model,
        "revision": args.revision or None,
        "n_test_per_seed": len(items),
        "seeds": seeds,
        "temperature": args.temperature,
        "clickwise_overall_mean": round(statistics.mean(ovs), 2),
        "clickwise_overall_std": round(statistics.stdev(ovs), 2) if len(ovs) > 1 else 0.0,
        "actionable_mean": round(statistics.mean(m["actionable_click_acc"] for m in per_seed), 2),
        "false_refusal_mean": round(statistics.mean(m["actionable_false_refusal_rate"] for m in per_seed), 2),
        "missing_mean": round(statistics.mean(m["by_state"]["missing"]["acc"] for m in per_seed), 2),
        "blocked_mean": round(statistics.mean(m["by_state"]["blocked"]["acc"] for m in per_seed), 2),
        "disabled_mean": round(statistics.mean(m["by_state"]["disabled"]["acc"] for m in per_seed), 2),
        "avg_tokens_mean": round(statistics.mean(m["avg_tokens"] for m in per_seed), 1),
        "per_seed": per_seed,
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFINAL JUDGE SUMMARY:\n", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
