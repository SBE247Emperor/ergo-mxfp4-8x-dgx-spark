#!/usr/bin/env python3
"""
bench_structured_batch.py — High-concurrency (C8/C12) structured JSON batch
reliability and throughput benchmark for Amazon Ergo MXFP4 on 8x DGX Spark.
Zero external dependencies (Python stdlib only).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

PROMPTS: List[str] = [
    (
        "Return ONLY valid JSON with keys: task, steps (list of 3 short strings), "
        "code (a 15-line Python binary search function with edge-case checks), "
        "and complexity (string). No markdown fences."
    ),
    (
        "Return ONLY valid JSON with keys: topic, summary (80 words), key_metrics (list of 4 strings), "
        "and failure_mode (string) explaining RoCEv2 PFC pause-frame deadlock prevention. No markdown fences."
    ),
    (
        "Return ONLY valid JSON with keys: query_goal, sql (valid PostgreSQL CTE query computing "
        "7-day rolling averages per group_id), and index_recommendation (string). No markdown fences."
    ),
    (
        "Return ONLY valid JSON with keys: algorithm, invariants (list of 3 strings), "
        "time_complexity (string), and space_complexity (string) for an O(1) LRU cache. No markdown fences."
    ),
]


def repetition_ratio(text: str) -> float:
    toks = re.findall(r"\S+", text)
    if len(toks) < 20:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - (len(set(grams)) / len(grams))


def valid_json_dict(text: str) -> bool:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return isinstance(obj, dict) and len(obj) >= 3
    except Exception:
        return False


def call_one(url: str, model: str, prompt: str, max_tokens: int, thinking_off: bool, timeout: int) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": max_tokens,
        "temperature": 0.2,
    }
    if thinking_off:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = body["choices"][0]
    content = ch["message"].get("content") or ""
    toks = int((body.get("usage") or {}).get("completion_tokens", 0))
    return {
        "elapsed_s": round(dt, 3),
        "tokens": toks,
        "tps": round(toks / max(dt, 1e-6), 2),
        "finish_reason": ch.get("finish_reason"),
        "json_valid": valid_json_dict(content),
        "rep_ratio": round(repetition_ratio(content), 4),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C8/C12 structured JSON batch benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8399/v1/chat/completions")
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--concurrencies", default="8,12")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--thinking-off", action="store_true")
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args(argv)

    batches = []
    for c in [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            futs = [pool.submit(call_one, args.url, args.model, PROMPTS[i % len(PROMPTS)], args.max_tokens, args.thinking_off, args.timeout) for i in range(c)]
            rows = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot = sum(r["tokens"] for r in rows)
        agg = tot / max(wall, 1e-6)
        batches.append({
            "concurrency": c,
            "thinking_off": args.thinking_off,
            "wall_s": round(wall, 3),
            "total_tokens": tot,
            "agg_tps": round(agg, 2),
            "est_m_tok_per_day": round((agg * 86400) / 1e6, 2),
            "json_valid": f"{sum(1 for r in rows if r['json_valid'])}/{c}",
            "clean_stop": f"{sum(1 for r in rows if r['finish_reason'] == 'stop')}/{c}",
            "max_rep_ratio": max(r["rep_ratio"] for r in rows),
        })
    print(json.dumps({"batches": batches}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
