#!/usr/bin/env python3
"""
bench_parity.py — Decode throughput and teacher-forced single-step KL / argmax Top-1
parity benchmark for Amazon Ergo MXFP4 on 8x DGX Spark.
Zero external dependencies (Python stdlib only).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_SEQS: Dict[str, str] = {
    "code_lru": (
        "def lru_get(cache, key):\n"
        "    if key not in cache:\n"
        "        return -1\n"
        "    node = cache[key]\n"
        "    move_to_front(node)\n"
        "    return node.value\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.cap = capacity\n"
        "        self.map = {}\n"
    ),
    "math_primes": (
        "To compute the sum of squares of all prime numbers below 20, list the primes: "
        "2, 3, 5, 7, 11, 13, 17, 19. Their squares are 4, 9, 25, 49, 121, 169, 289, 361. "
        "Summing them gives 4+9+25+49+121+169+289+361 = 1027."
    ),
    "json_struct": (
        '{"task": "binary_search", "reasoning_steps": ["Initialize lo=0 and hi=len(arr)-1", '
        '"Compute mid = lo + (hi - lo) // 2", "Narrow bounds until found or lo > hi"], '
        '"complexity": "O(log n)"}'
    ),
    "roce_prose": (
        "In an 8-node tensor-parallel LLM cluster over dual-port 200G RoCEv2, single-token decode "
        "executes 128 small all-reduce collectives per forward pass. Priority Flow Control prevents "
        "packet drops on lossless priority 3 while ECN marks packets before pause frames trigger "
        "head-of-line blocking."
    ),
}


def post_json(url: str, payload: Dict[str, Any], timeout: int = 180) -> Tuple[Dict[str, Any], float]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8")), time.perf_counter() - t0


def teacher_forced_logprobs(chat_url: str, model: str, text: str, timeout: int = 120) -> List[Dict[str, Any]]:
    comp_url = chat_url.replace("/v1/chat/completions", "/v1/completions")
    resp, _ = post_json(
        comp_url,
        {"model": model, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 5, "temperature": 0.0},
        timeout=timeout,
    )
    lp = resp["choices"][0].get("logprobs") or {}
    tokens = lp.get("tokens") or []
    tok_lps = lp.get("token_logprobs") or []
    top_lps = lp.get("top_logprobs") or []
    out: List[Dict[str, Any]] = []
    for i, tok in enumerate(tokens):
        if i == 0 or tok_lps[i] is None:
            continue
        top = top_lps[i] if i < len(top_lps) and isinstance(top_lps[i], dict) else {tok: float(tok_lps[i])}
        out.append({"token": tok, "logprob": float(tok_lps[i]), "top": {k: float(v) for k, v in top.items()}})
    return out


def compute_tf_kl_and_argmax(
    ref_steps: List[Dict[str, Any]],
    cand_steps: List[Dict[str, Any]],
) -> Tuple[float, float, int]:
    n = min(len(ref_steps), len(cand_steps))
    if n == 0:
        return float("nan"), 0.0, 0
    eps = 1e-12
    kl_sum = 0.0
    argmax_hits = 0
    for i in range(n):
        r_top = ref_steps[i]["top"]
        c_top = cand_steps[i]["top"]
        if max(r_top, key=r_top.get) == max(c_top, key=c_top.get):
            argmax_hits += 1
        keys = set(r_top.keys()) | set(c_top.keys())
        r_probs = {k: math.exp(r_top.get(k, -20.0)) for k in keys}
        c_probs = {k: math.exp(c_top.get(k, -20.0)) for k in keys}
        r_z = sum(r_probs.values()) + eps
        c_z = sum(c_probs.values()) + eps
        step_kl = 0.0
        for k in keys:
            p = max(r_probs[k] / r_z, eps)
            q = max(c_probs[k] / c_z, eps)
            step_kl += p * math.log(p / q)
        kl_sum += max(0.0, step_kl)
    return kl_sum / n, argmax_hits / n, n


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Teacher-forced KL & argmax Top-1 parity benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8399/v1/chat/completions")
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--save-ref", type=Path, default=None)
    ap.add_argument("--compare-ref", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args(argv)

    if args.save_ref is not None:
        out = {}
        for k, txt in DEFAULT_SEQS.items():
            out[k] = {"text": txt, "steps": teacher_forced_logprobs(args.url, args.model, txt, args.timeout)}
        args.save_ref.parent.mkdir(parents=True, exist_ok=True)
        args.save_ref.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({"saved_ref": str(args.save_ref), "counts": {k: len(v["steps"]) for k, v in out.items()}}, indent=2))
        return 0

    if args.compare_ref is not None:
        ref = json.loads(args.compare_ref.read_text(encoding="utf-8"))
        per_seq: Dict[str, Any] = {}
        kls, ams = [], []
        for k, v in ref.items():
            cand = teacher_forced_logprobs(args.url, args.model, v["text"], args.timeout)
            kl, am, n = compute_tf_kl_and_argmax(v["steps"], cand)
            per_seq[k] = {"tf_kl_nats": round(kl, 6), "argmax_top1": round(am, 4), "tokens": n}
            kls.append(kl)
            ams.append(am)
        print(json.dumps({
            "mean_tf_kl_nats": round(sum(kls) / len(kls), 6),
            "mean_argmax_top1": round(sum(ams) / len(ams), 4),
            "per_seq": per_seq,
        }, indent=2))
        return 0

    ap.error("Specify --save-ref or --compare-ref")
    return 2


if __name__ == "__main__":
    sys.exit(main())
