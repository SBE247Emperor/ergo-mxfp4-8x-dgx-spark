#!/usr/bin/env python3
"""Stdlib-only Golden-Set C1 + grouped C4 smoke probe & DSpark metrics readout for Amazon Ergo."""
import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request


def call_one(url: str, model: str, prompt: str, max_tok: int = 4096, timeout: int = 180) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": max_tok,
        "temperature": 1.0,
        "top_p": 0.99,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    msg = data["choices"][0]["message"]
    return {
        "toks": toks,
        "elapsed_s": round(dt, 2),
        "tps": round(toks / max(dt, 1e-6), 2),
        "finish": data["choices"][0].get("finish_reason"),
        "content": (msg.get("content") or "").strip(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8399")
    ap.add_argument("--model", default="ergo")
    args = ap.parse_args()

    c1 = call_one(
        args.url,
        args.model,
        "Write a single-line Python expression that returns the sum of squares of all prime numbers below 20, then state the exact integer value.",
        max_tok=8192,
    )
    golden_ok = "1027" in c1["content"]

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        c4 = list(pool.map(
            lambda _: call_one(args.url, args.model, "Return only the integer sum of 19 + 23.", max_tok=2048),
            range(4),
        ))
    c4_wall = time.perf_counter() - t0
    c4_toks = sum(x["toks"] for x in c4)

    spec = {}
    try:
        raw = urllib.request.urlopen(f"{args.url.rstrip('/')}/metrics", timeout=10).read().decode("utf-8")
        for line in raw.splitlines():
            if line.startswith("vllm:spec_decode_num_drafts_total"):
                spec["drafts"] = float(line.split()[-1])
            elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
                spec["accepted"] = float(line.split()[-1])
        if spec.get("drafts"):
            spec["mean_accepted_len"] = round(1.0 + spec["accepted"] / spec["drafts"], 2)
    except Exception:
        pass

    print(json.dumps({
        "golden_1027_ok": golden_ok,
        "c1_tps": c1["tps"],
        "c1_toks": c1["toks"],
        "c4_agg_tps": round(c4_toks / max(c4_wall, 1e-6), 2),
        "c4_per_req_tps": [x["tps"] for x in c4],
        "dspark_metrics": spec,
    }, indent=2))
    return 0 if golden_ok else 1


if __name__ == "__main__":
    sys.exit(main())
