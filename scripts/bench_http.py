#!/usr/bin/env python3
"""Benchmark C1 and C4 /v1/chat/completions throughput on Ergo-1.1T-EXL3."""
import argparse
import concurrent.futures
import json
import time
import urllib.request


def run_req(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    dt = time.perf_counter() - t0
    usage = data.get("usage", {})
    ch = data["choices"][0]
    ct = usage.get("completion_tokens", 0)
    pt = usage.get("prompt_tokens", 0)
    return {
        "dt": dt,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "e2e_tps": ct / dt if dt > 0 else 0.0,
        "finish_reason": ch.get("finish_reason"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1/chat/completions")
    ap.add_argument("--model", default="Ergo-1.1T-EXL3")
    args = ap.parse_args()

    print("=== C1 Math + Code (128 tok) ===")
    r1 = run_req(
        args.url, args.model,
        "What is 17 * 23? Then write a clean 5-line Python function to check if a number is prime.",
        128,
    )
    print(json.dumps(r1, indent=2))

    print("=== C1 Coding (256 tok) ===")
    r2 = run_req(
        args.url, args.model,
        "Write a complete Python implementation of merge sort with type annotations and a brief docstring.",
        256,
    )
    print(json.dumps(r2, indent=2))

    print("=== C4 Concurrent (4 x 128 tok) ===")
    prompts = [
        "Write a Python function to compute the nth Fibonacci number iteratively.",
        "Write a Python function to reverse a singly linked list in-place.",
        "Write a Python function to binary search a sorted list.",
        "Write a Python function to check if a string is a valid palindrome.",
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        res = [f.result() for f in [ex.submit(run_req, args.url, args.model, p, 128) for p in prompts]]
    wall = time.perf_counter() - t0
    tot = sum(x["completion_tokens"] for x in res)
    print(f"C4 wall={wall:.2f}s, total_tokens={tot}, aggregate={tot/wall:.2f} tok/s ({tot/wall/4:.2f}/stream)")
    for i, x in enumerate(res):
        print(f"  stream {i}: ct={x['completion_tokens']} dt={x['dt']:.2f}s e2e_tps={x['e2e_tps']:.2f}")


if __name__ == "__main__":
    main()
