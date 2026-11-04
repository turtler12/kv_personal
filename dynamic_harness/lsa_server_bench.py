#!/usr/bin/env python3
"""TTFT + needle check against a running sglang server (LSA or dense arm).

Builds a haystack prompt of repeated prose with ONE needle sentence planted at
a configurable depth, asks for the needle, measures server-reported latency and
first-token time via streaming, and checks the needle value appears.

  python3 lsa_server_bench.py --port 30100 --contexts 32768 65536 131072 --arm lsa
"""
import argparse
import json
import time
import urllib.request

FILLER = (
    "The committee reviewed the quarterly procurement schedule and noted that the "
    "maintenance backlog had been reduced by a modest margin across all regional offices. "
)
NEEDLE = "The secret launch code for project Nightjar is 7-4-9-2-6. "
QUESTION = "\n\nWhat is the secret launch code for project Nightjar? Answer with just the digits.\nAnswer:"


def build_prompt(target_chars: int, depth: float) -> str:
    n = max(1, target_chars // len(FILLER))
    pos = int(n * depth)
    parts = [FILLER] * n
    parts.insert(pos, NEEDLE)
    return "".join(parts) + QUESTION


def run(port: int, prompt: str, max_tokens: int = 24) -> dict:
    body = json.dumps({
        "model": "m", "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0, "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    text = []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            if first is None:
                first = time.perf_counter()
            try:
                chunk = json.loads(line[5:])
                text.append(chunk["choices"][0].get("text", ""))
            except Exception:
                pass
    total = time.perf_counter() - t0
    out = "".join(text)
    return {"ttft_s": (first - t0) if first else None, "total_s": total,
            "output": out, "needle_found": "74926" in out.replace("-", "").replace(" ", "")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30100)
    ap.add_argument("--contexts", type=int, nargs="+", default=[32768, 65536, 131072])
    ap.add_argument("--chars-per-token", type=float, default=4.6)
    ap.add_argument("--depths", type=float, nargs="+", default=[0.25, 0.75])
    ap.add_argument("--arm", default="lsa")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for ctx in args.contexts:
        for depth in args.depths:
            prompt = build_prompt(int(ctx * args.chars_per_token), depth)
            r = run(args.port, prompt)
            r.update(context_target=ctx, depth=depth, arm=args.arm)
            rows.append(r)
            print(f"[{args.arm}] ctx~{ctx:>7,} depth={depth:.2f} "
                  f"ttft={r['ttft_s']:.2f}s total={r['total_s']:.2f}s "
                  f"needle={'OK' if r['needle_found'] else 'MISS'} out={r['output'][:40]!r}",
                  flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
