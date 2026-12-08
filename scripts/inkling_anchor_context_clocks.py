"""Join original-input anchor-v2 and standalone stock timings by context length."""

import argparse
import json
from pathlib import Path
from statistics import median


def clocks(root):
    stock_files = list((root / "stock-small").rglob("summary.json"))
    if len(stock_files) != 1:
        raise ValueError("require one stock timing panel")
    stock = {r["uid"]: r for r in json.loads(stock_files[0].read_text())["rows"]}
    matched = []
    for path in (root / "profiles").glob("*/measurements/*.json"):
        r = json.loads(path.read_text())
        if not isinstance(r, dict) or r.get("arm") != "routed" or "client_ttft_ms" not in r:
            continue
        s = stock[r["uid"]]
        if not s["engine_prefill_verified"] or r["original_input_ids_sha256"] != s["original_input_ids_sha256"]:
            raise ValueError("stock engine clock or original IDs unverified")
        matched.append(
            dict(
                uid=s["uid"],
                tokens=s["actual_prompt_tokens"],
                route=r["route"]["route"],
                stock_engine_ms=s["engine_prefill_ms"],
                stock_client_ms=s["client_ttft_ms"],
                service_to_logits_ms=r["prefill_to_logits_ms"],
                service_client_ms=r["client_ttft_ms"],
            )
        )
    if len(matched) != 64 or {r["uid"] for r in matched} != set(stock):
        raise ValueError("require the complete paired development panel")
    bins = []
    lower = 0
    for upper in (1024, 4096, 8192, 16384, 32768):
        cases = [r for r in matched if lower < r["tokens"] <= upper]
        if cases:
            bins.append(
                dict(
                    min_exclusive=lower,
                    max_inclusive=upper,
                    n=len(cases),
                    genuine_transfers=sum(r["route"] == "transfer" for r in cases),
                    median_ms={k: median(r[k] for r in cases) for k in cases[0] if k.endswith("_ms")},
                    stock_over_service_client=sum(r["stock_client_ms"] for r in cases)
                    / sum(r["service_client_ms"] for r in cases),
                )
            )
        lower = upper
    if sum(b["n"] for b in bins) != len(matched):
        raise ValueError("observed prompt outside the specified bins")
    return dict(
        scope="same-host cold-prompt mixed development64; one trial per original input",
        stock_engine="stock server engine prefill",
        service_to_logits="end-to-end prefill to synchronized logits",
        speedup="ratio of total client times in the bin",
        bins=bins,
        cases=sorted(matched, key=lambda r: r["tokens"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(clocks(args.root), indent=2))
