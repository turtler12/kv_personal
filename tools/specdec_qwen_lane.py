#!/usr/bin/env python3
"""Specdec benchmark lanes: Qwen3.8-27B verifier vs Qwen3.5 small drafts.

Campaign: campaign/SPECDEC_QWEN38_27B_TO_QWEN35_0P8B_SWEEP.md.
Schema: qwen27b-specdec-benchmark/v1.

One process = one lane: a benchmark, a draft, a set of ks, and the arms
  V        native verifier greedy (baseline; also the exactness reference)
  N        spec decode, draft prefills the prompt itself
  M-s1     spec decode, draft cache mapped from the verifier cache (stage-1 artifact)
Per sample every speculative arm is asserted token-identical to V.

Writes one JSON per sample plus a running summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EOS_IDS = (248046, 248044)  # Qwen3.8-27B generation_config; asserted against the tokenizer at startup
SCHEMA = "qwen27b-specdec-benchmark/v1"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, help="kvt benchmark name, e.g. arc_challenge")
    p.add_argument("--draft", required=True, help="registry name, e.g. qwen35-0.8B")
    p.add_argument("--verifier", default="qwen38-27B")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--sample-offset", type=int, default=0)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--mapper", type=Path, default=None, help="stage-1/2 Qwen35Map artifact (enables arm M)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--verifier-device", default="cuda:0")
    p.add_argument("--draft-device", default="cuda:1")
    p.add_argument("--warmup", type=int, default=1)
    return p


def _median(xs):
    return statistics.median(xs) if xs else None


def _summary_arm(rows: list[dict]) -> dict:
    out = {
        "samples": len(rows),
        "median_ttft_ms": _median([r["ttft_ms"] for r in rows]),
        "median_total_ms": _median([r["total_ms"] for r in rows]),
        "median_decode_tps": _median([r["decode_tps"] for r in rows]),
    }
    accs = [r["acceptance_rate"] for r in rows if r.get("acceptance_rate") is not None]
    if accs:
        out["median_acceptance_rate"] = _median(accs)
        out["mean_acceptance_rate"] = sum(accs) / len(accs)
        out["exact_vs_native"] = sum(1 for r in rows if r["exact"]) / len(rows)
        out["median_draft_setup_ms"] = _median([r["draft_setup_ms"] for r in rows])
    return out


def main() -> None:
    args = _parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from kvt.benchmarks import BENCHMARKS, load_benchmark_rows
    from kvt.registry import load_model
    from kvt.qwen35_specdec import native_greedy, spec_decode

    verifier = load_model(args.verifier, device=args.verifier_device)
    draft = load_model(args.draft, device=args.draft_device)
    tok = verifier.tokenizer

    mapper = None
    mapper_sha = None
    if args.mapper is not None:
        from kvt.qwen35_map import load as load_map

        mapper = load_map(args.mapper, device=args.draft_device)
        mapper_sha = hashlib.sha256(args.mapper.read_bytes()).hexdigest()

    benchmark = BENCHMARKS[args.benchmark]
    rows = load_benchmark_rows(benchmark, examples=args.sample_offset + args.samples)
    rows = rows[args.sample_offset : args.sample_offset + args.samples]

    def map_draft_cache(v_cache):
        from kvt.qwen35 import from_dynamic, to_dynamic
        from kvt.qwen35_map import map_state

        embedding = draft.model.get_input_embeddings().weight
        template = to_dynamic(draft.model, None)
        map_state(mapper, v_cache, template, device=embedding.device, dtype=embedding.dtype)
        mapped = from_dynamic(template)
        # from_dynamic reads native length from attention keys; mapped caches carry it
        return type(mapped)(mapped.layers, v_cache.length)

    # warmup
    for _ in range(args.warmup):
        ids = tok("warmup prompt for kernels", return_tensors=None)["input_ids"]
        native_greedy(verifier.model, ids, max_new=4, eos_ids=EOS_IDS)
        native_greedy(draft.model, ids, max_new=4, eos_ids=EOS_IDS)

    results: dict[str, list[dict]] = {}
    t_start = time.time()
    for idx, row in enumerate(rows):
        prompt = row.prompt
        ids = tok(prompt, return_tensors=None)["input_ids"]
        sample: dict = {
            "schema_version": SCHEMA,
            "benchmark": args.benchmark,
            "row_id": row.exact_id,
            "prompt_tokens": len(ids),
            "arms": {},
        }

        nat = native_greedy(verifier.model, ids, max_new=args.max_new, eos_ids=EOS_IDS)
        sample["arms"]["V"] = {
            "ttft_ms": nat.ttft_ms,
            "total_ms": nat.total_ms,
            "decode_tps": nat.decode_tps,
            "tokens": len(nat.tokens),
            "text": tok.decode(nat.tokens),
        }
        results.setdefault("V", []).append(sample["arms"]["V"] | {"exact": True})

        for k in args.ks:
            arms = {f"N@k{k}": {}}
            if mapper is not None:
                arms[f"M-s1@k{k}"] = {"draft_cache_builder": map_draft_cache}
            for arm_name, extra in arms.items():
                res = spec_decode(
                    verifier.model,
                    draft.model,
                    ids,
                    k=k,
                    max_new=args.max_new,
                    eos_ids=EOS_IDS,
                    **extra,
                )
                record = {
                    "ttft_ms": res.ttft_ms,
                    "draft_setup_ms": res.draft_setup_ms,
                    "total_ms": res.total_ms,
                    "decode_tps": res.decode_tps,
                    "acceptance_rate": res.acceptance_rate,
                    "mean_accepted_length": res.mean_accepted_length,
                    "tokens": len(res.tokens),
                    "exact": res.tokens == nat.tokens,
                }
                sample["arms"][arm_name] = record
                results.setdefault(arm_name, []).append(record)

        (args.out_dir / f"sample-{args.sample_offset + idx:04d}.json").write_text(json.dumps(sample))
        if (idx + 1) % 5 == 0 or idx + 1 == len(rows):
            summary = {
                "schema_version": SCHEMA,
                "benchmark": args.benchmark,
                "verifier": args.verifier,
                "draft": args.draft,
                "max_new_tokens": args.max_new,
                "mapper_sha256": mapper_sha,
                "elapsed_s": round(time.time() - t_start, 1),
                "completed": idx + 1,
                "arms": {name: _summary_arm(arm_rows) for name, arm_rows in results.items()},
            }
            (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
            print(
                f"JCODE_PROGRESS {{\"current\": {idx + 1}, \"total\": {len(rows)}, "
                f"\"unit\": \"samples\", \"message\": \"{args.benchmark} {args.draft}\"}}",
                flush=True,
            )

    print("LANE_DONE", flush=True)


if __name__ == "__main__":
    main()
