"""Regenerate the policy-store turns of a natural-policy chat stage 2 (e.g. G2n8's 8B turns) when the store files are
lost: the SAME code path the fit runs (kvt.distill.mixed_thinking_turns -> policy_continuations: same prompts / rows /
order, per-row seeded streams item_seed(0, str(i)), same sampling, stop ids and cap), so the files land under the keys
the fit (and tools/truncate_policy_store.py) look up.

GPU sampling is NOT bitwise reproducible (batch layout / kernels): a regenerated store is a fresh draw from the same
streams and distribution, not a copy of the lost one. Declare that wherever it is used.

    KVT_POLICY_STORE=/root/bs/policy_cont python tools/regen_policy_store.py --rc G2n8.json --prefill 1.7B \\
        --sampler 8B [--write]

--prefill = the model whose tokenizer draws the prompts (the fit's source model; Qwen3 tokenizers are identical);
--sampler = the model that samples (the fit's decode model, or its DistillConfig.teacher). Without --write: dry run
(store paths, present / missing)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    from truncate_policy_store import fit_inputs

    from kvt.distill import mixed_thinking_turns, natural_policy_stats
    from kvt.registry import load_model, load_tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True, help="run config JSON of the natural-policy stage 2 (e.g. G2n8)")
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--sampler", default="8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    print(f"KVT_POLICY_STORE={os.environ.get('KVT_POLICY_STORE')} KVT_POLICY_SLOTS={os.environ.get('KVT_POLICY_SLOTS')}")
    tok = load_tokenizer(a.prefill)
    fi = fit_inputs(a.rc, a.prefill, a.sampler, tok)
    print(f"{a.rc}: {fi['n_train']} train + {fi['n_heldout']} held-out rows, continuation "
          f"{fi['d'].continuation_len}")
    for r in fi["reqs"]:
        print(f"  thinking={r['flag']}: {len(r['idx'])} rows cap {r['cap']} sampling {r['sampling']} -> {r['path']} "
              f"({'present' if r['path'].exists() else 'missing'})")
    if not a.write:
        return 0
    model = load_model(a.sampler, device=a.device, dtype="bfloat16").model
    tails, pol = mixed_thinking_turns(model, a.sampler, tok, fi["prompts"], fi["thinking"], fi["d"].continuation_len)
    assert tails == fi["tails"]
    stop = fi["reqs"][0]["stop_ids"]
    for r in fi["reqs"]:
        print(f"  thinking={r['flag']}: {natural_policy_stats([pol[i] for i in r['idx']], r['cap'], stop)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
