"""Capture B's native per-(layer, head, K/V) mean log-RMS over held-out FineWeb docs.

One-off stat capture for the per-head norm-matching arm (manifold-20261015 Worker 1 arm 3):
B natively prefills N held-out FineWeb documents (the run config's SELECTION docs -- disjoint
from the mapper's training docs, never eval benchmarks), `kvt.arm.head_log_rms_stats` computes
each layer/head/kind's mean log-RMS over all positions, and the per-doc stats are averaged
(every doc has the same length, so this is the pooled position mean). Saved as JSON for
`kvt evaluate-benchmark --head-norm-stats <file>`.

    KVT_SHARD="q25-72B=cuda:0,1,2" python tools/capture_headnorm.py \
        --model q25-72B --run-config sweeps/1015v_nu4.json --docs 16 --length 2048 \
        --out ~/results/manifold-20261015/headnorm-q25-72B-16x2048.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/capture_headnorm.py")
    ap.add_argument("--model", required=True, help="decode model B (registry name, e.g. q25-72B)")
    ap.add_argument("--run-config", required=True,
                    help="RunConfig JSON whose base calibration supplies the held-out (selection) docs")
    ap.add_argument("--docs", type=int, default=16)
    ap.add_argument("--length", type=int, default=2048, help="tokens per doc for the native prefill")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch

    from kvt import arm as arm_mod
    from kvt.calibration import select_calibration_tokens
    from kvt.registry import load_model, resolve
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    spec = rc.calibration_spec()
    bundle = load_model(a.model, device=a.device, dtype=a.dtype)
    model = bundle.model.eval()
    _train, selection = select_calibration_tokens(spec, bundle.tokenizer)
    if len(selection) < a.docs:
        raise SystemExit(f"only {len(selection)} selection docs in {a.run_config}; need {a.docs}")
    docs = [ids[: a.length] for ids in selection[: a.docs]]
    if any(len(ids) < a.length for ids in docs):
        raise SystemExit("a selection doc is shorter than --length; lower --length")

    per_layer_sums: dict[str, list[torch.Tensor]] = {}
    for index, ids in enumerate(docs):
        cache = arm_mod.native_prefix_cache(model, torch.tensor([ids], dtype=torch.long))
        stats = arm_mod.head_log_rms_stats(cache)
        for kind, layers in stats.items():
            acc = per_layer_sums.setdefault(kind, [torch.zeros(len(v)) for v in layers])
            for li, head_vals in enumerate(layers):
                acc[li] += torch.tensor(head_vals)
        del cache
        print(f"[headnorm] doc {index + 1}/{len(docs)} done", flush=True)

    stats_out = {kind: [(acc / len(docs)).tolist() for acc in layer_accs]
                 for kind, layer_accs in per_layer_sums.items()}
    pin = resolve(a.model)
    payload = {
        "model": a.model, "model_id": pin.model_id, "model_rev": pin.revision,
        "run_config": str(a.run_config), "run_hash": rc.run_hash(), "calib_key": spec.key(),
        "docs": a.docs, "length": a.length, "dtype": a.dtype,
        "doc_source": "run-config selection (held-out) docs, truncated",
        "stat": "mean over docs and positions of log RMS per (layer, head, kind)",
        "stats": stats_out,
    }
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, sort_keys=True))
    print(f"[headnorm] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
