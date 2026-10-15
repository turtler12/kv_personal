"""Anchor-tail recompute sweep (manifold-20261015 Worker 1 arm 1): inference-time only.

For each m in --anchor-tails: bridge A's ctx cache for positions [0, L-m) and let B natively
recompute the last m context tokens on top of the mapped prefix before running the question.
This is exactly evaluate-benchmark's ctx split with ``--native-window m`` (kvt/evaluate_benchmark.py
`split_ctx_window` + `run_on_prefix` semantics): B's recompute tokens are the head of its tail.
m=0 is the plain ctx arm and must reproduce the champion baseline (correctness gate).

Each (benchmark, m) runs as its own `python -m kvt evaluate-benchmark` invocation so every point
gets its own run dir + result.json; results are also copied to --out-dir as
anchor-<prefill>-<decode>-<bench>-m<m>.json. Arms are cache-keyed by their label
(A->B(ctx+win<m>)@rc-<hash>), so points are resumable and never collide.

Usage (hannah convention: 72B sharded on cuda:0,1,2 via KVT_SHARD, driver on cuda:3):
    KVT_SHARD="q25-72B=cuda:0,1,2" python tools/anchor_eval.py \
        --prefill q25-7B --decode q25-72B --run-config sweeps/1015v_nu4.json \
        --benchmarks quality_d50q10 contractnli_d50q10 --anchor-tails 0 16 64 256 1024 \
        --examples 150 --device cuda:3 --out-dir ~/results/manifold-20261015
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/anchor_eval.py")
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True, help="typed RunConfig JSON (e.g. sweeps/1015v_nu4.json)")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--anchor-tails", type=int, nargs="+", default=[],
                    help="m values; m=0 = plain ctx baseline (gate)")
    ap.add_argument("--anchor-fracs", type=float, nargs="*", default=[],
                    help="fractional arms: per-document m=int(L*frac), clamped to L-1 "
                         "(0.5 = half the context, 1.0 = recompute everything = native-equivalent sanity)")
    ap.add_argument("--examples", type=int, default=150)
    ap.add_argument("--option-format", default="letters")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra evaluate-benchmark flags appended verbatim (e.g. --head-norm-stats f.json)")
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    arms: list[tuple[str, list[str]]] = (
        [(f"m{m}", ["--native-window", str(m)] if m else []) for m in a.anchor_tails]
        + [(f"f{f:g}", ["--native-window-frac", str(f)]) for f in a.anchor_fracs])
    if not arms:
        ap.error("need --anchor-tails and/or --anchor-fracs")
    for bench in a.benchmarks:
        for tag, win_flags in arms:
            dest = out_dir / f"anchor-{a.prefill}-{a.decode}-{bench}-{tag}.json"
            if dest.exists():
                print(f"[anchor] SKIP (exists) {dest}", flush=True)
                summary.append(json.loads(dest.read_text()))
                continue
            cmd = [sys.executable, "-m", "kvt", "--device", a.device, "--json", "evaluate-benchmark",
                   "--prefill", a.prefill, "--decode", a.decode, "--benchmarks", bench,
                   "--run-config", a.run_config, "--option-format", a.option_format,
                   "--transfer-split", "ctx", "--examples", str(a.examples), "--gpus", "1",
                   *win_flags, *a.extra]
            print(f"[anchor] RUN {bench} {tag}: {' '.join(cmd)}", flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
            minutes = (time.time() - t0) / 60
            if proc.returncode != 0:
                print(proc.stdout[-4000:], proc.stderr[-4000:], sep="\n", flush=True)
                print(f"[anchor] FAIL {bench} {tag} after {minutes:.1f} min", flush=True)
                return 1
            payload = None
            for line in reversed(proc.stdout.strip().splitlines()):
                if line.startswith("{"):  # --json prints the report as the last JSON line
                    payload = json.loads(line)
                    break
            if payload is None:
                print(proc.stdout[-4000:], flush=True)
                print(f"[anchor] FAIL {bench} {tag}: no JSON report in output", flush=True)
                return 1
            payload["anchor_tail"] = tag
            payload["wall_minutes"] = round(minutes, 2)
            dest.write_text(json.dumps(payload, sort_keys=True))
            print(f"[anchor] OK {bench} {tag} ({minutes:.1f} min) -> {dest}", flush=True)
            summary.append(payload)

    for payload in summary:
        for row in payload.get("rows", []):
            arms = {k: v for k, v in row.items() if k.startswith("A->B(ctx") and not k.endswith("_ci")}
            for arm, acc in arms.items():
                print(f"[anchor] {row['benchmark']} m={payload.get('anchor_tail')}: {arm} = {acc:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
