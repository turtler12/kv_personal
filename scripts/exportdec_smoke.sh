#!/bin/bash
# GPU smoke of exported prefixes (docs/RUN.md "Exported prefixes"), on the b300 from a checkout of this branch, once no
# other runner uses its GPUs:
#   bash scripts/exportdec_smoke.sh [live hot root, default /root/kvt] [scratch hot root, default /root/kvt-xd]
# The scratch root links the live root's inputs (data, maps, weights, venv, ...) and gets its own results, runs,
# ledger and durable dir, so configs/pipelines/exportdec-smoke.toml re-decodes items whose live-path rows (same keys)
# sit under the live root. The runner stops glm5.3-b300, starts glm4.7-flash-b300 for the export, swaps back for the
# decode (each switch's seconds: server_switched events). Then: rows / scores / finish states vs the live rows, and
# glm5.3-b300's external_prefix_cache_hits_total. Leaves glm5.3-b300 up and the scratch root in place.
set -euo pipefail
LIVE=${1:-/root/kvt}; XD=${2:-/root/kvt-xd}
cd "$(dirname "$0")/.."
mkdir -p "$XD/_hot" "$XD/durable"
for e in data heads maps policy stats tokcache; do
  if [ -e "$LIVE/$e" ] && [ ! -e "$XD/$e" ]; then ln -s "$LIVE/$e" "$XD/$e"; fi
done
for e in weights venv cache hf tokcache triton inductor nv scorer_envs setup teacher; do
  if [ -e "$LIVE/_hot/$e" ] && [ ! -e "$XD/_hot/$e" ]; then ln -s "$LIVE/_hot/$e" "$XD/_hot/$e"; fi
done
export KVT_HOT=$XD KVT_DURABLE=$XD/durable
source scripts/env.sh >/dev/null
P=configs/pipelines/exportdec-smoke.toml
python -m kvt run "$P" --plan --no-restore | grep -E "export|eval |EXPORTED|error" || true
python -m kvt run "$P" --no-restore
echo "--- server switches"
grep -h '"server_switched\|"server_failed' "$XD"/runs/exportdec-smoke/events.*.jsonl | tail -8 || true
echo "--- exported vs live rows (same keys)"
python - "$LIVE" "$XD" <<'PY'
import sys
from pathlib import Path

from kvt.analysis.results import read_result, read_scores, score_path
from kvt.scoring.base import score_file_name

live, xd = Path(sys.argv[1]), Path(sys.argv[2])
base = xd / "results" / "docmath@on" / "mapped" / "glm4.7-flash__glm5.3"
scorer = score_file_name("docmath")
bad = 0


def val(r):
    return float(r.get("score", r.get("correct")) or 0)


for res in sorted(base.glob("*.jsonl")):
    ref = live / res.relative_to(xd)
    if not ref.is_file():
        print(f"{res.name}: no live-path result with this key under {live}")
        bad = 1
        continue
    a, b = read_result(res)[1], read_result(ref)[1]
    sa, sb = read_scores(score_path(res, scorer))[1], read_scores(score_path(ref, scorer))[1]
    common = sorted(set(a) & set(b))
    print(f"{res.name}: {len(a)} exported rows, {len(common)} with a live row of the same key")
    for f in ("stop", "length", "error"):
        print(f"  finish {f}: exported {sum(a[k].finish == f for k in common)}, "
              f"live {sum(b[k].finish == f for k in common)}")
    both = [k for k in common if k in sa and k in sb]
    if both:
        print(f"  score exported {sum(val(sa[k]) for k in both) / len(both):.3f}, live "
              f"{sum(val(sb[k]) for k in both) / len(both):.3f} over {len(both)} rows "
              f"({sum(val(sa[k]) == val(sb[k]) for k in both)} equal)")
    bad |= len(common) < len(a) or not a
sys.exit(int(bad))
PY
echo "--- injection counter"
PORT=$(python -c "from kvt.config.load import load_vllm_servers as l; print(l()['glm5.3-b300'].port)")
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:external_prefix_cache_hits_total' \
  || { echo "no injected tokens on glm5.3-b300"; exit 1; }
