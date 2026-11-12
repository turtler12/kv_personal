#!/usr/bin/env python3
import json, math, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = Path(os.environ.get('GLM_ZEBRA_MANIFEST', ROOT / 'zebra-manifest.jsonl'))

for required in (
    MANIFEST,
    ROOT / 'zebra-mapped.scores.jsonl',
    ROOT / 'zebra-source.scores.jsonl',
    ROOT / 'longreason-source.scores.jsonl',
    ROOT / 'docmath-source.scores.jsonl',
):
    if not required.exists():
        raise SystemExit(f'Required GLM input does not exist: {required}')


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row.get("score"), (int, float)) and row.get("id"):
            rows.append(row)
    return rows


def wilson(correct, n, z=1.959963984540054):
    if not n:
        return [None, None]
    p = correct / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt((p*(1-p) + z*z/(4*n))/n)/den
    return [center-half, center+half]


def summarize(rows):
    correct = sum(float(r["score"]) > 0.5 for r in rows)
    n = len(rows)
    return {"n": n, "correct": correct, "accuracy": correct/n if n else None, "wilson95": wilson(correct, n)}


def exact_mcnemar(wins, losses):
    d = wins + losses
    if d == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(d, i) for i in range(k+1)) / (2**d)
    return min(1.0, 2*tail)

mapped = load(ROOT / "zebra-mapped.scores.jsonl")
source = load(ROOT / "zebra-source.scores.jsonl")
manifest_rows = []
for line in MANIFEST.read_text().splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if row.get("eval_id") == "zebralogic_r@on":
        manifest_rows.append(row)
bucket_by_id = {r["item_id"]: r["bucket"] for r in manifest_rows}
manifest_ids = set(bucket_by_id)
source_by_id = {r["id"]: r for r in source}
pairs = [(m, source_by_id[m["id"]]) for m in mapped if m["id"] in source_by_id]
wins = sum(m["score"] > 0.5 and s["score"] <= 0.5 for m, s in pairs)
losses = sum(m["score"] <= 0.5 and s["score"] > 0.5 for m, s in pairs)
both = sum(m["score"] > 0.5 and s["score"] > 0.5 for m, s in pairs)
neither = len(pairs)-wins-losses-both

by_bucket = {}
for bucket in ("small", "medium", "large", "xlarge"):
    mapped_bucket = [r for r in mapped if bucket_by_id.get(r["id"]) == bucket]
    source_bucket = [r for r in source if bucket_by_id.get(r["id"]) == bucket]
    bucket_pairs = [(m, source_by_id[m["id"]]) for m in mapped_bucket if m["id"] in source_by_id]
    bw = sum(m["score"] > 0.5 and s["score"] <= 0.5 for m, s in bucket_pairs)
    bl = sum(m["score"] <= 0.5 and s["score"] > 0.5 for m, s in bucket_pairs)
    by_bucket[bucket] = {
        "mapped": summarize(mapped_bucket),
        "source": summarize(source_bucket),
        "paired_n": len(bucket_pairs),
        "mapped_wins": bw,
        "mapped_losses": bl,
        "exact_mcnemar_p_two_sided": exact_mcnemar(bw, bl),
    }

out = {
    "generated_at": "2026-11-11T23:12:00Z",
    "glm_zebralogic": {
        "mapped": summarize(mapped),
        "source": summarize(source),
        "missing_mapped_ids": sorted(manifest_ids - {r["id"] for r in mapped}),
        "by_bucket": by_bucket,
        "paired": {
            "n": len(pairs), "mapped_wins": wins, "mapped_losses": losses,
            "both_correct": both, "neither_correct": neither,
            "exact_mcnemar_p_two_sided": exact_mcnemar(wins, losses),
        },
    },
    "glm_source_progress": {
        "longreason": summarize(load(ROOT / "longreason-source.scores.jsonl")),
        "docmath": summarize(load(ROOT / "docmath-source.scores.jsonl")),
    },
}
(ROOT / "fresh_metrics.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(json.dumps(out, indent=2, sort_keys=True))
