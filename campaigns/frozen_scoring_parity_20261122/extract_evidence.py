#!/usr/bin/env python3
"""Deterministically extract publication evidence from frozen-parity KVT artifacts.

The extractor reads KVT result RowLogs under ``results/``, joins score RowLogs by
``(item id, pass, text_sha)``, applies KVT's first/retry merge rule, and refuses
ambiguous or mismatched artifacts. It never mutates run state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kvt.analysis.results import merge_retry, read_result, read_scores
from kvt.config.load import load_evals, load_globals
from kvt.evals.benches import bench
from kvt.evals.protocol import eval_items
from kvt.scoring.base import score_file_name
from kvt.scoring.common import text_sha

FORMAT = "qwen38-frozen-parity-evidence-v1"
MAP_ARMS = (
    "map:sup1k_s2_tok",
    "map:task_deveval_qwen38_frozen",
    "map:task_bcb_t1024_qwen38_frozen",
)
NATIVE_ARM = "native:receiver"
NATIVE_RESULT_ARM = "native:qwen3.8-27b"
RECEIVER_HF_ID = "Qwen/Qwen3.8-27B"
ARMS = (*MAP_ARMS, NATIVE_ARM)
EVAL_VIEWS = {"parity_math200@off": "parity_math500@off"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_files(base: Path) -> list[Path]:
    return [base, *sorted(base.parent.glob(f"{base.stem}.shard*.jsonl"))]


def _artifact_inventory(base: Path, root: Path) -> list[dict[str, str | int]]:
    return [
        {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in _artifact_files(base)
    ]


def artifact_eval_id(eval_id: str) -> str:
    """Return the executable result population that backs a locked evaluation view."""
    return EVAL_VIEWS.get(eval_id, eval_id)


def canonical_arm(header: Mapping[str, Any]) -> str | None:
    """Normalize the receiver's concrete KVT native label to the campaign's logical arm label."""
    label = str(header.get("arm_label", ""))
    if label in MAP_ARMS:
        return label
    if label != NATIVE_RESULT_ARM:
        return None
    arm = header.get("arm")
    model = arm.get("model") if isinstance(arm, Mapping) else None
    if not isinstance(arm, Mapping) or arm.get("kind") != "native" \
            or not isinstance(model, Mapping) or model.get("hf_id") != RECEIVER_HF_ID:
        raise ValueError(f"invalid receiver-native artifact header: {header}")
    return NATIVE_ARM


def discover(root: Path, eval_ids: Sequence[str]) -> dict[tuple[str, str], Path]:
    """Find exactly one base result per requested (eval, frozen arm), by validated headers."""
    wanted = set(eval_ids)
    found: dict[tuple[str, str], Path] = {}
    for path in sorted((root / "results").glob("**/*.jsonl")):
        if ".scores" in path.parts or ".shard" in path.name:
            continue
        header, _ = read_result(path)
        eval_id, arm = str(header.get("eval_id", "")), canonical_arm(header)
        if eval_id not in wanted or arm is None:
            continue
        key = (eval_id, arm)
        if key in found:
            raise ValueError(f"ambiguous artifacts for {eval_id} {arm}: {found[key]} and {path}")
        found[key] = path
    missing = [(e, a) for e in eval_ids for a in ARMS if (e, a) not in found]
    if missing:
        raise FileNotFoundError("missing frozen-parity artifacts: " + ", ".join(f"{e} {a}" for e, a in missing))
    return found


def _score_rows(base: Path, scorer: str | None) -> tuple[dict[str, object], dict[str, dict[str, object]], Path | None]:
    if scorer is None:
        return {}, {}, None
    path = base.parent / f"{base.stem}.scores" / f"{score_file_name(scorer)}.jsonl"
    header, rows = read_scores(path)
    if not header:
        raise FileNotFoundError(f"missing score artifact: {path}")
    return header, rows, path


def _value(row: Any, scores: Mapping[str, Mapping[str, object]] | None) -> float | None:
    if scores is None:
        if row.score is not None:
            return float(row.score)
        return None if row.correct is None else float(row.correct)
    if row.text is None:
        return None
    scored = scores.get(f"{row.id}|{row.pass_}|{text_sha(row.text)}")
    if scored is None:
        return None
    if scored.get("score") is not None:
        return float(scored["score"])
    return None if scored.get("correct") is None else float(bool(scored["correct"]))


def _bucket(eval_id: str, meta: Mapping[str, str]) -> str | None:
    if "ruler" in eval_id:
        return meta.get("length")
    if "mrcr" in eval_id:
        b = int(meta["bin"])
        lower, upper = 4 * (2**b), 8 * (2**b)
        return f"{lower}k-{upper}k"
    return None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _require_complete(inventory: Sequence[Mapping[str, Any]]) -> None:
    """Refuse to summarize a locked population until every arm has a final score."""
    incomplete: list[str] = []
    for item in inventory:
        arms = item.get("arms")
        for arm in ARMS:
            row = arms.get(arm) if isinstance(arms, Mapping) else None
            score = row.get("score") if isinstance(row, Mapping) else None
            if (
                not isinstance(row, Mapping)
                or row.get("scored") is not True
                or row.get("retry_pending") is not False
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
            ):
                incomplete.append(f"{item.get('eval_id')} {item.get('item_id')} {arm}")
    if incomplete:
        preview = ", ".join(incomplete[:10])
        suffix = f" (and {len(incomplete) - 10} more)" if len(incomplete) > 10 else ""
        raise ValueError(f"incomplete frozen-parity rows: {preview}{suffix}")


def paired_bootstrap(rows: Sequence[Mapping[str, Any]], *, mapped_key: str = "mapped_score",
                     replicates: int = 10_000) -> dict[str, Any]:
    """Cluster-paired percentile CI, seeded from the canonical paired observations."""
    paired = [r for r in rows if r.get(mapped_key) is not None and r.get("native_score") is not None]
    deltas = [float(r[mapped_key]) - float(r["native_score"]) for r in paired]
    clusters: dict[str, list[float]] = defaultdict(list)
    for row, delta in zip(paired, deltas, strict=True):
        clusters[str(row.get("cluster", row["doc"]))].append(delta)
    if not deltas:
        return {"n": 0, "mean_delta": None, "percentile95": [None, None], "replicates": replicates}
    names = sorted(clusters)
    seed_payload = json.dumps([(r["item_id"], mapped_key, r[mapped_key], r["native_score"]) for r in paired],
                              separators=(",", ":"))
    rng = random.Random(int(hashlib.sha256(seed_payload.encode()).hexdigest()[:16], 16))
    draws = []
    for _ in range(replicates):
        sampled = [clusters[rng.choice(names)] for _ in names]
        flat = [value for cluster in sampled for value in cluster]
        draws.append(sum(flat) / len(flat))
    draws.sort()
    lo = draws[math.floor(0.025 * (replicates - 1))]
    hi = draws[math.ceil(0.975 * (replicates - 1))]
    return {"n": len(deltas), "clusters": len(names), "mean_delta": _mean(deltas),
            "percentile95": [lo, hi], "replicates": replicates}


def extract(root: Path, item_lock: Path, *, eval_ids: Sequence[str] | None = None,
            replicates: int = 10_000) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lock = json.loads(item_lock.read_text())
    locked = lock["evals"]
    selected = sorted(eval_ids or locked)
    unknown = sorted(set(selected) - set(locked))
    if unknown:
        raise KeyError(f"evals absent from item lock: {unknown}")
    physical_eval_ids = sorted({artifact_eval_id(eval_id) for eval_id in selected})
    artifacts = discover(root, physical_eval_ids)
    eval_config = load_evals()
    specs = eval_config.evals
    rules = load_globals()
    inventory: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []

    for eval_id in selected:
        source_eval_id = artifact_eval_id(eval_id)
        spec = specs[eval_id]
        resolved_items = eval_items(spec, bench(spec.bench), "eval", rules=rules)
        items = {item.id: item for item in resolved_items}
        lock_rows = locked[eval_id]["items"]
        lock_by_id = {row["id"]: row for row in lock_rows}
        resolved_by_id = {item.id: item for item in resolved_items}
        if any(item_id not in resolved_by_id for item_id in lock_by_id):
            raise ValueError(f"{eval_id}: item lock contains items absent from current resolved eval")
        resolved_order = [item.id for item in resolved_items if item.id in lock_by_id]
        if list(lock_by_id) != resolved_order:
            raise ValueError(f"{eval_id}: executable item lock order differs from current resolved eval")
        arm_rows: dict[str, dict[str, dict[str, Any]]] = {}
        for arm in ARMS:
            base = artifacts[(source_eval_id, arm)]
            header, raw = read_result(base)
            if header.get("result_key") != base.stem:
                raise ValueError(f"{base}: header result_key does not match filename")
            merged, first, retry_pending = merge_retry(raw)
            score_header, scores, score_path = _score_rows(base, spec.scorer)
            if score_header and score_header.get("result_key") != header.get("result_key"):
                raise ValueError(f"{score_path}: score/result key mismatch")
            per_item: dict[str, dict[str, Any]] = {}
            for item_id in lock_by_id:
                row = merged.get(item_id)
                if row is None:
                    continue
                value = _value(row, scores if spec.scorer else None)
                per_item[item_id] = {
                    "pass": row.pass_, "completion": row.text, "prediction": row.pred,
                    "stop_reason": row.finish, "sampler": row.sampler, "score": value,
                    "scored": value is not None, "retry_pending": item_id in retry_pending,
                    "first_stop_reason": first[item_id].finish,
                }
            arm_rows[arm] = per_item
            arm_fields = header.get("arm") if isinstance(header.get("arm"), Mapping) else {}
            sources.append({"eval_id": eval_id, "source_eval_id": source_eval_id, "arm": arm,
                            "model": arm_fields.get("model"), "result_key": header["result_key"],
                            "code_commit": header.get("code_commit"), "created": header.get("created"),
                            "bench": header.get("bench"), "bench_version": header.get("bench_version"),
                            "items": header.get("items"), "protocol": header.get("protocol"),
                            "result_files": _artifact_inventory(base, root),
                            "score_path": str(score_path.relative_to(root)) if score_path else None,
                            "score_bytes": score_path.stat().st_size if score_path else None,
                            "score_sha256": _sha256(score_path) if score_path else None,
                            "scorer": score_header.get("scorer") if score_header else "inline",
                            "harness_lock": score_header.get("harness_lock") if score_header else None,
                            "result_rows": len(raw), "merged_items": len(merged), "scored_items": sum(
                                row["scored"] for row in per_item.values())})
        for item_id, locked_item in lock_by_id.items():
            item = items[item_id]
            per_arm = {arm: arm_rows[arm].get(item_id) for arm in ARMS}
            scores_by_arm = {arm: None if per_arm[arm] is None else per_arm[arm]["score"] for arm in ARMS}
            cluster = item.id if spec.mode == "choice" and spec.split == "full" else item.doc
            inventory.append({"eval_id": eval_id, "item_id": item_id, "doc": item.doc, "cluster": cluster,
                              "prompt_sha256": locked_item["prompt_sha256"], "meta": dict(item.meta),
                              "length_bucket": _bucket(eval_id, item.meta), "arms": per_arm,
                              "scores": scores_by_arm,
                              # Stable aliases for the original generic-map publication view.
                              "mapped": per_arm[MAP_ARMS[0]], "native": per_arm[NATIVE_ARM],
                              "mapped_score": scores_by_arm[MAP_ARMS[0]],
                              "native_score": scores_by_arm[NATIVE_ARM]})

    _require_complete(inventory)
    comparisons = []
    for eval_id in selected:
        rows = [row for row in inventory if row["eval_id"] == eval_id]
        for map_arm in MAP_ARMS:
            mapped_key = f"score:{map_arm}"
            comparison_rows = [{**row, mapped_key: row["scores"][map_arm]} for row in rows]
            paired = paired_bootstrap(comparison_rows, mapped_key=mapped_key, replicates=replicates)
            mapped = [float(r[mapped_key]) for r in comparison_rows if r[mapped_key] is not None]
            native = [float(r["native_score"]) for r in comparison_rows if r["native_score"] is not None]
            native_mean, mapped_mean = _mean(native), _mean(mapped)
            buckets = []
            for name in sorted({r["length_bucket"] for r in comparison_rows if r["length_bucket"] is not None}):
                bucket_rows = [r for r in comparison_rows if r["length_bucket"] == name]
                buckets.append({"bucket": name,
                                **paired_bootstrap(bucket_rows, mapped_key=mapped_key, replicates=replicates),
                                "mapped_mean": _mean([float(r[mapped_key]) for r in bucket_rows
                                                      if r[mapped_key] is not None]),
                                "native_mean": _mean([float(r["native_score"]) for r in bucket_rows
                                                      if r["native_score"] is not None])})
            comparisons.append({"eval_id": eval_id, "map_arm": map_arm, "base_arm": NATIVE_ARM,
                                "locked_n": len(rows), "mapped_scored_n": len(mapped),
                                "native_scored_n": len(native), "mapped_mean": mapped_mean,
                                "native_mean": native_mean,
                                "native_retention": (mapped_mean / native_mean
                                                     if native_mean not in (None, 0) and mapped_mean is not None else None),
                                "paired": paired, "length_buckets": buckets})
    report = {"format": FORMAT, "item_lock": {"path": str(item_lock), "sha256": _sha256(item_lock)},
              "arms": list(ARMS), "eval_views": EVAL_VIEWS, "sources": sources, "comparisons": comparisons}
    return report, inventory


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="KVT hot root containing results/")
    parser.add_argument("--item-lock", type=Path, default=Path(__file__).with_name("item-lock.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval", action="append", dest="eval_ids")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    report, inventory = extract(args.root, args.item_lock, eval_ids=args.eval_ids, replicates=args.bootstrap_replicates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evidence.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "items.jsonl").open("w") as handle:
        for row in inventory:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
