"""Freeze sixteen fresh TRAIN cases for the three-objective fitting diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import prepare_base as base

SCHEMA = "natural-training-fit-diagnostic-cases/v1"
SEED = 2026100106
ALIASES = base.ALIASES
BUCKETS = base.BUCKETS
DIMENSIONS = base.DIMENSIONS
ARTICLE_RE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')


class DataError(RuntimeError):
    """The prospective TRAIN-only data contract changed."""


canonical = base.canonical
binding = base.binding
file_sha256 = base.file_sha256
load_module = base.load_module


def exposed_article_hashes(results: Path, *, current: Path) -> set[str]:
    found: set[str] = set()
    current = current.resolve()
    for path in sorted(results.rglob("*")):
        if (not path.is_file() or path.is_symlink() or current in path.resolve().parents
                or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}
                or path.stat().st_size > 256 << 20):
            continue
        try:
            found.update(ARTICLE_RE.findall(path.read_text(errors="strict")))
        except (OSError, UnicodeError):
            continue
    return found


def _candidate_rows(*, bucket: str, prefix_chars: int, lower: int, upper: int,
                    parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any,
                    rendering: Any, tokenizers: Mapping[str, Any], exposed: set[str]
                    ) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    raw = mesh_data.load_wikitext_cases(
        parquet_paths, split="train", count=4096, seed=SEED,
        prefix_chars=prefix_chars, continuation_chars=2500, pin_path=pin_path)
    eligible: list[dict[str, Any]] = []
    for candidate in raw:
        if candidate["article_sha256"] in exposed:
            continue
        checks = base._render_checks(candidate, tokenizers, rendering, lower=lower, upper=upper)
        if checks is None:
            continue
        row = dict(candidate)
        row.update({"study_split": "training", "prefix_bucket": bucket,
                    "render_checks": checks})
        eligible.append(row)
    ordered = sorted(eligible, key=lambda row: (
        row["render_checks"]["phi3"]["prefix_tokens"], row["id"]))
    if len(ordered) < 32:
        raise DataError(f"only {len(ordered)} novel eligible cases satisfy {bucket}")
    midpoint = len(ordered) // 2
    selected: dict[int, list[dict[str, Any]]] = {}
    for half_index, half in enumerate((ordered[:midpoint], ordered[midpoint:]), 1):
        ranked = sorted(half, key=lambda row: (
            hashlib.sha256(f"{SEED}:{bucket}:half-{half_index}:{row['id']}".encode()).hexdigest(),
            row["id"]))
        selected[half_index] = []
        for row in ranked[:4]:
            value = dict(row)
            value["phi_prefix_half"] = half_index
            value["selection_rank_sha256"] = hashlib.sha256(
                f"{SEED}:{bucket}:half-{half_index}:{row['id']}".encode()).hexdigest()
            qwen = value["render_checks"]["qwen3"]
            declaration = {"case_id": value["id"], "article_sha256": value["article_sha256"],
                "source_alias": "qwen3", "source_render_sha256": canonical(qwen),
                "expected_source_shape": [DIMENSIONS["source_layers"], qwen["prefix_tokens"],
                                          DIMENSIONS["source_width"]]}
            value["source_capture_declaration"] = {
                **declaration, "declaration_sha256": canonical(declaration)}
            selected[half_index].append(value)
    return selected, {"bucket": bucket, "eligible_count": len(ordered), "midpoint": midpoint,
        "lower_half_phi_max": ordered[midpoint - 1]["render_checks"]["phi3"]["prefix_tokens"],
        "upper_half_phi_min": ordered[midpoint]["render_checks"]["phi3"]["prefix_tokens"],
        "eligible_pool_sha256": canonical([{"id": row["id"],
            "article_sha256": row["article_sha256"],
            "phi_prefix_tokens": row["render_checks"]["phi3"]["prefix_tokens"]}
            for row in ordered])}


def build_payload(*, parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any,
                  rendering: Any, tokenizers: Mapping[str, Any],
                  tokenizer_paths: Mapping[str, Path], exposed: set[str],
                  historical_paths: Sequence[Path]) -> dict[str, Any]:
    selected: dict[tuple[str, int], list[dict[str, Any]]] = {}
    strata: list[dict[str, Any]] = []
    already: set[str] = set()
    for bucket, prefix_chars, lower, upper in BUCKETS:
        halves, evidence = _candidate_rows(bucket=bucket, prefix_chars=prefix_chars,
            lower=lower, upper=upper, parquet_paths=parquet_paths, pin_path=pin_path,
            mesh_data=mesh_data, rendering=rendering, tokenizers=tokenizers,
            exposed=exposed | already)
        strata.append(evidence)
        for half, rows in halves.items():
            selected[(bucket, half)] = rows
            already.update(row["article_sha256"] for row in rows)
    short, long = BUCKETS[0][0], BUCKETS[1][0]
    cases = [selected[(bucket, half)][index] for index in range(4)
             for bucket, half in ((short, 1), (long, 1), (short, 2), (long, 2))]
    indexed = {row["id"]: row for row in cases}
    wrong: dict[str, str] = {}
    for bucket in (short, long):
        rows = [row for row in cases if row["prefix_bucket"] == bucket]
        for index, row in enumerate(rows):
            wrong[row["id"]] = rows[(index + 1) % len(rows)]["id"]
    payload: dict[str, Any] = {"schema": SCHEMA, "selection_seed": SEED,
        "scope": "fresh TRAIN-only 16-case objective fitting diagnostic",
        "scored_tokens": 64, "edge": {"source": "qwen3", "target": "phi3"},
        "dimensions": DIMENSIONS, "cases": cases, "case_ids": [row["id"] for row in cases],
        "selection_strata": strata, "wrong_source_ids": wrong,
        "wrong_source_evidence": [{"case_id": row["id"],
            "case_article_sha256": row["article_sha256"], "donor_case_id": wrong[row["id"]],
            "donor_article_sha256": indexed[wrong[row["id"]]]["article_sha256"]} for row in cases],
        "wrong_source_control": {"kind": "deterministic-corrupted-source-content/v1",
            "derangement": "rotate within frozen TRAIN prefix-bucket order",
            "resampling": "linear token-axis resampling before the correct alignment plan",
            "semantic_alignment_claimed": False},
        "inventory": {"training": {"count": 16, "per_bucket": 8,
            "per_bucket_phi_prefix_half": 4, "source_partition": "train"}},
        "novelty": {"excluded_exposed_article_count": len(exposed),
            "excluded_exposed_article_hashes_sha256": canonical(sorted(exposed)),
            "selected_article_count": 16, "all_selected_absent_from_exposed": True},
        "historical_bindings": [binding(path) for path in historical_paths],
        "corpus": {"pin": json.loads(pin_path.read_text()), "pin_sha256": file_sha256(pin_path),
            "parquet_files": [binding(path) for path in parquet_paths]},
        "tokenizers": base._tokenizer_bindings(tokenizer_paths),
        "schedule": [{"step": step, "epoch": (step - 1) // 16 + 1,
            "case_id": cases[(step - 1) % 16]["id"]} for step in range(1, 513)],
        "capture_performed": False, "model_inference_performed": False,
        "checkpoint_inspection_performed": False, "outcomes_inspected": False,
        "data_only": True, "quality_certified": False, "heldout_claimed": False}
    payload["payload_sha256"] = canonical(payload)
    validate_payload(payload, exposed=exposed)
    return payload


def validate_payload(payload: Mapping[str, Any], *, exposed: set[str] | None = None) -> None:
    body = dict(payload)
    observed = body.pop("payload_sha256", None)
    cases = payload.get("cases")
    if (payload.get("schema") != SCHEMA or observed != canonical(body)
            or payload.get("selection_seed") != SEED or payload.get("scored_tokens") != 64
            or payload.get("edge") != {"source": "qwen3", "target": "phi3"}
            or payload.get("dimensions") != DIMENSIONS or not isinstance(cases, list)
            or len(cases) != 16 or payload.get("case_ids") != [row.get("id") for row in cases]
            or payload.get("capture_performed") is not False
            or payload.get("model_inference_performed") is not False
            or payload.get("checkpoint_inspection_performed") is not False
            or payload.get("outcomes_inspected") is not False or payload.get("data_only") is not True
            or payload.get("quality_certified") is not False or payload.get("heldout_claimed") is not False):
        raise DataError("TRAIN-only payload envelope changed")
    ids = [row["id"] for row in cases]
    articles = [row["article_sha256"] for row in cases]
    if (len(set(ids)) != 16 or len(set(articles)) != 16
            or exposed is not None and bool(set(articles) & exposed)):
        raise DataError("TRAIN case identity or novelty changed")
    expected_strata = [(BUCKETS[0][0], 1), (BUCKETS[1][0], 1),
                       (BUCKETS[0][0], 2), (BUCKETS[1][0], 2)] * 4
    if [(row.get("prefix_bucket"), row.get("phi_prefix_half")) for row in cases] != expected_strata:
        raise DataError("balanced frozen case order changed")
    schedule = payload.get("schedule")
    expected_schedule = [{"step": step, "epoch": (step - 1) // 16 + 1,
        "case_id": ids[(step - 1) % 16]} for step in range(1, 513)]
    if schedule != expected_schedule:
        raise DataError("cyclic 512-update schedule changed")
    wrong = payload.get("wrong_source_ids")
    evidence = payload.get("wrong_source_evidence")
    if not isinstance(wrong, Mapping) or set(wrong) != set(ids) or not isinstance(evidence, list):
        raise DataError("wrong-source inventory changed")
    indexed = {row["id"]: row for row in cases}
    expected_evidence = []
    for bucket, _chars, lower, upper in BUCKETS:
        rows = [row for row in cases if row["prefix_bucket"] == bucket]
        donors = {row["id"]: rows[(index + 1) % 8]["id"] for index, row in enumerate(rows)}
        for row in rows:
            if wrong[row["id"]] != donors[row["id"]]:
                raise DataError("wrong-source derangement changed")
            _validate_case(row, indexed[donors[row["id"]]], lower, upper)
            expected_evidence.append({"case_id": row["id"],
                "case_article_sha256": row["article_sha256"], "donor_case_id": donors[row["id"]],
                "donor_article_sha256": indexed[donors[row["id"]]]["article_sha256"]})
    if evidence != [next(item for item in expected_evidence if item["case_id"] == case_id)
                    for case_id in ids]:
        raise DataError("wrong-source evidence changed")


def _validate_case(row: Mapping[str, Any], donor: Mapping[str, Any], lower: int, upper: int) -> None:
    checks = row.get("render_checks", {})
    declaration = row.get("source_capture_declaration", {})
    body = {key: value for key, value in declaration.items() if key != "declaration_sha256"}
    qwen = checks.get("qwen3", {})
    rank = hashlib.sha256(
        f"{SEED}:{row['prefix_bucket']}:half-{row['phi_prefix_half']}:{row['id']}".encode()).hexdigest()
    if (row.get("split") != "train" or row.get("study_split") != "training"
            or donor.get("article_sha256") == row.get("article_sha256")
            or donor.get("prefix_bucket") != row.get("prefix_bucket") or set(checks) != set(ALIASES)
            or row.get("selection_rank_sha256") != rank
            or any(check.get("continuation_ids", {}).get("count") != 65
                   or check.get("target_ids", {}).get("count") != 64
                   or not lower <= check.get("prefix_tokens", 0) <= upper
                   or check.get("total_tokens_through_targets", 0) > 1200
                   or check.get("geometry_sha256") != canonical(check.get("geometry"))
                   for check in checks.values())
            or declaration.get("declaration_sha256") != canonical(body)
            or declaration.get("case_id") != row["id"]
            or declaration.get("article_sha256") != row["article_sha256"]
            or declaration.get("source_alias") != "qwen3"
            or declaration.get("source_render_sha256") != canonical(qwen)
            or declaration.get("expected_source_shape") != [36, qwen.get("prefix_tokens"), 2048]):
        raise DataError("TRAIN render, geometry, target, or capture declaration changed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument("--mesh-data", type=Path, required=True)
    parser.add_argument("--rendering", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--historical", type=Path, action="append", required=True)
    parser.add_argument("--parquet", type=Path, action="append", required=True)
    parser.add_argument("--tokenizer", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer_paths = {item.split("=", 1)[0]: Path(item.split("=", 1)[1])
                       for item in args.tokenizer}
    if set(tokenizer_paths) != set(ALIASES) or args.output.exists() or args.output.is_symlink():
        raise DataError("tokenizer aliases or exclusive output changed")
    os.environ.update({"USE_TF": "0", "USE_FLAX": "0", "CUDA_VISIBLE_DEVICES": ""})
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    tokenizers = {alias: AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
                  for alias, path in tokenizer_paths.items()}
    current = Path(__file__).resolve().parent
    exposed = exposed_article_hashes(args.results, current=current)
    payload = build_payload(parquet_paths=args.parquet, pin_path=args.pin,
        mesh_data=load_module(args.mesh_data, "fit_mesh_data"),
        rendering=load_module(args.rendering, "fit_mesh_rendering"), tokenizers=tokenizers,
        tokenizer_paths=tokenizer_paths, exposed=exposed, historical_paths=args.historical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
