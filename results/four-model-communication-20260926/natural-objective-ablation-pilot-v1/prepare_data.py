"""Freeze the matched TRAIN/DEV cohort for the conditional objective-ablation pilot."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "natural-objective-ablation-pilot-cases/v1"
SELECTION_SEED = 2026100105
ALIASES = ("qwen3", "phi3")
BUCKETS = (("approximately-256", 1200, 160, 360),
           ("approximately-512", 2400, 360, 720))
DIMENSIONS = {"source_layers": 36, "source_width": 2048, "target_layers": 32,
              "target_width": 6144, "rank": 256, "residual_rank": 64}
ARTICLE_RE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')
OUTCOME_DIRS = {"attempt-v1", "retrieved-v1", "run-v1", "upload-v1",
                "unpublished-draft-1"}


class DataError(RuntimeError):
    """The frozen objective-ablation data contract changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": file_sha256(path)}


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DataError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def exposed_article_hashes(results: Path, *, exclude: Path | None = None) -> set[str]:
    found: set[str] = set()
    excluded = exclude.resolve() if exclude is not None else None
    for path in sorted(results.rglob("*")):
        if (not path.is_file() or path.is_symlink()
                or (excluded is not None and path.resolve() == excluded)
                or bool(OUTCOME_DIRS & set(path.parts))
                or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}):
            continue
        try:
            if path.stat().st_size <= 256 << 20:
                found.update(ARTICLE_RE.findall(path.read_text(errors="strict")))
        except (OSError, UnicodeError):
            continue
    return found


def _ids(values: Sequence[int]) -> dict[str, Any]:
    ids = [int(value) for value in values]
    return {"count": len(ids), "sha256": canonical(ids)}


def _render_checks(
    case: Mapping[str, Any], tokenizers: Mapping[str, Any], rendering: Any,
    *, lower: int, upper: int,
) -> dict[str, Any] | None:
    checks: dict[str, Any] = {}
    for alias in ALIASES:
        rendered = rendering.render_natural(tokenizers[alias], case, scored_tokens=64)
        prefix_tokens = int(rendered["prefix_tokens"])
        continuation_ids = list(rendered["continuation_ids"])
        target_ids = list(rendered["target_ids"])
        geometry = rendered["geometry"]
        if (not lower <= prefix_tokens <= upper or prefix_tokens > 1024
                or prefix_tokens + len(continuation_ids) > 1200):
            return None
        if len(continuation_ids) != 65 or len(target_ids) != 64:
            raise DataError("natural continuation geometry changed")
        checks[alias] = {
            "prefix_ids": _ids(rendered["prefix_ids"]),
            "continuation_ids": _ids(continuation_ids),
            "target_ids": _ids(target_ids),
            "prefix_tokens": prefix_tokens,
            "total_tokens_through_targets": prefix_tokens + len(continuation_ids),
            "split_character": int(rendered["split_character"]),
            "prefix_sha256": rendered["prefix_sha256"],
            "continuation_sha256": rendered["continuation_sha256"],
            "geometry": geometry,
            "geometry_sha256": canonical(geometry),
        }
    return checks


def _tokenizer_bindings(paths: Mapping[str, Path]) -> dict[str, Any]:
    ignored = (".safetensors", ".bin", ".pt", ".pth", ".index.json")
    result: dict[str, Any] = {}
    for alias in ALIASES:
        files = [{"name": path.name, "bytes": path.stat().st_size,
                  "sha256": file_sha256(path)}
                 for path in sorted(paths[alias].iterdir())
                 if path.is_file() and not path.name.endswith(ignored)]
        if not files:
            raise DataError(f"{alias} tokenizer closure is empty")
        result[alias] = {"path": str(paths[alias].resolve()), "files": files}
    return result


def _select_bucket(
    *, bucket: str, prefix_chars: int, lower: int, upper: int,
    parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any, rendering: Any,
    tokenizers: Mapping[str, Any], exposed: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_candidates = mesh_data.load_wikitext_cases(
        parquet_paths, split="train", count=4096, seed=SELECTION_SEED,
        prefix_chars=prefix_chars, continuation_chars=2500, pin_path=pin_path,
    )
    eligible: list[dict[str, Any]] = []
    for raw in raw_candidates:
        if raw["article_sha256"] in exposed:
            continue
        checks = _render_checks(raw, tokenizers, rendering, lower=lower, upper=upper)
        if checks is None:
            continue
        row = dict(raw)
        row.update({"study_split": "training", "prefix_bucket": bucket,
                    "render_checks": checks})
        eligible.append(row)
    if len(eligible) < 288:
        raise DataError(f"only {len(eligible)} novel eligible cases satisfy {bucket}")
    ordered = sorted(eligible, key=lambda row: (
        row["render_checks"]["phi3"]["prefix_tokens"], row["id"]
    ))
    midpoint = len(ordered) // 2
    halves = (ordered[:midpoint], ordered[midpoint:])
    selected: list[dict[str, Any]] = []
    for half_index, half in enumerate(halves, start=1):
        ranked = sorted(half, key=lambda row: (
            hashlib.sha256(
                f"{SELECTION_SEED}:{bucket}:half-{half_index}:{row['id']}".encode()
            ).hexdigest(), row["id"],
        ))
        for half_rank, row in enumerate(ranked[:144]):
            row["phi_prefix_half"] = half_index
            row["study_split"] = "training" if half_rank < 128 else "validation"
            row["selection_rank_sha256"] = hashlib.sha256(
                f"{SELECTION_SEED}:{bucket}:half-{half_index}:{row['id']}".encode()
            ).hexdigest()
            declaration = {
                "case_id": row["id"], "article_sha256": row["article_sha256"],
                "source_alias": "qwen3", "source_render_sha256": canonical(
                    row["render_checks"]["qwen3"]),
                "expected_source_shape": [DIMENSIONS["source_layers"],
                                           row["render_checks"]["qwen3"]["prefix_tokens"],
                                           DIMENSIONS["source_width"]],
            }
            row["source_capture_declaration"] = {
                **declaration, "declaration_sha256": canonical(declaration)}
            selected.append(row)
    pool_evidence = [{"id": row["id"], "article_sha256": row["article_sha256"],
                      "phi_prefix_tokens": row["render_checks"]["phi3"]["prefix_tokens"]}
                     for row in ordered]
    return selected, {
        "bucket": bucket, "eligible_count": len(ordered), "midpoint": midpoint,
        "lower_half_phi_max": ordered[midpoint - 1]["render_checks"]["phi3"]["prefix_tokens"],
        "upper_half_phi_min": ordered[midpoint]["render_checks"]["phi3"]["prefix_tokens"],
        "eligible_pool_sha256": canonical(pool_evidence),
    }


def build_payload(
    *, parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any, rendering: Any,
    tokenizers: Mapping[str, Any], tokenizer_paths: Mapping[str, Path], exposed: set[str],
    historical_paths: Sequence[Path],
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    strata: list[dict[str, Any]] = []
    already_selected: set[str] = set()
    for bucket, prefix_chars, lower, upper in BUCKETS:
        selected, evidence = _select_bucket(
            bucket=bucket, prefix_chars=prefix_chars, lower=lower, upper=upper,
            parquet_paths=parquet_paths, pin_path=pin_path, mesh_data=mesh_data,
            rendering=rendering, tokenizers=tokenizers,
            exposed=exposed | already_selected,
        )
        cases.extend(selected)
        already_selected.update(row["article_sha256"] for row in selected)
        strata.append(evidence)
    cases = sorted(cases, key=lambda row: (
        0 if row["study_split"] == "training" else 1,
        hashlib.sha256(
            f"{SELECTION_SEED}:schedule:{row['study_split']}:{row['id']}".encode()
        ).hexdigest(),
        row["id"],
    ))
    selected_articles = {row["article_sha256"] for row in cases}
    if len(cases) != 576 or len(selected_articles) != 576 or selected_articles & exposed:
        raise DataError("selected ablation cohort is not novel and unique")
    wrong: dict[str, str] = {}
    for study_split in ("training", "validation"):
        for bucket, *_ in BUCKETS:
            rows = [row for row in cases if row["prefix_bucket"] == bucket
                    and row["study_split"] == study_split]
            for index, row in enumerate(rows):
                wrong[row["id"]] = rows[(index + 1) % len(rows)]["id"]
    indexed = {row["id"]: row for row in cases}
    pin = json.loads(pin_path.read_text())
    payload: dict[str, Any] = {
        "schema": SCHEMA, "selection_seed": SELECTION_SEED,
        "scope": "prospective matched objective-ablation pilot; 512 TRAIN and 64 DEV cases",
        "scored_tokens": 64, "edge": {"source": "qwen3", "target": "phi3"},
        "dimensions": DIMENSIONS, "cases": cases,
        "case_ids": [row["id"] for row in cases], "selection_strata": strata,
        "wrong_source_ids": wrong,
        "wrong_source_evidence": [
            {"case_id": row["id"], "case_article_sha256": row["article_sha256"],
             "donor_case_id": wrong[row["id"]],
             "donor_article_sha256": indexed[wrong[row["id"]]]["article_sha256"]}
            for row in cases
        ],
        "wrong_source_control": {
            "kind": "deterministic-corrupted-source-content/v1",
            "derangement": "rotate within each frozen study-split and prefix-bucket order",
            "resampling": "linear token-axis resampling before the correct alignment plan",
            "semantic_alignment_claimed": False,
        },
        "inventory": {
            "training": {"count": 512, "per_bucket": 256,
                         "per_bucket_phi_prefix_half": 128,
                         "source_partition": "train"},
            "validation": {"count": 64, "per_bucket": 32,
                           "per_bucket_phi_prefix_half": 16,
                           "source_partition": "train"}},
        "novelty": {"excluded_exposed_article_count": len(exposed),
                    "excluded_exposed_article_hashes_sha256": canonical(sorted(exposed)),
                    "selected_article_count": 576,
                    "all_selected_absent_from_exposed": not bool(selected_articles & exposed)},
        "historical_bindings": [binding(path) for path in historical_paths],
        "corpus": {"pin": pin, "pin_sha256": file_sha256(pin_path),
                   "parquet_files": [binding(path) for path in parquet_paths]},
        "tokenizers": _tokenizer_bindings(tokenizer_paths),
        "capture_performed": False, "model_inference_performed": False,
        "checkpoint_inspection_performed": False, "outcomes_inspected": False,
        "data_only": True, "quality_certified": False, "heldout_claimed": True,
    }
    payload["payload_sha256"] = canonical(payload)
    validate_payload(payload, exposed=exposed)
    return payload


def validate_payload(payload: Mapping[str, Any], *, exposed: set[str] | None = None) -> None:
    body = dict(payload)
    observed = body.pop("payload_sha256", None)
    cases, case_ids = payload.get("cases"), payload.get("case_ids")
    wrong, evidence = payload.get("wrong_source_ids"), payload.get("wrong_source_evidence")
    strata = payload.get("selection_strata")
    if (payload.get("schema") != SCHEMA or observed != canonical(body)
            or payload.get("selection_seed") != SELECTION_SEED
            or payload.get("scored_tokens") != 64
            or payload.get("edge") != {"source": "qwen3", "target": "phi3"}
            or payload.get("dimensions") != DIMENSIONS
            or not isinstance(cases, list) or len(cases) != 576
            or not isinstance(case_ids, list) or len(case_ids) != 576
            or not isinstance(wrong, Mapping) or not isinstance(evidence, list)
            or not isinstance(strata, list) or len(strata) != 2
            or len(evidence) != 576 or payload.get("capture_performed") is not False
            or payload.get("model_inference_performed") is not False
            or payload.get("checkpoint_inspection_performed") is not False
            or payload.get("outcomes_inspected") is not False
            or payload.get("data_only") is not True
            or payload.get("quality_certified") is not False
            or payload.get("heldout_claimed") is not True):
        raise DataError("ablation payload envelope changed")
    for expected_bucket, record in zip((row[0] for row in BUCKETS), strata, strict=True):
        if (not isinstance(record, Mapping) or record.get("bucket") != expected_bucket
                or isinstance(record.get("eligible_count"), bool)
                or not isinstance(record.get("eligible_count"), int)
                or record["eligible_count"] < 288
                or record.get("midpoint") != record["eligible_count"] // 2
                or not isinstance(record.get("eligible_pool_sha256"), str)
                or len(record["eligible_pool_sha256"]) != 64
                or record.get("lower_half_phi_max", 0) > record.get("upper_half_phi_min", 0)):
            raise DataError("frozen eligible-pool or Phi-half evidence changed")
    ids = [row.get("id") for row in cases]
    articles = [row.get("article_sha256") for row in cases]
    if (ids != case_ids or len(set(ids)) != 576 or len(set(articles)) != 576
            or set(wrong) != set(ids) or len(set(wrong.values())) != 576
            or (exposed is not None and bool(set(articles) & exposed))):
        raise DataError("ablation identity, novelty, or donor closure changed")
    expected_order = sorted(cases, key=lambda row: (
        0 if row["study_split"] == "training" else 1,
        hashlib.sha256(
            f"{SELECTION_SEED}:schedule:{row['study_split']}:{row['id']}".encode()
        ).hexdigest(), row["id"]))
    if list(cases) != expected_order:
        raise DataError("frozen TRAIN/DEV schedule changed")
    indexed = {row["id"]: row for row in cases}
    expected_evidence = [
        {"case_id": row["id"], "case_article_sha256": row["article_sha256"],
         "donor_case_id": wrong[row["id"]],
         "donor_article_sha256": indexed[wrong[row["id"]]]["article_sha256"]}
        for row in cases
    ]
    if evidence != expected_evidence:
        raise DataError("wrong-source evidence changed")
    for bucket, _prefix_chars, lower, upper in BUCKETS:
        for study_split, expected_count, expected_half in (
                ("training", 256, 128), ("validation", 32, 16)):
            rows = [row for row in cases if row.get("prefix_bucket") == bucket
                    and row.get("study_split") == study_split]
            if (len(rows) != expected_count
                    or sum(row.get("phi_prefix_half") == 1 for row in rows) != expected_half
                    or sum(row.get("phi_prefix_half") == 2 for row in rows) != expected_half):
                raise DataError("split, bucket, or Phi-prefix-half balance changed")
            expected_donors = {row["id"]: rows[(index + 1) % len(rows)]["id"]
                               for index, row in enumerate(rows)}
            for row in rows:
                _validate_case(row, indexed, wrong, expected_donors, bucket, study_split,
                               lower, upper)


def _validate_case(
    row: Mapping[str, Any], indexed: Mapping[str, Any], wrong: Mapping[str, Any],
    expected_donors: Mapping[str, str], bucket: str, study_split: str,
    lower: int, upper: int,
) -> None:
    donor = indexed.get(wrong[row["id"]])
    checks = row.get("render_checks", {})
    declaration = row.get("source_capture_declaration", {})
    declaration_body = {key: value for key, value in declaration.items()
                        if key != "declaration_sha256"}
    expected_rank = hashlib.sha256(
        f"{SELECTION_SEED}:{bucket}:half-{row.get('phi_prefix_half')}:{row['id']}".encode()
    ).hexdigest()
    qwen = checks.get("qwen3", {})
    if (row.get("split") != "train" or row.get("study_split") != study_split
            or donor is None or donor is row or donor.get("prefix_bucket") != bucket
            or donor.get("study_split") != study_split
            or wrong[row["id"]] != expected_donors[row["id"]]
            or set(checks) != set(ALIASES)
            or checks["phi3"].get("target_ids", {}).get("count") != 64
            or any(check.get("continuation_ids", {}).get("count") != 65
                   or check.get("target_ids", {}).get("count") != 64
                   or not lower <= check.get("prefix_tokens", 0) <= upper
                   or check.get("total_tokens_through_targets", 0) > 1200
                   or check.get("geometry_sha256") != canonical(check.get("geometry"))
                   for check in checks.values())
            or row.get("selection_rank_sha256") != expected_rank
            or declaration.get("declaration_sha256") != canonical(declaration_body)
            or declaration.get("case_id") != row["id"]
            or declaration.get("article_sha256") != row["article_sha256"]
            or declaration.get("source_alias") != "qwen3"
            or declaration.get("source_render_sha256") != canonical(qwen)
            or declaration.get("expected_source_shape") != [
                DIMENSIONS["source_layers"], qwen.get("prefix_tokens"),
                DIMENSIONS["source_width"]]):
        raise DataError("render, geometry, target, or capture declaration changed")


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
    tokenizers = {alias: AutoTokenizer.from_pretrained(
        path, local_files_only=True, use_fast=True) for alias, path in tokenizer_paths.items()}
    exposed = exposed_article_hashes(args.results, exclude=args.output)
    payload = build_payload(
        parquet_paths=args.parquet, pin_path=args.pin,
        mesh_data=load_module(args.mesh_data, "audit_mesh_data"),
        rendering=load_module(args.rendering, "audit_mesh_rendering"),
        tokenizers=tokenizers, tokenizer_paths=tokenizer_paths, exposed=exposed,
        historical_paths=args.historical,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
