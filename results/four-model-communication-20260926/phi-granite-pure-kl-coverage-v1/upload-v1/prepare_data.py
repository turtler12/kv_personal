"""Freeze a broad Phi-to-Granite TRAIN cohort and fresh matched DEV cohort."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "phi-granite-pure-kl-coverage-cases/v1"
SEED = 2026100113
RUNTIME_SEED = 2026100111
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
ARTICLE_RE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')


class DataError(RuntimeError):
    """The frozen coverage-data contract changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_binding(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DataError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def exposed_article_hashes(results: Path, current: Path) -> set[str]:
    """Return every historical article identity outside this new study."""
    found: set[str] = set()
    current = current.resolve()
    for path in sorted(results.rglob("*")):
        if (
            not path.is_file()
            or path.is_symlink()
            or current in path.resolve().parents
            or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}
            or path.stat().st_size > 256 << 20
        ):
            continue
        try:
            found.update(ARTICLE_RE.findall(path.read_text(errors="strict")))
        except (OSError, UnicodeError):
            continue
    return found


def reference_quartiles(original: Mapping[str, Any]) -> dict[str, Any]:
    training = [
        row for row in original["cases"] if row.get("study_split") == "training"
    ]
    proof: dict[str, Any] = {}
    for bucket in BUCKETS:
        ordered = sorted(
            (
                int(row["render_checks"]["granite"]["prefix_tokens"]),
                str(row["article_sha256"]),
            )
            for row in training
            if row["prefix_bucket"] == bucket
        )
        if len(ordered) != 64:
            raise DataError("original TRAIN bucket changed")
        proof[bucket] = {
            "reference_train_cases": 64,
            "cut_prefix_token_article_tuples": [
                list(ordered[index]) for index in (15, 31, 47)
            ],
            "reference_order_sha256": canonical(ordered),
            "original_per_stratum": {label: 16 for label in STRATA},
            "added_train_per_stratum": {label: 240 for label in STRATA},
            "total_train_per_stratum": {label: 256 for label in STRATA},
            "dev_per_stratum": {label: 8 for label in STRATA},
        }
    return proof


def stratum(row: Mapping[str, Any], proof: Mapping[str, Any]) -> str:
    bucket = str(row["prefix_bucket"])
    cuts = proof[bucket]["cut_prefix_token_article_tuples"]
    value = (
        int(row["render_checks"]["granite"]["prefix_tokens"]),
        str(row["article_sha256"]),
    )
    return f"q{1 + sum(value > tuple(cut) for cut in cuts)}"


def select_matched(
    *,
    split: str,
    study_split: str,
    per_stratum: int,
    candidate_count: int,
    proof: Mapping[str, Any],
    parquet_paths: Sequence[Path],
    pin_path: Path,
    mesh_data: Any,
    rendering: Any,
    tokenizers: Mapping[str, Any],
    original_prepare: Any,
    unavailable: set[str],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for bucket, prefix_chars, lower, upper in original_prepare.BUCKETS:
        groups: dict[str, list[dict[str, Any]]] = {label: [] for label in STRATA}
        candidates = mesh_data.load_wikitext_cases(
            parquet_paths,
            split=split,
            count=candidate_count,
            seed=SEED,
            prefix_chars=prefix_chars,
            continuation_chars=2500,
            pin_path=pin_path,
        )
        for raw in candidates:
            article = str(raw["article_sha256"])
            if article in unavailable:
                continue
            checks = original_prepare._render_checks(
                raw, tokenizers, rendering, lower=lower, upper=upper
            )
            if checks is None:
                continue
            row = dict(raw)
            row.update(
                {
                    "study_split": study_split,
                    "prefix_bucket": bucket,
                    "render_checks": checks,
                }
            )
            label = stratum(row, proof)
            row["granite_prefix_quantile_stratum"] = label
            groups[label].append(row)
            unavailable.add(article)
            if all(len(groups[name]) >= per_stratum for name in STRATA):
                break
        counts = {label: len(groups[label]) for label in STRATA}
        if any(count < per_stratum for count in counts.values()):
            raise DataError(
                f"insufficient {study_split} candidates in {bucket}: {counts}"
            )
        for label in STRATA:
            selected.extend(groups[label][:per_stratum])
    return selected


def training_order(
    original_order: Sequence[Mapping[str, Any]], new_training_ids: Sequence[str]
) -> list[dict[str, Any]]:
    original_ids = [str(row["case_id"]) for row in original_order]
    additions = sorted(
        new_training_ids,
        key=lambda case_id: (
            hashlib.sha256(f"{SEED}:training-order:{case_id}".encode()).hexdigest(),
            case_id,
        ),
    )
    ordered = [*original_ids, *additions]
    return [
        {"step": index + 1, "epoch": 1, "case_id": case_id}
        for index, case_id in enumerate(ordered)
    ]


def build(
    *,
    original: dict[str, Any],
    added_training: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    proof: dict[str, Any],
    exposed_count: int,
    exposed_sha256: str,
    historical_bindings: list[dict[str, Any]],
) -> dict[str, Any]:
    reused = [
        row for row in original["cases"] if row.get("study_split") == "training"
    ]
    if len(reused) != 128 or len(added_training) != 1920 or len(validation) != 64:
        raise DataError("split inventory changed")
    training = [*reused, *added_training]
    training_ids = [str(row["id"]) for row in training]
    new_training_ids = [row["id"] for row in added_training]
    order = training_order(original["training_order"], new_training_ids)
    validation_ids = [str(row["id"]) for row in validation]
    wrong: dict[str, str] = {}
    for bucket in BUCKETS:
        rows = [row["id"] for row in validation if row["prefix_bucket"] == bucket]
        if len(rows) != 32:
            raise DataError("DEV bucket balance changed")
        for index, case_id in enumerate(rows):
            wrong[case_id] = rows[(index + 1) % len(rows)]
    indexed = {row["id"]: row for row in validation}
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seed": SEED,
        "selection_seed": SEED,
        "runtime_seed": RUNTIME_SEED,
        "cases": [*training, *validation],
        "training_ids": training_ids,
        "reused_training_ids": list(original["training_ids"]),
        "new_training_ids": new_training_ids,
        "validation_ids": validation_ids,
        "capture_reuse_ids": list(original["training_ids"]),
        "capture_required_ids": [
            *new_training_ids,
            *validation_ids,
        ],
        "training_order": order,
        "training_order_sha256": canonical(order),
        "training_schedule": order,
        "training_schedule_sha256": canonical(order),
        "wrong_source_ids": wrong,
        "wrong_source_evidence": [
            {
                "case_id": case_id,
                "case_article_sha256": indexed[case_id]["article_sha256"],
                "donor_case_id": wrong[case_id],
                "donor_article_sha256": indexed[wrong[case_id]]["article_sha256"],
            }
            for case_id in validation_ids
        ],
        "granite_prefix_quartile_matching": proof,
        "original_training_payload_sha256": original["payload_sha256"],
        "original_training_rows_sha256": canonical(reused),
        "historical_bindings": historical_bindings,
        "exposed_article_count_before_selection": exposed_count,
        "exposed_article_hashes_sha256": exposed_sha256,
        "updates": 2048,
        "epochs": 1,
        "scored_tokens": 64,
        "selection_outcome_blind": True,
        "prior_dev_is_primary": False,
        "training_only_optimization": True,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "winner_selected": False,
        "promotion_allowed": False,
    }
    payload["payload_sha256"] = canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )
    validate_payload(payload, original)
    return payload


def validate_payload(
    payload: dict[str, Any],
    original: dict[str, Any] | None = None,
    *,
    original_order: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    if (
        payload.get("schema") != SCHEMA
        or payload.get("seed") != SEED
        or payload.get("selection_seed") != SEED
        or payload.get("runtime_seed") != RUNTIME_SEED
    ):
        raise DataError("data identity changed")
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != 2112:
        raise DataError("case inventory changed")
    training = [row for row in cases if row.get("study_split") == "training"]
    validation = [row for row in cases if row.get("study_split") == "validation"]
    if len(training) != 2048 or len(validation) != 64:
        raise DataError("split inventory changed")
    if len({row["id"] for row in cases}) != 2112 or len(
        {row["article_sha256"] for row in cases}
    ) != 2112:
        raise DataError("case or article identities are not unique")
    if original is not None:
        expected = [
            row for row in original["cases"] if row.get("study_split") == "training"
        ]
        if training[:128] != expected or payload.get("reused_training_ids") != original.get(
            "training_ids"
        ):
            raise DataError("original 128 TRAIN rows changed")
        if [row["case_id"] for row in payload.get("training_order", [])[:128]] != [
            row["case_id"] for row in original["training_order"]
        ]:
            raise DataError("original 128 TRAIN order changed")
    proof = payload.get("granite_prefix_quartile_matching")
    if not isinstance(proof, dict):
        raise DataError("quartile proof missing")
    for bucket in BUCKETS:
        bucket_proof = proof.get(bucket)
        if not isinstance(bucket_proof, dict):
            raise DataError("quartile proof changed")
        cuts = bucket_proof.get("cut_prefix_token_article_tuples")
        if not isinstance(cuts, list) or len(cuts) != 3:
            raise DataError("quartile cuts changed")
        counts = {
            "original": {label: 0 for label in STRATA},
            "new": {label: 0 for label in STRATA},
            "dev": {label: 0 for label in STRATA},
        }
        for index, row in enumerate(cases):
            if row["prefix_bucket"] != bucket:
                continue
            expected_label = stratum(row, proof)
            if index < 128:
                counts["original"][expected_label] += 1
            else:
                if row.get("granite_prefix_quantile_stratum") != expected_label:
                    raise DataError("quartile label changed")
                counts["dev" if row["study_split"] == "validation" else "new"][
                    expected_label
                ] += 1
        if counts != {
            "original": {label: 16 for label in STRATA},
            "new": {label: 240 for label in STRATA},
            "dev": {label: 8 for label in STRATA},
        }:
            raise DataError(f"quartile counts changed: {counts}")
    training_ids = [row["id"] for row in training]
    declared_order = payload.get("training_order")
    reused_ids = payload.get("reused_training_ids")
    if not isinstance(declared_order, list) or not isinstance(reused_ids, list):
        raise DataError("training order changed")
    if original is not None:
        replay_order = original["training_order"]
    elif original_order is not None:
        replay_order = list(original_order)
    else:
        # The standalone artifact can prove that the replay prefix is an exact
        # permutation of the declared reused cohort. The producer separately
        # binds its order to the accepted narrow-prefix reference.
        replay_order = declared_order[:128]
    if any(not isinstance(row, Mapping) for row in replay_order):
        raise DataError("original replay prefix changed")
    replay_ids = [row.get("case_id") for row in replay_order]
    if (
        len(replay_ids) != 128
        or len(set(replay_ids)) != 128
        or set(replay_ids) != set(reused_ids)
    ):
        raise DataError("original replay prefix changed")
    order = training_order(replay_order, payload.get("new_training_ids", []))
    if (
        payload.get("training_ids") != training_ids
        or payload.get("new_training_ids") != training_ids[128:]
        or payload.get("training_order") != order
        or payload.get("training_order_sha256") != canonical(order)
        or payload.get("training_schedule") != order
        or payload.get("training_schedule_sha256") != canonical(order)
        or {row["case_id"] for row in order} != set(training_ids)
    ):
        raise DataError("training order changed")
    reused = payload.get("capture_reuse_ids")
    required = payload.get("capture_required_ids")
    if (
        not isinstance(reused, list)
        or not isinstance(required, list)
        or len(reused) != 128
        or len(required) != 1984
        or set(reused) & set(required)
        or set(reused) | set(required) != {row["id"] for row in cases}
    ):
        raise DataError("capture reuse inventory changed")
    validation_ids = [row["id"] for row in validation]
    wrong = payload.get("wrong_source_ids")
    if payload.get("validation_ids") != validation_ids or not isinstance(wrong, dict):
        raise DataError("DEV identity changed")
    evidence = []
    index = {row["id"]: row for row in validation}
    for bucket in BUCKETS:
        group = [row["id"] for row in validation if row["prefix_bucket"] == bucket]
        for position, case_id in enumerate(group):
            donor = group[(position + 1) % len(group)]
            if wrong.get(case_id) != donor or donor == case_id:
                raise DataError("wrong source control changed")
            evidence.append(
                {
                    "case_id": case_id,
                    "case_article_sha256": index[case_id]["article_sha256"],
                    "donor_case_id": donor,
                    "donor_article_sha256": index[donor]["article_sha256"],
                }
            )
    evidence = [
        next(row for row in evidence if row["case_id"] == case_id)
        for case_id in validation_ids
    ]
    if payload.get("wrong_source_evidence") != evidence:
        raise DataError("wrong source evidence changed")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise DataError("payload digest changed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parent
    original_path = root / "phi-granite-natural-pilot-v1/cases-v1.json"
    h_generalization_path = root / "phi-granite-pure-kl-generalization-v1/cases-v1.json"
    gh_duration_path = root / "natural-pure-kl-duration-v1/cases-v1.json"
    original = json.loads(original_path.read_text())
    original_prepare = load(
        root / "phi-granite-natural-pilot-v1/prepare_data.py", "coverage_original_prepare"
    )
    mesh_data = load(
        Path("research/router/research/real_kv_transfer/mesh_data.py").resolve(),
        "coverage_mesh_data",
    )
    rendering = load(
        root / "phi-granite-natural-pilot-v1/mesh_rendering.py",
        "coverage_mesh_rendering",
    )
    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            Path(record["path"]), local_files_only=True, use_fast=True
        )
        for alias, record in original["tokenizers"].items()
    }
    exposed = exposed_article_hashes(root, here)
    unavailable = set(exposed)
    proof = reference_quartiles(original)
    parquet_paths = [Path(record["path"]) for record in original["corpus"]["pin"]["files"]]
    pin_path = root / "data-scale-v1/corpus-pin.json"
    added_training = select_matched(
        split="train",
        study_split="training",
        per_stratum=240,
        candidate_count=8192,
        proof=proof,
        parquet_paths=parquet_paths,
        pin_path=pin_path,
        mesh_data=mesh_data,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=unavailable,
    )
    validation = select_matched(
        split="dev",
        study_split="validation",
        per_stratum=8,
        candidate_count=1024,
        proof=proof,
        parquet_paths=parquet_paths,
        pin_path=pin_path,
        mesh_data=mesh_data,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=unavailable,
    )
    historical_bindings = [
        file_binding(path)
        for path in (original_path, h_generalization_path, gh_duration_path)
    ]
    payload = build(
        original=original,
        added_training=added_training,
        validation=validation,
        proof=proof,
        exposed_count=len(exposed),
        exposed_sha256=canonical(sorted(exposed)),
        historical_bindings=historical_bindings,
    )
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
