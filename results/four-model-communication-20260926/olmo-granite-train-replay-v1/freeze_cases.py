from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


BUCKETS = ("approximately-256", "approximately-512")
POSITIONS = (16, 48, 80, 112, 144, 176, 208, 240)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class FreezeError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.is_symlink():
        raise FreezeError(f"input is not a regular file: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def _ids(value: Any, count: int, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) != count
        or len(set(value)) != count
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise FreezeError(f"{label} changed")
    return value


def select_cases(data: Mapping[str, Any]) -> dict[str, Any]:
    if data.get("schema") != "olmo-granite-route-cases/v1":
        raise FreezeError("route data schema changed")
    training_ids = _ids(data.get("training_ids"), 2048, "training IDs")
    cases = data.get("training_cases")
    order = data.get("training_order")
    if not isinstance(cases, list) or len(cases) != 2048:
        raise FreezeError("training cases changed")
    if not isinstance(order, list) or len(order) != 2048:
        raise FreezeError("training order changed")
    by_id: dict[str, Mapping[str, Any]] = {}
    for case in cases:
        if (
            not isinstance(case, Mapping)
            or case.get("id") not in training_ids
            or case.get("split") != "train"
            or case.get("study_split") != "training"
            or case.get("prefix_bucket") not in BUCKETS
            or not isinstance(case.get("article_sha256"), str)
        ):
            raise FreezeError("training case contract changed")
        by_id[str(case["id"])] = case
    if len(by_id) != 2048:
        raise FreezeError("training case identities changed")
    ordered: list[tuple[int, str]] = []
    for step, row in enumerate(order, 1):
        if (
            not isinstance(row, Mapping)
            or row.get("step") != step
            or row.get("epoch") != 1
            or row.get("case_id") not in by_id
        ):
            raise FreezeError("training order contract changed")
        ordered.append((step, str(row["case_id"])))
    if [case_id for _, case_id in ordered] != training_ids:
        raise FreezeError("training IDs and order differ")

    records = []
    for bucket in BUCKETS:
        bucket_order = [(step, case_id) for step, case_id in ordered if by_id[case_id]["prefix_bucket"] == bucket]
        if len(bucket_order) != 1024:
            raise FreezeError("per-bucket training order changed")
        for quartile in range(4):
            start = quartile * 256
            for position in POSITIONS:
                original_step, case_id = bucket_order[start + position - 1]
                case = by_id[case_id]
                records.append(
                    {
                        "case_id": case_id,
                        "article_sha256": case["article_sha256"],
                        "prefix_bucket": bucket,
                        "order_quartile": quartile + 1,
                        "position_within_quartile": position,
                        "quartile_offset": start,
                        "bucket_order_position": start + position,
                        "original_step": original_step,
                    }
                )
    for bucket in BUCKETS:
        bucket_records = [row for row in records if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_records):
            donor = bucket_records[(index + 1) % len(bucket_records)]
            if (
                donor["case_id"] == row["case_id"]
                or donor["article_sha256"] == row["article_sha256"]
            ):
                raise FreezeError("wrong-source cyclic donor is not article-disjoint")
            row["wrong_source_case_id"] = donor["case_id"]
            row["wrong_source_article_sha256"] = donor["article_sha256"]
    selected_ids = [row["case_id"] for row in records]
    if len(records) != 64 or len(set(selected_ids)) != 64:
        raise FreezeError("selected replay cohort changed")
    return {
        "schema": "olmo-granite-train-replay-selection/v1",
        "source_data_schema": data["schema"],
        "selection_basis": "original_training_order_only",
        "runtime_seed": 2026100222,
        "buckets": list(BUCKETS),
        "bucket_training_cases": 1024,
        "order_quartiles": 4,
        "cases_per_bucket_quartile": len(POSITIONS),
        "positions_within_each_quartile": list(POSITIONS),
        "records": records,
        "records_sha256": canonical(records),
        "selected_ids": selected_ids,
        "selected_ids_sha256": canonical(selected_ids),
        "wrong_source_plan": "cyclic_next_selected_case_within_bucket",
        "wrong_source_plan_sha256": canonical(
            [
                {
                    "case_id": row["case_id"],
                    "wrong_source_case_id": row["wrong_source_case_id"],
                }
                for row in records
            ]
        ),
        "cases": 64,
        "dev_or_validation_cases_accessed": False,
        "loss_or_metric_outcomes_used_for_selection": False,
        "selection_adaptive": False,
        **FLAGS,
    }


def validate_updates_after_selection(path: Path, selection: Mapping[str, Any]) -> dict[str, Any]:
    selected = {row["original_step"]: row["case_id"] for row in selection["records"]}
    matched: dict[int, str] = {}
    rows = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            rows += 1
            if row.get("step") != rows or not isinstance(row.get("case_id"), str):
                raise FreezeError("training update order changed")
            if rows in selected:
                if row["case_id"] != selected[rows]:
                    raise FreezeError("selected case and update differ")
                matched[rows] = row["case_id"]
    if rows != 2048 or matched != selected:
        raise FreezeError("training update crosslink changed")
    return {
        "rows": rows,
        "selected_rows_crosslinked": len(matched),
        "selection_performed_before_updates_loaded": True,
        "outcome_fields_copied": False,
    }


def freeze(
    *,
    data_path: Path,
    updates_path: Path,
    dependencies: Mapping[str, Path],
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    data = json.loads(data_path.read_text())
    selection = select_cases(data)
    update_crosslink = validate_updates_after_selection(updates_path, selection)
    dependency_bindings = {"data": binding(data_path), "updates": binding(updates_path)}
    dependency_bindings.update({name: binding(path) for name, path in dependencies.items()})
    dependency_record = {
        "schema": "olmo-granite-train-replay-dependencies/v1",
        "bindings": dependency_bindings,
        "updates_crosslink": update_crosslink,
        "selection_sha256": canonical(selection),
        **FLAGS,
    }
    output.mkdir(parents=False, exist_ok=False)
    selection_binding = write(output / "selection-v1.json", selection)
    selection_binding["path"] = "selection-v1.json"
    dependency_record["selection"] = selection_binding
    write(output / "dependency-bindings-v1.json", dependency_record)
    return selection, dependency_record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--updates", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--training-acceptance", type=Path, required=True)
    parser.add_argument("--source-physical", type=Path, required=True)
    parser.add_argument("--evaluation-comparison", type=Path, required=True)
    parser.add_argument("--evaluation-acceptance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    freeze(
        data_path=args.data,
        updates_path=args.updates,
        dependencies={
            "training_config": args.training_config,
            "training_acceptance": args.training_acceptance,
            "source_physical": args.source_physical,
            "evaluation_comparison": args.evaluation_comparison,
            "evaluation_acceptance": args.evaluation_acceptance,
        },
        output=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
