"""Prepare the frozen TRAIN-only direct Qwen-to-Granite diagnostic metadata."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SCHEMA = "qwen-granite-layer-correspondence-cases/v1"
EDGE = "qwen3_to_granite"
SEED = 2026100115
PROBES = (7, 23, 39, 55, 71, 87, 103, 119)
EXPECTED_SPLITS = {"fit": 32, "selection": 32, "validation": 64}
RENDERING_SHA256 = "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded"
SOURCE_MANIFEST_SHA256 = (
    "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
)
TARGET_MANIFEST_SHA256 = (
    "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
)


class PreparationError(RuntimeError):
    """The reviewed preparation contract changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Snapshot:
    path: Path
    raw: bytes
    binding: dict[str, Any]
    identity: tuple[int, int, int, int]


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def snapshot(path: Path) -> Snapshot:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise PreparationError(f"not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    if stat.S_ISLNK(current.st_mode) or _identity(before) != _identity(after):
        raise PreparationError(f"file changed while read: {path}")
    if _identity(after) != _identity(current):
        raise PreparationError(f"path identity changed: {path}")
    raw = b"".join(chunks)
    if len(raw) != after.st_size:
        raise PreparationError(f"short read: {path}")
    return Snapshot(
        path=path,
        raw=raw,
        binding={
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        identity=_identity(after),
    )


def parse_json(item: Snapshot) -> dict[str, Any]:
    value = json.loads(item.raw)
    if not isinstance(value, dict):
        raise PreparationError(f"JSON object required: {item.path}")
    return value


def same_content(binding: Mapping[str, Any], item: Snapshot) -> bool:
    return (
        binding.get("bytes") == item.binding["bytes"]
        and binding.get("sha256") == item.binding["sha256"]
    )


def load_module(item: Snapshot, name: str) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(item.path))
    if spec is None:
        raise PreparationError("cannot construct rendering module")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(item.raw, str(item.path), "exec"), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def positions(geometry: Mapping[str, Any], count: int = 128) -> list[int]:
    regular = sorted(
        {
            int(piece["token"])
            for region in geometry["regions"]
            for piece in region.get("token_pieces", [])
        }
    )
    if len(regular) < count:
        raise PreparationError("too few regular Granite positions")
    indices = [
        min(len(regular) - 1, (2 * index + 1) * len(regular) // (2 * count))
        for index in range(count)
    ]
    chosen = [regular[index] for index in indices]
    if len(set(chosen)) != count:
        raise PreparationError("Granite diagnostic positions are not unique")
    return chosen


def _validate_review(
    proposal: Snapshot,
    plan: Snapshot,
    review: Mapping[str, Any],
) -> None:
    if (
        review.get("schema") != "qwen-granite-layer-proposal-independent-review/v1"
        or review.get("verdict") != "APPROVE_PROSPECTIVE_DIAGNOSTIC_PLAN"
        or review.get("gpu_ready") is not False
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise PreparationError("proposal review contract changed")
    bindings = review.get("bindings")
    if not isinstance(bindings, dict):
        raise PreparationError("proposal review bindings missing")
    if not same_content(bindings.get("PROPOSAL.md", {}), proposal):
        raise PreparationError("reviewed proposal changed")
    if not same_content(bindings.get("source-availability-plan-v1.json", {}), plan):
        raise PreparationError("reviewed availability plan changed")


def _validate_availability(
    plan: Mapping[str, Any],
    availability: Mapping[str, Any],
    plan_snapshot: Snapshot,
) -> list[dict[str, Any]]:
    if (
        availability.get("schema")
        != "qwen-granite-layer-current-source-stat-inventory/v1"
        or availability.get("historical_content_reverified") is not False
        or availability.get("current_sha256_verified") is not False
        or any(availability.get(key) is not False for key in FLAGS)
        or not same_content(availability.get("plan", {}), plan_snapshot)
    ):
        raise PreparationError("source availability receipt changed")
    counts = availability.get("counts")
    expected_counts = {
        "records": 128,
        "fit": 32,
        "selection": 32,
        "validation": 64,
        "unique_case_ids": 128,
        "unique_articles": 128,
        "unique_paths": 128,
        "unique_current_inodes": 128,
        "tensor_bytes_read": 0,
        "tensor_deserializations": 0,
        "historical_hashes_computed": 0,
    }
    if counts != expected_counts:
        raise PreparationError("source availability counts changed")
    rows = availability.get("path_stat_identities")
    if not isinstance(rows, list) or len(rows) != 128:
        raise PreparationError("source stat inventory changed")
    planned = plan.get("source_records")
    if not isinstance(planned, list) or len(planned) != 128:
        raise PreparationError("source plan inventory changed")
    for index, (row, expected) in enumerate(zip(rows, planned, strict=True)):
        if (
            row.get("order_index") != index
            or row.get("case_id") != expected.get("case_id")
            or row.get("article_sha256") != expected.get("article_sha256")
            or row.get("audit_split") != expected.get("audit_split")
            or row.get("path")
            != expected.get("accepted_source_binding", {}).get("path")
            or row.get("historical_sha256_lineage")
            != expected.get("accepted_source_binding", {}).get("sha256")
            or row.get("historical_content_reverified") is not False
            or row.get("current_sha256_verified") is not False
        ):
            raise PreparationError("source stat row lineage changed")
        stat_row = row.get("stat")
        if (
            not isinstance(stat_row, dict)
            or set(stat_row) != {"st_dev", "st_ino", "st_size", "st_mtime_ns"}
            or any(
                not isinstance(stat_row[key], int) or stat_row[key] < 0
                for key in stat_row
            )
            or stat_row["st_size"]
            != expected.get("accepted_source_binding", {}).get("bytes")
        ):
            raise PreparationError("source stat identity changed")
    return rows


def _validate_availability_acceptance(
    acceptance: Mapping[str, Any],
    availability: Snapshot,
    plan: Snapshot,
    review: Snapshot,
) -> None:
    if (
        acceptance.get("schema")
        != "qwen-granite-layer-source-availability-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_CURRENT_SOURCE_STAT_AVAILABILITY"
        or acceptance.get("records") != 128
        or acceptance.get("unique_current_inodes") != 128
        or acceptance.get("historical_content_reverified") is not False
        or acceptance.get("current_sha256_verified") is not False
        or acceptance.get("historical_hashes_computed") != 0
        or acceptance.get("tensor_bytes_read") != 0
        or acceptance.get("tensor_deserializations") != 0
        or acceptance.get("exit_code") != 0
        or acceptance.get("reaped") is not True
        or any(acceptance.get(key) is not False for key in FLAGS)
    ):
        raise PreparationError("availability acceptance contract changed")
    bindings = acceptance.get("bindings")
    if not isinstance(bindings, dict):
        raise PreparationError("availability acceptance bindings missing")
    for name, item in (
        ("source-availability-v1.json", availability),
        ("source-availability-plan-v1.json", plan),
        ("proposal-independent-review-v1.json", review),
    ):
        if not same_content(bindings.get(name, {}), item):
            raise PreparationError(f"accepted availability input changed: {name}")


def _tokenizer_snapshots(
    directory: Path, target_spec: Mapping[str, Any]
) -> dict[str, Snapshot]:
    manifest = target_spec.get("artifact_manifest", {})
    expected = {
        str(row["path"]): row
        for row in manifest.get("files", [])
        if str(row.get("path"))
        in {
            "added_tokens.json",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        }
    }
    if len(expected) != 8:
        raise PreparationError("Granite tokenizer manifest changed")
    result: dict[str, Snapshot] = {}
    for name, binding in expected.items():
        item = snapshot(directory / name)
        if not same_content(binding, item):
            raise PreparationError(f"Granite tokenizer file changed: {name}")
        result[name] = item
    return result


def _materialize_tokenizer(
    snapshots: Mapping[str, Snapshot], factory: Callable[[Path], Any]
) -> Any:
    with tempfile.TemporaryDirectory(prefix="qg-layer-tokenizer-") as temporary:
        directory = Path(temporary)
        for name, item in snapshots.items():
            path = directory / name
            path.write_bytes(item.raw)
        return factory(directory)


def default_tokenizer_factory(path: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)


def prepare_payload(
    *,
    source: Mapping[str, Any],
    plan: Mapping[str, Any],
    availability: Mapping[str, Any],
    current_stats: Sequence[dict[str, Any]],
    proposal_binding: Mapping[str, Any],
    review_binding: Mapping[str, Any],
    plan_binding: Mapping[str, Any],
    availability_binding: Mapping[str, Any],
    availability_acceptance_binding: Mapping[str, Any],
    rendering_binding: Mapping[str, Any],
    rendering: Any,
    tokenizer: Any,
    tokenizer_bindings: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    source_edge = source.get("edges", {}).get("qwen3_to_phi3")
    granite_edge = source.get("edges", {}).get("phi3_to_granite")
    if not isinstance(source_edge, dict) or not isinstance(granite_edge, dict):
        raise PreparationError("accepted constituent edges missing")
    if (
        source_edge.get("source_layers") != 36
        or source_edge.get("dimensions", {}).get("source_width") != 2048
        or source_edge.get("source_model_spec", {})
        .get("artifact_manifest", {})
        .get("manifest_sha256")
        != SOURCE_MANIFEST_SHA256
        or granite_edge.get("target_layers") != 40
        or granite_edge.get("dimensions", {}).get("target_width") != 2048
        or granite_edge.get("target_model_spec", {})
        .get("artifact_manifest", {})
        .get("manifest_sha256")
        != TARGET_MANIFEST_SHA256
    ):
        raise PreparationError("model geometry or artifact lineage changed")
    cases = source_edge.get("cases")
    if not isinstance(cases, list) or len(cases) != 128 or len(current_stats) != 128:
        raise PreparationError("accepted case inventory changed")
    if (
        len({row.get("case_id") for row in cases}) != 128
        or len({row.get("article_sha256") for row in cases}) != 128
    ):
        raise PreparationError("accepted case identities changed")
    split_counts = {
        name: sum(row.get("audit_split") == name for row in cases)
        for name in EXPECTED_SPLITS
    }
    if split_counts != EXPECTED_SPLITS:
        raise PreparationError("accepted diagnostic roles changed")
    planned_ids = [row.get("case_id") for row in plan.get("source_records", [])]
    if planned_ids != [row.get("case_id") for row in cases]:
        raise PreparationError("accepted diagnostic order changed")

    prepared: list[dict[str, Any]] = []
    for index, (case, stat_row) in enumerate(zip(cases, current_stats, strict=True)):
        if (
            case.get("raw_case", {}).get("study_split") != "training"
            or case.get("raw_case", {}).get("split") != "train"
            or stat_row.get("case_id") != case.get("case_id")
            or stat_row.get("article_sha256") != case.get("article_sha256")
            or stat_row.get("order_index") != index
        ):
            raise PreparationError("case/stat TRAIN lineage changed")
        rendered = rendering.render_natural(
            tokenizer, case["raw_case"], scored_tokens=64
        )
        expected = case["raw_case"].get("render_checks", {}).get("granite", {})
        if (
            len(rendered["prefix_ids"]) != expected.get("prefix_ids", {}).get("count")
            or canonical(rendered["prefix_ids"])
            != expected.get("prefix_ids", {}).get("sha256")
            or len(rendered["continuation_ids"])
            != expected.get("continuation_ids", {}).get("count")
            or canonical(rendered["continuation_ids"])
            != expected.get("continuation_ids", {}).get("sha256")
        ):
            raise PreparationError("Granite rendering changed")
        cka_positions = positions(rendered["geometry"])
        probe_positions = [cka_positions[position] for position in PROBES]
        prepared.append(
            {
                "case_id": case["case_id"],
                "article_sha256": case["article_sha256"],
                "prefix_bucket": case["prefix_bucket"],
                "quartile": case["quartile"],
                "audit_split": case["audit_split"],
                "raw_case": case["raw_case"],
                "capture": case["capture"],
                "source_render": case["source_render"],
                "source_current_stat": stat_row,
                "target_render": {
                    "prefix_ids": rendered["prefix_ids"],
                    "continuation_ids": rendered["continuation_ids"],
                    "geometry": rendered["geometry"],
                    "prefix_sha256": rendered["prefix_sha256"],
                    "geometry_sha256": canonical(rendered["geometry"]),
                },
                "cka_positions": cka_positions,
                "probe_positions": probe_positions,
            }
        )
    edge = {
        "source_alias": "qwen3",
        "target_alias": "granite",
        "dimensions": {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 40,
            "target_width": 2048,
        },
        "source_layers": 36,
        "target_layers": 40,
        "fixed_source_layer_map": [round(index * 35 / 39) for index in range(40)],
        "source_model_spec": source_edge["source_model_spec"],
        "target_model_spec": granite_edge["target_model_spec"],
        "source_payload": source_edge["source_payload"],
        "source_capture_index": source_edge["source_capture_index"],
        "case_ids_sha256": canonical([row["case_id"] for row in prepared]),
        "cases": prepared,
    }
    return {
        "schema": SCHEMA,
        "seed": SEED,
        "audit_only": True,
        "route_heldout_claimed": False,
        "edges": {EDGE: edge},
        "bindings": {
            "proposal": dict(proposal_binding),
            "proposal_review": dict(review_binding),
            "source_availability_plan": dict(plan_binding),
            "source_availability": dict(availability_binding),
            "source_availability_acceptance": dict(availability_acceptance_binding),
            "rendering_code": dict(rendering_binding),
            "granite_tokenizer_files": {
                name: dict(value) for name, value in sorted(tokenizer_bindings.items())
            },
        },
        "limitations": {
            "articles": "previously_exposed_train",
            "outer_role": "probe_internal_only",
            "fresh_quality_cohort": False,
            "historical_content_reverified": False,
            "current_sha256_verified": False,
            "new_cohort_selected": False,
            "new_tensor_files": 0,
        },
        **FLAGS,
    }


def revalidate(items: Sequence[Snapshot]) -> None:
    for item in items:
        current = item.path.lstat()
        if stat.S_ISLNK(current.st_mode) or _identity(current) != item.identity:
            raise PreparationError(f"reviewed input changed: {item.path}")


def write_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    opened = os.fstat(descriptor)
    owned = (opened.st_dev, opened.st_ino)

    def unlink_owned() -> None:
        try:
            current = path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == owned:
            path.unlink()

    try:
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise PreparationError("output write made no progress")
            view = view[written:]
        os.fsync(descriptor)
        if os.fstat(descriptor).st_size != len(raw):
            raise PreparationError("output length changed")
    except BaseException:
        os.close(descriptor)
        unlink_owned()
        raise
    os.close(descriptor)
    try:
        if snapshot(path).raw != raw:
            raise PreparationError("published output changed")
    except BaseException:
        unlink_owned()
        raise


def prepare(
    args: argparse.Namespace,
    tokenizer_factory: Callable[[Path], Any] = default_tokenizer_factory,
) -> dict[str, Any]:
    paths = [
        args.source_cases,
        args.source_plan,
        args.source_availability,
        args.source_availability_acceptance,
        args.proposal,
        args.proposal_review,
        args.rendering,
    ]
    items = [snapshot(path) for path in paths]
    (
        source_item,
        plan_item,
        availability_item,
        availability_acceptance_item,
        proposal_item,
        review_item,
        rendering_item,
    ) = items
    if rendering_item.binding["sha256"] != RENDERING_SHA256:
        raise PreparationError("rendering implementation changed")
    plan = parse_json(plan_item)
    accepted_cases = plan.get("prerequisite_bindings", {}).get("accepted_cases", {})
    if not same_content(accepted_cases, source_item):
        raise PreparationError("accepted source cases changed")
    source = parse_json(source_item)
    availability = parse_json(availability_item)
    availability_acceptance = parse_json(availability_acceptance_item)
    review = parse_json(review_item)
    _validate_review(proposal_item, plan_item, review)
    current_stats = _validate_availability(plan, availability, plan_item)
    _validate_availability_acceptance(
        availability_acceptance, availability_item, plan_item, review_item
    )
    rendering = load_module(rendering_item, "qg_layer_correspondence_rendering")
    target_spec = source["edges"]["phi3_to_granite"]["target_model_spec"]
    tokenizer_items = _tokenizer_snapshots(args.granite_tokenizer, target_spec)
    tokenizer = _materialize_tokenizer(tokenizer_items, tokenizer_factory)
    payload = prepare_payload(
        source=source,
        plan=plan,
        availability=availability,
        current_stats=current_stats,
        proposal_binding=proposal_item.binding,
        review_binding=review_item.binding,
        plan_binding=plan_item.binding,
        availability_binding=availability_item.binding,
        availability_acceptance_binding=availability_acceptance_item.binding,
        rendering_binding=rendering_item.binding,
        rendering=rendering,
        tokenizer=tokenizer,
        tokenizer_bindings={
            name: item.binding for name, item in tokenizer_items.items()
        },
    )
    revalidate([*items, *tokenizer_items.values()])
    write_exclusive(args.output, payload)
    return payload


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--source-cases",
        type=Path,
        default=CAMPAIGN / "layer-correspondence-audit-v1/cases-v1.json",
    )
    result.add_argument(
        "--source-plan", type=Path, default=HERE / "source-availability-plan-v1.json"
    )
    result.add_argument(
        "--source-availability", type=Path, default=HERE / "source-availability-v1.json"
    )
    result.add_argument(
        "--source-availability-acceptance",
        type=Path,
        default=HERE / "source-availability-independent-acceptance-v1.json",
    )
    result.add_argument("--proposal", type=Path, default=HERE / "PROPOSAL.md")
    result.add_argument(
        "--proposal-review",
        type=Path,
        default=HERE / "proposal-independent-review-v1.json",
    )
    result.add_argument(
        "--rendering",
        type=Path,
        default=CAMPAIGN / "layer-correspondence-audit-v1/mesh_rendering.py",
    )
    result.add_argument(
        "--granite-tokenizer",
        type=Path,
        default=Path("/private/tmp/native-roster-tokenizers/granite"),
    )
    result.add_argument("--output", type=Path, default=HERE / "cases-v1.json")
    return result


def main() -> None:
    args = parser().parse_args()
    payload = prepare(args)
    print(
        json.dumps(
            {
                "schema": payload["schema"],
                "edge": EDGE,
                "cases": len(payload["edges"][EDGE]["cases"]),
                "output": str(args.output),
                **FLAGS,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
