"""Freeze TRAIN-only layer-correspondence cohorts for two directed edges."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "layer-correspondence-audit-cases/v1"
SEED = 2026100115
SPLIT_COUNTS = {"fit": 4, "selection": 4, "validation": 8}
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")


class AuditDataError(RuntimeError):
    """The prospective audit cohort or its provenance changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuditDataError(f"cannot import {path}")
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


def _tokenizer_path(record: Mapping[str, Any], alias: str) -> Path:
    declared = Path(str(record["path"]))
    candidates = [declared]
    if alias == "qwen3":
        candidates.append(
            Path.home()
            / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507"
            / "snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
        )
    else:
        candidates.append(Path("/private/tmp/native-roster-tokenizers") / alias)
    path = next((candidate for candidate in candidates if candidate.is_dir()), None)
    if path is None:
        raise AuditDataError(f"pinned tokenizer unavailable: {alias}")
    for expected in record["files"]:
        file = path / expected["name"]
        if not file.is_file() or binding(file)["sha256"] != expected["sha256"]:
            raise AuditDataError(
                f"tokenizer binding changed: {alias}/{expected['name']}"
            )
    return path


def _positions(geometry: Mapping[str, Any], count: int) -> list[int]:
    regular = sorted(
        {
            int(piece["token"])
            for region in geometry["regions"]
            for piece in region.get("token_pieces", [])
        }
    )
    if len(regular) < count:
        raise AuditDataError("too few regular target positions")
    indices = [
        min(len(regular) - 1, (2 * index + 1) * len(regular) // (2 * count))
        for index in range(count)
    ]
    selected = [regular[index] for index in indices]
    if len(set(selected)) != count:
        raise AuditDataError("deterministic target positions are not unique")
    return selected


def _qwen_phi_stratum(case: Mapping[str, Any]) -> str:
    value = case.get("phi_prefix_quantile_stratum")
    if isinstance(value, int) and 1 <= value <= 4:
        return f"q{value}"
    if isinstance(value, str) and value in STRATA:
        return value
    raise AuditDataError("Qwen-Phi quartile label changed")


def _granite_strata(cases: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for bucket in BUCKETS:
        rows = sorted(
            (
                int(case["render_checks"]["granite"]["prefix_tokens"]),
                str(case["article_sha256"]),
                str(case["id"]),
            )
            for case in cases
            if case["prefix_bucket"] == bucket
        )
        if len(rows) != 64:
            raise AuditDataError("Phi-Granite TRAIN bucket changed")
        cuts = [rows[index][:2] for index in (15, 31, 47)]
        for length, article, case_id in rows:
            result[case_id] = f"q{1 + sum((length, article) > cut for cut in cuts)}"
    return result


def _assign(
    cases: Sequence[Mapping[str, Any]], edge: str, strata: Mapping[str, str]
) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for bucket in BUCKETS:
        for label in STRATA:
            rows = [
                case
                for case in cases
                if case["prefix_bucket"] == bucket and strata[str(case["id"])] == label
            ]
            ordered = sorted(
                rows,
                key=lambda case: (
                    hashlib.sha256(f"{SEED}:{edge}:{case['id']}".encode()).hexdigest(),
                    str(case["id"]),
                ),
            )[:16]
            if len(ordered) != 16:
                raise AuditDataError(f"insufficient {edge} cases for {bucket}/{label}")
            cursor = 0
            for split, count in SPLIT_COUNTS.items():
                for case in ordered[cursor : cursor + count]:
                    assignments[str(case["id"])] = split
                cursor += count
    if len(assignments) != 128:
        raise AuditDataError("audit split inventory changed")
    return assignments


def _fixed_map(source_layers: int, target_layers: int) -> list[int]:
    return [
        round(index * (source_layers - 1) / max(1, target_layers - 1))
        for index in range(target_layers)
    ]


def _edge(
    *,
    name: str,
    source_alias: str,
    target_alias: str,
    source_layers: int,
    source_width: int,
    target_layers: int,
    target_width: int,
    payload_path: Path,
    capture_path: Path,
    manifest: Mapping[str, Any],
    rendering: Any,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    payload = json.loads(payload_path.read_text())
    captures = json.loads(capture_path.read_text())
    training = [
        case for case in payload["cases"] if case.get("study_split") == "training"
    ]
    if name == "qwen3_to_phi3":
        strata = {str(case["id"]): _qwen_phi_stratum(case) for case in training}
    else:
        if len(training) != 128:
            raise AuditDataError("Phi-Granite original TRAIN inventory changed")
        strata = _granite_strata(training)
    assignments = _assign(training, name, strata)
    source_record = payload["tokenizers"][source_alias]
    target_record = payload["tokenizers"][target_alias]
    source_tokenizer = AutoTokenizer.from_pretrained(
        _tokenizer_path(source_record, source_alias),
        local_files_only=True,
        use_fast=True,
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        _tokenizer_path(target_record, target_alias),
        local_files_only=True,
        use_fast=True,
    )
    selected: list[dict[str, Any]] = []
    for case in training:
        case_id = str(case["id"])
        if case_id not in assignments:
            continue
        capture = captures.get(case_id)
        if (
            not isinstance(capture, dict)
            or capture.get("article_sha256") != case["article_sha256"]
        ):
            raise AuditDataError("source capture identity changed")
        if capture.get("shape", [None])[0] != source_layers:
            raise AuditDataError("source capture layer count changed")
        source_render = rendering.render_natural(
            source_tokenizer, case, scored_tokens=64
        )
        target_render = rendering.render_natural(
            target_tokenizer, case, scored_tokens=64
        )
        if (
            capture.get("prefill_proof", {}).get("consumed_input_ids")
            != source_render["prefix_ids"]
        ):
            raise AuditDataError("source capture prefix changed")
        expected_source = case["render_checks"][source_alias]["prefix_ids"]
        expected_target = case["render_checks"][target_alias]["prefix_ids"]
        if (
            len(source_render["prefix_ids"]) != expected_source["count"]
            or canonical(source_render["prefix_ids"]) != expected_source["sha256"]
            or len(target_render["prefix_ids"]) != expected_target["count"]
            or canonical(target_render["prefix_ids"]) != expected_target["sha256"]
        ):
            raise AuditDataError("rendered prefix binding changed")
        cka_positions = _positions(target_render["geometry"], 128)
        ridge_positions = [
            cka_positions[index] for index in (7, 23, 39, 55, 71, 87, 103, 119)
        ]
        selected.append(
            {
                "case_id": case_id,
                "article_sha256": case["article_sha256"],
                "prefix_bucket": case["prefix_bucket"],
                "quartile": strata[case_id],
                "audit_split": assignments[case_id],
                "raw_case": case,
                "capture": capture,
                "source_render": {
                    "prefix_ids": source_render["prefix_ids"],
                    "geometry": source_render["geometry"],
                    "prefix_sha256": source_render["prefix_sha256"],
                    "geometry_sha256": canonical(source_render["geometry"]),
                },
                "target_render": {
                    "prefix_ids": target_render["prefix_ids"],
                    "continuation_ids": target_render["continuation_ids"],
                    "geometry": target_render["geometry"],
                    "prefix_sha256": target_render["prefix_sha256"],
                    "geometry_sha256": canonical(target_render["geometry"]),
                },
                "cka_positions": cka_positions,
                "probe_positions": ridge_positions,
            }
        )
    selected.sort(
        key=lambda row: (
            tuple(SPLIT_COUNTS).index(row["audit_split"]),
            row["prefix_bucket"],
            row["quartile"],
            row["case_id"],
        )
    )
    models = manifest["models"]
    result = {
        "source_alias": source_alias,
        "target_alias": target_alias,
        "dimensions": {
            "source_layers": source_layers,
            "source_width": source_width,
            "target_layers": target_layers,
            "target_width": target_width,
        },
        "source_layers": source_layers,
        "target_layers": target_layers,
        "fixed_source_layer_map": _fixed_map(source_layers, target_layers),
        "source_model_spec": models[source_alias],
        "target_model_spec": models[target_alias],
        "source_payload": binding(payload_path),
        "source_capture_index": binding(capture_path),
        "cases": selected,
    }
    result["case_ids_sha256"] = canonical([row["case_id"] for row in selected])
    return result


def validate_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("schema") != SCHEMA or payload.get("seed") != SEED:
        raise AuditDataError("audit identity changed")
    edges = payload.get("edges")
    if not isinstance(edges, Mapping) or set(edges) != {
        "qwen3_to_phi3",
        "phi3_to_granite",
    }:
        raise AuditDataError("edge inventory changed")
    for edge, record in edges.items():
        cases = record.get("cases")
        if not isinstance(cases, list) or len(cases) != 128:
            raise AuditDataError("edge case inventory changed")
        if (
            len({row["case_id"] for row in cases}) != 128
            or len({row["article_sha256"] for row in cases}) != 128
        ):
            raise AuditDataError("edge identities are not unique")
        counts: dict[tuple[str, str, str], int] = {}
        for row in cases:
            key = (row["audit_split"], row["prefix_bucket"], row["quartile"])
            counts[key] = counts.get(key, 0) + 1
            source_render = row["source_render"]
            target_render = row["target_render"]
            if (
                source_render["geometry_sha256"] != canonical(source_render["geometry"])
                or target_render["geometry_sha256"]
                != canonical(target_render["geometry"])
                or len(row["cka_positions"]) != 128
                or len(set(row["cka_positions"])) != 128
                or len(row["probe_positions"]) != 8
                or not set(row["probe_positions"]).issubset(row["cka_positions"])
            ):
                raise AuditDataError("geometry or sampling contract changed")
        expected = {
            (split, bucket, stratum): count
            for split, count in SPLIT_COUNTS.items()
            for bucket in BUCKETS
            for stratum in STRATA
        }
        if counts != expected or record.get("case_ids_sha256") != canonical(
            [row["case_id"] for row in cases]
        ):
            raise AuditDataError(f"stratified split changed: {edge}")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise AuditDataError("payload digest changed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parent
    rendering_path = root / "natural-scale-pilot-v1/mesh_rendering.py"
    rendering = load(rendering_path, "layer_correspondence_rendering")
    manifest_path = root / "native-roster-preflight-v1/roster-manifest-v1.json"
    manifest = json.loads(manifest_path.read_text())
    edges = {
        "qwen3_to_phi3": _edge(
            name="qwen3_to_phi3",
            source_alias="qwen3",
            target_alias="phi3",
            source_layers=36,
            source_width=2048,
            target_layers=32,
            target_width=6144,
            payload_path=root / "natural-scale-pilot-v1/cases-v1.json",
            capture_path=root
            / "natural-scale-pilot-v1/retrieved-v1/gh200/run-v1/source/captures.json",
            manifest=manifest,
            rendering=rendering,
        ),
        "phi3_to_granite": _edge(
            name="phi3_to_granite",
            source_alias="phi3",
            target_alias="granite",
            source_layers=32,
            source_width=6144,
            target_layers=40,
            target_width=2048,
            payload_path=root / "phi-granite-natural-pilot-v1/cases-v1.json",
            capture_path=root
            / "phi-granite-natural-pilot-v1/retry-v3/retrieved-v1/h100/run-v1/source/captures.json",
            manifest=manifest,
            rendering=rendering,
        ),
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seed": SEED,
        "model_manifest": binding(manifest_path),
        "rendering_code": binding(rendering_path),
        "edges": edges,
        "audit_only": True,
        "route_heldout_claimed": False,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "winner_selected": False,
        "promotion_allowed": False,
    }
    payload["payload_sha256"] = canonical(payload)
    validate_payload(payload)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
