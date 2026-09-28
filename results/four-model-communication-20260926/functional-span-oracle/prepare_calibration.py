#!/usr/bin/env python3
"""Prepare a sealed, calibration-only manifest for the functional-span oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from transformers import AutoTokenizer


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "research"))

from router.research.real_kv_transfer.mesh_campaign import digest, file_digest  # noqa: E402
from router.research.real_kv_transfer.mesh_rendering import (  # noqa: E402
    render_case,
    render_natural,
)


ROOT = REPO / "results/four-model-communication-20260926"
SCHEMA = "mesh-functional-span-calibration/v1"
EXPECTED_CHECKPOINT_SHA256 = "787a01042c7127ef6052cc62dc65051eee9827d727c134fb62c47dd74367befe"
EXPECTED_SELECTION_SHA256 = "66616d29b7cc8720ac762f0bf46bb20d27fcaae291ec0580199bc284c391eb71"
NATURAL_PROBE_TEXTS = ("\n\nSummary:", "\n\nMain topic:", "\n\nKey facts:")

DEFAULT_SELECTION = ROOT / "layer-oracle-diagnostic/selection.json"
DEFAULT_EXACT = ROOT / "data-v1/dev-exact.json"
DEFAULT_NATURAL = ROOT / "data-v1/dev-natural.json"
DEFAULT_MANIFEST = ROOT / "candidate-v3-frozen-local.json"
DEFAULT_CHECKPOINT = ROOT / "mps-qwen-phi-train-scale-v1-memory1/best.pt"
DEFAULT_SOURCE_CAPTURE = ROOT / "mps-capture-qwen3-dev-v1"
DEFAULT_TARGET_CAPTURE = ROOT / "mps-capture-phi3-dev-v1"
DEFAULT_HYPOTHESIS = ROOT / "functional-span-hypothesis.json"
DEFAULT_OUTPUT = Path(__file__).with_name("calibration-manifest.json")

_TOP_KEYS = {"schema", "quality_certified", "oracle_target_prefill_used", "bindings", "policy", "cases"}
_CASE_KEYS = {
    "case_id", "category", "original_case_sha256", "prefix_ids", "prefix_geometry",
    "prefix_text_sha256", "prefix_ids_sha256", "prefix_geometry_sha256", "captures", "probes",
}
_CAPTURE_KEYS = {
    "index_entry_sha256", "file", "tensor_sha256", "case_sha256", "prefix_tokens",
    "geometry", "geometry_sha256",
}
_PROBE_KEYS = {"probe_id", "probe_kind", "probe_text", "suffix_ids", "suffix_ids_sha256"}
_BINDING_KEYS = {
    "checkpoint", "selection", "source_files", "manifest", "source_capture",
    "target_capture", "prepare_code_sha256", "hypothesis",
}
_CAPTURE_SET_KEYS = {"root", "index_path", "index_sha256", "config_sha256", "done_sha256"}
_POLICY = {
    "fit_objective": "temperature_1_native_teacher_kl_only",
    "expected_answer_usage": "calibration_accuracy_diagnostic_only",
    "original_exact_question_and_answer_sealed": True,
    "original_natural_continuation_never_exported": True,
    "checkpoint_promotion_allowed": False,
}


def canonical_digest(value: Any) -> str:
    """SHA-256 of canonical compact JSON, shared with the experiment modules."""

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO / value


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON artifact: {path}") from exc


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def natural_probe_specs(tokenizer: Any) -> list[dict[str, Any]]:
    """Build fixed natural probes without accepting a case or continuation."""

    probes = []
    for index, text in enumerate(NATURAL_PROBE_TEXTS):
        suffix_ids = [int(value) for value in tokenizer.encode(text, add_special_tokens=False)]
        if not suffix_ids:
            raise ValueError("natural calibration probe tokenized to an empty sequence")
        probes.append(
            {
                "probe_id": f"natural-{index + 1}",
                "probe_kind": "natural_literal",
                "probe_text": text,
                "suffix_ids": suffix_ids,
                "suffix_ids_sha256": digest(suffix_ids),
            }
        )
    return probes


def _answer_request(question: str) -> str:
    return question + " Reply with only the single lowercase value, without explanation."


def _comparison_specs(case: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    candidates = [record for record in case["records"] if record.get("candidate") is True]
    if len(candidates) != 8:
        raise ValueError("comparison calibration requires exactly eight candidates")
    winner = max(candidates, key=lambda record: int(record["score"]))
    nonwinners = [record for record in candidates if record is not winner]
    first, second = nonwinners[:4], nonwinners[4:]

    def listed(records: Sequence[Mapping[str, Any]]) -> str:
        return ", ".join(str(record["key"]) for record in records)

    def extreme(
        probe_id: str, kind: str, records: Sequence[Mapping[str, Any]], highest: bool
    ) -> tuple[str, str, str, str]:
        adjective = "highest" if highest else "lowest"
        chosen = (max if highest else min)(records, key=lambda record: int(record["score"]))
        question = _answer_request(
            f"Among candidate records {listed(records)}, what color label has the {adjective} numerical score?"
        )
        return probe_id, kind, question, str(chosen["value"])

    def pair(probe_id: str, records: Sequence[Mapping[str, Any]]) -> tuple[str, str, str, str]:
        left, right = records
        chosen = max(records, key=lambda record: int(record["score"]))
        question = _answer_request(
            f"Between candidate records {left['key']} and {right['key']}, which color label has the higher numerical score?"
        )
        return probe_id, "pairwise_nonwinner", question, str(chosen["value"])

    return [
        extreme("comparison-min-all", "minimum_all_candidates", candidates, False),
        extreme("comparison-max-partition-1", "maximum_nonwinner_partition", first, True),
        extreme("comparison-max-partition-2", "maximum_nonwinner_partition", second, True),
        extreme("comparison-min-partition-1", "minimum_nonwinner_partition", first, False),
        extreme("comparison-min-partition-2", "minimum_nonwinner_partition", second, False),
        pair("comparison-pair-1", nonwinners[:2]),
        pair("comparison-pair-2", nonwinners[2:4]),
    ]


def _exact_specs(case: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    if case["category"] == "comparison":
        return _comparison_specs(case)
    records = list(case["records"])
    original = [record for record in records if str(record["key"]) in case["question"]]
    if len(records) != 8 or len(original) != 1:
        raise ValueError("exact calibration requires eight records and one held-out key")
    held_out = original[0]
    return [
        (
            f"{case['category']}-{index + 1}",
            "alternate_record",
            str(case["question"]).replace(str(held_out["key"]), str(record["key"])),
            str(record["value"]),
        )
        for index, record in enumerate(records)
        if record is not held_out
    ]


def exact_probe_specs(
    tokenizer: Any, case: Mapping[str, Any], sealed: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Render seven disjoint exact probes while preserving the sealed prefix."""

    probes = []
    for probe_id, kind, question, answer in _exact_specs(case):
        view = {**case, "question": question}
        rendered = render_case(tokenizer, view)
        if (
            rendered["prefix_ids"] != sealed["prefix_ids"]
            or rendered["geometry"] != sealed["geometry"]
            or _sha_text(rendered["prefix"]) != _sha_text(str(sealed["prefix"]))
        ):
            raise ValueError("calibration query changes the sealed exact prefix")
        if question == case["question"] or answer == case["answer"]:
            raise ValueError("calibration probe exposes the sealed evaluation question or answer")
        suffix_ids = [int(value) for value in rendered["suffix_ids"]]
        probes.append(
            {
                "probe_id": probe_id,
                "probe_kind": kind,
                # Store the complete rendered suffix text so the isolated fit
                # process can derive contextual answer token boundaries without
                # loading the original case or its sealed evaluation suffix.
                "probe_text": rendered["suffix"],
                "suffix_ids": suffix_ids,
                "suffix_ids_sha256": digest(suffix_ids),
                "expected_answer": answer,
            }
        )
    if len(probes) != 7:
        raise ValueError("every exact case requires seven calibration probes")
    return probes


def _capture_binding(root: Path, row: Mapping[str, Any], case_sha256: str) -> dict[str, Any]:
    if row.get("case_sha256") != case_sha256:
        raise ValueError("capture index entry has a different original case fingerprint")
    relative = row.get("file")
    if not isinstance(relative, str) or not relative:
        raise ValueError("capture tensor path is invalid")
    tensor_path = (root / relative).resolve()
    if not tensor_path.is_relative_to(root.resolve()) or not tensor_path.is_file():
        raise ValueError("capture tensor path escapes its root or is missing")
    if file_digest(tensor_path) != row.get("tensor_sha256"):
        raise ValueError("capture tensor fingerprint mismatch")
    geometry = row.get("geometry")
    prefix_tokens = row.get("prefix_tokens")
    if not isinstance(geometry, dict) or not isinstance(prefix_tokens, int):
        raise ValueError("capture index geometry is invalid")
    return {
        "index_entry_sha256": canonical_digest(row),
        "file": relative,
        "tensor_sha256": row["tensor_sha256"],
        "case_sha256": row["case_sha256"],
        "prefix_tokens": prefix_tokens,
        "geometry": geometry,
        "geometry_sha256": digest(geometry),
    }


def _capture_set_binding(root: Path) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    files = {name: root / name for name in ("index.json", "config.json", "DONE.json")}
    if any(not path.is_file() for path in files.values()):
        raise ValueError(f"capture set is incomplete: {root}")
    rows = _load_json(files["index.json"])
    if not isinstance(rows, list) or not rows:
        raise ValueError("capture index must be a non-empty list")
    by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("capture index contains duplicate case IDs")
    binding = {
        "root": str(root),
        "index_path": str(files["index.json"]),
        "index_sha256": file_digest(files["index.json"]),
        "config_sha256": file_digest(files["config.json"]),
        "done_sha256": file_digest(files["DONE.json"]),
    }
    return binding, by_id


def _load_selected_cases(
    selection_path: Path,
    exact_path: Path,
    natural_path: Path,
    expected_selection_sha256: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selection = _load_json(selection_path)
    frozen_selection = {
        "source_files": selection.get("source_files"),
        "cases": selection.get("cases"),
        "selection_rule": selection.get("selection_rule"),
    }
    if digest(frozen_selection) != selection.get("selection_sha256"):
        raise ValueError("selection fingerprint is invalid")
    if (
        expected_selection_sha256 is not None
        and selection.get("selection_sha256") != expected_selection_sha256
    ):
        raise ValueError("selection identity differs from the frozen 12-case panel")
    for name, path in (("dev_exact", exact_path), ("dev_natural", natural_path)):
        record = selection.get("source_files", {}).get(name, {})
        recorded_path = record.get("path")
        if (
            not isinstance(recorded_path, str)
            or _resolve(recorded_path).resolve() != path.resolve()
            or file_digest(path) != record.get("sha256")
        ):
            raise ValueError(f"selection source file changed: {name}")
    source_cases = _load_json(exact_path) + _load_json(natural_path)
    by_id = {case["id"]: case for case in source_cases}
    selected = []
    for record in selection.get("cases", []):
        case = by_id.get(record.get("id"))
        if case is None or digest(case) != record.get("case_sha256"):
            raise ValueError("selected original case changed")
        selected.append(case)
    if len(selected) != 12 or len({case["id"] for case in selected}) != 12:
        raise ValueError("calibration requires the frozen 12 unique cases")
    counts = {
        category: sum(
            ("natural" if "continuation" in case else case["category"]) == category
            for case in selected
        )
        for category in ("comparison", "lookup", "prose", "relation", "natural")
    }
    if counts != {"comparison": 2, "lookup": 2, "prose": 2, "relation": 2, "natural": 4}:
        raise ValueError("calibration selection category counts differ from the frozen panel")
    return selection, selected


def build_manifest(
    *,
    selection_path: Path,
    exact_path: Path,
    natural_path: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    source_capture: Path,
    target_capture: Path,
    hypothesis_path: Path,
    expected_checkpoint_sha256: str | None = EXPECTED_CHECKPOINT_SHA256,
    expected_selection_sha256: str | None = EXPECTED_SELECTION_SHA256,
) -> dict[str, Any]:
    """Build the only artifact that calibration fitting is allowed to read."""

    selection, cases = _load_selected_cases(
        selection_path, exact_path, natural_path, expected_selection_sha256
    )
    checkpoint_sha256 = file_digest(checkpoint_path)
    if expected_checkpoint_sha256 is not None and checkpoint_sha256 != expected_checkpoint_sha256:
        raise ValueError("checkpoint differs from the frozen selected step 4608")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("schema") != "mesh-directed-adapter/v2" or checkpoint.get("step") != 4608:
        raise ValueError("functional-span calibration requires the selected V2 step-4608 checkpoint")
    checkpoint_step = int(checkpoint["step"])
    del checkpoint

    model_manifest = _load_json(manifest_path)
    phi = model_manifest.get("models", {}).get("phi3", {})
    artifact_sha = phi.get("artifact_manifest", {}).get("manifest_sha256")
    if not isinstance(artifact_sha, str) or not artifact_sha:
        raise ValueError("Phi model artifact manifest is not frozen")
    tokenizer = AutoTokenizer.from_pretrained(
        phi["path"], use_fast=True, trust_remote_code=False
    )
    source_binding, source_rows = _capture_set_binding(source_capture)
    target_binding, target_rows = _capture_set_binding(target_capture)

    safe_cases = []
    for case in cases:
        case_sha256 = digest(case)
        natural = "continuation" in case
        rendered = render_natural(tokenizer, case) if natural else render_case(tokenizer, case)
        prefix_text = rendered["prefix_text"] if natural else rendered["prefix"]
        prefix_ids = [int(value) for value in rendered["prefix_ids"]]
        prefix_geometry = rendered["geometry"]
        source = _capture_binding(source_capture, source_rows[case["id"]], case_sha256)
        target = _capture_binding(target_capture, target_rows[case["id"]], case_sha256)
        if target["geometry"] != prefix_geometry or target["prefix_tokens"] != len(prefix_ids):
            raise ValueError("target capture geometry differs from sealed Phi rendering")
        probes = natural_probe_specs(tokenizer) if natural else exact_probe_specs(tokenizer, case, rendered)
        safe_cases.append(
            {
                "case_id": case["id"],
                "category": "natural" if natural else case["category"],
                "original_case_sha256": case_sha256,
                "prefix_ids": prefix_ids,
                "prefix_geometry": prefix_geometry,
                "prefix_text_sha256": _sha_text(prefix_text),
                "prefix_ids_sha256": digest(prefix_ids),
                "prefix_geometry_sha256": digest(prefix_geometry),
                "captures": {"source": source, "target": target},
                "probes": probes,
            }
        )

    result = {
        "schema": SCHEMA,
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "bindings": {
            "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_sha256, "step": checkpoint_step},
            "selection": {
                "path": str(selection_path),
                "file_sha256": file_digest(selection_path),
                "selection_sha256": selection["selection_sha256"],
            },
            "source_files": selection["source_files"],
            "manifest": {
                "path": str(manifest_path),
                "sha256": file_digest(manifest_path),
                "target_identity": phi["identity"],
                "target_artifact_manifest_sha256": artifact_sha,
            },
            "source_capture": source_binding,
            "target_capture": target_binding,
            "prepare_code_sha256": file_digest(Path(__file__)),
            "hypothesis": {"path": str(hypothesis_path), "sha256": file_digest(hypothesis_path)},
        },
        "policy": dict(_POLICY),
        "cases": safe_cases,
    }
    validate_safe_manifest(result)
    return result


def validate_safe_manifest(value: Mapping[str, Any]) -> None:
    """Fail closed on fields that could disclose a sealed evaluation suffix."""

    if (
        set(value) != _TOP_KEYS
        or value.get("schema") != SCHEMA
        or value.get("quality_certified") is not False
        or value.get("oracle_target_prefill_used") is not True
        or value.get("policy") != _POLICY
    ):
        raise ValueError("calibration manifest top-level schema or fields are invalid")
    bindings = value.get("bindings")
    if not isinstance(bindings, dict) or set(bindings) != _BINDING_KEYS:
        raise ValueError("calibration manifest bindings are invalid")
    for side in ("source_capture", "target_capture"):
        capture_set = bindings.get(side)
        if not isinstance(capture_set, dict) or set(capture_set) != _CAPTURE_SET_KEYS:
            raise ValueError("calibration capture-set bindings are invalid")
    bound_hashes = (
        bindings.get("prepare_code_sha256"),
        bindings.get("checkpoint", {}).get("sha256"),
        bindings.get("selection", {}).get("file_sha256"),
        bindings.get("selection", {}).get("selection_sha256"),
        bindings.get("manifest", {}).get("sha256"),
        bindings.get("manifest", {}).get("target_artifact_manifest_sha256"),
        bindings.get("hypothesis", {}).get("sha256"),
        *(bindings[side][name] for side in ("source_capture", "target_capture")
          for name in ("index_sha256", "config_sha256", "done_sha256")),
    )
    if any(
        not isinstance(item, str)
        or len(item) != 64
        or any(character not in "0123456789abcdef" for character in item)
        for item in bound_hashes
    ):
        raise ValueError("calibration artifact fingerprint is invalid")
    cases = value.get("cases")
    if not isinstance(cases, list) or len(cases) != 12:
        raise ValueError("calibration manifest must contain exactly 12 cases")
    case_ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    if len(set(case_ids)) != 12 or any(not isinstance(case_id, str) or not case_id for case_id in case_ids):
        raise ValueError("calibration case IDs must be unique non-empty strings")
    counts = {
        category: sum(case.get("category") == category for case in cases)
        for category in ("comparison", "lookup", "prose", "relation", "natural")
    }
    if counts != {"comparison": 2, "lookup": 2, "prose": 2, "relation": 2, "natural": 4}:
        raise ValueError("calibration category counts differ from the frozen panel")
    for case in cases:
        if not isinstance(case, dict) or set(case) != _CASE_KEYS:
            raise ValueError("calibration case fields are not whitelisted")
        if (
            not isinstance(case["prefix_ids"], list)
            or not case["prefix_ids"]
            or any(isinstance(item, bool) or not isinstance(item, int) for item in case["prefix_ids"])
        ):
            raise ValueError("calibration prefix IDs are invalid")
        if case["prefix_ids_sha256"] != digest(case["prefix_ids"]):
            raise ValueError("calibration prefix ID fingerprint mismatch")
        if case["prefix_geometry_sha256"] != digest(case["prefix_geometry"]):
            raise ValueError("calibration prefix geometry fingerprint mismatch")
        captures = case.get("captures")
        if not isinstance(captures, dict) or set(captures) != {"source", "target"}:
            raise ValueError("calibration case must bind source and target captures")
        for side, capture in captures.items():
            if not isinstance(capture, dict) or set(capture) != _CAPTURE_KEYS:
                raise ValueError("calibration capture fields are not whitelisted")
            if capture["geometry_sha256"] != digest(capture["geometry"]):
                raise ValueError("calibration capture geometry fingerprint mismatch")
            if (
                capture["case_sha256"] != case["original_case_sha256"]
                or capture["prefix_tokens"] != capture["geometry"].get("token_count")
            ):
                raise ValueError("calibration capture case or token binding differs")
            original_entry = {
                "case_id": case["case_id"],
                "case_sha256": capture["case_sha256"],
                "file": capture["file"],
                "tensor_sha256": capture["tensor_sha256"],
                "geometry": capture["geometry"],
                "prefix_tokens": capture["prefix_tokens"],
            }
            if capture["index_entry_sha256"] != canonical_digest(original_entry):
                raise ValueError(f"calibration {side} capture entry fingerprint mismatch")
        target = captures["target"]
        if (
            target["prefix_tokens"] != len(case["prefix_ids"])
            or target["geometry"] != case["prefix_geometry"]
        ):
            raise ValueError("target capture differs from sealed Phi prefix")
        probes = case.get("probes")
        natural = case.get("category") == "natural"
        expected_count = 3 if natural else 7
        if not isinstance(probes, list) or len(probes) != expected_count:
            raise ValueError("calibration probe coverage is invalid")
        probe_ids = [probe.get("probe_id") for probe in probes if isinstance(probe, dict)]
        if len(set(probe_ids)) != expected_count:
            raise ValueError("calibration probe IDs must be unique per case")
        for probe in probes:
            expected_keys = _PROBE_KEYS if natural else _PROBE_KEYS | {"expected_answer"}
            if not isinstance(probe, dict) or set(probe) != expected_keys:
                raise ValueError("calibration probe fields are not whitelisted")
            if (
                not isinstance(probe["probe_text"], str)
                or not probe["probe_text"]
                or not isinstance(probe["suffix_ids"], list)
                or not probe["suffix_ids"]
                or any(isinstance(item, bool) or not isinstance(item, int) for item in probe["suffix_ids"])
            ):
                raise ValueError("calibration probe text or suffix IDs are invalid")
            if probe["suffix_ids_sha256"] != digest(probe["suffix_ids"]):
                raise ValueError("calibration suffix fingerprint mismatch")
            if natural and probe["probe_text"] not in NATURAL_PROBE_TEXTS:
                raise ValueError("natural calibration probe is not predeclared")
            if not natural and (
                not isinstance(probe["expected_answer"], str) or not probe["expected_answer"]
            ):
                raise ValueError("exact calibration expected answer is invalid")
    serialized = json.dumps(value, sort_keys=True)
    forbidden = ("question_ids", "answer_ids", "gold", "continuation", "full_text", "empty_ids")
    if any(f'"{name}"' in serialized for name in forbidden):
        raise ValueError("calibration manifest contains a sealed evaluation field")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--exact", type=Path, default=DEFAULT_EXACT)
    parser.add_argument("--natural", type=Path, default=DEFAULT_NATURAL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-capture", type=Path, default=DEFAULT_SOURCE_CAPTURE)
    parser.add_argument("--target-capture", type=Path, default=DEFAULT_TARGET_CAPTURE)
    parser.add_argument("--hypothesis", type=Path, default=DEFAULT_HYPOTHESIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_manifest(
        selection_path=args.selection,
        exact_path=args.exact,
        natural_path=args.natural,
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        source_capture=args.source_capture,
        target_capture=args.target_capture,
        hypothesis_path=args.hypothesis,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": file_digest(args.output), "cases": len(result["cases"])}))


if __name__ == "__main__":
    main()


__all__ = [
    "EXPECTED_CHECKPOINT_SHA256",
    "EXPECTED_SELECTION_SHA256",
    "NATURAL_PROBE_TEXTS",
    "SCHEMA",
    "build_manifest",
    "canonical_digest",
    "exact_probe_specs",
    "natural_probe_specs",
    "validate_safe_manifest",
]
