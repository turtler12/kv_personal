#!/usr/bin/env python3
"""Prepare and validate the full sparse-construction/dense-GEMM benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Iterator, Mapping


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/cache-alignment-optimization-20260928"
PARENT_PROTOCOL = RESULTS / "gpu-protocol-v1.json"
PROBE_PROTOCOL = RESULTS / "kernel-probe-v1/protocol-v3.json"
PROBE_OUTPUT = RESULTS / "kernel-probe-v1/mps-v1"
PROBE_RESULTS = {
    "probe_score": PROBE_OUTPUT / "score.json",
    "probe_rows": PROBE_OUTPUT / "raw-rows.jsonl",
    "probe_terminal": PROBE_OUTPUT / "FAILED.json",
    "probe_exit": RESULTS / "kernel-probe-v1/mps-v1-exit.json",
    "probe_release": RESULTS / "kernel-probe-v1/experiment-release-mps-v1.json",
    "probe_independent_verification": (
        RESULTS / "kernel-probe-v1/independent-review-mps-v1.json"
    ),
}
ARMS = (
    "dense-construction-dense-gemm-sequential-cold",
    "sparse-construction-dense-gemm-sequential-cold",
    "sparse-construction-dense-gemm-overlap-cold",
    "dense-construction-dense-gemm-metadata-hit",
    "sparse-construction-dense-gemm-metadata-hit",
)
CONTROLS = (
    "mapped",
    "native",
    "split_native",
    "wrong_native",
    "no_context",
    "sourcezero",
    "targetzero",
    "wrongsource",
)
PARENT_ARMS = (
    "dense-sequential-cold",
    "sparse-sequential-cold",
    "sparse-overlap-cold",
    "dense-metadata-hit",
    "sparse-metadata-hit",
)
ARM_FROM_PARENT = dict(zip(PARENT_ARMS, ARMS, strict=True))
ARM_TO_PARENT = dict(zip(ARMS, PARENT_ARMS, strict=True))
MATRIX_BYTE_LIMIT = 8 * 1024 * 1024
PERMANENT_FALSE_FIELDS = (
    "quality_certified",
    "latency_certified",
    "promotion_allowed",
    "training_allowed",
    "network_allowed",
)


class CompatibilityError(RuntimeError):
    """Raised when immutable preparation or compatibility evidence is invalid."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def _binding(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": file_sha256(path)}


def _canonical_binding(record: Mapping[str, Any]) -> tuple[str, str]:
    return str(Path(record["path"]).resolve()), str(record["sha256"])


def _validate_sidecar(path: Path) -> None:
    sidecar = _sidecar(path)
    if not sidecar.is_file() or sidecar.read_text().strip() != file_sha256(path):
        raise CompatibilityError(f"sidecar is missing or changed: {path}")


def _validate_records(records: Mapping[str, Any]) -> None:
    for name, record in records.items():
        path = Path(record["path"])
        if not path.is_file() or file_sha256(path) != record.get("sha256"):
            raise CompatibilityError(f"bound input is missing or changed: {name}")


def _load_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_sidecar(PARENT_PROTOCOL)
    _validate_sidecar(PROBE_PROTOCOL)
    parent = json.loads(PARENT_PROTOCOL.read_text())
    probe = json.loads(PROBE_PROTOCOL.read_text())
    if parent.get("schema") != "cache-alignment-gpu-benchmark/v1":
        raise CompatibilityError("parent protocol schema changed")
    if probe.get("schema") != "cache-alignment-kernel-probe/v1":
        raise CompatibilityError("probe protocol schema changed")
    probe_internal = dict(probe)
    probe_digest = probe_internal.pop("protocol_sha256", None)
    if probe_digest != canonical_sha256(probe_internal):
        raise CompatibilityError("probe protocol internal hash changed")
    if len(parent.get("bindings", {})) != 18 or len(probe.get("bindings", {})) != 30:
        raise CompatibilityError("parent/probe binding inventory changed")
    _validate_records(parent["bindings"])
    _validate_records(probe["bindings"])
    for name, record in parent["bindings"].items():
        if _canonical_binding(record) != _canonical_binding(probe["bindings"][f"base:{name}"]):
            raise CompatibilityError(f"duplicated parent/probe binding differs: {name}")
    return parent, probe


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_local_tokenizers(parent: Mapping[str, Any]) -> tuple[Any, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    AutoTokenizer = importlib.import_module("transformers").AutoTokenizer

    length = json.loads(Path(parent["bindings"]["length_protocol"]["path"]).read_text())
    source = AutoTokenizer.from_pretrained(
        length["models"]["source"]["path"], local_files_only=True, trust_remote_code=False
    )
    target = AutoTokenizer.from_pretrained(
        length["models"]["target"]["path"], local_files_only=True, trust_remote_code=False
    )
    return source, target


def _encode_offsets(tokenizer: Any, text: str) -> tuple[tuple[int, int], ...]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = tuple(tuple(pair) for pair in encoded["offset_mapping"])
    if len(ids) != len(offsets):
        raise CompatibilityError("tokenizer ID/offset counts differ")
    return offsets


def cpu_preflight(
    parent: Mapping[str, Any], source_tokenizer: Any, target_tokenizer: Any, candidate: Any
) -> dict[str, Any]:
    research = str(ROOT / "research")
    if research not in sys.path:
        sys.path.insert(0, research)
    from router.research.real_kv_transfer.cross_family_alignment_fast import token_overlap_plan

    cases = [*parent["length_cases"], *parent["heldout_cases"]]
    if len(cases) != 256 or len({case["id"] for case in cases}) != 256:
        raise CompatibilityError("preflight requires exactly 256 unique frozen cases")
    rows = []
    maximum = 0
    for case in cases:
        for variant, field in (("original", "prefix"), ("wrong", "wrong_prefix")):
            text = case[field]
            source_offsets = _encode_offsets(source_tokenizer, text)
            target_offsets = _encode_offsets(target_tokenizer, text)
            plan = token_overlap_plan(source_offsets, target_offsets, text_length=len(text))
            byte_count = candidate.matrix_bytes(
                plan.target_tokens, plan.source_tokens, plan.weight.element_size()
            )
            if byte_count > MATRIX_BYTE_LIMIT:
                raise CompatibilityError(
                    f"8 MiB matrix ceiling exceeded: {case['id']}/{variant}/{byte_count}"
                )
            storage = candidate.sparse_plan_storage(plan)
            row = {
                "case_id": case["id"],
                "variant": variant,
                "source_tokens": plan.source_tokens,
                "target_tokens": plan.target_tokens,
                "weight_dtype": str(plan.weight.dtype),
                "element_size": plan.weight.element_size(),
                "matrix_bytes": byte_count,
                "sparse_plan_bytes": storage["sparse_plan_bytes"],
                "plan_digest": candidate.plan_digest(plan),
            }
            row["variant_digest"] = canonical_sha256(row)
            rows.append(row)
            maximum = max(maximum, byte_count)
    if len(rows) != 512 or len({(row["case_id"], row["variant"]) for row in rows}) != 512:
        raise CompatibilityError("preflight did not produce exact 512-variant inventory")
    manifest = {
        "schema": "compat-dense-matrix-preflight/v1",
        "matrix_byte_limit": MATRIX_BYTE_LIMIT,
        "variant_count": 512,
        "maximum_matrix_bytes": maximum,
        "rows": rows,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def _probe_result_bindings() -> dict[str, dict[str, str]]:
    bindings = {name: _binding(path) for name, path in PROBE_RESULTS.items()}
    rows_path = PROBE_RESULTS["probe_rows"]
    evidence_root = (PROBE_OUTPUT / "first-logits").resolve()
    evidence: dict[str, dict[str, str]] = {}
    with rows_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            path = Path(row["logits_evidence"]).resolve()
            if not path.is_relative_to(evidence_root):
                raise CompatibilityError("probe first-logit evidence escapes its root")
            if file_sha256(path) != row.get("logits_sha256"):
                raise CompatibilityError("probe first-logit evidence changed")
            key = f"probe_logit:{row['case_id']}:{row['control']}:{row['arm']}"
            evidence[key] = _binding(path)
    if len(evidence) != 16:
        raise CompatibilityError("probe must bind exactly 16 first-logit tensors")
    return {**bindings, **evidence}


def prepare_protocol(
    output: Path,
    *,
    tokenizers: tuple[Any, Any] | None = None,
    candidate_module: Any | None = None,
) -> dict[str, Any]:
    if output.exists() or _sidecar(output).exists():
        raise FileExistsError("protocol or sidecar already exists")
    parent, probe = _load_inputs()
    source_tokenizer, target_tokenizer = tokenizers or _load_local_tokenizers(parent)
    candidate = candidate_module or _load_module("compat_dense_candidate", HERE / "candidate.py")
    preflight = cpu_preflight(parent, source_tokenizer, target_tokenizer, candidate)
    bindings = {name: dict(record) for name, record in probe["bindings"].items()}
    additions = {
        "compat:parent_sidecar": _binding(_sidecar(PARENT_PROTOCOL)),
        "compat:probe_protocol": _binding(PROBE_PROTOCOL),
        "compat:probe_sidecar": _binding(_sidecar(PROBE_PROTOCOL)),
        "compat:plan": _binding(HERE / "PLAN.md"),
        "compat:candidate": _binding(HERE / "candidate.py"),
        "compat:runner": _binding(Path(__file__).resolve()),
        "compat:tests": _binding(HERE / "test_runner.py"),
        **_probe_result_bindings(),
    }
    for name in set(bindings).intersection(additions):
        if _canonical_binding(bindings[name]) != _canonical_binding(additions[name]):
            raise CompatibilityError(f"duplicate compatibility binding differs: {name}")
    bindings.update(additions)
    _validate_records(bindings)
    byte_inventory = {
        name: Path(record["path"]).stat().st_size for name, record in bindings.items()
    }
    orders = [
        [ARM_FROM_PARENT[arm] for arm in order]
        for order in parent["orders"]
    ]
    protocol = {
        "schema": "compat-dense-gpu-benchmark/v1",
        **{field: False for field in PERMANENT_FALSE_FIELDS},
        "compatibility_preservation_passed": False,
        "frozen_range_latency_gates_passed": False,
        "compatibility_accepted": False,
        "arms": list(ARMS),
        "controls": list(CONTROLS),
        "inventory": {
            "cases": 256,
            "controls": 8,
            "arms": 5,
            "measured_rows": 10_240,
            "excluded_warmups": 20,
        },
        "thresholds": dict(parent["thresholds"]),
        "canonical_reference_arm": ARMS[0],
        "orders": orders,
        "case_ids": [
            case["id"] for case in [*parent["length_cases"], *parent["heldout_cases"]]
        ],
        "preflight": preflight,
        "bindings": bindings,
        "binding_bytes": byte_inventory,
        "execution_contract": dict(parent["execution_contract"]),
        "parent_protocol_sha256": file_sha256(PARENT_PROTOCOL),
        "probe_protocol_sha256": file_sha256(PROBE_PROTOCOL),
    }
    protocol["protocol_sha256"] = canonical_sha256(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    _sidecar(output).write_text(file_sha256(output) + "\n")
    return protocol


def validate_protocol(path: Path) -> dict[str, Any]:
    _validate_sidecar(path)
    protocol = json.loads(path.read_text())
    if protocol.get("schema") != "compat-dense-gpu-benchmark/v1":
        raise CompatibilityError("compatibility protocol schema changed")
    internal = dict(protocol)
    recorded = internal.pop("protocol_sha256", None)
    if recorded != canonical_sha256(internal):
        raise CompatibilityError("compatibility protocol internal hash changed")
    if any(protocol.get(field) is not False for field in PERMANENT_FALSE_FIELDS):
        raise CompatibilityError("certification/promotion fields must remain false")
    if (
        protocol.get("compatibility_preservation_passed") is not False
        or protocol.get("frozen_range_latency_gates_passed") is not False
        or protocol.get("compatibility_accepted") is not False
        or protocol.get("arms") != list(ARMS)
        or protocol.get("controls") != list(CONTROLS)
        or protocol.get("inventory")
        != {"cases": 256, "controls": 8, "arms": 5, "measured_rows": 10_240,
            "excluded_warmups": 20}
    ):
        raise CompatibilityError("compatibility protocol scientific contract changed")
    _validate_records(protocol["bindings"])
    for name, record in protocol["bindings"].items():
        if Path(record["path"]).stat().st_size != protocol["binding_bytes"].get(name):
            raise CompatibilityError(f"binding byte inventory changed: {name}")
    preflight = protocol["preflight"]
    manifest = dict(preflight)
    digest = manifest.pop("manifest_sha256", None)
    if (
        digest != canonical_sha256(manifest)
        or preflight.get("variant_count") != 512
        or len(preflight.get("rows", [])) != 512
        or preflight.get("matrix_byte_limit") != MATRIX_BYTE_LIMIT
        or preflight.get("maximum_matrix_bytes", MATRIX_BYTE_LIMIT + 1) > MATRIX_BYTE_LIMIT
    ):
        raise CompatibilityError("matrix preflight changed or is incomplete")
    return protocol


@contextmanager
def alignment_scope(
    pipeline: Any, arm: str, recorder: Any, candidate: Any, real_torch: Any
) -> Iterator[None]:
    original_torch = pipeline.torch
    original_reducer = pipeline.apply_alignment
    try:
        if arm.startswith("dense-construction-"):
            pipeline.torch = candidate.TorchMatmulProxy(real_torch, recorder)
        else:
            pipeline.apply_alignment = candidate.make_sparse_dense_reducer(recorder)
        yield
    finally:
        pipeline.torch = original_torch
        pipeline.apply_alignment = original_reducer


def reference_metadata() -> dict[str, Any]:
    return {
        "alignment_applied": False,
        "alignment_constructor": "none",
        "alignment_reducer": "none",
        "alignment_call_count": 0,
        "matrix_metadata": None,
    }


def mapped_invocation(case: Mapping[str, Any], control: str) -> tuple[str, str]:
    if control not in {"mapped", "sourcezero", "targetzero", "wrongsource"}:
        raise ValueError("control does not use mapped prefill")
    if control == "wrongsource":
        return str(case["wrong_prefix"]), "mapped"
    return str(case["prefix"]), control


def score_rows(rows: list[dict[str, Any]], protocol: Mapping[str, Any], benchmark: Any) -> dict[str, Any]:
    parent = json.loads(PARENT_PROTOCOL.read_text())
    translated = [{**row, "arm": ARM_TO_PARENT[row["arm"]]} for row in rows]
    base = benchmark.score_rows(translated, parent)
    errors = list(base["errors"])
    expected = {
        (case_id, control, arm)
        for case_id in protocol["case_ids"]
        for control in CONTROLS
        for arm in ARMS
    }
    indexed = {(row.get("case_id"), row.get("control"), row.get("arm")): row for row in rows}
    if set(indexed) != expected or len(rows) != 10_240:
        errors.append("compatibility row inventory differs from exact 10,240 rows")
    mapped_controls = {"mapped", "sourcezero", "targetzero", "wrongsource"}
    for key, row in indexed.items():
        _, control, arm = key
        if not isinstance(control, str) or not isinstance(arm, str):
            errors.append(f"{key} has invalid control or arm identity")
            continue
        applied = control in mapped_controls
        expected_constructor = "dense" if arm.startswith("dense-construction-") else "sparse"
        expected_reducer = "dense-gemm" if expected_constructor == "dense" else "sparse-to-dense-gemm"
        if applied:
            metadata = row.get("matrix_metadata")
            if (
                row.get("alignment_applied") is not True
                or row.get("alignment_constructor") != expected_constructor
                or row.get("alignment_reducer") != expected_reducer
                or row.get("alignment_call_count") != 1
                or not isinstance(metadata, dict)
                or metadata.get("matrix_bytes", MATRIX_BYTE_LIMIT + 1) > MATRIX_BYTE_LIMIT
            ):
                errors.append(f"{key} has invalid physical alignment evidence")
        elif any(
            (
                row.get("alignment_applied") is not False,
                row.get("alignment_constructor") != "none",
                row.get("alignment_reducer") != "none",
                row.get("alignment_call_count") != 0,
                row.get("matrix_metadata") is not None,
            )
        ):
            errors.append(f"{key} reference path applied alignment")
    preservation_errors = [error for error in errors if "speed gate failed" not in error]
    speed_errors = [error for error in errors if "speed gate failed" in error]
    preservation_passed = not preservation_errors
    latency_passed = not speed_errors and all(item["passed"] for item in base["speed"].values())
    accepted = preservation_passed and latency_passed and not errors
    return {
        **base,
        "schema": "compat-dense-gpu-score/v1",
        **{field: False for field in PERMANENT_FALSE_FIELDS},
        "compatibility_preservation_passed": preservation_passed,
        "frozen_range_latency_gates_passed": latency_passed,
        "compatibility_accepted": accepted,
        "passed": accepted,
        "errors": errors,
        "canonical_reference_arm": ARMS[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.protocol is None:
            parser.error("--prepare requires --protocol")
        prepare_protocol(args.protocol)
    elif args.validate:
        if args.protocol is None:
            parser.error("--validate requires --protocol")
        validate_protocol(args.protocol)
    else:
        parent, _ = _load_inputs()
        candidate = _load_module("compat_dense_candidate_preflight", HERE / "candidate.py")
        manifest = cpu_preflight(parent, *_load_local_tokenizers(parent), candidate)
        print(json.dumps({key: value for key, value in manifest.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
