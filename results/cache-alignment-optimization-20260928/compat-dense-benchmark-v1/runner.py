#!/usr/bin/env python3
"""Prepare and validate the full sparse-construction/dense-GEMM benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import ModuleType
from typing import Any, Callable, Iterator, Mapping


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/cache-alignment-optimization-20260928"
PARENT_PROTOCOL = RESULTS / "gpu-protocol-v1.json"
PROBE_PROTOCOL = RESULTS / "kernel-probe-v1/protocol-v3.json"
PROBE_OUTPUT = RESULTS / "kernel-probe-v1/mps-v1"
CPU_VERIFICATION = HERE / "cpu-verification-v3.json"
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
NATIVE_RELEASE_SCHEMA = "counterfactual-native-parity-experiment-release/v1"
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


def _snapshot_bindings() -> dict[str, dict[str, str]]:
    snapshot = HERE / "pre-run-cpu-v1"
    paths = sorted(path for path in snapshot.iterdir() if path.is_file())
    if not paths:
        raise CompatibilityError("pre-run CPU snapshot is missing")
    return {f"pre-run-snapshot:{path.name}": _binding(path) for path in paths}


def _rejected_v1_bindings() -> dict[str, dict[str, str]]:
    snapshot = HERE / "rejected-v1-bound-sources"
    paths = sorted(path for path in snapshot.iterdir() if path.is_file())
    if not paths:
        raise CompatibilityError("rejected v1 snapshot is missing")
    return {f"rejected-v1:{path.name}": _binding(path) for path in paths}


def _rejected_v2_bindings() -> dict[str, dict[str, str]]:
    snapshot = HERE / "rejected-v2-bound-sources"
    paths = sorted(path for path in snapshot.iterdir() if path.is_file())
    if not paths:
        raise CompatibilityError("rejected v2 snapshot is missing")
    return {f"rejected-v2:{path.name}": _binding(path) for path in paths}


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
        "compat:candidate_tests": _binding(HERE / "test_candidate.py"),
        "compat:cpu_verification": _binding(CPU_VERIFICATION),
        **_probe_result_bindings(),
        **_snapshot_bindings(),
        **_rejected_v1_bindings(),
        **_rejected_v2_bindings(),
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
    parent, _ = _load_inputs()
    if any(protocol.get(field) is not False for field in PERMANENT_FALSE_FIELDS):
        raise CompatibilityError("certification/promotion fields must remain false")
    if (
        protocol.get("compatibility_preservation_passed") is not False
        or protocol.get("frozen_range_latency_gates_passed") is not False
        or protocol.get("compatibility_accepted") is not False
        or protocol.get("arms") != list(ARMS)
        or protocol.get("controls") != list(CONTROLS)
        or protocol.get("thresholds") != parent["thresholds"]
        or protocol.get("canonical_reference_arm") != ARMS[0]
        or protocol.get("orders")
        != [[ARM_FROM_PARENT[arm] for arm in order] for order in parent["orders"]]
        or protocol.get("case_ids")
        != [case["id"] for case in [*parent["length_cases"], *parent["heldout_cases"]]]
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
    rows = preflight.get("rows", [])
    expected_variants = {
        (case_id, variant) for case_id in protocol["case_ids"] for variant in ("original", "wrong")
    }
    observed_variants = {(row.get("case_id"), row.get("variant")) for row in rows}
    row_invalid = False
    maxima = []
    for row in rows:
        row_body = dict(row)
        row_digest = row_body.pop("variant_digest", None)
        expected_bytes = (
            row.get("target_tokens", -1)
            * row.get("source_tokens", -1)
            * row.get("element_size", -1)
        )
        if (
            row_digest != canonical_sha256(row_body)
            or row.get("matrix_bytes") != expected_bytes
            or not isinstance(expected_bytes, int)
            or expected_bytes < 0
            or expected_bytes > MATRIX_BYTE_LIMIT
            or row.get("weight_dtype") != "torch.float32"
            or row.get("element_size") != 4
            or not isinstance(row.get("sparse_plan_bytes"), int)
            or row["sparse_plan_bytes"] < 0
        ):
            row_invalid = True
        maxima.append(expected_bytes)
    if (
        digest != canonical_sha256(manifest)
        or preflight.get("variant_count") != 512
        or len(rows) != 512
        or observed_variants != expected_variants
        or preflight.get("matrix_byte_limit") != MATRIX_BYTE_LIMIT
        or preflight.get("maximum_matrix_bytes", MATRIX_BYTE_LIMIT + 1) > MATRIX_BYTE_LIMIT
        or preflight.get("maximum_matrix_bytes") != max(maxima, default=-1)
        or row_invalid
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


def _row_logits(row: Mapping[str, Any], torch: Any) -> Any:
    values = row.get("first_logits")
    if isinstance(values, list):
        return torch.tensor(values, dtype=torch.float32)
    evidence = Path(str(row.get("logits_evidence", "")))
    if not evidence.is_file() or file_sha256(evidence) != row.get("logits_sha256"):
        raise CompatibilityError("row first-logit evidence is missing or changed")
    loaded = torch.load(evidence, map_location="cpu", weights_only=True)
    return loaded["first_logits"].detach().float().flatten()


def _historical_full_logit_checks(
    indexed: Mapping[tuple[Any, Any, Any], dict[str, Any]],
    protocol: Mapping[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    import torch

    errors: list[str] = []
    evidence: list[dict[str, Any]] = []
    bindings = {
        name: record
        for name, record in protocol["bindings"].items()
        if name.startswith("historical_logit:")
    }
    if len(bindings) != 4:
        return ["protocol lacks exact four historical dense-logit bindings"], evidence
    for name, record in sorted(bindings.items()):
        _, case_id, control = name.split(":", 2)
        row = indexed.get((case_id, control, ARMS[0]))
        if row is None:
            errors.append(f"missing canonical historical comparison: {case_id}/{control}")
            continue
        current = _row_logits(row, torch)
        loaded = torch.load(Path(record["path"]), map_location="cpu", weights_only=True)
        historical = loaded["first_logits"].detach().float().flatten()
        if current.shape != historical.shape or current.numel() == 0:
            errors.append(f"historical logit shape differs: {case_id}/{control}")
            continue
        difference = (current - historical).abs()
        maximum = float(difference.max())
        historical_log = historical.log_softmax(-1)
        current_log = current.log_softmax(-1)
        kl = float(torch.sum(historical_log.exp() * (historical_log - current_log)))
        if not all(map(lambda value: isinstance(value, float) and math.isfinite(value), (maximum, kl))):
            errors.append(f"nonfinite historical full-logit evidence: {case_id}/{control}")
            maximum_value: float | None = None
            kl_value: float | None = None
        else:
            maximum = max(0.0, maximum)
            kl = max(0.0, kl)
            maximum_value = maximum
            kl_value = kl
            if maximum > 0.05 or kl > 1e-5:
                errors.append(f"historical full-logit gate failed: {case_id}/{control}")
        evidence.append(
            {
                "case_id": case_id,
                "control": control,
                "arm": ARMS[0],
                "historical_binding": name,
                "first_logit_max_abs": maximum_value,
                "kl_historical_to_current": kl_value,
            }
        )
    return errors, evidence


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
    preflight = {
        (row["case_id"], row["variant"]): row for row in protocol["preflight"]["rows"]
    }
    case_positions = {case_id: index for index, case_id in enumerate(protocol["case_ids"])}
    for key, row in indexed.items():
        case_id, control, arm = key
        if not isinstance(control, str) or not isinstance(arm, str):
            errors.append(f"{key} has invalid control or arm identity")
            continue
        case_position = case_positions.get(case_id)
        expected_order = protocol["orders"][case_position] if case_position is not None else []
        if (
            case_position is None
            or arm not in expected_order
            or row.get("case_index") != case_position
            or row.get("execution_order_index")
            != expected_order.index(arm)
        ):
            errors.append(f"{key} has invalid paired execution order evidence")
        applied = control in mapped_controls
        expected_constructor = "dense" if arm.startswith("dense-construction-") else "sparse"
        expected_reducer = "dense-gemm" if expected_constructor == "dense" else "sparse-to-dense-gemm"
        if applied:
            metadata = row.get("matrix_metadata")
            aligned_zero = row.get("aligned_zero_evidence")
            mapped_zero = row.get("mapped_zero_evidence")
            variant = "wrong" if control == "wrongsource" else "original"
            expected_plan = preflight.get((case_id, variant))
            sparse_bytes = None if expected_constructor == "dense" else (
                metadata.get("sparse_plan_bytes") if isinstance(metadata, dict) else None
            )
            storage = metadata.get("plan_storage") if isinstance(metadata, dict) else None
            unique = storage.get("unique_storages") if isinstance(storage, dict) else None
            unique_keys = (
                [tuple(item.get("storage_key", ())) for item in unique]
                if isinstance(unique, list)
                else []
            )
            storage_sum = (
                sum(item.get("bytes", -1) for item in unique)
                if isinstance(unique, list)
                else None
            )
            if (
                row.get("alignment_applied") is not True
                or row.get("alignment_constructor") != expected_constructor
                or row.get("alignment_reducer") != expected_reducer
                or row.get("alignment_call_count") != 1
                or not isinstance(metadata, dict)
                or expected_plan is None
                or metadata.get("target_tokens") != expected_plan["target_tokens"]
                or metadata.get("source_tokens") != expected_plan["source_tokens"]
                or metadata.get("shape")
                != [expected_plan["target_tokens"], expected_plan["source_tokens"]]
                or metadata.get("dtype") != expected_plan["weight_dtype"]
                or metadata.get("element_size") != expected_plan["element_size"]
                or metadata.get("matrix_bytes") != expected_plan["matrix_bytes"]
                or metadata.get("matrix_byte_limit") != MATRIX_BYTE_LIMIT
                or metadata.get("preflight_variant_digest") != expected_plan["variant_digest"]
                or (
                    expected_constructor == "dense"
                    and (
                        metadata.get("sparse_plan_bytes") is not None
                        or metadata.get("plan_storage") is not None
                        or metadata.get("runtime_plan_digest") is not None
                    )
                )
                or (
                    expected_constructor == "sparse"
                    and (
                        not isinstance(sparse_bytes, int)
                        or sparse_bytes != expected_plan["sparse_plan_bytes"]
                        or metadata.get("runtime_plan_digest") != expected_plan["plan_digest"]
                        or not isinstance(unique, list)
                        or len(unique_keys) != len(set(unique_keys))
                        or storage_sum != sparse_bytes
                    )
                )
                or metadata.get("accounted_live_bytes")
                != expected_plan["matrix_bytes"] + (sparse_bytes or 0)
                or not isinstance(aligned_zero, dict)
                or not isinstance(mapped_zero, dict)
                or not isinstance(aligned_zero.get("nonzero_count"), int)
                or not isinstance(mapped_zero.get("nonzero_count"), int)
                or aligned_zero["nonzero_count"] < 0
                or mapped_zero["nonzero_count"] < 0
                or not isinstance(aligned_zero.get("l2_norm"), (int, float))
                or not isinstance(mapped_zero.get("l2_norm"), (int, float))
                or not math.isfinite(float(aligned_zero["l2_norm"]))
                or not math.isfinite(float(mapped_zero["l2_norm"]))
                or float(aligned_zero["l2_norm"]) < 0
                or float(mapped_zero["l2_norm"]) < 0
            ):
                errors.append(f"{key} has invalid physical alignment evidence")
            if control == "sourcezero" and (
                not isinstance(aligned_zero, dict)
                or aligned_zero.get("nonzero_count") != 0
                or aligned_zero.get("l2_norm") != 0.0
            ):
                errors.append(f"{key} sourcezero aligned content is not exactly zero")
            if control == "targetzero" and (
                not isinstance(mapped_zero, dict)
                or mapped_zero.get("nonzero_count") != 0
                or mapped_zero.get("l2_norm") != 0.0
            ):
                errors.append(f"{key} targetzero mapped content is not exactly zero")
        elif any(
            (
                row.get("alignment_applied") is not False,
                row.get("alignment_constructor") != "none",
                row.get("alignment_reducer") != "none",
                row.get("alignment_call_count") != 0,
                row.get("matrix_metadata") is not None,
                row.get("aligned_zero_evidence") is not None,
                row.get("mapped_zero_evidence") is not None,
            )
        ):
            errors.append(f"{key} reference path applied alignment")
    historical_errors, historical_evidence = _historical_full_logit_checks(indexed, protocol)
    errors.extend(historical_errors)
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
        "historical_full_logit_evidence": historical_evidence,
    }


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _validate_bound_record(record: Any, label: str) -> None:
    if not isinstance(record, dict):
        raise CompatibilityError(f"native parity release lacks {label}")
    path = Path(record.get("path", ""))
    if not path.is_file() or file_sha256(path) != record.get("sha256"):
        raise CompatibilityError(f"native parity release {label} changed")


def authorize_run(
    protocol_path: Path,
    protocol: Mapping[str, Any],
    review_path: Path,
    native_release_path: Path,
    *,
    pid_alive: Callable[[int], bool] | None = None,
) -> None:
    review = json.loads(review_path.read_text())
    reviewed_release = review.get("native_parity_release")
    if (
        review.get("schema") != "compat-dense-benchmark-review/v1"
        or review.get("decision") != "approved"
        or review.get("independent_review") is not True
        or review.get("quality_certified") is not False
        or review.get("protocol_file_sha256") != file_sha256(protocol_path)
        or review.get("protocol_sha256") != protocol["protocol_sha256"]
        or not isinstance(reviewed_release, dict)
        or reviewed_release.get("schema") != NATIVE_RELEASE_SCHEMA
        or Path(reviewed_release.get("path", "")).resolve() != native_release_path.resolve()
        or reviewed_release.get("sha256") != file_sha256(native_release_path)
    ):
        raise CompatibilityError("independent compatibility review is absent or invalid")
    release = json.loads(native_release_path.read_text())
    if (
        release.get("schema") != NATIVE_RELEASE_SCHEMA
        or release.get("evaluation_valid") is not True
        or release.get("independent_review") is not True
        or release.get("processes_verified_exited") is not True
        or any(release.get(field) is not False for field in PERMANENT_FALSE_FIELDS)
    ):
        raise CompatibilityError("native parity release is absent or invalid")
    for artifact in ("raw_rows", "score", "exit_marker", "exit_record", "review"):
        _validate_bound_record(release.get(artifact), artifact)
    processes = release.get("processes")
    if not isinstance(processes, dict) or not processes:
        raise CompatibilityError("native parity release process inventory is invalid")
    pids = list(processes.values())
    if any(not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 for pid in pids):
        raise CompatibilityError("native parity release process inventory is invalid")
    process_is_alive = _pid_alive if pid_alive is None else pid_alive
    alive = [pid for pid in pids if process_is_alive(pid)]
    if alive:
        raise CompatibilityError(f"native parity processes are still active: {alive}")


def warmup_schedule(parent: Mapping[str, Any]) -> list[tuple[dict[str, Any], str]]:
    return [(case, arm) for case in parent["excluded_warmups"] for arm in ARMS]


def measured_groups(
    parent: Mapping[str, Any], protocol: Mapping[str, Any]
) -> Iterator[tuple[int, dict[str, Any], str, list[str]]]:
    cases = [*parent["length_cases"], *parent["heldout_cases"]]
    for index, case in enumerate(cases):
        for control in CONTROLS:
            yield index, case, control, list(protocol["orders"][index])


def _execute_gpu(
    protocol: dict[str, Any], protocol_path: Path, output: Path, benchmark: Any
) -> None:
    import torch

    if not torch.backends.mps.is_available():
        raise CompatibilityError("MPS is unavailable")
    if output.exists():
        raise FileExistsError("output exists; benchmark evidence is immutable")
    research = str(ROOT / "research")
    if research not in sys.path:
        sys.path.insert(0, research)
    from router.research.real_kv_transfer import cross_family_fast_pipeline as pipeline
    from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor

    parent = json.loads(Path(protocol["bindings"]["parent_protocol"]["path"]).read_text())
    candidate = _load_module(
        "compat_dense_frozen_candidate", Path(protocol["bindings"]["compat:candidate"]["path"])
    )
    length_runner = benchmark._load_module(
        "compat_dense_frozen_length_runner",
        Path(protocol["bindings"]["base:length_runner"]["path"]),
    )
    length_protocol = json.loads(
        Path(protocol["bindings"]["base:length_protocol"]["path"]).read_text()
    )
    length_runner.validate_protocol(length_protocol)
    output.mkdir(parents=True)
    evidence_directory = output / "first-logits"
    evidence_directory.mkdir()
    snapshots = output / "snapshots"
    snapshots.mkdir()
    shutil.copy2(protocol_path, snapshots / "prepared-protocol.json")
    shutil.copy2(_sidecar(protocol_path), snapshots / "prepared-protocol.json.sha256")
    for name in ("compat:plan", "compat:candidate", "compat:runner", "compat:tests",
                 "compat:candidate_tests", "base:fast_pipeline", "base:preprocessing",
                 "base:sparse_alignment", "base:dense_alignment"):
        source = Path(protocol["bindings"][name]["path"])
        shutil.copy2(source, snapshots / f"{name.replace(':', '-')}{source.suffix}")
    implementation = length_runner.load_archived_implementation(length_protocol)
    args = length_runner.experiment_args(length_protocol, output, "mps")
    benchmark.validate_execution_args(args, parent, length_protocol)
    experiment = implementation.Experiment(args)
    experiment.load(Path(protocol["bindings"]["base:checkpoint"]["path"]))
    length_runner.freeze_experiment(experiment)
    source_fingerprint = benchmark.canonical_sha(length_protocol["models"]["source"])
    target_fingerprint = benchmark.canonical_sha(length_protocol["models"]["target"])
    preprocessors = {
        alignment: PrefixPreprocessor(
            experiment.source_tokenizer,
            experiment.target_tokenizer,
            source_fingerprint=source_fingerprint,
            target_fingerprint=target_fingerprint,
            renderer_version="frozen-native-prefix/v1",
            alignment=alignment,
        )
        for alignment in ("dense", "sparse")
    }
    preflight = {
        (row["case_id"], row["variant"]): row for row in protocol["preflight"]["rows"]
    }
    rows_path = output / "raw-rows.jsonl"
    plan_checks: list[dict[str, Any]] = []

    def runtime_cases() -> list[dict[str, Any]]:
        heldout = parent["heldout_cases"]
        if any(not {"empty", "wrong_prefix", "wrong_answer"} <= set(case) for case in heldout):
            heldout_protocol = json.loads(
                Path(protocol["bindings"]["base:heldout_protocol"]["path"]).read_text()
            )
            regenerated = implementation.make_cases(
                experiment.target_tokenizer,
                heldout_protocol["test_generator_seed"],
                heldout_protocol["test_count"],
                8,
            )
            by_id = {case["id"]: case for case in regenerated}
            heldout = [
                {
                    **case,
                    **{
                        key: by_id[case["id"]][key]
                        for key in ("empty", "wrong_prefix", "wrong_answer")
                    },
                }
                for case in heldout
            ]
        return [*parent["length_cases"], *heldout]

    cases = runtime_cases()

    def check_plan(case: Mapping[str, Any], variant: str) -> None:
        prefix = str(case["wrong_prefix"] if variant == "wrong" else case["prefix"])
        dense_pre, sparse_pre = preprocessors["dense"], preprocessors["sparse"]
        dense_pre.clear()
        sparse_pre.clear()
        dense_plan = dense_pre.prepare(prefix).plan
        sparse_plan = sparse_pre.prepare(prefix).plan
        if not isinstance(dense_plan, torch.Tensor) or isinstance(sparse_plan, torch.Tensor):
            raise CompatibilityError("preprocessors returned wrong plan representations")
        expected = preflight[(case["id"], variant)]
        reconstructed = sparse_plan.to_dense()
        if not torch.equal(dense_plan, reconstructed):
            raise CompatibilityError(f"dense/sparse plan mismatch: {case['id']}/{variant}")
        if (
            candidate.plan_digest(sparse_plan) != expected["plan_digest"]
            or candidate.sparse_plan_storage(sparse_plan)["sparse_plan_bytes"]
            != expected["sparse_plan_bytes"]
            or reconstructed.numel() * reconstructed.element_size() != expected["matrix_bytes"]
        ):
            raise CompatibilityError(f"plan differs from CPU preflight: {case['id']}/{variant}")
        plan_checks.append(
            {
                "case_id": case["id"],
                "variant": variant,
                "variant_digest": expected["variant_digest"],
                "bitwise_equal": True,
            }
        )
        dense_pre.clear()
        sparse_pre.clear()

    def run_arm(
        case: dict[str, Any], control: str, arm: str, *, warmup: bool = False
    ) -> tuple[dict[str, Any], tuple[Any, ...]]:
        alignment = "dense" if arm.startswith("dense-construction-") else "sparse"
        preprocessor = preprocessors[alignment]
        mapped = control in {"mapped", "sourcezero", "targetzero", "wrongsource"}
        variant = "wrong" if control == "wrongsource" else "original"
        expected = preflight.get((case["id"], variant))
        if warmup:
            digest = "excluded-warmup"
        else:
            if expected is None:
                raise CompatibilityError("measured row lacks frozen preflight entry")
            digest = expected["variant_digest"]
        constructor = "dense" if alignment == "dense" else "sparse"
        reducer = "dense-gemm" if alignment == "dense" else "sparse-to-dense-gemm"
        recorder = candidate.AlignmentRecorder(constructor, reducer, digest)
        result = None
        prefix = ""
        pipeline_control = ""
        if mapped:
            prefix, pipeline_control = mapped_invocation(case, control)
            preprocessor.clear()
            if arm.endswith("metadata-hit"):
                preprocessor.prepare(prefix)
        experiment.target_forward_lengths.clear()
        experiment.sync()
        started = time.perf_counter()
        if mapped:
            with alignment_scope(pipeline, arm, recorder, candidate, torch):
                result = pipeline.mapped_prefill(
                    experiment,
                    implementation,
                    preprocessor,
                    prefix,
                    case["suffix"],
                    overlap=arm == ARMS[2],
                    control=pipeline_control,
                )
            first_output = result.output
            tensors = (result.raw_content, result.aligned_content, result.mapped_content)
            suffix_tokens = result.suffix_tokens
        else:
            cache = None
            native = None
            if control == "native":
                text = case["prefix"] + case["suffix"]
            elif control == "wrong_native":
                text = case["wrong_prefix"] + case["suffix"]
            elif control == "no_context":
                text = case["empty"]
            elif control == "split_native":
                native = experiment.target(
                    input_ids=experiment.ids(experiment.target_tokenizer, case["prefix"]),
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = native.past_key_values
                text = case["suffix"]
            else:
                raise CompatibilityError(f"unknown reference control: {control}")
            ids = experiment.ids(experiment.target_tokenizer, text)
            suffix_tokens = int(ids.shape[-1])
            first_output = experiment.target(
                input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            del ids, cache, native
            empty = torch.empty(0, dtype=torch.float32)
            tensors = (empty, empty, empty)
        experiment.sync()
        pipeline_ms = (time.perf_counter() - started) * 1000.0
        if mapped:
            recorder.finalize()
            physical = recorder.row_metadata(applied=True)
            aligned_zero_evidence = {
                "nonzero_count": int(torch.count_nonzero(tensors[1]).item()),
                "l2_norm": float(torch.linalg.vector_norm(tensors[1].detach().float()).item()),
            }
            mapped_zero_evidence = {
                "nonzero_count": int(torch.count_nonzero(tensors[2]).item()),
                "l2_norm": float(torch.linalg.vector_norm(tensors[2].detach().float()).item()),
            }
        else:
            physical = reference_metadata()
            aligned_zero_evidence = None
            mapped_zero_evidence = None
        first_logits = first_output.logits[:, -1].detach().float().cpu()
        generated: list[int] = []
        eos = False
        current = first_output
        token = None
        termination_ids = length_runner.eos_ids(experiment.target)
        for index in range(experiment.args.max_new_tokens):
            token = current.logits[:, -1].argmax(-1)
            if int(token) in termination_ids:
                eos = True
                break
            generated.append(int(token))
            if index + 1 < experiment.args.max_new_tokens:
                current = experiment.target(
                    input_ids=token[:, None],
                    past_key_values=current.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
        answer = experiment.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
        normalized = answer.lower().strip(". !\n")
        gold = case["wrong_answer"] if control in {"wrongsource", "wrong_native"} else case["answer"]
        row = {
            "case_id": case["id"],
            "bucket": case.get("bucket_target_tokens", 0),
            "control": control,
            "arm": arm,
            "generated_ids": generated,
            "eos": eos,
            "answer": answer,
            "normalized": normalized,
            "gold": gold,
            "correct_original": eos and normalized == case["answer"],
            "correct_counterfactual": eos and normalized == case["wrong_answer"],
            "control_classification": (
                "counterfactual" if control in {"wrongsource", "wrong_native"} else "original"
            ),
            "pipeline_ms": pipeline_ms,
            "suffix_tokens": suffix_tokens,
            "target_forward_lengths": experiment.target_forward_lengths.copy(),
            "target_prefix_forwarded": control in {"native", "split_native", "wrong_native"},
            "aligned_zero_evidence": aligned_zero_evidence,
            "mapped_zero_evidence": mapped_zero_evidence,
            **physical,
        }
        cpu_tensors = tuple(tensor.detach().float().cpu().clone() for tensor in tensors)
        del current, first_output, tensors, result, token
        torch.mps.empty_cache()
        return row, (first_logits, *cpu_tensors)

    (output / "RUN.json").write_text(
        json.dumps(
            {
                "schema": "compat-dense-benchmark-run/v1",
                "protocol_sha256": protocol["protocol_sha256"],
                **{field: False for field in PERMANENT_FALSE_FIELDS},
            },
            indent=2,
        )
        + "\n"
    )
    try:
        with torch.inference_mode():
            for case in cases:
                check_plan(case, "original")
                check_plan(case, "wrong")
            (output / "plan-checks.json").write_text(
                json.dumps({"rows": plan_checks, "sha256": canonical_sha256(plan_checks)}, indent=2)
                + "\n"
            )
            for warmup, arm in warmup_schedule(parent):
                _, tensors = run_arm(warmup, "mapped", arm, warmup=True)
                del tensors
            all_rows: list[dict[str, Any]] = []
            for case_index, case, control, order in measured_groups(
                {**parent, "length_cases": cases[:64], "heldout_cases": cases[64:]}, protocol
            ):
                rows_by_arm: dict[str, dict[str, Any]] = {}
                dense_tensors = None
                pending: dict[str, Path] = {}
                for arm in order:
                    row, tensors = run_arm(case, control, arm)
                    row["case_index"] = case_index
                    row["execution_order_index"] = order.index(arm)
                    if arm == ARMS[0]:
                        dense_tensors = tensors
                        rows_by_arm[arm] = benchmark._finalize_evidence(
                            row,
                            tensors,
                            dense_tensors,
                            evidence_directory,
                            f"{case_index:04d}-{control}-{arm}.pt",
                        )
                        for pending_arm, pending_path in list(pending.items()):
                            saved = torch.load(pending_path, map_location="cpu", weights_only=True)
                            rows_by_arm[pending_arm] = benchmark._finalize_evidence(
                                saved["row"],
                                saved["tensors"],
                                dense_tensors,
                                evidence_directory,
                                f"{case_index:04d}-{control}-{pending_arm}.pt",
                            )
                            pending_path.unlink()
                        pending.clear()
                    elif dense_tensors is None:
                        pending_path = output / f".pending-{case_index}-{control}-{arm}.pt"
                        torch.save({"row": row, "tensors": tensors}, pending_path)
                        pending[arm] = pending_path
                    else:
                        rows_by_arm[arm] = benchmark._finalize_evidence(
                            row,
                            tensors,
                            dense_tensors,
                            evidence_directory,
                            f"{case_index:04d}-{control}-{arm}.pt",
                        )
                    del tensors
                if pending or dense_tensors is None:
                    raise CompatibilityError("balanced order omitted canonical dense reference")
                for arm in ARMS:
                    row = rows_by_arm[arm]
                    all_rows.append(row)
                    with rows_path.open("a") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
            report = score_rows(all_rows, protocol, benchmark)
            (output / "score.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            marker_name = "DONE.json" if report["compatibility_accepted"] else "FAILED.json"
            (output / marker_name).write_text(
                json.dumps(
                    {
                        "compatibility_accepted": report["compatibility_accepted"],
                        "rows": len(all_rows),
                        **{field: False for field in PERMANENT_FALSE_FIELDS},
                    },
                    indent=2,
                )
                + "\n"
            )
            if not report["compatibility_accepted"]:
                raise CompatibilityError("compatibility preservation or latency gates failed")
    except BaseException as exc:
        marker = output / "FAILED.json"
        if not marker.exists():
            marker.write_text(
                json.dumps(
                    {
                        "compatibility_accepted": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        **{field: False for field in PERMANENT_FALSE_FIELDS},
                    },
                    indent=2,
                )
                + "\n"
            )
        raise
    finally:
        for preprocessor in preprocessors.values():
            preprocessor.close()


def run_benchmark(
    protocol_path: Path,
    output: Path,
    review_path: Path,
    native_release_path: Path,
    *,
    benchmark_loader: Callable[[], Any] | None = None,
    execute: Callable[[dict[str, Any], Path, Path, Any], None] = _execute_gpu,
) -> None:
    protocol = validate_protocol(protocol_path)
    authorize_run(
        protocol_path,
        protocol,
        review_path,
        native_release_path,
    )
    if output.exists():
        raise FileExistsError("output exists; benchmark evidence is immutable")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    benchmark = (
        benchmark_loader()
        if benchmark_loader is not None
        else _load_module(
            "compat_dense_frozen_benchmark",
            Path(protocol["bindings"]["base:benchmark_gpu"]["path"]),
        )
    )
    with benchmark.exclusive_run_lock(output):
        benchmark.assert_exclusive_gpu_job()
        try:
            execute(protocol, protocol_path, output, benchmark)
        except BaseException as exc:
            output.mkdir(parents=True, exist_ok=True)
            marker = output / "FAILED.json"
            if not marker.exists():
                marker.write_text(
                    json.dumps(
                        {
                            "compatibility_accepted": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            **{field: False for field in PERMANENT_FALSE_FIELDS},
                        },
                        indent=2,
                    )
                    + "\n"
                )
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--native-parity-release", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.protocol is None:
            parser.error("--prepare requires --protocol")
        prepare_protocol(args.protocol)
    elif args.validate:
        if args.protocol is None:
            parser.error("--validate requires --protocol")
        validate_protocol(args.protocol)
    elif args.preflight:
        parent, _ = _load_inputs()
        candidate = _load_module("compat_dense_candidate_preflight", HERE / "candidate.py")
        manifest = cpu_preflight(parent, *_load_local_tokenizers(parent), candidate)
        print(json.dumps({key: value for key, value in manifest.items() if key != "rows"}, indent=2))
    else:
        if any(
            value is None
            for value in (
                args.protocol,
                args.output,
                args.review,
                args.native_parity_release,
            )
        ):
            parser.error(
                "--run requires --protocol, --output, --review, "
                "and --native-parity-release"
            )
        run_benchmark(
            args.protocol,
            args.output,
            args.review,
            args.native_parity_release,
        )


if __name__ == "__main__":
    main()
