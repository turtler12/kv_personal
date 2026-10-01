#!/usr/bin/env python3
"""Bounded four-kernel alignment probe with fail-closed MPS authorization."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Any, Callable, Iterator, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/cache-alignment-optimization-20260928"
PARENT_PROTOCOL = RESULTS / "gpu-protocol-v1.json"
ACTIVE_DIAGNOSTIC = (
    ROOT
    / "results/four-model-communication-20260926/counterfactual-logit-diagnostic/mps-v2"
)
ARMS = (
    "dense",
    "current-sparse",
    "bmm",
    "direct-sparse-dense-gemm",
)
SELECTION = (
    ("test-256-02", "mapped"),
    ("test-512-14", "mapped"),
    ("test-1024-13", "wrongsource"),
    ("20271021-115", "wrongsource"),
)
THRESHOLDS = {"first_logit_max_abs": 0.05, "kl_dense_to_optimized": 1e-5}
EXTRA_BINDINGS = {
    "candidate": RESULTS / "bmm-candidate-v1/candidate.py",
    "runner": Path(__file__).resolve(),
    "tests": HERE / "test_runner.py",
    "plan": HERE / "PLAN.md",
    "selection_reference": RESULTS / "diagnosis-v1.md",
    "completed_raw_rows": RESULTS / "mps-v1/raw-rows.jsonl",
    "completed_score": RESULTS / "mps-v1/score.json",
    "parent_protocol": PARENT_PROTOCOL,
}


class ProbeError(RuntimeError):
    """Raised when a probe contract or preservation gate fails."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": file_sha256(path), "bytes": path.stat().st_size}


def _canonical_sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _parent_protocol() -> dict[str, Any]:
    sidecar = PARENT_PROTOCOL.with_suffix(PARENT_PROTOCOL.suffix + ".sha256")
    if not sidecar.is_file() or sidecar.read_text().strip() != file_sha256(PARENT_PROTOCOL):
        raise ProbeError("parent protocol sidecar is missing or changed")
    parent = json.loads(PARENT_PROTOCOL.read_text())
    if parent.get("schema") != "cache-alignment-gpu-benchmark/v1":
        raise ProbeError("parent protocol schema changed")
    base = parent.get("bindings")
    if not isinstance(base, dict) or len(base) != 18:
        raise ProbeError("parent protocol must contain exactly 18 base bindings")
    for name, record in base.items():
        path = Path(record["path"])
        if not path.is_file() or file_sha256(path) != record.get("sha256"):
            raise ProbeError(f"parent base binding changed: {name}")
    return parent


def _completed_rows() -> dict[tuple[str, str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    with EXTRA_BINDINGS["completed_raw_rows"].open() as stream:
        for line in stream:
            row = json.loads(line)
            indexed[(row["case_id"], row["control"], row["arm"])] = row
    return indexed


def _selected_case(parent: Mapping[str, Any], case_id: str) -> dict[str, Any]:
    cases = [*parent["length_cases"], *parent["heldout_cases"]]
    matches = [case for case in cases if case["id"] == case_id]
    if len(matches) != 1:
        raise ProbeError(f"selected case is missing or duplicated: {case_id}")
    return matches[0]


def _selected_metric(score: Mapping[str, Any], case_id: str, control: str) -> dict[str, float]:
    matches = [
        item
        for item in score["evidence"]
        if item["case_id"] == case_id
        and item["control"] == control
        and item["arm"] == "sparse-overlap-cold"
    ]
    if len(matches) != 1:
        raise ProbeError(f"selection evidence is missing or duplicated: {case_id}/{control}")
    return {
        "first_logit_max_abs": float(matches[0]["first_logit_max_abs"]),
        "kl_dense_to_optimized": float(matches[0]["kl_dense_to_optimized"]),
    }


def prepare_protocol(output: Path) -> dict[str, Any]:
    sidecar = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or sidecar.exists():
        raise FileExistsError("probe protocol or sidecar already exists")
    parent = _parent_protocol()
    score = json.loads(EXTRA_BINDINGS["completed_score"].read_text())
    if score.get("schema") != "cache-alignment-gpu-score/v1" or score.get("passed") is not False:
        raise ProbeError("completed failed score is unavailable")
    completed = _completed_rows()
    historical_root = (RESULTS / "mps-v1/first-logits").resolve()
    bindings = {
        **{f"base:{name}": dict(record) for name, record in parent["bindings"].items()},
        **{name: _binding(path) for name, path in EXTRA_BINDINGS.items()},
    }
    cases = []
    for index, (case_id, control) in enumerate(SELECTION):
        historical = completed.get((case_id, control, "dense-sequential-cold"))
        if historical is None:
            raise ProbeError(f"completed dense row missing: {case_id}/{control}")
        logit_path = Path(historical["logits_evidence"]).resolve()
        if not logit_path.is_relative_to(historical_root):
            raise ProbeError(f"historical logits escape completed evidence root: {case_id}/{control}")
        if not logit_path.is_file() or file_sha256(logit_path) != historical.get("logits_sha256"):
            raise ProbeError(f"historical logits are missing or changed: {case_id}/{control}")
        logit_binding = f"historical_logit:{case_id}:{control}"
        bindings[logit_binding] = _binding(logit_path)
        cases.append(
            {
                "case": _selected_case(parent, case_id),
                "control": control,
                "selection_metric": _selected_metric(score, case_id, control),
                "historical_dense": {
                    key: historical[key] for key in ("generated_ids", "eos", "answer")
                },
                "historical_dense_logits_binding": logit_binding,
                "order": [*ARMS[index:], *ARMS[:index]],
            }
        )
    if len(bindings) != 30:
        raise ProbeError("probe must bind 18 base files, eight probe inputs, and four logits")
    protocol = {
        "schema": "cache-alignment-kernel-probe/v1",
        "quality_certified": False,
        "latency_certified": False,
        "promotion_allowed": False,
        "speed_gate_applied": False,
        "training_allowed": False,
        "network_allowed": False,
        "arms": list(ARMS),
        "thresholds": dict(THRESHOLDS),
        "inventory": {"warmups": 4, "measured_rows": 16, "cases": 4},
        "warmup_case": parent["excluded_warmups"][0],
        "cases": cases,
        "historical_logits_root": str(historical_root),
        "execution_contract": dict(parent["execution_contract"]),
        "bindings": bindings,
        "dependency": {
            "output": str(ACTIVE_DIAGNOSTIC),
            "required_recipient_pid": 68213,
            "terminal_markers": ["DONE.json", "FAILED.json"],
        },
        "interpretation_limits": [
            "This is a four-case kernel diagnostic, not all-route quality certification.",
            "Its timings are descriptive and do not satisfy or change latency gates.",
            "All numerical thresholds and exact generated-output requirements remain unchanged.",
        ],
    }
    protocol["protocol_sha256"] = _canonical_sha(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    sidecar.write_text(file_sha256(output) + "\n")
    return protocol


def validate_protocol(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.is_file() or sidecar.read_text().strip() != file_sha256(path):
        raise ProbeError("probe protocol sidecar is missing or changed")
    protocol = json.loads(path.read_text())
    if protocol.get("schema") != "cache-alignment-kernel-probe/v1":
        raise ProbeError("probe protocol schema changed")
    internal = dict(protocol)
    recorded = internal.pop("protocol_sha256", None)
    if recorded != _canonical_sha(internal):
        raise ProbeError("probe protocol internal hash changed")
    if (
        protocol.get("quality_certified") is not False
        or protocol.get("latency_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("speed_gate_applied") is not False
        or protocol.get("training_allowed") is not False
        or protocol.get("network_allowed") is not False
        or protocol.get("arms") != list(ARMS)
        or protocol.get("thresholds") != THRESHOLDS
        or protocol.get("inventory") != {"warmups": 4, "measured_rows": 16, "cases": 4}
    ):
        raise ProbeError("probe scientific contract changed")
    bindings = protocol.get("bindings")
    if not isinstance(bindings, dict) or len(bindings) != 30:
        raise ProbeError("probe binding inventory changed")
    for name, record in bindings.items():
        bound = Path(record["path"])
        if (
            not bound.is_file()
            or file_sha256(bound) != record.get("sha256")
            or bound.stat().st_size != record.get("bytes", bound.stat().st_size)
        ):
            raise ProbeError(f"probe binding changed: {name}")
    parent = json.loads(Path(bindings["parent_protocol"]["path"]).read_text())
    for name, record in parent["bindings"].items():
        if bindings.get(f"base:{name}") != record:
            raise ProbeError(f"copied base binding differs from parent: {name}")
    if [
        (item["case"]["id"], item["control"]) for item in protocol.get("cases", [])
    ] != list(SELECTION):
        raise ProbeError("probe selection changed")
    historical_root = Path(protocol.get("historical_logits_root", "")).resolve()
    for selected in protocol["cases"]:
        binding_name = selected.get("historical_dense_logits_binding")
        record = bindings.get(binding_name)
        if not isinstance(record, dict):
            raise ProbeError("selected case lacks historical dense-logit binding")
        if not Path(record["path"]).resolve().is_relative_to(historical_root):
            raise ProbeError("historical dense-logit path escapes confined root")
    expected_orders = [[*ARMS[index:], *ARMS[:index]] for index in range(4)]
    if [item["order"] for item in protocol["cases"]] != expected_orders:
        raise ProbeError("probe Latin arm orders changed")
    return protocol


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _authorize_run(
    protocol_path: Path,
    protocol: Mapping[str, Any],
    review_path: Path,
    release_path: Path,
    *,
    pid_alive: Callable[[int], bool] | None = None,
) -> None:
    process_is_alive = _pid_alive if pid_alive is None else pid_alive
    review = json.loads(review_path.read_text())
    if (
        review.get("schema") != "cache-alignment-kernel-probe-review/v1"
        or review.get("decision") != "approved"
        or review.get("independent_review") is not True
        or review.get("quality_certified") is not False
        or review.get("protocol_file_sha256") != file_sha256(protocol_path)
        or review.get("protocol_sha256") != protocol["protocol_sha256"]
    ):
        raise ProbeError("independent probe review is absent or invalid")
    release = json.loads(release_path.read_text())
    dependency = protocol["dependency"]
    marker = Path(release.get("completion_marker", ""))
    processes = release.get("processes")
    exit_record = release.get("exit_record")
    diagnostic_review = release.get("review")
    if (
        release.get("schema") != "counterfactual-diagnostic-experiment-release/v1"
        or release.get("evaluated") is not True
        or release.get("independent_review") is not True
        or release.get("experiment_process_exited") is not True
        or release.get("quality_certified") is not False
        or release.get("experiment_output") != dependency["output"]
        or not isinstance(processes, dict)
        or set(processes) != {"source", "recipient", "supervisor"}
        or processes.get("recipient") != dependency["required_recipient_pid"]
        or marker.parent != Path(dependency["output"])
        or marker.name not in dependency["terminal_markers"]
        or not marker.is_file()
        or file_sha256(marker) != release.get("completion_marker_sha256")
    ):
        raise ProbeError("accuracy diagnostic execution release is absent or invalid")
    for label, record in (("exit_record", exit_record), ("review", diagnostic_review)):
        if not isinstance(record, dict):
            raise ProbeError(f"accuracy diagnostic release lacks {label}")
        path = Path(record.get("path", ""))
        if not path.is_file() or file_sha256(path) != record.get("sha256"):
            raise ProbeError(f"accuracy diagnostic release {label} changed")
    pids = list(processes.values())
    if any(not isinstance(pid, int) or pid <= 0 for pid in pids):
        raise ProbeError("accuracy diagnostic release process inventory is invalid")
    alive = [pid for pid in pids if process_is_alive(pid)]
    if alive:
        raise ProbeError(f"accuracy diagnostic processes are still active: {alive}")


@contextmanager
def _alignment_override(module: Any, reducer: Callable[..., Any]) -> Iterator[None]:
    original = module.apply_alignment
    module.apply_alignment = reducer
    try:
        yield
    finally:
        module.apply_alignment = original


def _schedule(protocol: Mapping[str, Any]) -> list[tuple[bool, dict[str, Any], str, str]]:
    scheduled = [
        (False, protocol["warmup_case"], "mapped", arm) for arm in ARMS
    ]
    for selected in protocol["cases"]:
        scheduled.extend(
            (True, selected["case"], selected["control"], arm)
            for arm in selected["order"]
        )
    return scheduled


def _max_rms(left: Sequence[float], right: Sequence[float]) -> tuple[float, float]:
    if len(left) != len(right) or not left:
        raise ProbeError("logit vectors must have equal nonzero lengths")
    if not all(math.isfinite(value) for value in (*left, *right)):
        raise ProbeError("logit vectors must contain only finite values")
    differences = [abs(a - b) for a, b in zip(left, right, strict=True)]
    maximum = max(differences)
    rms = math.sqrt(math.fsum(value * value for value in differences) / len(differences))
    if not math.isfinite(maximum) or not math.isfinite(rms):
        raise ProbeError("logit error summaries must be finite")
    return maximum, rms


def _finite_nonnegative(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _score_rows(rows: list[dict[str, Any]], protocol: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    errors: list[str] = []
    expected = {
        (selected["case"]["id"], selected["control"], arm)
        for selected in protocol["cases"]
        for arm in ARMS
    }
    indexed = {(row["case_id"], row["control"], row["arm"]): row for row in rows}
    if set(indexed) != expected or len(indexed) != len(rows):
        errors.append("measured row inventory differs from exact 16-row contract")
    evidence = []
    for selected in protocol["cases"]:
        case_id, control = selected["case"]["id"], selected["control"]
        dense = indexed.get((case_id, control, "dense"))
        if dense is None:
            continue
        for arm in ARMS:
            row = indexed.get((case_id, control, arm))
            if row is None:
                continue
            trace = row.get("target_forward_lengths")
            if (
                row.get("target_prefix_forwarded") is not False
                or not isinstance(trace, list)
                or not trace
                or trace[0] != row.get("suffix_tokens")
                or any(length != 1 for length in trace[1:])
            ):
                errors.append(f"{case_id}/{control}/{arm} violated source-only trace")
            if not _finite_nonnegative(row.get("pipeline_ms")) or float(row["pipeline_ms"]) <= 0.0:
                errors.append(f"{case_id}/{control}/{arm} has invalid timing")
            for metric in (
                "raw_max_abs",
                "raw_rms",
                "aligned_max_abs",
                "aligned_rms",
                "mapped_max_abs",
                "mapped_rms",
            ):
                if not _finite_nonnegative(row.get(metric)):
                    errors.append(f"{case_id}/{control}/{arm} has invalid {metric}")
        for field, expected_value in selected["historical_dense"].items():
            if dense.get(field) != expected_value:
                errors.append(f"{case_id}/{control}/dense changed historical {field}")
        dense_logits = dense.pop("_first_logits")
        try:
            _max_rms(dense_logits, dense_logits)
        except ProbeError:
            errors.append(f"{case_id}/{control}/dense logits are invalid")
            continue
        dense_tensor = torch.tensor(dense_logits, dtype=torch.float32)
        dense_log = dense_tensor.log_softmax(-1)
        historical_logits = selected.get("_historical_logits")
        historical_log = None
        if not isinstance(historical_logits, list):
            errors.append(f"{case_id}/{control}/dense lacks historical logits")
        else:
            try:
                historical_maximum, _ = _max_rms(historical_logits, dense_logits)
            except ProbeError:
                errors.append(f"{case_id}/{control}/historical dense logits are invalid")
            else:
                historical_log = torch.tensor(
                    historical_logits, dtype=torch.float32
                ).log_softmax(-1)
                historical_kl = float(
                    torch.sum(
                        historical_log.exp() * (historical_log - dense_log)
                    )
                )
                if math.isfinite(historical_kl):
                    historical_kl = max(0.0, historical_kl)
                if not math.isfinite(historical_kl):
                    errors.append(f"{case_id}/{control}/dense historical KL is nonfinite")
                if (
                    historical_maximum > THRESHOLDS["first_logit_max_abs"]
                    or historical_kl > THRESHOLDS["kl_dense_to_optimized"]
                ):
                    errors.append(f"{case_id}/{control}/dense historical numerical gate failed")
                evidence.append(
                    {
                        "case_id": case_id,
                        "control": control,
                        "arm": "dense-vs-historical-dense",
                        "first_logit_max_abs": historical_maximum,
                        "kl_dense_to_arm": historical_kl if math.isfinite(historical_kl) else None,
                        "pipeline_ms": (
                            dense["pipeline_ms"]
                            if _finite_nonnegative(dense.get("pipeline_ms"))
                            and float(dense["pipeline_ms"]) > 0.0
                            else None
                        ),
                    }
                )
        for arm in ARMS[1:]:
            row = indexed.get((case_id, control, arm))
            if row is None:
                continue
            for field in ("generated_ids", "eos", "answer", "target_forward_lengths"):
                if row.get(field) != dense.get(field):
                    errors.append(f"{case_id}/{control}/{arm} changed {field}")
            for field, expected_value in selected["historical_dense"].items():
                if row.get(field) != expected_value:
                    errors.append(f"{case_id}/{control}/{arm} changed historical {field}")
            logits = row.pop("_first_logits")
            try:
                maximum, rms = _max_rms(dense_logits, logits)
            except ProbeError:
                errors.append(f"{case_id}/{control}/{arm} logits are invalid")
                continue
            actual_log = torch.tensor(logits, dtype=torch.float32).log_softmax(-1)
            kl = float(torch.sum(dense_log.exp() * (dense_log - actual_log)))
            if math.isfinite(kl):
                kl = max(0.0, kl)
            historical_maximum = None
            historical_kl = None
            if isinstance(historical_logits, list) and historical_log is not None:
                historical_maximum, _ = _max_rms(historical_logits, logits)
                historical_kl = float(
                    torch.sum(
                        historical_log.exp() * (historical_log - actual_log)
                    )
                )
                if math.isfinite(historical_kl):
                    historical_kl = max(0.0, historical_kl)
            item = {
                "case_id": case_id,
                "control": control,
                "arm": arm,
                "first_logit_max_abs": maximum,
                "first_logit_rms": rms,
                "kl_dense_to_arm": kl if math.isfinite(kl) else None,
                "historical_dense_first_logit_max_abs": historical_maximum,
                "kl_historical_dense_to_arm": (
                    historical_kl
                    if historical_kl is not None and math.isfinite(historical_kl)
                    else None
                ),
                "pipeline_ms": (
                    row["pipeline_ms"]
                    if _finite_nonnegative(row.get("pipeline_ms"))
                    and float(row["pipeline_ms"]) > 0.0
                    else None
                ),
                "dense_pipeline_ms": (
                    dense["pipeline_ms"]
                    if _finite_nonnegative(dense.get("pipeline_ms"))
                    and float(dense["pipeline_ms"]) > 0.0
                    else None
                ),
            }
            evidence.append(item)
            if (
                not math.isfinite(kl)
                or historical_kl is None
                or not math.isfinite(historical_kl)
            ):
                errors.append(f"{case_id}/{control}/{arm} has nonfinite KL")
            if (
                maximum > THRESHOLDS["first_logit_max_abs"]
                or kl > THRESHOLDS["kl_dense_to_optimized"]
                or historical_maximum is None
                or historical_maximum > THRESHOLDS["first_logit_max_abs"]
                or historical_kl is None
                or historical_kl > THRESHOLDS["kl_dense_to_optimized"]
            ):
                errors.append(f"{case_id}/{control}/{arm} numerical gate failed")
    return {
        "schema": "cache-alignment-kernel-probe-score/v1",
        "quality_certified": False,
        "latency_certified": False,
        "promotion_allowed": False,
        "speed_gate_applied": False,
        "training_allowed": False,
        "network_allowed": False,
        "passed": not errors,
        "errors": errors,
        "evidence": evidence,
        "inventory": {"warmups": 4, "measured_rows": len(rows)},
        "thresholds": dict(THRESHOLDS),
        "timing_interpretation": "descriptive only; no latency gate applied",
    }


def _execute_gpu(protocol: dict[str, Any], output: Path, benchmark: ModuleType) -> None:
    output.mkdir(parents=True)
    evidence_directory = output / "first-logits"
    evidence_directory.mkdir()

    import torch

    research = str(ROOT / "research")
    if research not in sys.path:
        sys.path.insert(0, research)
    from router.research.real_kv_transfer import cross_family_fast_pipeline as pipeline
    from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor

    if not torch.backends.mps.is_available():
        raise ProbeError("MPS is unavailable")
    bindings = protocol["bindings"]
    parent = json.loads(Path(bindings["parent_protocol"]["path"]).read_text())
    for selected in protocol["cases"]:
        record = bindings[selected["historical_dense_logits_binding"]]
        loaded = torch.load(Path(record["path"]), map_location="cpu", weights_only=True)
        selected["_historical_logits"] = loaded["first_logits"].float().flatten().tolist()
    runner = benchmark._load_module(
        "kernel_probe_frozen_length_runner", Path(bindings["base:length_runner"]["path"])
    )
    length_protocol = json.loads(Path(bindings["base:length_protocol"]["path"]).read_text())
    runner.validate_protocol(length_protocol)
    implementation = runner.load_archived_implementation(length_protocol)
    args = runner.experiment_args(length_protocol, output, "mps")
    benchmark.validate_execution_args(args, parent, length_protocol)
    experiment = implementation.Experiment(args)
    experiment.load(Path(bindings["base:checkpoint"]["path"]))
    runner.freeze_experiment(experiment)
    candidate = benchmark._load_module("kernel_probe_bmm_candidate", Path(bindings["candidate"]["path"]))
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

    def direct_sparse_dense(features: Any, plan: Any) -> Any:
        return torch.matmul(plan.to_dense(), features)

    reducers = {
        "current-sparse": pipeline.apply_alignment,
        "bmm": candidate.apply_alignment_bmm,
        "direct-sparse-dense-gemm": direct_sparse_dense,
    }

    def runtime_case(case: dict[str, Any]) -> dict[str, Any]:
        if {"empty", "wrong_prefix", "wrong_answer"} <= set(case):
            return case
        heldout_protocol = json.loads(Path(bindings["base:heldout_protocol"]["path"]).read_text())
        regenerated = implementation.make_cases(
            experiment.target_tokenizer,
            heldout_protocol["test_generator_seed"],
            heldout_protocol["test_count"],
            8,
        )
        by_id = {item["id"]: item for item in regenerated}
        return {**case, **{key: by_id[case["id"]][key] for key in ("empty", "wrong_prefix", "wrong_answer")}}

    selected_runtime = {
        selected["case"]["id"]: runtime_case(selected["case"])
        for selected in protocol["cases"]
    }
    warmup = runtime_case(protocol["warmup_case"])
    rows_path = output / "raw-rows.jsonl"
    plan_checks: dict[str, Any] = {}

    def check_plan(case: dict[str, Any], control: str) -> None:
        prefix = case["wrong_prefix"] if control == "wrongsource" else case["prefix"]
        dense_pre, sparse_pre = preprocessors["dense"], preprocessors["sparse"]
        dense_pre.clear()
        sparse_pre.clear()
        dense_plan = dense_pre.prepare(prefix).plan
        sparse_plan = sparse_pre.prepare(prefix).plan
        if not isinstance(dense_plan, torch.Tensor) or isinstance(
            sparse_plan, torch.Tensor
        ):
            raise ProbeError("dense/sparse preprocessors returned wrong plan types")
        reconstructed = sparse_plan.to_dense()
        difference = (dense_plan - reconstructed).abs()
        plan_checks[case["id"]] = {
            "exact": bool(torch.equal(dense_plan, reconstructed)),
            "max_abs": float(difference.max()) if difference.numel() else 0.0,
        }
        dense_pre.clear()
        sparse_pre.clear()
        if not plan_checks[case["id"]]["exact"]:
            raise ProbeError(f"dense and reconstructed sparse weights differ: {case['id']}")

    def run_arm(case: dict[str, Any], control: str, arm: str) -> tuple[dict[str, Any], tuple[Any, ...]]:
        alignment = "dense" if arm == "dense" else "sparse"
        preprocessor = preprocessors[alignment]
        preprocessor.clear()
        prefix = case["wrong_prefix"] if control == "wrongsource" else case["prefix"]
        experiment.target_forward_lengths.clear()
        reducer = reducers.get(arm)
        experiment.sync()
        started = time.perf_counter()
        if reducer is None:
            result = pipeline.mapped_prefill(
                experiment, implementation, preprocessor, prefix, case["suffix"], overlap=False, control="mapped"
            )
        else:
            with _alignment_override(pipeline, reducer):
                result = pipeline.mapped_prefill(
                    experiment, implementation, preprocessor, prefix, case["suffix"], overlap=False, control="mapped"
                )
        first_output = result.output
        experiment.sync()
        pipeline_ms = (time.perf_counter() - started) * 1000.0
        first_logits = first_output.logits[:, -1].detach().float().cpu()
        generated: list[int] = []
        eos = False
        current = first_output
        termination_ids = runner.eos_ids(experiment.target)
        for index in range(experiment.args.max_new_tokens):
            token = current.logits[:, -1].argmax(-1)
            if int(token) in termination_ids:
                eos = True
                break
            generated.append(int(token))
            if index + 1 < experiment.args.max_new_tokens:
                current = experiment.target(
                    input_ids=token[:, None], past_key_values=current.past_key_values, use_cache=True, logits_to_keep=1
                )
        answer = experiment.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
        trace = experiment.target_forward_lengths.copy()
        if not trace or trace[0] != result.suffix_tokens or any(length != 1 for length in trace[1:]):
            raise ProbeError(f"source-only receiver trace changed: {case['id']}/{arm}")
        row = {
            "case_id": case["id"],
            "control": control,
            "arm": arm,
            "generated_ids": generated,
            "eos": eos,
            "answer": answer,
            "pipeline_ms": pipeline_ms,
            "suffix_tokens": result.suffix_tokens,
            "target_forward_lengths": trace,
            "target_prefix_forwarded": False,
        }
        tensors = tuple(
            tensor.detach().float().cpu().clone()
            for tensor in (first_logits, result.raw_content, result.aligned_content, result.mapped_content)
        )
        torch.mps.empty_cache()
        return row, tensors

    (output / "RUN.json").write_text(
        json.dumps({"schema": "cache-alignment-kernel-probe-run/v1", "protocol_sha256": protocol["protocol_sha256"]}, indent=2) + "\n"
    )
    rows: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for arm in ARMS:
                _, tensors = run_arm(warmup, "mapped", arm)
                del tensors
            for selected in protocol["cases"]:
                case = selected_runtime[selected["case"]["id"]]
                control = selected["control"]
                check_plan(case, control)
                pending: dict[str, Path] = {}
                for arm in selected["order"]:
                    row, tensors = run_arm(case, control, arm)
                    pending_path = output / f".pending-{case['id']}-{arm}.pt"
                    torch.save({"row": row, "tensors": tensors}, pending_path)
                    pending[arm] = pending_path
                    del tensors
                dense_saved = torch.load(pending["dense"], map_location="cpu", weights_only=True)
                dense_tensors = dense_saved["tensors"]
                for arm in ARMS:
                    saved = torch.load(pending[arm], map_location="cpu", weights_only=True)
                    row, tensors = saved["row"], saved["tensors"]
                    for field, reference, actual in zip(
                        ("raw", "aligned", "mapped"), dense_tensors[1:], tensors[1:], strict=True
                    ):
                        row[f"{field}_max_abs"], row[f"{field}_rms"] = benchmark._tensor_errors(reference, actual)
                    evidence = evidence_directory / f"{case['id']}-{control}-{arm}.pt"
                    torch.save({"first_logits": tensors[0]}, evidence)
                    row["logits_evidence"] = str(evidence)
                    row["logits_sha256"] = file_sha256(evidence)
                    row["_first_logits"] = tensors[0].flatten().tolist()
                    rows.append(row)
                    serializable = {
                        key: (
                            None
                            if isinstance(value, float) and not math.isfinite(value)
                            else value
                        )
                        for key, value in row.items()
                        if key != "_first_logits"
                    }
                    with rows_path.open("a") as stream:
                        stream.write(json.dumps(serializable, allow_nan=False) + "\n")
                    pending[arm].unlink()
                    del saved
                del dense_saved, dense_tensors
        report = _score_rows(rows, protocol, torch)
        report["plan_checks"] = plan_checks
        (output / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        marker = "DONE.json" if report["passed"] else "FAILED.json"
        (output / marker).write_text(
            json.dumps(
                {
                    "passed": report["passed"],
                    "rows": len(rows),
                    "warmups": 4,
                    "quality_certified": False,
                    "latency_certified": False,
                    "promotion_allowed": False,
                    "speed_gate_applied": False,
                    "training_allowed": False,
                    "network_allowed": False,
                },
                indent=2,
            )
            + "\n"
        )
        if not report["passed"]:
            raise ProbeError("kernel probe preservation gates failed")
    finally:
        for preprocessor in preprocessors.values():
            preprocessor.close()


def run_probe(
    protocol_path: Path,
    output: Path,
    review_path: Path,
    release_path: Path,
    *,
    benchmark_loader: Callable[[], Any] | None = None,
    execute: Callable[[dict[str, Any], Path, Any], None] = _execute_gpu,
) -> None:
    protocol = validate_protocol(protocol_path)
    _authorize_run(protocol_path, protocol, review_path, release_path)
    if output.exists():
        raise FileExistsError("probe output already exists")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    benchmark = (
        benchmark_loader()
        if benchmark_loader is not None
        else _load_module("kernel_probe_frozen_benchmark", Path(protocol["bindings"]["base:benchmark_gpu"]["path"]))
    )
    with benchmark.exclusive_run_lock(output):
        benchmark.assert_exclusive_gpu_job()
        try:
            execute(protocol, output, benchmark)
        except BaseException as exc:
            output.mkdir(parents=True, exist_ok=True)
            marker = output / "FAILED.json"
            if not marker.exists():
                marker.write_text(
                    json.dumps(
                        {
                            "passed": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "quality_certified": False,
                            "latency_certified": False,
                            "promotion_allowed": False,
                            "speed_gate_applied": False,
                            "training_allowed": False,
                            "network_allowed": False,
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
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--release", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare_protocol(args.protocol)
        return
    validate_protocol(args.protocol)
    if args.validate:
        return
    if args.output is None or args.review is None or args.release is None:
        parser.error("--run requires --output, --review, and --release")
    run_probe(args.protocol, args.output, args.review, args.release)


if __name__ == "__main__":
    main()
