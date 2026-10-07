"""Fixed TRAIN-only diagnostic for the complete adapter FiLM block."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
import traceback
from types import MethodType
from typing import Any, Iterator, Mapping, Sequence

SCHEMA = "qwen-granite-film-block-bypass-train-config/v1"
RESULT_SCHEMA = "qwen-granite-film-block-bypass-train-result/v1"
CONDITIONS = ("LEARNED_FILM_BLOCK", "FILM_BLOCK_BYPASS")
ARMS = (
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
)
BUCKETS = ("approximately-256", "approximately-512")
FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
LABEL = "fresh_normalized_depth_endpoint_00960"
CONTROL_ARM = "fresh_normalized_depth"
SEED = 2026100222
TIMEOUT = 600
INNER_TIMEOUT = 480
FORWARDS = 416
RESOURCE_ROWS = 102
NATIVE_BYTES = 32 * 64 * 49159 * 4
REMOTE_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/film-block-bypass-train-v1"
HELPERS = {
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
    "exact_map_initializer",
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "manifest",
    "stage1_config",
    "stage1_acceptance",
    "stage1_result",
    "stage1_physical_closure",
    "stage1_selection",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    "normalized_checkpoint",
    "normalized_metadata",
    "checkpoint_stat_identity",
    "accepted_target_model_manifest",
    "proposal",
    "proposal_review",
    "reference_evaluator",
    "film_comparator",
    "film_comparator_review",
    "code",
    "output_root",
    "cuda",
    "lock",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "parity",
    "tensor_budget",
    "flags",
}
SUCCESS_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    "model-before.json",
    "model-after.json",
    "cleanup.json",
    "result.json",
    "WORK-COMPLETE.json",
    "native/references.json",
    "native/NATIVE-REFERENCES-FROZEN.json",
    "measurement-source-identities.json",
    "checkpoint-identities.json",
    "diagnostic/LEARNED_FILM_BLOCK-measurements.jsonl",
    "diagnostic/FILM_BLOCK_BYPASS-measurements.jsonl",
    "diagnostic/adapter-before.json",
    "diagnostic/adapter-after.json",
    "diagnostic/summary.json",
)


class FilmDiagnosticError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _read_regular(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        chunks = []
        while block := os.read(fd, 8 << 20):
            chunks.append(block)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise FilmDiagnosticError(f"bound file changed: {path}")
    return raw


def same_content(value: Any, raw: bytes) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "sha256"}
        and value.get("bytes") == len(raw)
        and value.get("sha256") == hashlib.sha256(raw).hexdigest()
    )


def binding(path: Path) -> dict[str, Any]:
    raw = _read_regular(path)
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    record = config.get(key)
    if not isinstance(record, Mapping):
        raise FilmDiagnosticError(key + " binding missing")
    raw = _read_regular(Path(str(record.get("path"))))
    if not same_content(record, raw):
        raise FilmDiagnosticError(key + " binding changed")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise FilmDiagnosticError(key + " is not an object")
    return value


def _crosslink(config: Mapping[str, Any], key: str, value: Any) -> bool:
    record = config.get(key)
    if not isinstance(record, Mapping):
        return False
    return same_content(value, _read_regular(Path(str(record.get("path")))))


def _load_module(record: Mapping[str, Any], name: str) -> Any:
    path = Path(str(record.get("path")))
    raw = _read_regular(path)
    if not same_content(record, raw):
        raise FilmDiagnosticError(name + " binding changed")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FilmDiagnosticError(name + " cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise FilmDiagnosticError(label + " flags changed")


def _stat(value: Any) -> dict[str, Any]:
    keys = {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
    if not isinstance(value, Mapping) or set(value) != keys:
        raise FilmDiagnosticError("stat identity changed")
    return dict(value)


def _source_stat(value: Any) -> dict[str, Any]:
    keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if not isinstance(value, Mapping) or set(value) != keys:
        raise FilmDiagnosticError("source stat identity changed")
    return dict(value)


def fixed_donors(cases: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    donors: dict[str, str] = {}
    for bucket in BUCKETS:
        rows = [row for row in cases if row.get("prefix_bucket") == bucket]
        if len(rows) != 16:
            raise FilmDiagnosticError("fixed 16/16 TRAIN bucket inventory changed")
        for index, row in enumerate(rows):
            donors[str(row["id"])] = str(rows[(index + 1) % 16]["id"])
    return donors


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != SCHEMA
        or config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("flags") != FLAGS
        or set(config.get("helpers", {})) != HELPERS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
        or config.get("output_root") != REMOTE_ROOT + "/attempt-v1"
        or config.get("dimensions")
        != {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 40,
            "target_width": 2048,
            "rank": 256,
            "residual_rank": 64,
        }
        or config.get("parity")
        != {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64}
        or config.get("tensor_budget")
        != {
            "native_reference_cpu_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        }
    ):
        raise FilmDiagnosticError("fixed diagnostic config changed")
    proposal_review = read_bound(config, "proposal_review")
    comparator_review = read_bound(config, "film_comparator_review")
    if (
        proposal_review.get("approved") is not True
        or proposal_review.get("reviewed_by") != "/root/local_probe_review"
        or not _crosslink(config, "proposal", proposal_review.get("proposal"))
        or comparator_review.get("approved") is not True
        or comparator_review.get("reviewed_by") != "/root/local_probe_review"
        or not _crosslink(
            config, "film_comparator", comparator_review.get("comparator")
        )
    ):
        raise FilmDiagnosticError("independent diagnostic review changed")
    selection = read_bound(config, "stage1_selection")
    physical = read_bound(config, "stage1_physical_closure")
    acceptance = read_bound(config, "stage1_acceptance")
    result = read_bound(config, "stage1_result")
    measurement = selection.get("measurement", {})
    cases, records = measurement.get("cases"), measurement.get("records")
    stats = physical.get("measurement_source_stat_identities")
    ids = measurement.get("case_ids")
    if (
        selection.get("outcome_blind") is not True
        or selection.get("new_dev_cases") != 0
        or selection.get("tensor_values_read") is not False
        or not isinstance(cases, list)
        or not isinstance(records, list)
        or not isinstance(stats, list)
        or len(cases) != 32
        or len(records) != 32
        or len(stats) != 32
        or measurement.get("bucket_counts")
        != {"approximately-256": 16, "approximately-512": 16}
        or [row.get("id") for row in cases] != ids
        or [row.get("case_id") for row in records] != ids
        or [row.get("path") for row in stats]
        != [row.get("file", {}).get("path") for row in records]
        or acceptance.get("approved") is not True
        or acceptance.get("numerical_screen_passed") is not True
        or not _crosslink(config, "stage1_config", acceptance.get("config"))
        or not _crosslink(config, "stage1_result", acceptance.get("result"))
        or not _crosslink(config, "stage1_physical_closure", acceptance.get("physical"))
        or result.get("measurement_cases") != 32
    ):
        raise FilmDiagnosticError("accepted Stage1 TRAIN inventory changed")
    if any(
        case.get("study_split") != "training"
        or case.get("prefix_bucket") not in BUCKETS
        for case in cases
    ) or any(
        record.get("case_id") != case.get("id")
        or record.get("article_sha256") != case.get("article_sha256")
        or record.get("study_split") != "training"
        or not isinstance(record.get("shape"), list)
        or len(record["shape"]) != 3
        or record["shape"][0] != 36
        or record["shape"][2] != 2048
        or not isinstance(record["shape"][1], int)
        or record["shape"][1] <= 0
        or record.get("dtype") != "torch.float32"
        for case, record in zip(cases, records, strict=True)
    ):
        raise FilmDiagnosticError("Stage1 TRAIN domain changed")
    for value, label in (
        (selection, "selection"),
        (physical, "physical"),
        (acceptance, "acceptance"),
        (result, "result"),
    ):
        _false(value, label)
    sources = {
        str(record["case_id"]): {**record, "stat_identity": _source_stat(stat_row)}
        for record, stat_row in zip(records, stats, strict=True)
    }
    training = read_bound(config, "training_result")
    training_physical = read_bound(config, "training_physical_closure")
    training_acceptance = read_bound(config, "training_acceptance")
    if (
        training_acceptance.get("approved") is not True
        or training.get("updates_per_arm") != 960
        or training.get("total_updates") != 1920
        or training_physical.get("new_endpoint_files_statted") != 2
        or not _crosslink(config, "training_result", training_acceptance.get("result"))
        or not _crosslink(
            config,
            "training_physical_closure",
            training_acceptance.get("physical_closure"),
        )
    ):
        raise FilmDiagnosticError("accepted fresh training changed")
    for value, label in (
        (training, "training result"),
        (training_physical, "training physical"),
        (training_acceptance, "training acceptance"),
    ):
        _false(value, label)
    endpoint = read_bound(config, "normalized_metadata")
    checkpoint = config.get("normalized_checkpoint")
    checkpoint_stat = _stat(read_bound(config, "checkpoint_stat_identity").get("file"))
    if (
        endpoint.get("label") != LABEL
        or endpoint.get("arm") != CONTROL_ARM
        or endpoint.get("checkpoint") != checkpoint
        or endpoint.get("checkpoint_stat_identity") != checkpoint_stat
        or endpoint.get("step") != 960
    ):
        raise FilmDiagnosticError("normalized endpoint binding changed")
    _false(endpoint, "endpoint")
    return {
        "cases": cases,
        "sources": sources,
        "donors": fixed_donors(cases),
        "checkpoint_stat": checkpoint_stat,
    }


def load_stage1_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    """Load one accepted Stage1 source from a held descriptor without hashing it."""
    expected = _source_stat(record.get("stat_identity"))
    path = Path(str(record.get("file", {}).get("path")))
    if str(path) != expected["path"]:
        raise FilmDiagnosticError("source path binding changed")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        observed = {
            "path": str(path),
            "bytes": before.st_size,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
        }
        if observed != expected or not stat.S_ISREG(before.st_mode):
            raise FilmDiagnosticError("source identity changed before load")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        after = os.fstat(descriptor)
        current = path.lstat()
    finally:
        os.close(descriptor)

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

    if identity(before) != identity(after) or identity(after) != identity(current):
        raise FilmDiagnosticError("source identity changed during load")
    expected_keys = {
        "source",
        "case_id",
        "article_sha256",
        "source_geometry",
        "prefix_ids",
        "prefix_sha256",
        "source_only_trace",
        "prefill_proof",
    }
    source = payload.get("source") if isinstance(payload, Mapping) else None
    if (
        not isinstance(payload, Mapping)
        or set(payload) != expected_keys
        or payload.get("case_id") != record.get("case_id")
        or payload.get("article_sha256") != record.get("article_sha256")
        or payload.get("source_geometry") != record.get("source_geometry")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or payload.get("source_only_trace") != record.get("source_only_trace")
        or payload.get("prefill_proof") != record.get("prefill_proof")
        or list(getattr(source, "shape", ())) != record.get("shape")
        or str(getattr(source, "dtype", "")) != record.get("dtype")
        or bool(getattr(source, "requires_grad", True))
        or not bool(torch.isfinite(source).all())
    ):
        raise FilmDiagnosticError("Stage1 source payload changed")
    return payload


def load_normalized_adapter(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
) -> Any:
    """Load the accepted J endpoint in its exact Stage1 manifest domain."""
    reference = mods["reference_evaluator"]
    payload = reference.torch_load_statted(
        config["normalized_checkpoint"], inputs["checkpoint_stat"], torch
    )
    endpoint = read_bound(config, "normalized_metadata")
    if (
        payload.get("schema")
        != "qwen-granite-fresh-map-initialization-training-checkpoint/v1"
        or payload.get("label") != LABEL
        or payload.get("arm") != CONTROL_ARM
        or payload.get("mapping_sha256") != reference.NORMALIZED_MAP_SHA256
        or payload.get("step") != 960
        or payload.get("optimizer_steps") != 960
        or payload.get("fresh_optimizer") is not True
        or not isinstance(payload.get("state_dict"), Mapping)
        or endpoint.get("checkpoint") != config.get("normalized_checkpoint")
        or endpoint.get("checkpoint_stat_identity") != inputs["checkpoint_stat"]
        or endpoint.get("adapter_manifest") != payload.get("adapter_manifest")
        or endpoint.get("initialization_manifest")
        != payload.get("initialization_manifest")
    ):
        raise FilmDiagnosticError("normalized endpoint payload changed")
    adapter_class = mods["exact_map_initializer"].exact_mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter,
        arm=CONTROL_ARM,
        route=reference.NORMALIZED_MAP,
        torch=torch,
    )
    adapter = adapter_class(**config["dimensions"]).to(
        device="cpu", dtype=torch.float32
    )
    adapter.load_state_dict(payload["state_dict"], strict=True)
    if adapter.selected.detach().cpu().tolist() != reference.NORMALIZED_MAP:
        raise FilmDiagnosticError("normalized selected map changed")
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    observed = reference.stage1_state_manifest(adapter, torch)
    if observed != payload.get("adapter_manifest"):
        raise FilmDiagnosticError("normalized loaded state changed")
    return adapter


def film_block_bypass(adapter: Any, latent: Any, plan: Any, torch: Any) -> Any:
    """Apply only the fixed route's weighted scatter, omitting the whole FiLM block."""
    if (
        getattr(latent, "ndim", None) != 3
        or latent.shape[0] != adapter.dimensions["target_layers"]
        or latent.shape[1] != plan.source_tokens
        or latent.shape[2] != adapter.dimensions["rank"]
        or plan.edge_geometry.shape[-1] != adapter.position_feature_width
    ):
        raise FilmDiagnosticError("bypass latent or alignment geometry changed")
    plan = plan.to(latent.device)
    if (
        plan.target_index.numel() == 0
        or int(plan.target_index.min()) < 0
        or int(plan.target_index.max()) >= plan.target_tokens
        or int(plan.source_index.min()) < 0
        or int(plan.source_index.max()) >= plan.source_tokens
        or not bool(torch.isfinite(plan.weight).all())
        or not bool(torch.isfinite(plan.edge_geometry).all())
    ):
        raise FilmDiagnosticError("bypass alignment plan changed")
    row_mass = torch.zeros(
        plan.target_tokens, device=latent.device, dtype=torch.float32
    )
    row_mass.scatter_add_(0, plan.target_index, plan.weight)
    if not bool(
        torch.allclose(row_mass, torch.ones_like(row_mass), rtol=1e-5, atol=1e-6)
    ):
        raise FilmDiagnosticError("bypass alignment weights changed")
    messages = (
        latent[:, plan.source_index, :]
        * plan.weight.to(dtype=latent.dtype)[None, :, None]
    )
    aligned = latent.new_zeros(
        (
            adapter.dimensions["target_layers"],
            plan.target_tokens,
            adapter.dimensions["rank"],
        )
    )
    aligned.scatter_add_(
        1, plan.target_index[None, :, None].expand_as(messages), messages
    )
    if not bool(torch.isfinite(aligned).all()):
        raise FilmDiagnosticError("nonfinite bypass output")
    return aligned


@contextmanager
def film_condition(
    adapters: Sequence[Any], condition: str, torch: Any
) -> Iterator[None]:
    if condition not in CONDITIONS:
        raise FilmDiagnosticError("unknown FiLM condition")
    originals = []
    try:
        if condition == CONDITIONS[1]:
            for adapter in adapters:
                original = adapter.align_latent
                originals.append((adapter, original))
                adapter.align_latent = MethodType(
                    lambda self, latent, plan: film_block_bypass(
                        self, latent, plan, torch
                    ),
                    adapter,
                )
        yield
    finally:
        for adapter, original in originals:
            adapter.align_latent = original


def normalize_row(
    raw: Mapping[str, Any], case: Mapping[str, Any], condition: str
) -> dict[str, Any]:
    if raw.get("case_id") != case.get("id") or raw.get("article_sha256") != case.get(
        "article_sha256"
    ):
        raise FilmDiagnosticError("measurement case binding changed")
    if set(raw.get("arms", {})) != set(ARMS):
        raise FilmDiagnosticError("measurement arm inventory changed")
    parity = raw["arms"]["native_cached"]["parity"]
    if (
        parity.get("passed") is not True
        or abs(float(parity.get("kl", math.inf))) > 1e-5
        or abs(float(parity.get("nll_delta", math.inf))) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise FilmDiagnosticError("native parity changed")
    arms = {}
    for name in ARMS:
        item = raw["arms"][name]
        metrics = item["metrics"]
        kl, nll = metrics["kl_native_to_arm"], metrics["nll_delta"]
        if (
            isinstance(kl, bool)
            or isinstance(nll, bool)
            or not isinstance(kl, (int, float))
            or not isinstance(nll, (int, float))
            or not math.isfinite(float(kl))
            or not math.isfinite(float(nll))
            or float(kl) < -1e-5
        ):
            raise FilmDiagnosticError("measurement metric changed")
        arms[name] = {
            "film_condition": condition,
            "kl": kl,
            "nll_delta": nll,
            "evidence": {
                key: value
                for key, value in item.items()
                if key not in {"metrics", "parity"}
            },
        }
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "bucket": case["prefix_bucket"],
        "condition": condition,
        "parity": parity,
        "arms": arms,
        **FLAGS,
    }


def _validate_measurement_evidence(
    row: Mapping[str, Any],
    native: Mapping[str, Any],
    case: Mapping[str, Any],
    donor: Mapping[str, Any],
    *,
    launch_pid: int,
    target_artifact: str,
) -> None:
    """Join every persisted trace/proof to the frozen case and donor domains."""
    trace_keys = {
        "cache_present",
        "cache_seq_length",
        "generated_native_prefix",
        "input_ids_sha256",
        "input_tokens",
        "model_artifacts_sha256",
        "model_id",
        "prefix_tokens_forwarded",
        "process_id",
        "purpose",
        "used_native_prefix",
    }
    execution_keys = {
        "execution_kind",
        "prefix_tokens",
        "cache_tokens_consumed",
        "input_tokens",
        "consumed_input_ids",
        "input_ids_sha256",
        "target_ids",
        "target_ids_sha256",
        "scored_tokens",
    }
    target = case["render_checks"]["granite"]
    parity = row.get("parity")
    if (
        not isinstance(parity, Mapping)
        or set(parity) != {"passed", "kl", "nll_delta", "argmax_matches"}
        or parity.get("passed") is not True
        or any(
            isinstance(parity.get(key), bool)
            or not isinstance(parity.get(key), (int, float))
            or not math.isfinite(float(parity[key]))
            for key in ("kl", "nll_delta")
        )
        or abs(float(parity["kl"])) > 1e-5
        or abs(float(parity["nll_delta"])) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise FilmDiagnosticError("native parity changed")
    prefix_count = target["prefix_ids"]["count"]
    native_trace, native_proof = native.get("trace"), native.get("execution_proof")
    if (
        not isinstance(native_trace, list)
        or len(native_trace) != 1
        or not isinstance(native_trace[0], Mapping)
        or not isinstance(native_proof, Mapping)
        or set(native_trace[0]) != trace_keys
        or set(native_proof) != execution_keys
    ):
        raise FilmDiagnosticError("native-full proof changed")
    event = native_trace[0]
    consumed, targets = native_proof["consumed_input_ids"], native_proof["target_ids"]
    if (
        not isinstance(consumed, list)
        or not isinstance(targets, list)
        or len(consumed) != prefix_count + 64
        or len(targets) != 64
        or consumed[prefix_count + 1 :] != targets[:-1]
        or canonical(consumed[:prefix_count]) != target["prefix_ids"]["sha256"]
        or canonical(consumed[prefix_count:] + [targets[-1]])
        != target["continuation_ids"]["sha256"]
        or canonical(targets) != target["target_ids"]["sha256"]
        or native.get("target_ids_sha256") != target["target_ids"]["sha256"]
        or native_proof.get("input_ids_sha256") != canonical([consumed])
        or native_proof.get("target_ids_sha256") != canonical([targets])
        or native_proof.get("execution_kind") != "native_full"
        or native_proof.get("prefix_tokens") != prefix_count
        or native_proof.get("cache_tokens_consumed") != 0
        or native_proof.get("input_tokens") != prefix_count + 64
        or native_proof.get("scored_tokens") != 64
        or event.get("input_ids_sha256") != native_proof.get("input_ids_sha256")
        or event.get("model_id") != "granite"
        or event.get("model_artifacts_sha256") != target_artifact
        or event.get("process_id") != launch_pid
        or event.get("purpose") != "frozen_native_full"
        or event.get("cache_present") is not False
        or event.get("cache_seq_length") != 0
        or event.get("prefix_tokens_forwarded") != prefix_count
        or event.get("input_tokens") != prefix_count + 64
        or event.get("used_native_prefix") is not True
        or event.get("generated_native_prefix") is not True
    ):
        raise FilmDiagnosticError("native-full token domain changed")
    expected_evidence = {
        "native_cached": {
            "prefix_trace",
            "prefix_proof",
            "suffix_trace",
            "suffix_proof",
            "frozen_native_reference",
        },
        **{
            name: {"source_case_id", "control_proof", "suffix_trace", "suffix_proof"}
            for name in ARMS[1:]
        },
    }
    for name, arm in row["arms"].items():
        evidence = arm.get("evidence")
        if (
            not isinstance(evidence, Mapping)
            or set(evidence) != expected_evidence[name]
        ):
            raise FilmDiagnosticError("arm evidence fields changed")
        suffix, suffix_trace = (
            evidence.get("suffix_proof"),
            evidence.get("suffix_trace"),
        )
        if (
            not isinstance(suffix, Mapping)
            or set(suffix) != execution_keys
            or not isinstance(suffix_trace, list)
            or len(suffix_trace) != 1
            or not isinstance(suffix_trace[0], Mapping)
            or set(suffix_trace[0]) != trace_keys
        ):
            raise FilmDiagnosticError("cached-suffix proof changed")
        suffix_consumed, suffix_targets = (
            suffix["consumed_input_ids"],
            suffix["target_ids"],
        )
        suffix_event = suffix_trace[0]
        if (
            not isinstance(suffix_consumed, list)
            or not isinstance(suffix_targets, list)
            or len(suffix_consumed) != 64
            or len(suffix_targets) != 64
            or suffix_consumed[1:] != suffix_targets[:-1]
            or canonical(suffix_consumed + [suffix_targets[-1]])
            != target["continuation_ids"]["sha256"]
            or canonical(suffix_targets) != target["target_ids"]["sha256"]
            or suffix.get("input_ids_sha256") != canonical([suffix_consumed])
            or suffix.get("target_ids_sha256") != canonical([suffix_targets])
            or suffix.get("execution_kind") != "cached_suffix"
            or suffix.get("prefix_tokens") != prefix_count
            or suffix.get("cache_tokens_consumed") != prefix_count
            or suffix.get("input_tokens") != 64
            or suffix.get("scored_tokens") != 64
            or suffix_event.get("input_ids_sha256") != suffix["input_ids_sha256"]
            or suffix_event.get("model_id") != "granite"
            or suffix_event.get("model_artifacts_sha256") != target_artifact
            or suffix_event.get("process_id") != launch_pid
            or suffix_event.get("purpose") != name
            or suffix_event.get("cache_present") is not True
            or suffix_event.get("cache_seq_length") != prefix_count
            or suffix_event.get("prefix_tokens_forwarded") != 0
            or suffix_event.get("input_tokens") != 64
            or suffix_event.get("used_native_prefix") is not False
            or suffix_event.get("generated_native_prefix") is not False
        ):
            raise FilmDiagnosticError("cached-suffix token domain changed")
        control = evidence.get("control_proof")
        if name == "native_cached":
            prefix, prefix_trace = (
                evidence.get("prefix_proof"),
                evidence.get("prefix_trace"),
            )
            if (
                evidence.get("frozen_native_reference")
                != native.get("memory_reference")
                or not isinstance(prefix, Mapping)
                or set(prefix)
                != {
                    "input_tokens",
                    "consumed_input_ids",
                    "input_ids_sha256",
                    "resulting_cache_tokens",
                }
                or canonical(prefix.get("consumed_input_ids"))
                != target["prefix_ids"]["sha256"]
                or prefix.get("input_ids_sha256")
                != canonical([prefix.get("consumed_input_ids")])
                or prefix.get("input_tokens") != prefix_count
                or prefix.get("resulting_cache_tokens") != prefix_count
                or not isinstance(prefix_trace, list)
                or len(prefix_trace) != 1
                or set(prefix_trace[0]) != trace_keys
                or prefix_trace[0].get("purpose") != "native_prefix"
                or prefix_trace[0].get("process_id") != launch_pid
                or prefix_trace[0].get("model_id") != "granite"
                or prefix_trace[0].get("model_artifacts_sha256") != target_artifact
                or prefix_trace[0].get("input_ids_sha256")
                != prefix.get("input_ids_sha256")
                or prefix_trace[0].get("cache_present") is not False
                or prefix_trace[0].get("cache_seq_length") != 0
                or prefix_trace[0].get("prefix_tokens_forwarded") != prefix_count
                or prefix_trace[0].get("input_tokens") != prefix_count
                or prefix_trace[0].get("used_native_prefix") is not True
                or prefix_trace[0].get("generated_native_prefix") is not True
            ):
                raise FilmDiagnosticError("native-prefix proof changed")
        elif name in {"mapped_correct_source", "seeded_untrained"}:
            if evidence.get("source_case_id") != case["id"] or control != {
                "control": "correct_source",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
            }:
                raise FilmDiagnosticError("correct source proof changed")
        elif name == "physical_source_zero":
            source_tokens = case["render_checks"]["qwen3"]["prefix_tokens"]
            if evidence.get("source_case_id") != case["id"] or control != {
                "control": "physical_pre_adapter_source_zero",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
                "method": "zeros_like_float32",
                "shape": [36, source_tokens, 2048],
                "dtype": "float32",
                "nonzero_values": 0,
                "applied_before_adapter": True,
                "input_mutated": False,
            }:
                raise FilmDiagnosticError("physical source-zero proof changed")
        else:
            source_tokens = donor["render_checks"]["qwen3"]["prefix_tokens"]
            target_tokens = case["render_checks"]["qwen3"]["prefix_tokens"]
            method = (
                "identity_clone"
                if source_tokens == target_tokens
                else "linear_interpolate_align_corners_false"
            )
            if evidence.get("source_case_id") != donor["id"] or control != {
                "control": "mismatched_shuffled_source",
                "source_case_id": donor["id"],
                "recipient_case_id": case["id"],
                "method": method,
                "source_shape": [36, source_tokens, 2048],
                "result_shape": [36, target_tokens, 2048],
                "source_tokens": source_tokens,
                "target_source_tokens": target_tokens,
                "dtype": "float32",
                "align_corners": False if method.startswith("linear_") else None,
                "input_mutated": False,
                "wrong_source_case_id": donor["id"],
                "alignment_geometry_case_id": case["id"],
            }:
                raise FilmDiagnosticError("wrong-source proof changed")


def run_conditions(
    *,
    cases: Sequence[Mapping[str, Any]],
    source_by_id: Mapping[str, Mapping[str, Any]],
    donors: Mapping[str, str],
    native_refs: Mapping[str, Mapping[str, Any]],
    adapter: Any,
    seeded: Any,
    runtime: Any,
    config: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
    resource_sink: Any,
) -> dict[str, list[dict[str, Any]]]:
    rows = {condition: [] for condition in CONDITIONS}
    for condition in CONDITIONS:
        with film_condition((adapter, seeded), condition, torch):
            for index, case in enumerate(cases, 1):
                wrong_id = donors[str(case["id"])]
                correct = load_stage1_source(source_by_id[str(case["id"])], torch)
                wrong = load_stage1_source(source_by_id[wrong_id], torch)
                try:
                    raw = mods["fit_probe"]._measure(
                        runtime,
                        case,
                        {"cases": cases},
                        {},
                        {str(case["id"]): correct, wrong_id: wrong},
                        native_refs,
                        adapter,
                        seeded,
                        wrong_id,
                        config,
                        mods,
                        torch,
                    )
                    rows[condition].append(normalize_row(raw, case, condition))
                    resource_sink(condition, index)
                finally:
                    correct = wrong = None
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
    return rows


def _write(path: Path, value: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def _append(path: Path, value: Any) -> None:
    raw = (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )
    with path.open("ab") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _native_references(
    config: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
) -> dict[str, Any]:
    refs, records, resident = {}, [], 0
    reference = mods["reference_evaluator"]
    for index, case in enumerate(cases, 1):
        rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
        logits = mods["transfer_runtime"].continuation_logits(
            runtime, rendered, purpose="frozen_native_full"
        )
        proof = mods["continuation_scoring"].validate_execution(
            runtime.trace,
            len(rendered["prefix_ids"]),
            rendered["continuation_ids"],
            execution_kind="native_full",
            prefix_ids=rendered["prefix_ids"],
            model_id="granite",
            purpose="frozen_native_full",
        )
        cpu = logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if list(cpu.shape) != [1, 64, 49159] or not bool(torch.isfinite(cpu).all()):
            raise FilmDiagnosticError("native reference logits changed")
        size = int(cpu.numel() * cpu.element_size())
        resident += size
        digest = reference._native_content_digest(cpu, torch)
        memory = {
            "storage": "cpu_memory",
            "case_id": case["id"],
            "bytes": size,
            "content_sha256": digest,
        }
        row = {
            "case_id": case["id"],
            "article_sha256": case["article_sha256"],
            "target_ids_sha256": canonical(rendered["target_ids"]),
            "shape": [1, 64, 49159],
            "dtype": "torch.float32",
            "resident_bytes": size,
            "in_memory_content_sha256": digest,
            "trace": list(runtime.trace),
            "execution_proof": proof,
            "memory_reference": memory,
        }
        refs[str(case["id"])] = {**row, "file": memory, "logits": cpu}
        records.append(row)
        _append(resources, reference.resource_row(config, torch, f"native-{index}"))
        logits = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if resident != NATIVE_BYTES or len(refs) != 32:
        raise FilmDiagnosticError("native reference CPU bank changed")
    manifest = _write(
        out / "references.json",
        {
            "schema": "qwen-granite-film-block-bypass-train-native-reference-manifest/v1",
            "records": records,
            "cases": 32,
            "resident_cpu_tensor_bytes": resident,
            "resident_cpu_tensor_bytes_maximum": 1 << 30,
            "tensor_files": 0,
            "persisted_tensor_bytes": 0,
            "tensor_file_hashes": 0,
            **FLAGS,
        },
    )
    frozen = _write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "qwen-granite-film-block-bypass-train-native-references-frozen/v1",
            "manifest": manifest,
            "cases": 32,
            "resident_cpu_tensor_bytes": resident,
            "tensor_files": 0,
            "persisted_tensor_bytes": 0,
            "tensor_file_hashes": 0,
            "diagnostic_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest, "frozen": frozen}


def cpu_validate(config_path: Path, claimed: str) -> dict[str, Any]:
    raw = _read_regular(config_path)
    if hashlib.sha256(raw).hexdigest() != claimed:
        raise FilmDiagnosticError("config SHA changed")
    config = json.loads(raw)
    inputs = validate_prerequisites(config)
    reference = _load_module(config["reference_evaluator"], "cpu_reference_evaluator")
    modules = reference.load_helpers(config)
    if set(modules) != set(config["helpers"]):
        raise FilmDiagnosticError("CPU helper inventory changed")
    torch_module = __import__("sys").modules.get("torch")
    torch_imported = torch_module is not None
    cuda_initialized = bool(
        torch_imported
        and hasattr(torch_module, "cuda")
        and torch_module.cuda.is_initialized()
    )
    if cuda_initialized:
        raise FilmDiagnosticError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-film-block-bypass-train-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "cases": len(inputs["cases"]),
        "buckets": {"approximately-256": 16, "approximately-512": 16},
        "conditions": list(CONDITIONS),
        "forwards": FORWARDS,
        "resource_rows": RESOURCE_ROWS,
        "historical_tensor_files_statted": 33,
        "tensor_values_loaded": 0,
        "historical_tensor_files_hashed": 0,
        "gpu_started": False,
        "imported_helpers": sorted(modules),
        "torch_imported": torch_imported,
        "cuda_initialized": cuda_initialized,
        **FLAGS,
    }


def validate_outputs(
    config: Mapping[str, Any],
    metadata: Mapping[str, bytes],
    *,
    accepted_context: Mapping[str, bytes] | None = None,
    comparator: Any | None = None,
) -> dict[str, Any]:
    """Replay producer semantics without filesystem or tensor access."""
    if set(metadata) != set(SUCCESS_FILES):
        raise FilmDiagnosticError("success metadata inventory changed")

    def object_(name: str) -> dict[str, Any]:
        value = json.loads(metadata[name])
        if not isinstance(value, dict):
            raise FilmDiagnosticError(name + " changed")
        return value

    def rows_(name: str) -> list[dict[str, Any]]:
        values = [json.loads(line) for line in metadata[name].splitlines()]
        if not all(isinstance(value, dict) for value in values):
            raise FilmDiagnosticError(name + " rows changed")
        return values

    rows = {
        condition: rows_(f"diagnostic/{condition}-measurements.jsonl")
        for condition in CONDITIONS
    }
    if accepted_context is None:
        selection = read_bound(config, "stage1_selection")
        physical = read_bound(config, "stage1_physical_closure")
        checkpoint_anchor = read_bound(config, "checkpoint_stat_identity")
        accepted_model = read_bound(config, "accepted_target_model_manifest")
        endpoint_metadata = read_bound(config, "normalized_metadata")
    else:
        if set(accepted_context) != {
            "stage1_selection",
            "stage1_physical_closure",
            "checkpoint_stat_identity",
            "accepted_target_model_manifest",
            "normalized_metadata",
        }:
            raise FilmDiagnosticError("accepted replay context changed")
        for key, raw in accepted_context.items():
            if not same_content(config[key], raw):
                raise FilmDiagnosticError(key + " replay binding changed")
        selection = json.loads(accepted_context["stage1_selection"])
        physical = json.loads(accepted_context["stage1_physical_closure"])
        checkpoint_anchor = json.loads(accepted_context["checkpoint_stat_identity"])
        accepted_model = json.loads(accepted_context["accepted_target_model_manifest"])
        endpoint_metadata = json.loads(accepted_context["normalized_metadata"])
    cases = selection["measurement"]["cases"]
    if comparator is None:
        comparator = _load_module(config["film_comparator"], "film_comparator_replay")
    if comparator is None:
        raise FilmDiagnosticError("comparator unavailable")
    expected = comparator.summarize(rows, cases)
    if object_("diagnostic/summary.json") != expected:
        raise FilmDiagnosticError("diagnostic summary changed")
    run = object_("RUN.json")
    admission = object_("admission.json")
    runtime = object_("runtime-controls.json")
    cleanup = object_("cleanup.json")
    native = object_("native/references.json")
    frozen = object_("native/NATIVE-REFERENCES-FROZEN.json")
    source_ids = object_("measurement-source-identities.json")
    checkpoint_ids = object_("checkpoint-identities.json")
    adapter_before = object_("diagnostic/adapter-before.json")
    result, work = object_("result.json"), object_("WORK-COMPLETE.json")
    result_raw = metadata["result.json"]
    receipt = work.get("result", {})
    resource_rows = rows_("resources.jsonl")

    def state_manifest(value: Any) -> bool:
        if not isinstance(value, Mapping) or set(value) != {"rows", "sha256"}:
            return False
        manifest_rows = value.get("rows")
        return (
            isinstance(manifest_rows, list)
            and bool(manifest_rows)
            and value.get("sha256") == canonical(manifest_rows)
            and all(
                isinstance(row, Mapping)
                and set(row) == {"name", "shape", "dtype", "sha256"}
                and isinstance(row.get("name"), str)
                and isinstance(row.get("shape"), list)
                and isinstance(row.get("dtype"), str)
                and isinstance(row.get("sha256"), str)
                and len(row["sha256"]) == 64
                for row in manifest_rows
            )
            and len({row["name"] for row in manifest_rows}) == len(manifest_rows)
        )

    def bound(value: Any, name: str) -> bool:
        raw_value = metadata[name]
        return (
            isinstance(value, Mapping)
            and value.get("bytes") == len(raw_value)
            and value.get("sha256") == hashlib.sha256(raw_value).hexdigest()
            and str(value.get("path", "")).endswith("/" + name)
        )

    expected_stages = (
        ["target-model-loaded"]
        + [f"native-{index}" for index in range(1, 33)]
        + ["native-frozen", "endpoint-loaded"]
        + [f"{CONDITIONS[0]}-{index:02d}" for index in range(1, 33)]
        + [f"{CONDITIONS[0]}-complete"]
        + [f"{CONDITIONS[1]}-{index:02d}" for index in range(1, 33)]
        + [f"{CONDITIONS[1]}-complete", "completed"]
    )
    resource_keys = {
        "stage",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    if [row.get("stage") for row in resource_rows] != expected_stages:
        raise FilmDiagnosticError("resource chronology changed")
    last_unix = -math.inf
    for row in resource_rows:
        processes = row.get("processes", [])
        if (
            set(row) != resource_keys
            or set(row.get("gpu", {})) != {"uuid", "free_bytes", "total_bytes"}
            or set(row.get("host_memory", {}))
            != {"available_bytes", "process_rss_bytes"}
            or not isinstance(processes, list)
            or any(
                set(process) != {"pid", "used_bytes"}
                or type(process.get("pid")) is not int
                or type(process.get("used_bytes")) is not int
                or process["used_bytes"] < 0
                for process in processes
            )
            or {process.get("pid") for process in processes} != {run.get("pid")}
            or sum(process["used_bytes"] for process in processes)
            != row.get("own_bytes")
            or any(
                isinstance(row.get(key), bool)
                or not isinstance(row.get(key), (int, float))
                or row[key] < 0
                for key in (
                    "own_bytes",
                    "free_disk_bytes",
                    "unix",
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
            or row["own_bytes"] > config["cuda"]["process_ceiling_bytes"]
            or row["host_memory"]["process_rss_bytes"]
            > config["cuda"]["process_rss_ceiling_bytes"]
            or row["host_memory"]["available_bytes"]
            < config["cuda"]["minimum_host_available_bytes"]
            or row["free_disk_bytes"] < config["cuda"]["disk_reserve_bytes"]
            or row["peak_allocated_bytes"] > config["cuda"]["allocator_limit_bytes"]
            or row["peak_reserved_bytes"] > config["cuda"]["allocator_limit_bytes"]
            or row["allocated_bytes"] > row["peak_allocated_bytes"]
            or row["reserved_bytes"] > row["peak_reserved_bytes"]
            or row["gpu"]["uuid"] != config["cuda"]["gpu_uuid"]
            or row["gpu"]["free_bytes"] > row["gpu"]["total_bytes"]
            or row["unix"] < last_unix
        ):
            raise FilmDiagnosticError("resource evidence changed")
        last_unix = float(row["unix"])
    records = native.get("records")
    expected_cases = [case["id"] for case in cases]
    expected_articles = [case["article_sha256"] for case in cases]
    if isinstance(records, list):
        native_by_id = {record.get("case_id"): record for record in records}
        case_by_id = {case["id"]: case for case in cases}
        donors = fixed_donors(cases)
        for condition in CONDITIONS:
            for row, case in zip(rows[condition], cases, strict=True):
                _validate_measurement_evidence(
                    row,
                    native_by_id.get(case["id"], {}),
                    case,
                    case_by_id[donors[case["id"]]],
                    launch_pid=run["pid"],
                    target_artifact=config["models"]["target"][
                        "artifact_manifest_sha256"
                    ],
                )
    if (
        set(run)
        != {
            "schema",
            "pid",
            "started_unix",
            "config_sha256",
            "worker_id",
            *FLAGS,
        }
        or run.get("schema") != "qwen-granite-film-block-bypass-train-run/v1"
        or run.get("config_sha256") != result.get("config_sha256")
        or set(admission)
        != {
            "schema",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
            *FLAGS,
        }
        or admission.get("schema")
        != "qwen-granite-film-block-bypass-train-admission/v1"
        or admission.get("processes") != config["cuda"]["external_owner_baseline"]
        or admission.get("own_bytes") != 0
        or admission.get("free_disk_bytes", -1) < config["cuda"]["disk_reserve_bytes"]
        or admission.get("host_memory", {}).get("process_rss_bytes", math.inf)
        > config["cuda"]["process_rss_ceiling_bytes"]
        or admission.get("host_memory", {}).get("available_bytes", -1)
        < config["cuda"]["minimum_host_available_bytes"]
        + config["tensor_budget"]["native_reference_cpu_bytes_maximum"]
        or set(runtime)
        != {
            "schema",
            "seed",
            "cuda_visible_devices",
            "cublas_workspace_config",
            "deterministic_algorithms",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            *FLAGS,
        }
        or runtime.get("schema")
        != "qwen-granite-film-block-bypass-train-runtime-controls/v1"
        or runtime.get("seed") != SEED
        or runtime.get("deterministic_algorithms") is not True
        or runtime.get("matmul_allow_tf32") is not False
        or runtime.get("cudnn_allow_tf32") is not False
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        or metadata["model-before.json"] != metadata["model-after.json"]
        or object_("model-before.json") != accepted_model
        or metadata["diagnostic/adapter-before.json"]
        != metadata["diagnostic/adapter-after.json"]
        or adapter_before.get("schema")
        != "qwen-granite-film-block-bypass-train-adapters-frozen/v1"
        or adapter_before.get("endpoint") != endpoint_metadata.get("adapter_manifest")
        or not state_manifest(adapter_before.get("endpoint"))
        or not state_manifest(adapter_before.get("seeded_control"))
        or native.get("schema")
        != "qwen-granite-film-block-bypass-train-native-reference-manifest/v1"
        or native.get("cases") != 32
        or native.get("resident_cpu_tensor_bytes") != NATIVE_BYTES
        or native.get("tensor_files") != 0
        or native.get("persisted_tensor_bytes") != 0
        or native.get("tensor_file_hashes") != 0
        or not isinstance(records, list)
        or [row.get("case_id") for row in records] != expected_cases
        or [row.get("article_sha256") for row in records] != expected_articles
        or any(
            set(row)
            != {
                "case_id",
                "article_sha256",
                "target_ids_sha256",
                "shape",
                "dtype",
                "resident_bytes",
                "in_memory_content_sha256",
                "trace",
                "execution_proof",
                "memory_reference",
            }
            or row.get("shape") != [1, 64, 49159]
            or row.get("dtype") != "torch.float32"
            or row.get("resident_bytes") != 64 * 49159 * 4
            or not isinstance(row.get("in_memory_content_sha256"), str)
            or len(row["in_memory_content_sha256"]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in row["in_memory_content_sha256"]
            )
            or set(row.get("memory_reference", {}))
            != {"storage", "case_id", "bytes", "content_sha256"}
            or row.get("memory_reference")
            != {
                "storage": "cpu_memory",
                "case_id": row.get("case_id"),
                "bytes": 64 * 49159 * 4,
                "content_sha256": row.get("in_memory_content_sha256"),
            }
            for row in records
        )
        or frozen.get("schema")
        != "qwen-granite-film-block-bypass-train-native-references-frozen/v1"
        or not bound(frozen.get("manifest"), "native/references.json")
        or frozen.get("diagnostic_observed") is not False
        or source_ids.get("schema")
        != "qwen-granite-film-block-bypass-train-source-identities/v1"
        or source_ids.get("files") != physical.get("measurement_source_stat_identities")
        or source_ids.get("files_statted") != 32
        or source_ids.get("historical_tensor_files_hashed") != 0
        or checkpoint_ids.get("schema")
        != "qwen-granite-film-block-bypass-train-checkpoint-identities/v1"
        or checkpoint_ids.get("before") != checkpoint_ids.get("after")
        or checkpoint_ids.get("before") != checkpoint_anchor.get("file")
        or checkpoint_ids.get("unchanged") is not True
        or checkpoint_ids.get("files_statted") != 1
        or checkpoint_ids.get("historical_tensor_files_hashed") != 0
        or set(work)
        != {
            "schema",
            "pid",
            "completed_unix",
            "config_sha256",
            "result",
            *FLAGS,
        }
        or work.get("schema") != "qwen-granite-film-block-bypass-train-work-complete/v1"
        or work.get("pid") != run.get("pid")
        or work.get("config_sha256") != run.get("config_sha256")
        or not isinstance(work.get("completed_unix"), (int, float))
        or work["completed_unix"] < run.get("started_unix", math.inf)
    ):
        raise FilmDiagnosticError("lifecycle or frozen evidence changed")
    _false(adapter_before, "adapter manifests")
    for value, label in (
        (run, "RUN"),
        (admission, "admission"),
        (runtime, "runtime"),
        (native, "native"),
        (frozen, "frozen"),
        (source_ids, "source identities"),
        (checkpoint_ids, "checkpoint identities"),
        (work, "work"),
    ):
        _false(value, label)
    if (
        set(result)
        != {
            "schema",
            "config_sha256",
            "cases",
            "conditions",
            "condition_rows",
            "arm_rows",
            "forwards",
            "resource_rows",
            "summary",
            "measurements",
            "adapter_before",
            "adapter_after",
            "adapters_frozen",
            "native_references",
            "native_references_frozen",
            "measurement_source_identities",
            "checkpoint_identities",
            "resources",
            "model_before",
            "model_after",
            "cleanup",
            "historical_source_files_statted",
            "historical_checkpoint_files_statted",
            "historical_tensor_files_hashed",
            "new_tensor_files_written",
            "training_performed",
            "fresh_dev_values_read",
            "strict_zero",
            *FLAGS,
        }
        or result.get("schema") != RESULT_SCHEMA
        or result.get("cases") != 32
        or result.get("condition_rows") != 64
        or result.get("arm_rows") != 320
        or result.get("forwards") != FORWARDS
        or result.get("resource_rows") != RESOURCE_ROWS
        or result.get("historical_source_files_statted") != 32
        or result.get("historical_checkpoint_files_statted") != 1
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("new_tensor_files_written") != 0
        or result.get("adapters_frozen") is not True
        or result.get("strict_zero") is not True
        or len(resource_rows) != RESOURCE_ROWS
        or not bound(result.get("summary"), "diagnostic/summary.json")
        or not bound(
            result.get("measurements", {}).get(CONDITIONS[0]),
            f"diagnostic/{CONDITIONS[0]}-measurements.jsonl",
        )
        or not bound(
            result.get("measurements", {}).get(CONDITIONS[1]),
            f"diagnostic/{CONDITIONS[1]}-measurements.jsonl",
        )
        or not bound(result.get("adapter_before"), "diagnostic/adapter-before.json")
        or not bound(result.get("adapter_after"), "diagnostic/adapter-after.json")
        or not bound(result.get("native_references"), "native/references.json")
        or not bound(
            result.get("native_references_frozen"),
            "native/NATIVE-REFERENCES-FROZEN.json",
        )
        or not bound(
            result.get("measurement_source_identities"),
            "measurement-source-identities.json",
        )
        or not bound(result.get("checkpoint_identities"), "checkpoint-identities.json")
        or not bound(result.get("resources"), "resources.jsonl")
        or not bound(result.get("model_before"), "model-before.json")
        or not bound(result.get("model_after"), "model-after.json")
        or not bound(result.get("cleanup"), "cleanup.json")
        or receipt.get("bytes") != len(result_raw)
        or receipt.get("sha256") != hashlib.sha256(result_raw).hexdigest()
        or Path(str(receipt.get("path"))).name != "result.json"
    ):
        raise FilmDiagnosticError("result closure changed")
    _false(result, "result")
    return expected


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw = _read_regular(config_path)
    if hashlib.sha256(raw).hexdigest() != claimed:
        raise FilmDiagnosticError("config SHA changed")
    config = json.loads(raw)
    inputs = validate_prerequisites(config)
    if output.exists():
        raise FilmDiagnosticError("output already exists")
    output.mkdir(parents=True)
    diagnostic, native_dir = output / "diagnostic", output / "native"
    diagnostic.mkdir()
    native_dir.mkdir()
    _write(
        output / "RUN.json",
        {
            "schema": "qwen-granite-film-block-bypass-train-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
            **FLAGS,
        },
    )
    reference = _load_module(config["reference_evaluator"], "reference_evaluator")
    comparator = _load_module(config["film_comparator"], "film_comparator")
    mods = reference.load_helpers(config)
    mods["reference_evaluator"] = reference
    admission = reference.resource_snapshot(config, admission=True)
    _write(
        output / "admission.json",
        {
            "schema": "qwen-granite-film-block-bypass-train-admission/v1",
            **admission,
            **FLAGS,
        },
    )
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    _write(
        output / "runtime-controls.json",
        {
            "schema": "qwen-granite-film-block-bypass-train-runtime-controls/v1",
            "seed": SEED,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = output / "resources.jsonl"
    runtime = adapter = seeded = None
    primary: BaseException | None = None
    try:
        roster = mods["roster_runtime"]
        manifest = read_bound(config, "manifest")
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=mods["mesh_rendering"],
            roster=roster,
        )
        if (
            runtime.identity != config["models"]["target"]["identity"]
            or runtime.model_artifacts_sha256
            != config["models"]["target"]["artifact_manifest_sha256"]
        ):
            raise FilmDiagnosticError("Granite runtime identity changed")
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != read_bound(config, "accepted_target_model_manifest"):
            raise FilmDiagnosticError("accepted Granite manifest changed")
        _write(output / "model-before.json", model_before)
        _append(resources, reference.resource_row(config, torch, "target-model-loaded"))
        native = _native_references(
            config,
            inputs["cases"],
            runtime,
            native_dir,
            mods,
            torch,
            resources,
        )
        _append(resources, reference.resource_row(config, torch, "native-frozen"))
        adapter = load_normalized_adapter(config, inputs, mods, torch)
        seeded = reference.construct_seeded_route_control(LABEL, mods, torch, roster)
        _append(resources, reference.resource_row(config, torch, "endpoint-loaded"))
        before = {
            "schema": "qwen-granite-film-block-bypass-train-adapters-frozen/v1",
            "endpoint": reference.stage1_state_manifest(adapter, torch),
            "seeded_control": reference.stage1_state_manifest(seeded, torch),
            **FLAGS,
        }
        _write(diagnostic / "adapter-before.json", before)

        def resource_sink(condition: str, index: int) -> None:
            _append(
                resources,
                reference.resource_row(config, torch, f"{condition}-{index:02d}"),
            )

        rows = run_conditions(
            cases=inputs["cases"],
            source_by_id=inputs["sources"],
            donors=inputs["donors"],
            native_refs=native["rows"],
            adapter=adapter,
            seeded=seeded,
            runtime=runtime,
            config=config,
            mods=mods,
            torch=torch,
            resource_sink=resource_sink,
        )
        measurement_bindings = {}
        for condition in CONDITIONS:
            for row in rows[condition]:
                _append(diagnostic / f"{condition}-measurements.jsonl", row)
            measurement_bindings[condition] = binding(
                diagnostic / f"{condition}-measurements.jsonl"
            )
            _append(
                resources,
                reference.resource_row(config, torch, f"{condition}-complete"),
            )
        after = {
            "schema": "qwen-granite-film-block-bypass-train-adapters-frozen/v1",
            "endpoint": reference.stage1_state_manifest(adapter, torch),
            "seeded_control": reference.stage1_state_manifest(seeded, torch),
            **FLAGS,
        }
        if after != before:
            raise FilmDiagnosticError("accepted endpoint changed during diagnostic")
        _write(diagnostic / "adapter-after.json", after)
        summary = comparator.summarize(rows, inputs["cases"])
        summary_binding = _write(diagnostic / "summary.json", summary)
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_after != model_before:
            raise FilmDiagnosticError("Granite model changed")
        _write(output / "model-after.json", model_after)
        _append(resources, reference.resource_row(config, torch, "completed"))
        adapter.to("cpu")
        seeded.to("cpu")
        adapter = seeded = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, output / "cleanup.json"
        )
        runtime = None
        if cleanup.get("strict_zero") is not True:
            raise FilmDiagnosticError("diagnostic cleanup was not strict zero")
        if sum(1 for _ in resources.open()) != RESOURCE_ROWS:
            raise FilmDiagnosticError("resource row count changed")
        checkpoint_after = reference.stat_identity(
            reference.stat_check(config["normalized_checkpoint"])
        )
        if checkpoint_after != inputs["checkpoint_stat"]:
            raise FilmDiagnosticError("normalized checkpoint identity changed")
        source_ids = _write(
            output / "measurement-source-identities.json",
            {
                "schema": "qwen-granite-film-block-bypass-train-source-identities/v1",
                "files": [
                    inputs["sources"][str(case["id"])]["stat_identity"]
                    for case in inputs["cases"]
                ],
                "files_statted": 32,
                "historical_tensor_files_hashed": 0,
                **FLAGS,
            },
        )
        checkpoint_ids = _write(
            output / "checkpoint-identities.json",
            {
                "schema": "qwen-granite-film-block-bypass-train-checkpoint-identities/v1",
                "before": inputs["checkpoint_stat"],
                "after": checkpoint_after,
                "unchanged": True,
                "files_statted": 1,
                "historical_tensor_files_hashed": 0,
                **FLAGS,
            },
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "cases": 32,
            "conditions": list(CONDITIONS),
            "condition_rows": 64,
            "arm_rows": 320,
            "forwards": FORWARDS,
            "resource_rows": RESOURCE_ROWS,
            "summary": summary_binding,
            "measurements": measurement_bindings,
            "adapter_before": binding(diagnostic / "adapter-before.json"),
            "adapter_after": binding(diagnostic / "adapter-after.json"),
            "adapters_frozen": True,
            "native_references": native["manifest"],
            "native_references_frozen": native["frozen"],
            "measurement_source_identities": source_ids,
            "checkpoint_identities": checkpoint_ids,
            "resources": binding(resources),
            "model_before": binding(output / "model-before.json"),
            "model_after": binding(output / "model-after.json"),
            "cleanup": binding(output / "cleanup.json"),
            "historical_source_files_statted": 32,
            "historical_checkpoint_files_statted": 1,
            "historical_tensor_files_hashed": 0,
            "new_tensor_files_written": 0,
            "training_performed": False,
            "fresh_dev_values_read": False,
            "strict_zero": True,
            **FLAGS,
        }
        result_binding = _write(output / "result.json", result)
        _write(
            output / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-film-block-bypass-train-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": result_binding,
                **FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        try:
            _write(
                output / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        raise
    finally:
        cleanup_errors = []
        for value in (adapter, seeded):
            if value is not None:
                try:
                    value.to("cpu")
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
        if runtime is not None:
            try:
                mods["fit_probe"]._cleanup(
                    torch,
                    mods["roster_runtime"],
                    runtime,
                    output / "cleanup-error-state.json",
                )
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            evidence = {
                "schema": "qwen-granite-film-block-bypass-train-cleanup-error/v1",
                "primary_error": type(primary).__name__ if primary else None,
                "errors": [
                    {"type": type(error).__name__, "message": str(error)}
                    for error in cleanup_errors
                ],
                **FLAGS,
            }
            try:
                _write(output / "cleanup-error.json", evidence)
            except BaseException as evidence_error:
                if primary is not None:
                    primary.add_note(
                        "cleanup failed and cleanup evidence could not be written: "
                        + repr(evidence_error)
                    )
            if primary is None:
                raise FilmDiagnosticError(
                    "diagnostic cleanup failed"
                ) from cleanup_errors[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(json.dumps(cpu_validate(args.config, args.config_sha256), sort_keys=True))
        return
    config = json.loads(_read_regular(args.config))
    expected_output = Path(config["output_root"]) / "run-v1"
    if args.output != expected_output:
        raise FilmDiagnosticError("exact run-v1 output changed")
    execute(args.config, args.config_sha256, expected_output)


if __name__ == "__main__":
    main()
