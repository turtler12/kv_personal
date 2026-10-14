#!/usr/bin/env python3
"""Allocator-policy wrapper around the unchanged public-capacity v3 ladder.

This prospective wrapper changes only the process allocator policy.  The child
still runs v3's five budgets, each with one zero-gradient AdamW priming update
and one full four-context/32-question update with moments resident.  It is a
capacity probe and never admits scientific training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import torch

import run_public_capacity_v3 as capacity_v3


SCHEMA = "long-context-public-capacity-allocator-wrapper/v4"
ALLOCATOR_ENVIRONMENT = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_VALUE = "expandable_segments:True"
CHILD_NAME = "capacity-v3"
RELEVANT_ENVIRONMENT = (
    ALLOCATOR_ENVIRONMENT,
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "USE_TF",
    "USE_FLAX",
    "LONG_CONTEXT_CAMPAIGN_LOCK_FD",
    "LONG_CONTEXT_GPU_LOCK_FDS_JSON",
)
ALLOCATOR_POLICY = {
    "environment_variable": ALLOCATOR_ENVIRONMENT,
    "exact_value": ALLOCATOR_VALUE,
    "set_before_cuda_initialization": True,
    "expandable_segments_only_change": True,
    "empty_cache_between_budgets": False,
    "prefill_chunking": False,
    "child_runner": "run_public_capacity_v3.run",
    "child_schema": capacity_v3.SCHEMA,
    "budgets": list(capacity_v3.BUDGETS),
    "optimizer_updates_per_budget": {
        "zero_gradient_adamw_priming": 1,
        "full_four_context_32_question_update": 1,
    },
    "moments_resident_during_full_update": True,
}
CAPACITY_ONLY = {
    "capacity_only": True,
    "scientific_quality_result": False,
    "training_admissible": False,
    "private_inputs_read": False,
    "parent_checkpoint_loaded": False,
    "prospective_allocator_successor": True,
    "allocator_capture_probe_admitted": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def environment_receipt(environment: Mapping[str, str]) -> dict[str, str | None]:
    return {name: environment.get(name) for name in RELEVANT_ENVIRONMENT}


def environment_sha256(environment: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(sorted(environment.items())), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_pre_cuda(
    environment: Mapping[str, str], *, root: Path, lock_directory: Path
) -> dict[str, Any]:
    if environment.get(ALLOCATOR_ENVIRONMENT) != ALLOCATOR_VALUE:
        raise ValueError(f"{ALLOCATOR_ENVIRONMENT} must equal {ALLOCATOR_VALUE} exactly")
    if torch.cuda.is_initialized():
        raise ValueError("allocator policy must be admitted before CUDA initialization")
    machine_path = Path("/etc/machine-id")
    if capacity_v3.training.sha(machine_path) != capacity_v3.smoke.MACHINE_SHA256:
        raise ValueError("allocator capacity wrapper is on the wrong host")
    leases = capacity_v3.smoke.verify_leases(
        environment, root=root, lock_directory=lock_directory
    )
    if torch.cuda.is_initialized():
        raise ValueError("lease/host admission unexpectedly initialized CUDA")
    return {
        "machine_sha256": capacity_v3.smoke.MACHINE_SHA256,
        "leases": leases,
        "cuda_initialized": False,
    }


def source_closure() -> dict[str, dict[str, str]]:
    sources = capacity_v3.source_index()
    wrapper = Path(__file__).resolve()
    sources[wrapper.name] = {"path": str(wrapper), "sha256": sha256_file(wrapper)}
    return dict(sorted(sources.items()))


def _validate_child_success(child: Path, returned: Mapping[str, Any]) -> dict[str, Any]:
    done_path = child / "DONE.json"
    if (child / "FAILED.json").exists() or not done_path.is_file():
        raise ValueError("v3 child did not complete cleanly")
    done = read_json(done_path)
    completed = done.get("completed_budgets")
    if (
        done != dict(returned)
        or done.get("schema_version") != capacity_v3.SCHEMA
        or done.get("status") != "complete"
        or done.get("capacity_passed") is not True
        or done.get("optimizer_steps_per_budget") != 2
        or done.get("full_objective_updates_per_budget") != 1
        or not isinstance(completed, list)
        or [item.get("budget") for item in completed if isinstance(item, Mapping)]
        != list(capacity_v3.BUDGETS)
    ):
        raise ValueError("v3 child terminal contract differs")
    budget_receipts: dict[str, str] = {}
    completed_by_budget = {
        item["budget"]: item for item in completed if isinstance(item, Mapping)
    }
    for budget in capacity_v3.BUDGETS:
        stage = child / f"budget-{budget:05d}"
        stage_done_path = stage / "DONE.json"
        stage_result_path = stage / "RESULT.json"
        stage_done = read_json(stage / "DONE.json")
        result = read_json(stage / "RESULT.json")
        completed_item = completed_by_budget.get(budget)
        full = result.get("full_update")
        priming = result.get("optimizer_priming")
        report = full.get("report") if isinstance(full, Mapping) else None
        if (
            stage_done.get("status") != "complete"
            or stage_done.get("budget") != budget
            or result.get("schema_version") != capacity_v3.SCHEMA
            or result.get("status") != "capacity_passed"
            or result.get("optimizer_steps") != 2
            or result.get("full_objective_updates") != 1
            or result.get("moments_resident_during_capture_and_backward") is not True
            or not isinstance(completed_item, Mapping)
            or completed_item.get("done_sha256") != sha256_file(stage_done_path)
            or completed_item.get("result_sha256") != sha256_file(stage_result_path)
            or stage_done.get("result_sha256") != sha256_file(stage_result_path)
            or not isinstance(report, Mapping)
            or report.get("allocator_cache_cleared_between_budgets") is not False
        ):
            raise ValueError(f"v3 budget receipt differs: {budget}")
        for update, kind, recorded in (
            (1, "zero_gradient_optimizer_priming", priming),
            (2, "full_four_context_update_with_resident_moments", full),
        ):
            update_folder = stage / f"update-{update:02d}"
            update_done_path = update_folder / "DONE.json"
            update_result_path = update_folder / "RESULT.json"
            update_done = read_json(update_done_path)
            update_result = read_json(update_result_path)
            if (
                not isinstance(recorded, Mapping)
                or recorded.get("done_sha256") != sha256_file(update_done_path)
                or recorded.get("result_sha256") != sha256_file(update_result_path)
                or update_done.get("schema_version") != capacity_v3.SCHEMA
                or update_done.get("status") != "complete"
                or update_done.get("update") != update
                or update_done.get("kind") != kind
                or update_result.get("schema_version") != capacity_v3.SCHEMA
                or update_result.get("status") != "complete"
                or update_result.get("update") != update
                or update_result.get("kind") != kind
            ):
                raise ValueError(f"v3 update receipt differs: {budget}/{update}")
        budget_receipts[str(budget)] = sha256_file(stage_done_path)
    return {
        "done_sha256": sha256_file(done_path),
        "budget_done_sha256": budget_receipts,
    }


def run(
    *,
    output: Path,
    public_manifest: Path,
    source_model: Path,
    target_model: Path,
    canonical_qualification_done: Path,
    canonical_qualification_done_sha256: str,
    environment: Mapping[str, str] | None = None,
    root: Path = capacity_v3.ROOT,
    lock_directory: Path = Path("/tmp"),
    child_runner: Callable[..., Mapping[str, Any]] = capacity_v3.run,
    pre_cuda_validator: Callable[..., Mapping[str, Any]] = validate_pre_cuda,
) -> dict[str, Any]:
    actual_environment = os.environ if environment is None else environment
    before = environment_receipt(actual_environment)
    full_environment_before = environment_sha256(actual_environment)
    admission = pre_cuda_validator(
        actual_environment, root=root, lock_directory=lock_directory
    )
    output = capacity_v3.smoke.validate_output(output, root=root)
    sources_before = source_closure()
    output.mkdir(mode=0o700)
    child = output / CHILD_NAME
    reserved = {
        "schema_version": SCHEMA,
        "status": "reserved",
        "started": time.time(),
        "allocator_policy": ALLOCATOR_POLICY,
        "environment_before": before,
        "full_environment_sha256_before": full_environment_before,
        "pre_cuda_admission": admission,
        "source_sha256": sources_before,
        "child_output": str(child),
        "limitations": [
            "Prospective allocator-only capacity rerun; no scientific training admission.",
            "The unchanged v3 child performs no empty_cache between budgets and no prefill chunking.",
        ],
        **CAPACITY_ONLY,
    }
    write_new(output / "RESERVED.json", reserved)
    try:
        returned = child_runner(
            output=child,
            public_manifest=public_manifest,
            source_model=source_model,
            target_model=target_model,
            canonical_qualification_done=canonical_qualification_done,
            canonical_qualification_done_sha256=canonical_qualification_done_sha256,
        )
        if environment_receipt(actual_environment) != before:
            raise ValueError("allocator/relevant process environment changed during v3 child")
        if actual_environment.get(ALLOCATOR_ENVIRONMENT) != ALLOCATOR_VALUE:
            raise ValueError("allocator policy changed during v3 child")
        if source_closure() != sources_before:
            raise ValueError("capacity source closure changed during v3 child")
        child_proof = _validate_child_success(child, returned)
        after = environment_receipt(actual_environment)
        leases_after = capacity_v3.smoke.verify_leases(
            actual_environment, root=root, lock_directory=lock_directory
        )
        if leases_after != admission.get("leases"):
            raise ValueError("inherited lease identity changed during v3 child")
        done = {
            "schema_version": SCHEMA,
            "status": "complete",
            "capacity_passed": True,
            "training_admissible": False,
            "allocator_policy": ALLOCATOR_POLICY,
            "environment_before": before,
            "environment_after": after,
            "full_environment_sha256_before": full_environment_before,
            "full_environment_sha256_after": environment_sha256(actual_environment),
            "cuda_initialized_after": torch.cuda.is_initialized(),
            "leases_after": leases_after,
            "source_sha256": sources_before,
            "child": child_proof,
            "reservation_sha256": sha256_file(output / "RESERVED.json"),
            "finished": time.time(),
            **CAPACITY_ONLY,
        }
        write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        child_terminal: dict[str, str] = {}
        for name in ("DONE.json", "FAILED.json"):
            path = child / name
            if path.is_file():
                child_terminal[name] = sha256_file(path)
        failure = {
            "schema_version": SCHEMA,
            "status": "failed",
            "training_admissible": False,
            "allocator_policy": ALLOCATOR_POLICY,
            "environment_before": before,
            "environment_after": environment_receipt(actual_environment),
            "full_environment_sha256_before": full_environment_before,
            "full_environment_sha256_after": environment_sha256(actual_environment),
            "cuda_initialized_after": torch.cuda.is_initialized(),
            "source_sha256": sources_before,
            "child_terminal_sha256": child_terminal,
            "reservation_sha256": sha256_file(output / "RESERVED.json"),
            "error_type": type(error).__name__,
            "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "failed": time.time(),
            **CAPACITY_ONLY,
        }
        write_new(output / "FAILED.json", failure)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path, required=True)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--canonical-qualification-done", type=Path, required=True)
    parser.add_argument("--canonical-qualification-done-sha256", required=True)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
