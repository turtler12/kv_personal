from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

import run_public_capacity_v4 as capacity


def _environment() -> dict[str, str]:
    return {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "USE_TF": "0",
        "USE_FLAX": "0",
        "LONG_CONTEXT_CAMPAIGN_LOCK_FD": "10",
        "LONG_CONTEXT_GPU_LOCK_FDS_JSON": json.dumps({str(i): i + 11 for i in range(8)}),
    }


def _lease_receipt(environment: Mapping[str, str]) -> dict[str, object]:
    return {
        "campaign": {"fd": int(environment["LONG_CONTEXT_CAMPAIGN_LOCK_FD"])},
        "gpus": {str(i): {"fd": i + 11} for i in range(8)},
    }


def _patch_local_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        capacity.capacity_v3.smoke,
        "validate_output",
        lambda output, *, root: output,
    )
    monkeypatch.setattr(
        capacity.capacity_v3.smoke,
        "verify_leases",
        lambda environment, *, root, lock_directory: _lease_receipt(environment),
    )
    monkeypatch.setattr(
        capacity,
        "source_closure",
        lambda: {
            "run_public_capacity_v3.py": {"path": "/fixed/v3.py", "sha256": "a" * 64},
            "run_public_capacity_v4.py": {"path": "/fixed/v4.py", "sha256": "b" * 64},
        },
    )


def _fake_v3_success(*, allocator_cache_cleared: bool = False):
    def runner(**kwargs: Any) -> Mapping[str, Any]:
        child = Path(kwargs["output"])
        child.mkdir()
        completed = []
        for budget in capacity.capacity_v3.BUDGETS:
            stage = child / f"budget-{budget:05d}"
            recorded: dict[int, dict[str, object]] = {}
            for update, kind, report in (
                (1, "zero_gradient_optimizer_priming", {"optimizer_step": 1}),
                (
                    2,
                    "full_four_context_update_with_resident_moments",
                    {"allocator_cache_cleared_between_budgets": allocator_cache_cleared},
                ),
            ):
                update_folder = stage / f"update-{update:02d}"
                update_result = {
                    "schema_version": capacity.capacity_v3.SCHEMA,
                    "status": "complete",
                    "update": update,
                    "kind": kind,
                    **report,
                }
                capacity.write_new(update_folder / "RESULT.json", update_result)
                capacity.write_new(
                    update_folder / "DONE.json",
                    {
                        "schema_version": capacity.capacity_v3.SCHEMA,
                        "status": "complete",
                        "update": update,
                        "kind": kind,
                    },
                )
                recorded[update] = {
                    "report": update_result,
                    "done_sha256": capacity.sha256_file(update_folder / "DONE.json"),
                    "result_sha256": capacity.sha256_file(update_folder / "RESULT.json"),
                }
            result = {
                "schema_version": capacity.capacity_v3.SCHEMA,
                "status": "capacity_passed",
                "budget": budget,
                "optimizer_steps": 2,
                "full_objective_updates": 1,
                "moments_resident_during_capture_and_backward": True,
                "optimizer_priming": recorded[1],
                "full_update": recorded[2],
            }
            capacity.write_new(stage / "RESULT.json", result)
            result_sha = capacity.sha256_file(stage / "RESULT.json")
            capacity.write_new(
                stage / "DONE.json",
                {
                    "schema_version": capacity.capacity_v3.SCHEMA,
                    "status": "complete",
                    "budget": budget,
                    "result_sha256": result_sha,
                },
            )
            completed.append(
                {
                    "budget": budget,
                    "done_sha256": capacity.sha256_file(stage / "DONE.json"),
                    "result_sha256": result_sha,
                }
            )
        done = {
            "schema_version": capacity.capacity_v3.SCHEMA,
            "status": "complete",
            "capacity_passed": True,
            "optimizer_steps_per_budget": 2,
            "full_objective_updates_per_budget": 1,
            "completed_budgets": completed,
        }
        capacity.write_new(child / "DONE.json", done)
        return done

    return runner


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    child_runner=None,
    environment: dict[str, str] | None = None,
    leases_after: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    _patch_local_admission(monkeypatch)
    if leases_after is not None:
        monkeypatch.setattr(
            capacity.capacity_v3.smoke,
            "verify_leases",
            lambda environment, *, root, lock_directory: dict(leases_after),
        )
    return capacity.run(
        output=tmp_path / "capacity-v4",
        public_manifest=tmp_path / "public.json",
        source_model=tmp_path / "source",
        target_model=tmp_path / "target",
        canonical_qualification_done=tmp_path / "qualification/DONE.json",
        canonical_qualification_done_sha256="c" * 64,
        environment=_environment() if environment is None else environment,
        root=tmp_path,
        lock_directory=tmp_path,
        child_runner=_fake_v3_success() if child_runner is None else child_runner,
        pre_cuda_validator=lambda environment, **_kwargs: {
            "machine_sha256": "d" * 64,
            "leases": _lease_receipt(environment),
            "cuda_initialized": False,
        },
    )


def test_v4_is_thin_allocator_only_successor() -> None:
    assert capacity.capacity_v3.run is inspect.signature(capacity.run).parameters["child_runner"].default
    assert capacity.ALLOCATOR_POLICY["child_schema"] == "long-context-public-capacity/v3"
    assert capacity.ALLOCATOR_POLICY["budgets"] == [8192, 16384, 32768, 49152, 65536]
    assert capacity.ALLOCATOR_POLICY["optimizer_updates_per_budget"] == {
        "zero_gradient_adamw_priming": 1,
        "full_four_context_32_question_update": 1,
    }
    assert capacity.ALLOCATOR_POLICY["empty_cache_between_budgets"] is False
    assert capacity.ALLOCATOR_POLICY["prefill_chunking"] is False
    assert capacity.CAPACITY_ONLY["training_admissible"] is False
    assert capacity.CAPACITY_ONLY["allocator_capture_probe_admitted"] is False


def test_wrong_allocator_policy_fails_before_host_or_lease_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[object] = []
    monkeypatch.setattr(
        capacity.capacity_v3.smoke,
        "verify_leases",
        lambda *_args, **_kwargs: seen.append(object()),
    )
    environment = _environment()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    with pytest.raises(ValueError, match="must equal expandable_segments:True exactly"):
        capacity.validate_pre_cuda(environment, root=tmp_path, lock_directory=tmp_path)
    assert seen == []


def test_exact_allocator_policy_validates_host_and_all_inherited_leases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[Mapping[str, str], Path, Path]] = []
    monkeypatch.setattr(capacity.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        capacity.capacity_v3.training,
        "sha",
        lambda path: capacity.capacity_v3.smoke.MACHINE_SHA256,
    )

    def leases(environment: Mapping[str, str], *, root: Path, lock_directory: Path) -> dict[str, object]:
        seen.append((environment, root, lock_directory))
        return {"campaign": {}, "gpus": {str(i): {} for i in range(8)}}

    monkeypatch.setattr(capacity.capacity_v3.smoke, "verify_leases", leases)
    environment = _environment()
    result = capacity.validate_pre_cuda(environment, root=tmp_path, lock_directory=tmp_path / "locks")
    assert result["cuda_initialized"] is False
    assert set(result["leases"]["gpus"]) == {str(i) for i in range(8)}
    assert seen == [(environment, tmp_path, tmp_path / "locks")]


def test_success_records_wrapper_and_exact_unchanged_v3_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = _run(tmp_path, monkeypatch)
    output = tmp_path / "capacity-v4"
    assert done["status"] == "complete"
    assert done["training_admissible"] is False
    assert done["environment_before"] == done["environment_after"]
    assert done["full_environment_sha256_before"] == done["full_environment_sha256_after"]
    assert done["child"]["done_sha256"] == capacity.sha256_file(
        output / "capacity-v3/DONE.json"
    )
    assert set(done["child"]["budget_done_sha256"]) == {
        str(budget) for budget in capacity.capacity_v3.BUDGETS
    }
    assert not (output / "FAILED.json").exists()
    reserved = capacity.read_json(output / "RESERVED.json")
    assert reserved["allocator_policy"] == capacity.ALLOCATOR_POLICY
    assert reserved["scientific_quality_result"] is False


def test_child_failure_is_preserved_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def failed(**kwargs: Any) -> Mapping[str, Any]:
        nonlocal calls
        calls += 1
        child = Path(kwargs["output"])
        child.mkdir()
        capacity.write_new(child / "FAILED.json", {"schema_version": capacity.capacity_v3.SCHEMA, "status": "failed"})
        raise RuntimeError("recorded child OOM")

    with pytest.raises(RuntimeError, match="recorded child OOM"):
        _run(tmp_path, monkeypatch, child_runner=failed)
    assert calls == 1
    output = tmp_path / "capacity-v4"
    wrapper_failure = capacity.read_json(output / "FAILED.json")
    assert wrapper_failure["training_admissible"] is False
    assert wrapper_failure["child_terminal_sha256"]["FAILED.json"] == capacity.sha256_file(
        output / "capacity-v3/FAILED.json"
    )
    assert not (output / "DONE.json").exists()


def test_environment_mutation_after_child_is_terminal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _environment()
    success = _fake_v3_success()

    def mutating(**kwargs: Any) -> Mapping[str, Any]:
        result = success(**kwargs)
        environment["PYTORCH_CUDA_ALLOC_CONF"] = ""
        return result

    with pytest.raises(ValueError, match="environment changed"):
        _run(tmp_path, monkeypatch, child_runner=mutating, environment=environment)
    failure = capacity.read_json(tmp_path / "capacity-v4/FAILED.json")
    assert failure["environment_before"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert failure["environment_after"]["PYTORCH_CUDA_ALLOC_CONF"] == ""


def test_unrelated_lazy_import_environment_change_is_diagnostic_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _environment()
    success = _fake_v3_success()

    def mutating(**kwargs: Any) -> Mapping[str, Any]:
        result = success(**kwargs)
        environment["BENIGN_LIBRARY_CACHE"] = "initialized"
        return result

    done = _run(tmp_path, monkeypatch, child_runner=mutating, environment=environment)
    assert done["status"] == "complete"
    assert done["environment_before"] == done["environment_after"]
    assert done["full_environment_sha256_before"] != done["full_environment_sha256_after"]


def test_changed_inherited_lease_identity_is_terminal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = _lease_receipt(_environment())
    changed["campaign"] = {"fd": 999}
    with pytest.raises(ValueError, match="lease identity changed"):
        _run(tmp_path, monkeypatch, leases_after=changed)
    failure = capacity.read_json(tmp_path / "capacity-v4/FAILED.json")
    assert failure["training_admissible"] is False


def test_wrapper_rejects_empty_cache_or_changed_v3_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="budget receipt differs"):
        _run(
            tmp_path,
            monkeypatch,
            child_runner=_fake_v3_success(allocator_cache_cleared=True),
        )
    assert (tmp_path / "capacity-v4/FAILED.json").is_file()


def test_completed_budget_hashes_must_bind_actual_result_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    success = _fake_v3_success()

    def tampered(**kwargs: Any) -> Mapping[str, Any]:
        result = dict(success(**kwargs))
        completed = [dict(item) for item in result["completed_budgets"]]
        completed[0]["result_sha256"] = "f" * 64
        result["completed_budgets"] = completed
        Path(kwargs["output"], "DONE.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        return result

    with pytest.raises(ValueError, match="budget receipt differs"):
        _run(tmp_path, monkeypatch, child_runner=tampered)
