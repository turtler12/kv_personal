"""CPU-only checks for immutable expansion, preparation admission and proof gating."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("tested_expanded_preparation", HERE / "prepare_expanded_facts_v1.py")
assert SPEC is not None and SPEC.loader is not None
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)


def put(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(prep.canonical(value))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(str(value).encode()).hexdigest()


def records(count: int, start: int = 0) -> list[dict[str, Any]]:
    return [{"base_id": f"base-{index:04d}", "id": f"case-{index:04d}",
             "prefix": f"prefix-{index}", "wrong_prefix": f"wrong-{index}",
             "original_identity": fingerprint(f"prefix-{index}"),
             "wrong_identity": fingerprint(f"wrong-{index}")}
            for index in range(start, start + count)]


def old_schedule() -> list[dict[str, Any]]:
    return [{"update": index + 1, "base_id": case["base_id"], "assigned_length": prep.LENGTHS[index % 4],
             "case": case, "sentinel": {"immutable": [index, True]}}
            for index, case in enumerate(records(128))]


def length_builder(cases: list[dict[str, Any]], _tokenizer: Any, *, lengths: tuple[int, ...],
                   count_per_length: int) -> list[dict[str, Any]]:
    assert len(cases) == len(lengths) == count_per_length == 1
    return [{**copy.deepcopy(cases[0]), "target_prefix_tokens": lengths[0]}]


def test_schedule_matches_independent_seed_reconstruction_and_retains_every_old_field() -> None:
    old, additions = old_schedule(), records(384, 128)
    before, rng_state = copy.deepcopy(old), random.getstate()
    actual = prep.build_schedule(old, additions, None, length_builder)
    bases = sorted(additions, key=lambda row: row["base_id"])
    rng = random.Random(202610062)
    rng.shuffle(bases)
    assignments = [length for length in (1024, 2048, 4096, 8192) for _ in range(96)]
    rng.shuffle(assignments)
    expected = list(zip([row["base_id"] for row in bases], assignments, strict=True))
    random.Random(202610063).shuffle(expected)
    assert [(row["base_id"], row["assigned_length"]) for row in actual[128:]] == expected
    assert actual[:128] == old == before and random.getstate() == rng_state
    actual[0]["sentinel"]["immutable"][0] = -1
    assert old == before


@pytest.mark.parametrize("mutation", ["duplicate_base", "missing_row", "wrong_update", "bool_update", "changed_old_length", "unbalanced"])
def test_schedule_product_mutations_refuse(mutation: str) -> None:
    old = old_schedule()
    schedule = prep.build_schedule(old, records(384, 128), None, length_builder)
    if mutation == "duplicate_base":
        schedule[-1]["base_id"] = schedule[-2]["base_id"]
    elif mutation == "missing_row":
        schedule.pop()
    elif mutation == "wrong_update":
        schedule[-1]["update"] = 511
    elif mutation == "bool_update":
        schedule[0]["update"] = True
    elif mutation == "changed_old_length":
        schedule[0]["assigned_length"] = 8192
    else:
        schedule[-1]["assigned_length"] = 42
    with pytest.raises(ValueError):
        prep.check_schedule(schedule, old)


def test_geometry_failure_does_not_retry_replace_or_change_inputs() -> None:
    calls = []
    old, additions = old_schedule(), records(384, 128)
    before = copy.deepcopy((old, additions))
    def fail(cases: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls.append(cases[0]["base_id"])
        raise ValueError("geometry refusal")
    with pytest.raises(ValueError, match="geometry refusal"):
        prep.build_schedule(old, additions, None, fail)
    assert len(calls) == 1 and (old, additions) == before


@pytest.mark.parametrize("mutation", ["original_excluded", "counterfactual_excluded", "duplicate_pair", "forged_identity", "same_original_counterfactual"])
def test_identity_collision_and_forgery_refuse(mutation: str) -> None:
    additions, registry = records(384, 128), []
    if mutation == "original_excluded":
        registry.append(additions[0]["original_identity"])
    elif mutation == "counterfactual_excluded":
        registry.append(additions[0]["wrong_identity"])
    elif mutation == "duplicate_pair":
        additions[-1] = copy.deepcopy(additions[0])
    elif mutation == "forged_identity":
        additions[0]["original_identity"] = fingerprint("forged")
    else:
        additions[0]["wrong_prefix"] = additions[0]["prefix"]
        additions[0]["wrong_identity"] = additions[0]["original_identity"]
    with pytest.raises(ValueError):
        prep.validate_additions(additions, registry, fingerprint)


def test_valid_additions_and_all_context_negative_coverage() -> None:
    prep.validate_additions(records(384, 128), [fingerprint("reserved")], fingerprint)
    rows = [{"update": update, "context": name, "eligible_count": 8,
             "total_negatives": 24, "min_negatives": 3, "max_negatives": 3}
            for update in range(1, 513) for name in prep.CONTEXT_ORDER]
    result = prep.negative_audit(rows, "a" * 64)
    assert (result["total_contexts"], result["eligible_questions"], result["total_negatives"]) == (2048, 16384, 49152)
    for bad in (rows[:-1], rows + [rows[-1]], [rows[1], rows[0], *rows[2:]]):
        with pytest.raises(ValueError, match="product"):
            prep.negative_audit(bad, "a" * 64)
    rows[0]["eligible_count"] = True
    with pytest.raises(ValueError, match="count"):
        prep.negative_audit(rows, "a" * 64)


def test_config_preserves_every_unlisted_predecessor_field(tmp_path: Path) -> None:
    predecessor = json.loads((HERE / "remote-evidence/hardest-record-color-v1/config.json").read_bytes())
    policy = tmp_path / "policy.json"
    put(policy, {"prospective": True})
    schedule = prep.build_schedule(old_schedule(), records(384, 128), None, length_builder)
    artifacts = {key: fingerprint(key) for key in prep.ARTIFACTS}
    registry = {"registry_sha256": "a" * 64, "registry_done_sha256": "b" * 64}
    result = prep.config_for(predecessor, policy, schedule, artifacts, registry)
    changed = {"schema_version", "candidate", "updates", "checkpoint_steps", "policy_path", "policy_sha256",
               "assignment_seed", "order_seed", "base_to_length_assignment_sha256", "update_order_sha256",
               "hardest_color_negatives_sha256", "hardest_color_negative_audit_sha256",
               "record_order_augmentations_sha256", "record_order_augmentation_audit_sha256"}
    assert {key: value for key, value in result.items() if key in predecessor and key not in changed} == {
        key: value for key, value in predecessor.items() if key not in changed}
    assert result["seed"] == 202610041 and result["updates"] == 512
    assert result["checkpoint_steps"] == [0, 128, 256, 384, 512]
    assert result["objective_policy"] == predecessor["objective_policy"]


def test_bound_module_wrong_origin_and_changed_source_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "module.py"
    path.write_text("answer = 42\n")
    expected = prep.sha(path)
    assert prep.load_bound_module(path, expected, "_expanded_test_module").answer == 42
    monkeypatch.setitem(sys.modules, "_expanded_test_module", SimpleNamespace(
        __file__=str(tmp_path / "wrong.py"), __spec__=SimpleNamespace(origin=str(path))))
    with pytest.raises(ValueError, match="origin"):
        prep.load_bound_module(path, expected, "_expanded_test_module")
    path.write_text("answer = 43\n")
    with pytest.raises(ValueError, match="hash/origin"):
        prep.load_bound_module(path, expected, "_different_expanded_module")


@pytest.mark.parametrize("relative", ["expanded-facts-v1/final", "expanded-facts-evaluation-v1-final-RESERVED.json",
                                      "hardest-record-color-evaluation-v1-final-supervisor.json"])
def test_final_firewall(tmp_path: Path, relative: str) -> None:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="final"):
        prep.final_firewall(tmp_path)


def audit_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict[str, Any]]:
    output, source = tmp_path / prep.CAMPAIGN, tmp_path / prep.SOURCE
    policy_path = source / "policy.json"
    auditor_sha = "c" * 64
    put(policy_path, {"source_files_sha256": {"audit_expanded_facts_preparation_v1.py": auditor_sha}})
    put(source / "deployment-manifest.json", {"version": prep.SOURCE})
    config = {"registry_sha256": "a" * 64, "registry_done_sha256": "b" * 64}
    put(output / "config.json", config)
    for name in (*prep.ARTIFACTS.values(), "DONE.json", "audit-RESERVED.json"):
        put(output / "prepare" / name, {"name": name})
    proof = {"schema_version": prep.AUDIT_SCHEMA, "candidate": prep.CAMPAIGN, "validation_passed": True,
             "cpu_only": True, "cuda_initialized": False, **prep.COUNTS, **prep.artifact_hashes(output), **config,
             "config_sha256": prep.sha(output / "config.json"), "policy_sha256": prep.sha(policy_path),
             "prepare_done_sha256": prep.sha(output / "prepare/DONE.json"),
             "source_manifest_sha256": prep.sha(source / "deployment-manifest.json"), "auditor_sha256": auditor_sha,
             "reservation_sha256": prep.sha(output / "prepare/audit-RESERVED.json"), "retained_prefix_unchanged": True,
             "final_data_bytes_read": False, "private_payloads_exported": False, "model_parameters_loaded": False}
    monkeypatch.setattr(prep, "require_host_lock", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(prep, "verify_prepared", lambda *_args: (config, {}))
    return output, policy_path, proof


def test_load_prepared_requires_independent_terminal_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output, policy_path, proof = audit_fixture(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        prep.load_prepared(tmp_path, output, policy_path)
    put(output / "prepare/independent-audit.json", proof)
    assert prep.load_prepared(tmp_path, output, policy_path)[1] == proof
    put(output / "prepare/audit-FAILED.json", {})
    with pytest.raises(ValueError, match="audit failed"):
        prep.load_prepared(tmp_path, output, policy_path)


@pytest.mark.parametrize("key,value", [("validation_passed", 1), ("cuda_initialized", True),
    ("total_contexts", 512), ("schedule_rows", 128), ("unique_factual_identities", 512),
    ("retained_prefix_unchanged", False), ("final_data_bytes_read", True), ("auditor_sha256", "f" * 64),
    ("registry_sha256", "f" * 64), ("prepare_done_sha256", "f" * 64), ("config_sha256", "f" * 64)])
def test_independent_proof_mutations_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: Any) -> None:
    output, policy_path, proof = audit_fixture(tmp_path, monkeypatch)
    proof[key] = value
    put(output / "prepare/independent-audit.json", proof)
    with pytest.raises(ValueError, match="independent preparation proof"):
        prep.load_prepared(tmp_path, output, policy_path)


def test_changed_private_artifact_invalidates_existing_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output, policy_path, proof = audit_fixture(tmp_path, monkeypatch)
    put(output / "prepare/independent-audit.json", proof)
    put(output / "prepare/schedule.json", {"changed": True})
    with pytest.raises(ValueError, match="independent preparation proof"):
        prep.load_prepared(tmp_path, output, policy_path)


def test_preparation_failure_reserves_once_preserves_error_without_private_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output, source = tmp_path / prep.CAMPAIGN, tmp_path / prep.SOURCE
    policy_path = source / "policy.json"
    put(policy_path, {})
    put(source / "deployment-manifest.json", {})
    monkeypatch.setattr(prep, "require_host_lock", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(prep, "validate_policy", lambda *_args: ({}, {}))
    monkeypatch.setattr(prep, "verify_registry", lambda *_args: ([], {"registry_sha256": "a" * 64}))
    def fail(_root: Path) -> None:
        raise ValueError("private raw prefix must not escape")
    monkeypatch.setattr(prep, "load_legacy", fail)
    with pytest.raises(ValueError, match="private raw prefix"):
        prep.prepare(tmp_path, output, policy_path)
    failed_path = output / "prepare/FAILED.json"
    failed = failed_path.read_bytes()
    assert b"private raw prefix" not in failed and not (output / "prepare/DONE.json").exists()
    assert json.loads(failed)["error_sha256"] == fingerprint("private raw prefix must not escape")
    with pytest.raises(ValueError, match="already reserved"):
        prep.prepare(tmp_path, output, policy_path)
    assert failed_path.read_bytes() == failed


def test_exclusive_metadata_writer_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    prep.write_exclusive(path, {"first": True})
    with pytest.raises(FileExistsError):
        prep.write_exclusive(path, {"second": True})
    assert prep.read(path) == {"first": True}


@pytest.mark.parametrize("held,wrong_inode", [(True, False), (False, False), (True, True)])
def test_real_inherited_lock_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     held: bool, wrong_inode: bool) -> None:
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    monkeypatch.setattr(prep.sys, "executable", str(tmp_path / "runtime-v2/bin/python"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    machine_bytes = b"fixture-machine\n"
    monkeypatch.setattr(prep, "MACHINE_SHA256", hashlib.sha256(machine_bytes).hexdigest())
    original_read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: machine_bytes if path == Path("/etc/machine-id") else original_read(path))
    lock_path = tmp_path / "h100-campaign.lock"
    lock_path.touch()
    descriptor_path = tmp_path / "different.lock" if wrong_inode else lock_path
    with descriptor_path.open("a+") as lock:
        monkeypatch.setenv(prep.LOCK_ENV, str(lock.fileno()))
        if held:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if held and not wrong_inode:
            prep.require_host_lock(tmp_path, cpu=True)
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
            with pytest.raises(ValueError, match="CPU-only"):
                prep.require_host_lock(tmp_path, cpu=True)
        else:
            with pytest.raises(ValueError, match="lock"):
                prep.require_host_lock(tmp_path, cpu=True)
