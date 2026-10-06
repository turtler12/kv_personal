"""Policy/source pin tests using metadata-only filesystem fixtures."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load("policy_fixture_preparer", "prepare_expanded_facts_v1.py")
builder = load("policy_fixture_builder", "build_expanded_facts_policy_v1.py")


def put(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(prep.canonical(value))


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    source = root / prep.SOURCE
    source.mkdir(parents=True)
    for name in prep.SOURCE_FILES:
        if name != "policy.json":
            (source / name).write_text(name + "\n")
    predecessor = json.loads((HERE / "remote-evidence/hardest-record-color-v1/config.json").read_bytes())
    for relative in prep.INPUT_SHA256:
        put(root / relative, {"metadata": relative})
    put(root / prep.LEGACY_CAMPAIGN / "config.json", predecessor)
    train_done_hash = prep.sha(root / prep.LEGACY_CAMPAIGN / "train/DONE.json")
    hard_path = root / "hardest-record-color-evaluation-v1/independent-development-validation.json"
    put(hard_path, {"protocol_valid": True, "scientific_acceptance_passed": False,
                    "candidate_train_done_sha256": train_done_hash})
    put(source / "independent-early-layer-validation.json", {
        "protocol_valid": True, "scientific_acceptance_evaluated": False, "rows_checked": 2816,
        "reference_audit_sha256": prep.sha(hard_path)})
    pins = {relative: prep.sha(root / relative) for relative in prep.INPUT_SHA256}
    done_path = root / prep.LEGACY_CAMPAIGN / "prepare/DONE.json"
    put(done_path, {Path(relative).name.removesuffix(".json").replace("-", "_") + "_sha256": value
                   for relative, value in pins.items() if Path(relative).name in builder.PRIVATE_PREPARATION})
    pins[f"{prep.LEGACY_CAMPAIGN}/prepare/DONE.json"] = prep.sha(done_path)
    monkeypatch.setattr(prep, "INPUT_SHA256", pins)
    monkeypatch.setattr(prep, "PLAN_SHA256", prep.sha(source / "dev-next-iteration-analysis-v15.md"))
    monkeypatch.setattr(prep, "__file__", str(source / "prepare_expanded_facts_v1.py"))
    source_hashes = {name: prep.sha(source / name) for name in prep.SOURCE_FILES if name != "policy.json"}
    policy = prep.policy_contract(source_hashes, predecessor)
    put(source / "policy.json", policy)
    put(source / "deployment-manifest.json", {"version": prep.SOURCE,
        "files": {**source_hashes, "policy.json": prep.sha(source / "policy.json")}})
    return source / "policy.json", predecessor


def test_valid_prospective_policy_and_source_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, predecessor = fixture(tmp_path, monkeypatch)
    policy, actual = prep.validate_policy(tmp_path, path)
    assert actual == predecessor and policy["generation"]["train_count"] == 384
    assert "policy.json" not in policy["source_files_sha256"]
    assert len(policy["source_files_sha256"]) == 8


@pytest.mark.parametrize("mutation", ["source", "evidence", "extra_source", "plan", "loss", "updates", "generation", "truthy_final", "unknown_field"])
def test_policy_or_binding_mutation_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    path, _ = fixture(tmp_path, monkeypatch)
    policy = prep.read(path)
    if mutation == "source":
        (path.parent / "train_expanded_facts_v1.py").write_text("changed\n")
    elif mutation == "evidence":
        put(tmp_path / prep.LEGACY_CAMPAIGN / "config.json", {"changed": True})
    else:
        if mutation == "extra_source":
            policy["source_files_sha256"]["unexpected.py"] = "a" * 64
        elif mutation == "plan":
            policy["plan_sha256"] = "a" * 64
        elif mutation == "loss":
            policy["training"]["mse_weight"] = 0.5
        elif mutation == "updates":
            policy["updates"] = 1024
        elif mutation == "generation":
            policy["generation"]["test_count"] = 64
        elif mutation == "truthy_final":
            policy["final_evaluation_authorized"] = 0
        else:
            policy["extra"] = True
        put(path, policy)
    with pytest.raises((ValueError, KeyError)):
        prep.validate_policy(tmp_path, path)


def local_builder_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    policy_path, _ = fixture(root / "host", monkeypatch)
    local = root / "local"
    local.mkdir()
    for name in prep.SOURCE_FILES:
        if name != "policy.json":
            (local / name).write_bytes((policy_path.parent / name).read_bytes())
    for relative in prep.INPUT_SHA256:
        if Path(relative).name in builder.PRIVATE_PREPARATION:
            continue
        alternate = {
            "src-v10/deployment-manifest.json": "deployment-manifest-v10.json",
            "hardest-record-color-src-v1/deployment-manifest.json": "deployment-manifest-hardest-record-color-v1.json",
            "hardest-record-color-src-v1/policy.json": "hardest-record-color-policy-v1.json",
            "expanded-facts-src-v1/independent-early-layer-validation.json": "independent-early-layer-validation.json",
        }.get(relative)
        destination = local / alternate if alternate else local / "remote-evidence" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((root / "host" / relative).read_bytes())
    # The local canonical copy is independently retained; runtime uses the bundle.
    destination = local / "remote-evidence/early-layer-paired-v1/independent-validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((local / "independent-early-layer-validation.json").read_bytes())
    monkeypatch.setattr(builder, "contract", lambda _here: prep)
    return local


def test_builder_uses_bound_metadata_for_private_hashes_never_private_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = local_builder_fixture(tmp_path, monkeypatch)
    policy = builder.build_policy(local)
    assert policy["input_sha256"] == prep.INPUT_SHA256
    assert all(not path.exists() for path in [local / "remote-evidence/hardest-record-color-v1/prepare" / name
                                            for name in builder.PRIVATE_PREPARATION])
    assert policy == builder.build_policy(local)


@pytest.mark.parametrize("mutation", ["missing_owner_file", "changed_done", "changed_canonical", "changed_plan"])
def test_builder_refuses_incomplete_or_changed_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    local = local_builder_fixture(tmp_path, monkeypatch)
    if mutation == "missing_owner_file":
        (local / "train_expanded_facts_v1.py").unlink()
    elif mutation == "changed_done":
        put(local / "remote-evidence/hardest-record-color-v1/prepare/DONE.json", {"forged": True})
    elif mutation == "changed_canonical":
        put(local / "independent-early-layer-validation.json", {"forged": True})
    else:
        (local / "dev-next-iteration-analysis-v15.md").write_text("changed plan\n")
    with pytest.raises((ValueError, FileNotFoundError)):
        builder.build_policy(local)


def test_policy_training_contract_is_an_exact_snapshot() -> None:
    predecessor = json.loads((HERE / "remote-evidence/hardest-record-color-v1/config.json").read_bytes())
    policy = prep.policy_contract({}, copy.deepcopy(predecessor))
    for key, value in policy["training"].items():
        assert value == predecessor[key]
    assert policy["training"]["parent_checkpoint_sha256"] == "3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5"
