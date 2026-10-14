from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load("tested_original_host_freshness", HERE / "audit_freshness_original_host.py")
campaign = load("freshness_producer_contract", HERE / "prepare_campaign.py")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def fixture_projection() -> dict[str, Any]:
    rows, summary = [], {}
    for split, count in audit.SPLITS.items():
        for index in range(count):
            rows.append({"split": split, "base_index": index, "base_id_sha256": digest(f"{split}:{index}"),
                         "original_identity_sha256": digest(f"original:{split}:{index}"),
                         "wrong_identity_sha256": digest(f"wrong:{split}:{index}"), "filler_placement": index % 3})
        geometry = {}
        for budget in campaign.BUDGETS:
            geometry[str(budget)] = {"contexts": 4 * count, "source_tokens": {"min": budget, "max": budget},
                                    "target_prefix_tokens": {"min": budget - 40, "max": budget - 40},
                                    "max_question_suffix_tokens": {"min": 30, "max": 30},
                                    "unused_budget_tokens": {"min": 2, "max": 2}}
        summary[split] = {"bases": count, "factual_identities": 2 * count, "contexts": 20 * count,
                          "questions": 160 * count, "supervised_tokens": 320 * count,
                          "placement_counts": {str(key): value for key, value in Counter(index % 3 for index in range(count)).items()},
                          "per_budget": geometry}
    return {"schema_version": audit.PROJECTION_SCHEMA, "identities": rows,
            "runtime": {"preparation_workers": 1, "process_start_method": "serial", "maximum_pending_tasks": 1, "shared_tokenizer_threads": False},
            "identity_projection_sha256": audit.hash_json(rows), "fresh_bases": 194, "fresh_identities": 388,
            "config_sha256": "a" * 64, "source_manifest_sha256": "b" * 64,
            "private_artifacts_sha256": {f"private/{split}-cases.jsonl": digest(split) for split in audit.SPLITS},
            "summary": summary, "reservation_sha256": "c" * 64, "cpu_only": True, "cuda_initialized": False,
            "model_parameters_loaded": False, "prior_private_cases_read": False, "historical_freshness": "pending",
            "old_registry_transferred": False, "private_case_text_or_tokens_in_projection": False}


def fixture_done(projection: dict[str, Any], projection_sha256: str) -> dict[str, Any]:
    value = {key: copy.deepcopy(item) for key, item in projection.items() if key != "identities"}
    value.update(schema_version=audit.PREPARATION_SCHEMA, status="prepared_pending_freshness", training_admissible=False,
                 projection_sha256=projection_sha256, finished_at=1.0)
    return value


def test_complete_safe_projection_contract_and_split_product() -> None:
    projection = fixture_projection()
    fresh = audit.validate_projection(projection, fixture_done(projection, "d" * 64), "d" * 64)
    assert len(fresh) == 388
    assert set(projection) == audit.PROJECTION_KEYS
    assert campaign.PROJECTION_SCHEMA == audit.PROJECTION_SCHEMA and campaign.SCHEMA == audit.PREPARATION_SCHEMA
    assert campaign.FRESHNESS_SCHEMA == audit.SCHEMA


@pytest.mark.parametrize("mutation", ["duplicate", "omitted", "cross_split", "wrong_placement", "bool_index", "raw_text", "raw_summary", "false_count", "bool_overlap_flag"])
def test_malformed_or_private_projection_refuses_even_with_recomputed_self_hash(mutation: str) -> None:
    projection = fixture_projection()
    rows = projection["identities"]
    if mutation == "duplicate":
        rows[1]["original_identity_sha256"] = rows[0]["original_identity_sha256"]
    elif mutation == "omitted":
        rows.pop()
    elif mutation == "cross_split":
        rows[2]["original_identity_sha256"] = rows[0]["wrong_identity_sha256"]
    elif mutation == "wrong_placement":
        rows[0]["filler_placement"] = 1
    elif mutation == "bool_index":
        rows[0]["base_index"] = False
    elif mutation == "raw_text":
        rows[0]["prefix"] = "private case text"
    elif mutation == "raw_summary":
        projection["summary"]["train"]["prefix"] = "private case text"
    elif mutation == "false_count":
        projection["fresh_identities"] = 387
    else:
        projection["old_registry_transferred"] = 0
    projection["identity_projection_sha256"] = audit.hash_json(rows)
    with pytest.raises(ValueError):
        audit.validate_projection(projection, fixture_done(projection, "d" * 64), "d" * 64)


def test_preparation_terminal_digest_drift_refuses() -> None:
    projection = fixture_projection()
    done = fixture_done(projection, "d" * 64)
    done["config_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="metadata"):
        audit.validate_projection(projection, done, "d" * 64)


def _historical_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, set[str]]:
    root = tmp_path / "old"
    old = sorted(digest(f"old-{index}") for index in range(2196))
    extension = {digest(f"extension-{index}") for index in range(130)}
    old_hash = audit.hash_json(old)
    # The fixture supplies exactly the two immutable helper APIs used by the audit.
    helper = root / "context-extension-src-v1/prepare_context_extension_v1.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("def verify_inputs(root):\n    return {'private-schedule.json': 'a' * 64}\n"
                      f"def load_exclusions(root):\n    return {old!r}, {{'private_training_schedule_read_for_identity_exclusion': True}}, {{}}\n")
    manifest = helper.parent / "deployment-manifest.json"
    dump(manifest, {"files": {helper.name: audit.sha(helper)}})
    extension_values = sorted(extension)
    rows = [{"original_identity_sha256": extension_values[2 * (index % 65)],
             "wrong_identity_sha256": extension_values[2 * (index % 65) + 1]} for index in range(195)]
    generation = root / "context-extension-v1/prepare/generation-audit.json"
    dump(generation, {"validation_passed": True, "case_projection": rows, "case_projection_sha256": audit.hash_json(rows),
                      "exclusions": {"excluded_identities_sha256": old_hash}})
    cpu = root / "context-extension-v1/audit/CPU-proof.json"
    dump(cpu, {"validation_passed": True, "generation_audit_sha256": audit.sha(generation),
               "excluded_identities_sha256": old_hash, "fresh_exclusion_overlap": 0})
    for name, value in {"LEGACY_MANIFEST_SHA256": audit.sha(manifest), "LEGACY_HELPER_SHA256": audit.sha(helper),
                        "HISTORICAL_UNION_SHA256": old_hash, "EXTENSION_AUDIT_SHA256": audit.sha(generation),
                        "EXTENSION_CPU_SHA256": audit.sha(cpu)}.items():
        monkeypatch.setattr(audit, name, value)
    return root, set(old) | extension


def test_old2196_plus_extension130_are_loaded_in_place_and_only_aggregate_returned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, expected = _historical_fixture(tmp_path, monkeypatch)
    union, proof = audit.historical_union(root)
    assert union == expected and len(union) == 2326
    assert proof["excluded_identities"] == 2326 and proof["old_registry_exported"] is False
    assert proof["old_private_schedule_read_in_place"] is True
    encoded = json.dumps(proof)
    assert not any(value in encoded for value in union)
    (root / "context-extension-v1/prepare/generation-audit.json").write_text("{}")
    with pytest.raises(ValueError, match="proof changed"):
        audit.historical_union(root)


def test_actual_retrieved_extension_proof_exposes_exactly130_hashes_without_old_list() -> None:
    root = HERE.parent / "cross-family-scale72-20261003/remote-evidence"
    path = root / "context-extension-v1/prepare/generation-audit.json"
    assert audit.sha(path) == audit.EXTENSION_AUDIT_SHA256
    value = audit.read(path)
    rows = value["case_projection"]
    identities = {row[key] for row in rows for key in ("original_identity_sha256", "wrong_identity_sha256")}
    assert len(rows) == 195 and len(identities) == 130
    assert audit.hash_json(rows) == value["case_projection_sha256"]
    assert value["exclusions"]["excluded_identities"] == 2196
    assert value["exclusions"]["excluded_identities_sha256"] == audit.HISTORICAL_UNION_SHA256


def _run_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    source = tmp_path / "source"
    source.mkdir()
    shutil.copyfile(HERE / "audit_freshness_original_host.py", source / "audit_freshness_original_host.py")
    monkeypatch.setattr(audit, "__file__", str(source / "audit_freshness_original_host.py"))
    manifest = source / "deployment-manifest.json"
    dump(manifest, {"version": audit.SOURCE_VERSION, "files": {"audit_freshness_original_host.py": audit.sha(Path(audit.__file__))}})
    projection = tmp_path / "projection.json"
    done = tmp_path / "prepared-DONE.json"
    value = fixture_projection()
    dump(projection, value)
    dump(done, fixture_done(value, audit.sha(projection)))
    monkeypatch.setattr(audit, "verify_host", lambda root: None)
    history = {"historical_union_sha256": audit.HISTORICAL_UNION_SHA256,
               "extension_generation_audit_sha256": audit.EXTENSION_AUDIT_SHA256, "excluded_identities": 2326}
    monkeypatch.setattr(audit, "historical_union", lambda root: ({digest(f"old-{index}") for index in range(2326)}, history))
    return dict(root=tmp_path, projection_path=projection, done_path=done, output=tmp_path / "audit",
                source_manifest=manifest, source_manifest_sha256=audit.sha(manifest))


def test_exclusive_attestation_success_binds_preparation_and_contains_no_id_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(tmp_path, monkeypatch)
    prior = sys.dont_write_bytecode
    result = audit.run(**kwargs)
    assert result["validation_passed"] is True and result["historical_overlap"] == 0
    assert result["projection_sha256"] == audit.sha(kwargs["projection_path"])
    assert result["preparation_done_sha256"] == audit.sha(kwargs["done_path"])
    assert sys.dont_write_bytecode == prior
    saved = audit.read(kwargs["output"] / "DONE.json")
    assert saved["attestation_sha256"] == audit.sha(kwargs["output"] / "ATTESTATION.json")
    assert "identities" not in result and "private_artifacts_sha256" not in result
    with pytest.raises(ValueError, match="new canonical"):
        audit.run(**kwargs)


def test_historical_collision_records_failure_without_emitting_colliding_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(tmp_path, monkeypatch)
    collision = fixture_projection()["identities"][0]["original_identity_sha256"]
    monkeypatch.setattr(audit, "historical_union", lambda root: ({collision}, {}))
    with pytest.raises(ValueError, match="overlap"):
        audit.run(**kwargs)
    failure = (kwargs["output"] / "FAILED.json").read_text()
    assert collision not in failure and not (kwargs["output"] / "ATTESTATION.json").exists()


def test_projection_change_during_audit_cannot_be_certified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(tmp_path, monkeypatch)
    original = audit.historical_union
    def changed(root: Path) -> Any:
        result = original(root)
        kwargs["projection_path"].write_text("changed")
        return result
    monkeypatch.setattr(audit, "historical_union", changed)
    with pytest.raises(ValueError, match="changed"):
        audit.run(**kwargs)
    assert (kwargs["output"] / "FAILED.json").exists()


def test_machine_hash_includes_raw_newline_and_wrong_root_refuses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="canonical root"):
        audit.verify_host(tmp_path)
    data = b"machine-id\n"
    assert hashlib.sha256(data).hexdigest() != hashlib.sha256(data.strip()).hexdigest()
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "sha", lambda path: hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(audit, "MACHINE_SHA256", hashlib.sha256(data.strip()).hexdigest())
    with pytest.raises(ValueError, match="host identity"):
        audit.verify_host(tmp_path)
