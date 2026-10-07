from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load("run_completed_expanded_facts_audits_v1")
decode = load("run_completed_expanded_facts_decode_audit_v1")
producer = load("prepare_expanded_facts_v1")
prepared_auditor = load("audit_expanded_facts_preparation_v1")
objective = load("hardest_record_color_objective_v1")
legacy_fixtures = load("test_run_completed_hardest_record_color_audits_v1")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def disclosure() -> dict[str, Any]:
    return {
        "held_out_development_file_bytes_read_for_exclusion": 940966,
        "held_out_test_file_bytes_read_for_exclusion": 3757134,
        "held_out_text_materialized_by_json_parser": True,
        "held_out_text_fields_inspected": False,
        "held_out_identities_used_only_for_exclusion": True,
        "held_out_based_ranking": False,
        "training_on_held_out_examples": False,
        "final_data_bytes_read": False,
        "final_file_bytes_read": 0,
    }


def prepared_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Full synthetic 512-base product, built with the frozen producer's aggregate helpers."""
    schedule, records, negatives, additions, events, coverage = [], [], [], [], [], []
    for step in range(1, 513):
        length = (
            audit.LENGTHS[(step - 1) // 32]
            if step <= 128
            else audit.LENGTHS[(step - 129) // 96]
        )
        base = f"synthetic-{step}"
        prefixes = [
            "header\n"
            + "\n".join(
                f"The box_{step}_{slot} box is color_{slot + offset}."
                for slot in range(8)
            )
            + "\ntail"
            for offset in (0, 8)
        ]
        case = {
            "id": base,
            "base_id": base,
            "prefix": prefixes[0],
            "wrong_prefix": prefixes[1],
            "original_identity": audit.identity(prefixes[0]),
            "wrong_identity": audit.identity(prefixes[1]),
            "source_tokens": length + 1,
            "target_prefix_tokens": length,
        }
        swapped = {
            **case,
            "id": base + "-counterfactual",
            "prefix": prefixes[1],
            "wrong_prefix": prefixes[0],
        }
        item = {
            "update": step,
            "assigned_length": length,
            "base_id": base,
            "case": case,
            "counterfactual": swapped,
        }
        schedule.append(item)
        if step > 128:
            additions.append(copy.deepcopy(case))
        permutation, draws = objective.deterministic_permutation_record(
            case["original_identity"]
        )
        contexts = [
            case,
            swapped,
            objective.permute_case(case, permutation),
            objective.permute_case(swapped, permutation),
        ]
        # The production counterfactual helper swaps after permutation.
        contexts[3]["id"] = base + "-record-order-counterfactual"
        record = {
            "update": step,
            "base_id_sha256": sha_text(base),
            "assigned_length": length,
            "original_identity": case["original_identity"],
            "wrong_identity": case["wrong_identity"],
            "permutation": list(permutation),
            "permutation_draws": draws,
            "permutation_sha256": audit.hash_json(list(permutation)),
            "context_order": audit.CONTEXT_ORDER,
            "questions_per_context": 8,
            "supervised_tokens_per_context": 16,
            "source_tokens": [length + 1] * 4,
            "target_tokens": [length] * 4,
            "context_prefix_sha256": [sha_text(c["prefix"]) for c in contexts],
            "context_wrong_prefix_sha256": [
                sha_text(c["wrong_prefix"]) for c in contexts
            ],
        }
        records.append(record)
        negatives.extend(
            {
                "update": step,
                "base_id_sha256": sha_text(base),
                "context": context,
                "eligible_count": 8,
                "total_negatives": 16,
                "min_negatives": 2,
                "max_negatives": 2,
                "ordered_candidates_sha256": sha_text(base + context),
            }
            for context in audit.CONTEXT_ORDER
        )
        event = {
            "step": step,
            "base_id_sha256": sha_text(base),
            "case_id_sha256": sha_text(case["id"]),
            "counterfactual_case_id_sha256": sha_text(swapped["id"]),
            "context_id_sha256": [sha_text(c["id"]) for c in contexts],
            "augmentation_record_sha256": audit.hash_json(record),
            "metrics": {"eligible_questions": 32, "total_negatives": 64},
        }
        events.append(event)
        coverage.append(
            {
                "step": step,
                "base_id_sha256": sha_text(base),
                "assigned_length": length,
                "contexts": 4,
                "questions": 32,
                "supervised_tokens": 64,
            }
        )
    folder = root / audit.TRAIN / "prepare"
    for name, value in [
        ("schedule.json", schedule),
        ("additions.json", additions),
        ("record-order-augmentations.json", records),
        ("hardest-color-negatives.json", negatives),
    ]:
        write(folder / name, value)
    for name, value in [
        ("schedule.json", schedule[:128]),
        ("record-order-augmentations.json", records[:128]),
        ("hardest-color-negatives.json", negatives[:512]),
    ]:
        write(root / "hardest-record-color-v1/prepare" / name, value)
    write(
        folder / "record-order-augmentation-audit.json",
        prepared_auditor.augmentation_audit(
            records, audit.digest(folder / "record-order-augmentations.json")
        ),
    )
    negative = producer.negative_audit(
        negatives, audit.digest(folder / "hardest-color-negatives.json")
    )
    write(folder / "hardest-color-negative-audit.json", negative)
    registry = sorted(sha_text(f"excluded-{i}") for i in range(1428))
    write(root / "training-identity-registry-v1/registry.json", registry)
    write(
        root / "training-identity-registry-v1/DONE.json",
        {"registry_identities": 1428, **disclosure()},
    )
    config = {
        "candidate": audit.TRAIN,
        "schema_version": "scale72-expanded-facts/v1",
        "updates": 512,
        "augmentation": {"augmentation_seed": 202610052},
        "objective_policy": {"margin": 1.0},
        **{key: audit.digest(folder / name) for key, name in audit.ARTIFACTS.items()},
        "registry_sha256": audit.digest(
            root / "training-identity-registry-v1/registry.json"
        ),
        "registry_done_sha256": audit.digest(
            root / "training-identity-registry-v1/DONE.json"
        ),
        **{
            key: audit.digest(root / "hardest-record-color-v1/prepare" / name)
            for key, name in [
                ("retained_schedule_sha256", "schedule.json"),
                ("retained_augmentations_sha256", "record-order-augmentations.json"),
                ("retained_negatives_sha256", "hardest-color-negatives.json"),
            ]
        },
    }
    write(root / audit.TRAIN / "config.json", config)
    write(
        folder / "DONE.json",
        {
            key: config[key]
            for key in (*audit.ARTIFACTS, "registry_sha256", "registry_done_sha256")
        },
    )
    policy = root / "expanded-facts-src-v1/policy.json"
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_bytes((HERE / "expanded-facts-policy-v1.json").read_bytes())
    proof = {
        "schema_version": "scale72-expanded-facts-preparation-audit/v1",
        "candidate": audit.TRAIN,
        "validation_passed": True,
        "cpu_only": True,
        "cuda_initialized": False,
        **audit.COUNTS,
        **{key: config[key] for key in audit.ARTIFACTS},
        "config_sha256": audit.digest(root / audit.TRAIN / "config.json"),
        "policy_sha256": audit.digest(policy),
        "prepare_done_sha256": audit.digest(folder / "DONE.json"),
        "source_manifest_sha256": audit.TRAINING_MANIFEST_SHA256,
        "auditor_sha256": audit.PREPARATION_AUDITOR_SHA256,
        "retained_prefix_unchanged": True,
        "normalized_config_comparison_passed": True,
        "private_payloads_exported": False,
        "model_parameters_loaded": False,
        "registry_sha256": config["registry_sha256"],
        "registry_done_sha256": config["registry_done_sha256"],
        "registry_projection_independently_reconstructed": True,
        "final_identities_covered_by_test_superset": True,
        "additions_independently_regenerated": True,
        "schedule_independently_reconstructed": True,
        "all_context_boundaries_checked": True,
        "production_answer_eos_packing_checked": True,
        "nongold_candidate_sets_independently_reconstructed": True,
        "distinct_string_token_collisions": 0,
        "eligible_questions": 16384,
        "total_negatives": negative["total_negatives"],
        "minimum_negatives": 2,
        "maximum_negatives": 2,
        **disclosure(),
    }
    write(folder / "independent-audit.json", proof)
    write(root / audit.TRAIN / "train/coverage.json", coverage)
    (root / audit.TRAIN / "train/events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events)
    )
    winner = 97  # First retained 8K row wins the tie; later appended rows must not displace it.
    smoke = {
        key: events[winner - 1][key]
        for key in (
            "base_id_sha256",
            "case_id_sha256",
            "counterfactual_case_id_sha256",
            "context_id_sha256",
        )
    }
    write(
        root / audit.TRAIN / "smoke/result.json",
        {
            **smoke,
            "selected_update": winner,
            "selection_rule": "largest_8k_max_target_tokens_then_earliest_update",
        },
    )
    monkeypatch.setattr(audit, "require_evaluation_pin", lambda: None)
    monkeypatch.setattr(audit, "require_cpu_admission", lambda root: 1)
    monkeypatch.setattr(audit, "TRAINING_POLICY_SHA256", audit.digest(policy))
    loader = SimpleNamespace(
        load_prepared=lambda root, output, path: (
            audit.read(output / "config.json"),
            audit.read(output / "prepare/independent-audit.json"),
        )
    )
    monkeypatch.setattr(audit, "expanded_preparer", lambda root: loader)
    return config


def rebind(root: Path) -> dict[str, Any]:
    folder = root / audit.TRAIN / "prepare"
    config = audit.read(root / audit.TRAIN / "config.json")
    config.update(
        {key: audit.digest(folder / name) for key, name in audit.ARTIFACTS.items()}
    )
    config["registry_sha256"] = audit.digest(
        root / "training-identity-registry-v1/registry.json"
    )
    write(root / audit.TRAIN / "config.json", config)
    write(
        folder / "DONE.json",
        {
            key: config[key]
            for key in (*audit.ARTIFACTS, "registry_sha256", "registry_done_sha256")
        },
    )
    proof = audit.read(folder / "independent-audit.json")
    proof.update({key: config[key] for key in audit.ARTIFACTS})
    proof.update(
        config_sha256=audit.digest(root / audit.TRAIN / "config.json"),
        prepare_done_sha256=audit.digest(folder / "DONE.json"),
        registry_sha256=config["registry_sha256"],
    )
    write(folder / "independent-audit.json", proof)
    return config


def test_full_expanded_rehash_binds_original_host_arrays_without_export(
    tmp_path, monkeypatch
):
    config = prepared_fixture(tmp_path, monkeypatch)
    proof = audit.verify_expanded_preparation(tmp_path, config)
    assert {key: proof[key] for key in audit.COUNTS} == audit.COUNTS
    assert (
        proof["training_identity_rows"] == 512 and proof["smoke_selected_update"] == 97
    )
    assert proof["eligible_questions"] == 16384 and proof["total_negatives"] == 32768
    assert proof["registry_development_bytes_read_for_exclusion"] == 940966
    assert proof["preparation_audit_test_bytes_read_for_exclusion"] == 3757134
    assert (
        proof["private_arrays_transferred"] is proof["private_arrays_emitted"] is False
    )
    assert (
        proof["postrun_preparation_audit_rerun"]
        is proof["postrun_registry_projection_rerun"]
        is False
    )
    serialized = json.dumps(proof)
    assert "synthetic-" not in serialized and "The box" not in serialized
    assert not (tmp_path / audit.TRAIN / "prepare/audit-RESERVED.json").exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "old_count",
        "step",
        "permutation",
        "draws",
        "context_hash",
        "geometry",
        "negative",
        "retained",
        "exclusion",
    ],
)
def test_rehash_recomputes_geometry_even_when_declared_hashes_change(
    tmp_path, monkeypatch, mutation
):
    prepared_fixture(tmp_path, monkeypatch)
    folder = tmp_path / audit.TRAIN / "prepare"
    filename = "record-order-augmentations.json"
    rows = audit.read(folder / filename)
    if mutation == "old_count":
        rows[:] = rows[:128]
    elif mutation == "step":
        rows[128]["update"] = 128
    elif mutation == "permutation":
        rows[128]["permutation"] = list(range(8))
    elif mutation == "draws":
        rows[128]["permutation_draws"] += 1
    elif mutation == "context_hash":
        rows[128]["context_prefix_sha256"][2] = "0" * 64
    elif mutation == "geometry":
        rows[128]["target_tokens"][3] += 1
    elif mutation == "negative":
        filename = "hardest-color-negatives.json"
        rows = audit.read(folder / filename)
        rows[512]["eligible_count"] = 7
    elif mutation == "retained":
        filename = "schedule.json"
        rows = audit.read(folder / filename)
        rows[0]["case"]["unrelated"] = "changed"
    elif mutation == "exclusion":
        additions = audit.read(folder / "additions.json")
        path = tmp_path / "training-identity-registry-v1/registry.json"
        registry = audit.read(path)
        registry[0] = additions[0]["original_identity"]
        write(path, sorted(registry))
    write(folder / filename, rows)
    config = rebind(tmp_path)
    with pytest.raises(ValueError):
        audit.verify_expanded_preparation(tmp_path, config)


@pytest.mark.parametrize(
    "mutation",
    [
        "event",
        "coverage",
        "raw_id",
        "smoke_tie",
        "candidate_total",
        "disclosure",
        "bool",
    ],
)
def test_rehash_rejects_training_and_truthful_disclosure_mutations(
    tmp_path, monkeypatch, mutation
):
    config = prepared_fixture(tmp_path, monkeypatch)
    train = tmp_path / audit.TRAIN
    if mutation in ("event", "raw_id", "candidate_total"):
        path = train / "train/events.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if mutation == "event":
            rows[128]["context_id_sha256"][2] = "0" * 64
        elif mutation == "raw_id":
            rows[128]["base_id"] = "private"
        else:
            rows[128]["metrics"]["total_negatives"] -= 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        path = (
            train
            / {
                "coverage": "train/coverage.json",
                "smoke_tie": "smoke/result.json",
                "disclosure": "prepare/independent-audit.json",
                "bool": "prepare/independent-audit.json",
            }[mutation]
        )
        value = audit.read(path)
        if mutation == "coverage":
            value[0]["contexts"] = 2
        elif mutation == "smoke_tie":
            value["selected_update"] = 98
        elif mutation == "disclosure":
            value["held_out_test_file_bytes_read_for_exclusion"] = 0
        else:
            value["normalized_config_comparison_passed"] = 1
        write(path, value)
    with pytest.raises(ValueError):
        audit.verify_expanded_preparation(tmp_path, config)


def test_future_pins_refuse_before_files_or_attempts(tmp_path, monkeypatch):
    assert audit.unresolved_pins() == []
    for key in audit.DEVELOPMENT_SHA256:
        with monkeypatch.context() as patch:
            patch.setattr(
                audit, "DEVELOPMENT_SHA256", {**audit.DEVELOPMENT_SHA256, key: None}
            )
            assert audit.unresolved_pins() == [key]
            with pytest.raises(ValueError, match="pins unresolved"):
                audit.main(["--root", str(tmp_path)])
            assert not list(tmp_path.iterdir())


def test_five_checkpoint_inventory_and_single_five_stage_protocol(monkeypatch):
    monkeypatch.setattr(
        audit,
        "CHECKPOINT_SHA256",
        {f"step-{step:05d}.pt": "a" * 64 for step in (0, 32, 64, 96, 128)},
    )
    assert "checkpoint_inventory" in audit.unresolved_pins()
    assert set(audit.TRAINING_PROOF_SHA256) == set(
        load("evaluate_expanded_facts_v1").TRAINING_PROOF_SHA256
    )


def test_bound_loader_refuses_wrong_cached_origin_and_symlink(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 17\n")
    wanted = audit.digest(source)
    monkeypatch.setitem(
        sys.modules,
        "bound_fixture",
        SimpleNamespace(__file__=str(tmp_path / "wrong.py"), __spec__=None),
    )
    with pytest.raises(ValueError, match="origin"):
        audit.load_bound(source, wanted, "bound_fixture")
    symlink = tmp_path / "link.py"
    symlink.symlink_to(source)
    with pytest.raises(ValueError, match="bound source"):
        audit.load_bound(symlink, wanted, "fresh_fixture")
    assert audit.load_bound(source, wanted, "fresh_fixture").VALUE == 17
    assert not (tmp_path / "__pycache__").exists()


@pytest.mark.parametrize(
    "filename,functions",
    [
        (
            "audits",
            (
                "verify_paired_ancestry",
                "verify_stale_source_metadata_precedent",
                "verify_paired_raw_geometry",
                "verify_teacher_forcing_pair",
                "tokenizer_audit",
            ),
        ),
        (
            "decode_audit",
            (
                "audit_rows",
                "audit_selection_products",
                "rotated_order",
                "normalized",
                "eos_ids",
                "model_bindings",
            ),
        ),
    ],
)
def test_scientific_functions_unchanged_from_frozen_predecessor(filename, functions):
    old = (HERE / f"run_completed_hardest_record_color_{filename}_v1.py").read_text()
    new = (HERE / f"run_completed_expanded_facts_{filename}_v1.py").read_text()
    new = new.replace("expanded-facts", "hardest-record-color").replace(
        "expanded_facts", "hardest_record_color"
    )

    def bodies(source):
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef)
        }

    old_bodies, new_bodies = bodies(old), bodies(new)
    assert {name: new_bodies[name] for name in functions} == {
        name: old_bodies[name] for name in functions
    }


def test_actual_aggregate_snapshot_uses_exact_pinned_schema():
    snapshot = audit.read(
        HERE
        / "remote-evidence/snapshots/expanded-facts-audit-completed-1791260993729215000.json"
    )
    proof = snapshot["audit"]
    assert proof["source_manifest_sha256"] == audit.TRAINING_MANIFEST_SHA256
    assert proof["auditor_sha256"] == audit.PREPARATION_AUDITOR_SHA256
    assert proof["policy_sha256"] == audit.TRAINING_POLICY_SHA256
    assert (
        proof["unique_base_ids"],
        proof["total_contexts"],
        proof["eligible_questions"],
        proof["total_negatives"],
    ) == (512, 2048, 16384, 68960)
    assert proof["minimum_negatives"] == 2 and proof["maximum_negatives"] == 6
    assert proof["held_out_development_file_bytes_read_for_exclusion"] == 940966
    assert proof["held_out_test_file_bytes_read_for_exclusion"] == 3757134
    assert proof["final_file_bytes_read"] == 0
    assert (
        audit.CONFIG_SHA256 == proof["config_sha256"]
    )  # Actual config remains bound to the completed preparation metadata.


def test_local_metadata_validator_independently_assembles_exact_postrun_object(
    tmp_path, monkeypatch
):
    config = prepared_fixture(tmp_path, monkeypatch)
    local = load("validate_expanded_facts_development_v1")
    config.update(
        augmentation=local.AUGMENTATION_POLICY, objective_policy=local.OBJECTIVE_POLICY
    )
    write(tmp_path / audit.TRAIN / "config.json", config)
    config = rebind(tmp_path)
    emitted = audit.verify_expanded_preparation(tmp_path, config)
    expected = local._expected_augmentation_validation(local._paths(tmp_path))
    assert emitted == expected
    # The metadata-only assembler cannot depend on a private input file.
    for filename in (
        "schedule.json",
        "additions.json",
        "record-order-augmentations.json",
        "hardest-color-negatives.json",
    ):
        (tmp_path / audit.TRAIN / "prepare" / filename).unlink()
    (tmp_path / "training-identity-registry-v1/registry.json").unlink()
    assert local._expected_augmentation_validation(local._paths(tmp_path)) == emitted


def test_completed_training_and_deployed_evaluator_pins_match_actual_metadata():
    evidence = HERE / "remote-evidence"
    evaluator = load("evaluate_expanded_facts_v1")
    assert audit.CONFIG_SHA256 == audit.digest(evidence / audit.TRAIN / "config.json")
    assert audit.TRAIN_DONE_SHA256 == audit.digest(
        evidence / audit.TRAIN / "train/DONE.json"
    )
    assert (
        audit.CHECKPOINT_SHA256
        == audit.read(evidence / audit.TRAIN / "train/DONE.json")["checkpoint_sha256"]
    )
    assert audit.CHECKPOINT_SHA256 == evaluator.TRAINING_CHECKPOINT_SHA256
    assert audit.TRAINING_PROOF_SHA256 == evaluator.TRAINING_PROOF_SHA256
    for name, digest in audit.TRAINING_PROOF_SHA256.items():
        assert audit.digest(evidence / name) == digest
    assert audit.EVALUATOR_SHA256 == audit.digest(
        HERE / "evaluate_expanded_facts_v1.py"
    )
    assert audit.EVALUATION_SUPERVISOR_SHA256 == audit.digest(
        HERE / "supervise_expanded_facts_evaluation_v1.py"
    )
    assert audit.EVALUATION_MANIFEST_SHA256 == audit.digest(
        HERE / "deployment-manifest-expanded-facts-evaluation-v1.json"
    )
    for name, digest in audit.DEVELOPMENT_SHA256.items():
        assert audit.digest(evidence / name) == digest
    assert audit.unresolved_pins() == []


def test_actual_completed_development_receipt_and_product_contract(monkeypatch):
    evidence = HERE / "remote-evidence"
    # This adapter test rehashes metadata only; five checkpoint payloads remain on host.
    for name, digest in audit.DEVELOPMENT_SHA256.items():
        assert audit.digest(evidence / name) == digest
    monkeypatch.setattr(audit, "verify_completed_pins", lambda root: None)
    admission = audit.terminal_evaluation(evidence)
    assert admission["status"] == "development_complete_independent_audit_pending"
    receipt = admission["development_receipt"]
    done = audit.read(evidence / audit.EVALUATION / "development/DONE.json")
    development = evidence / audit.EVALUATION / "development"
    for key, filename in {
        "paired_rows_sha256": "paired-rows.jsonl",
        "paired_summary_sha256": "paired-summary.json",
        "selection_sha256": "selection.json",
        "verdict_sha256": done["verdict"],
    }.items():
        assert done[key] == audit.digest(development / filename)
    assert done["paired_cases_sha256"] == audit.digest(
        evidence / "campaign-v13/development/paired-cases.json"
    )
    assert (
        done["raw_rows"] == len(decode.jsonl(development / "paired-rows.jsonl")) == 3840
    )
    products = receipt["development_acceptance"]["selection_products_sha256"]
    assert set(products) == {str(step) for step in audit.STEPS}
    for step in audit.STEPS:
        stem = f"selection-step-{step:05d}"
        assert products[str(step)] == {
            "rows": audit.digest(development / f"{stem}.jsonl"),
            "summary": audit.digest(development / f"{stem}.summary.json"),
        }
        assert len(decode.jsonl(development / f"{stem}.jsonl")) == 512
    preflight = audit.read(
        evidence / "expanded-facts-evaluation-v1-preflight-client-receipt.json"
    )
    assert receipt["verified_training"] == preflight["verified_training"]
    current = {
        key: receipt[key]
        for key in (
            "evaluation_source_manifest_sha256",
            "training_source_manifest_sha256",
            "production_source_manifest_sha256",
            "evaluator_sha256",
        )
    }
    current.update(
        completed_training=receipt["verified_training"],
        returned_provenance=receipt["verified_training"][
            "evaluator_training_provenance"
        ],
        training_preparation=audit.read(
            evidence / audit.TRAIN / "prepare/independent-audit.json"
        ),
    )
    assert (
        audit.bind_completed_supervisor_validation(admission, current)[
            "development_supervisor_sha256"
        ]
        == admission["development_receipt_sha256"]
    )
