from __future__ import annotations
import ast
import importlib.util
import copy
import json
from pathlib import Path
from typing import Any
import pytest

SCRIPT=Path(__file__).with_name("validate_expanded_facts_development_v1.py")


def wrapper_fixture(value: Any, paths: dict[str, Path]) -> None:
    folder = paths["evidence"] / "completed-expanded-facts-cpu-audit-run-v1"
    write(folder / "DONE.json", {"tasks": ["tokenizer-checkpoints", "decode"], "exit_code": 0, "finished": 30})
    for index, task in enumerate(("tokenizer-checkpoints", "decode")):
        write(folder / f"{task}-exit.json", {"pid": 10 + index, "exit_code": 0, "started": 10 + index * 5, "finished": 14 + index * 5})


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "record_order_validator_v2_tested", SCRIPT
    )
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def selection_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path], dict[str, Any]]:
    value = module()
    paths = value._paths(tmp_path)
    checkpoint_hashes, candidates = ({}, [])
    parent_rows = [
        {
            "case": f"question-{index:03d}",
            "bucket": 128,
            "gold": "yes",
            "counterfactual_gold": "no",
            "source_tokens": 150,
            "target_prefix_tokens": 128,
            "suffix_tokens": 15,
        }
        for index in range(512)
    ]
    parent_path = paths["parent"] / "development/selection-step-00000.jsonl"
    parent_path.parent.mkdir(parents=True, exist_ok=True)
    parent_path.write_text("".join((json.dumps(row) + "\n" for row in parent_rows)))
    for index, step in enumerate(value.STEPS):
        stem = f"selection-step-{step:05d}"
        correct_count = 300 + index
        rows = [
            {
                **row,
                "arm": "mapped",
                "answer": "yes" if number < correct_count else "no",
                "terminated": True,
                "correct": number < correct_count,
                "gold_first_token_nll": float(5 - index),
            }
            for number, row in enumerate(parent_rows)
        ]
        rows_path = paths["evaluation"] / "development" / f"{stem}.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text("".join((json.dumps(row) + "\n" for row in rows)))
        arm = {
            "count": 512,
            "correct": correct_count,
            "accuracy": correct_count / 512,
            "mean_gold_first_token_nll": float(5 - index),
        }
        write(
            paths["evaluation"] / "development" / f"{stem}.summary.json",
            {
                "validation_errors": [],
                "arms": {"mapped": arm},
                "by_arm": {"mapped": arm},
            },
        )
        digest = f"{index + 1:064x}"
        checkpoint_hashes[f"step-{step:05d}.pt"] = digest
        candidates.append(
            {
                "step": step,
                "checkpoint": f"/remote/step-{step:05d}.pt",
                "checkpoint_sha256": digest,
                "accuracy": correct_count / 512,
                "mean_gold_first_token_nll": float(5 - index),
                "validation_errors": [],
            }
        )
    write(
        paths["selection"],
        {
            "rule": "highest development exact-answer accuracy, then lower first-token NLL, then earliest step",
            **candidates[-1],
            "candidates": candidates,
        },
    )
    return (value, paths, {"checkpoint_sha256": checkpoint_hashes})


def valid_metrics() -> dict[str, Any]:
    return {
        "ce": 1.2,
        "mse": 0.4,
        "hinge": 0.3,
        "loss": 1.2 + 0.05 * 0.4 + 0.1 * 0.3,
        "mean_margin": 0.8,
        "minimum_margin": -0.2,
        "gradient_norm": 0.9,
        "contexts": 4,
        "questions": 32,
        "supervised_tokens": 64,
        "eligible_questions": 32,
        "target_forwards": 32,
        "total_negatives": 64,
        "min_negatives": 2,
        "max_negatives": 2,
        "active_questions": 4,
        "hardest_color_margin": 1.0,
        "hardest_color_margin_weight": 0.1,
        "mse_weight": 0.05,
        "equal_context_weight": 0.25,
    }


def test_selection_recomputes_all_2560_rows(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    selection, products = value._validate_selection(paths, done)
    assert selection["step"] == 512 and len(products) == 10


def test_selection_rejects_correctness_tamper(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    path = paths["evaluation"] / "development/selection-step-00256.jsonl"
    rows = value.jsonl(path)
    rows[0]["correct"] = not rows[0]["correct"]
    path.write_text("".join((json.dumps(row) + "\n" for row in rows)))
    with pytest.raises(ValueError, match="selection correctness differs"):
        value._validate_selection(paths, done)


def test_objective_metrics_reconstruct_loss() -> None:
    module()._validate_objective_metrics(valid_metrics(), "bad objective")


def test_objective_metrics_reject_loss_or_margin_tamper() -> None:
    value = module()
    metrics = valid_metrics()
    metrics["loss"] += 0.01
    with pytest.raises(ValueError, match="bad objective"):
        value._validate_objective_metrics(metrics, "bad objective")
    metrics = valid_metrics()
    metrics["hardest_color_margin_weight"] = 0.2
    with pytest.raises(ValueError, match="bad objective"):
        value._validate_objective_metrics(metrics, "bad objective")


@pytest.mark.parametrize(
    ("field", "value"),
    [("hinge", -0.1), ("gradient_norm", 0.0), ("minimum_margin", 0.9)],
)
def test_objective_metrics_reject_impossible_telemetry(
    field: str, value: float
) -> None:
    validator = module()
    metrics = valid_metrics()
    metrics[field] = value
    if field == "hinge":
        metrics["loss"] = metrics["ce"] + 0.05 * metrics["mse"] + 0.1 * metrics["hinge"]
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")


def test_objective_metrics_require_active_hinge_consistency() -> None:
    validator = module()
    metrics = valid_metrics()
    metrics["active_questions"] = 0
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")
    metrics = valid_metrics()
    metrics["hinge"] = 0.0
    metrics["loss"] = metrics["ce"] + 0.05 * metrics["mse"]
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")


def test_scope_distinguishes_unadapted_and_adapted_selection() -> None:
    value = module()
    coverage = [
        {"step": 1, "assigned_length": 1024},
        {"step": 2, "assigned_length": 8192},
    ]
    assert value._selection_scope(0, coverage)[:2] == (False, [])
    assert value._selection_scope(2, coverage)[:2] == (True, [1024, 8192])


@pytest.mark.parametrize("count", [0, 1, 78, 80])
def test_exact_79_gates_required(count):
    with pytest.raises(ValueError, match="gates"):
        module()._require_complete_gates(
            {str(index): True for index in range(count)}, "gates"
        )


def test_integer_gate_truth_claims_are_rejected():
    value = module()
    gates = {str(index): True for index in range(79)}
    value._require_complete_gates(gates, "gates")
    with pytest.raises(ValueError, match="gates"):
        value._require_complete_gates({**gates, "0": 1}, "gates")


def historical_rows():
    value = module()
    root = value.DEFAULT_EVIDENCE
    cases = value.read(root / "campaign-v13/development/paired-cases.json")
    stage = root / "neighbor-margin-evaluation-v1/development"
    rows = value.jsonl(stage / "paired-rows.jsonl")
    value.contract.CHECKPOINT = value.read(stage / "selection.json")[
        "checkpoint_sha256"
    ]
    return (value, cases, rows, stage)


def test_unchanged_scientific_contract_recomputes_historical_3840_rows_and_79_gates():
    value, cases, rows, stage = historical_rows()
    indexed = value.contract.check_rows(rows, cases, stage="development", controls=True)
    metrics = value.legacy._metrics(rows, cases, indexed, bootstrap=False)
    value.legacy._require_summary(
        value.read(stage / "paired-summary.json"),
        metrics,
        rows,
        cases,
        indexed,
        label="historical regression",
    )
    gates = value.legacy._acceptance_gates(
        metrics, rows, cases, indexed, development_policy=True
    )
    value._require_complete_gates(gates, "gates")
    assert gates == value.read(stage / "REJECTED.json")["acceptance_gates"]


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "checkpoint", "timing", "nonfinite"]
)
def test_unchanged_row_contract_still_rejects_historical_corruption(mutation):
    value, cases, rows, _ = historical_rows()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "checkpoint":
        rows[0]["checkpoint_sha256"] = "0" * 64
    elif mutation == "timing":
        rows[0]["timing_mode"] = "decode_only"
    else:
        rows[0]["total_first_logit_ms"] = float("nan")
    with pytest.raises(ValueError):
        value.contract.check_rows(rows, cases, stage="development", controls=True)


def cpu_source_fixture(tmp_path):
    value = module()
    paths = value._paths(tmp_path)
    source_version = "completed-expanded-facts-audit-src-v1"
    local = tmp_path / "synthetic-cpu-source"
    local.mkdir()
    for name in value.CPU_SOURCE_SHA256:
        (local / name).write_text("# synthetic source binding fixture\n")
    value.HERE = local
    files = {
        name: value.sha(local / name)
        for name in (
            "run_completed_expanded_facts_audits_v1.py",
            "run_completed_expanded_facts_decode_audit_v1.py",
        )
    }
    manifest = tmp_path / source_version / "deployment-manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {"version": source_version, "files": files}, indent=2, sort_keys=True
        )
        + "\n"
    )
    value.CPU_SOURCE_SHA256 = files
    value.CPU_SOURCE_MANIFEST_SHA256 = value.sha(manifest)
    write(paths["development_supervisor"], {"synthetic": "source-binding-unit-test"})
    binding = {
        "source_version": source_version,
        "source_manifest_sha256": value.sha(manifest),
        "audit_source_sha256": files,
    }
    reservations = {}
    for name, schema in (
        ("completed-cpu-audits", "scale72-expanded-facts-cpu-audit-attempt/v1"),
        (
            "generated-token-decode-audit",
            "scale72-expanded-facts-decode-audit-attempt/v1",
        ),
    ):
        path = paths["evaluation"] / "audits-v1" / f"{name}-RESERVED.json"
        write(
            path,
            {
                "schema_version": schema,
                "status": "reserved",
                "campaign": value.EVALUATION,
                "cpu_only": True,
                "pid": 1,
                "lock_inode": 2,
                "started": 1.0,
                **binding,
                "development_supervisor_sha256": value.sha(
                    paths["development_supervisor"]
                ),
            },
        )
        reservations[name] = value.sha(path)
    products = {
        name: {
            **binding,
            "attempt_reservation_sha256": reservations[
                "generated-token-decode-audit"
                if name == "decode_audit"
                else "completed-cpu-audits"
            ],
        }
        for name in (
            "tokenizer_audit",
            "checkpoint_audit",
            "completed_audits",
            "decode_audit",
        )
    }
    wrapper_fixture(value, paths)
    return (value, paths, products)


def test_cpu_attempt_source_and_reservation_bindings(tmp_path):
    value, paths, products = cpu_source_fixture(tmp_path)
    hashes = value._validate_cpu_attempts(paths, products)
    assert len(hashes) == 6
    products["checkpoint_audit"]["source_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source/attempt binding"):
        value._validate_cpu_attempts(paths, products)


@pytest.mark.parametrize(
    "name", ["completed-cpu-audits", "generated-token-decode-audit"]
)
def test_cpu_failed_attempt_cannot_be_admitted(tmp_path, name):
    value, paths, products = cpu_source_fixture(tmp_path)
    write(paths["evaluation"] / "audits-v1" / f"{name}-FAILED.json", {"failed": True})
    with pytest.raises(ValueError, match="reservation differs"):
        value._validate_cpu_attempts(paths, products)


def test_cpu_audit_refuses_any_final_attempt_without_reading_it(tmp_path):
    value, paths, products = cpu_source_fixture(tmp_path)
    path = paths["evidence"] / f"{value.EVALUATION}-final-launch-reserved.json"
    path.write_text("not JSON; the validator must only inspect existence")
    with pytest.raises(ValueError, match="refuses final artifacts"):
        value._validate_cpu_attempts(paths, products)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("wrong_answer_suffix_boundary_checked", False),
        ("production_teacher_forcing_supervision_checked", 1),
        ("production_teacher_forcing_answer_eos_pairs_checked", 511),
        ("production_teacher_forcing_answer_eos_pairs_checked", 512.0),
        ("production_teacher_forcing_packer_sha256", "0" * 64),
    ],
)
def test_tokenizer_requires_both_answer_eos_pairs_from_frozen_packer(field, bad):
    value = module()
    tokenizer = {
        "wrong_answer_suffix_boundary_checked": True,
        "production_teacher_forcing_supervision_checked": True,
        "production_teacher_forcing_answer_eos_pairs_checked": 512,
        "production_teacher_forcing_packer_sha256": value.read(
            SCRIPT.with_name("deployment-manifest-v10.json")
        )["files"][
            "research/router/research/real_kv_transfer/cross_family_training.py"
        ],
    }
    value._validate_teacher_forcing_audit(tokenizer)
    tokenizer[field] = bad
    with pytest.raises(ValueError, match="teacher-forcing audit differs"):
        value._validate_teacher_forcing_audit(tokenizer)


@pytest.mark.parametrize("accepted", [False, True])
def test_terminal_selector_products_bind_all_ten_hashes(tmp_path, accepted):
    value = module()
    receipt_path = tmp_path / "terminal.json"
    field = "development_acceptance" if accepted else "development_rejection"
    artifacts = {
        f"selection-step-{step:05d}{suffix}": f"{index + kind:064x}"
        for index, step in enumerate(value.STEPS, start=1)
        for suffix, kind in ((".jsonl", 0), (".summary.json", 10))
    }
    expected = {
        str(step): {
            "rows": artifacts[f"selection-step-{step:05d}.jsonl"],
            "summary": artifacts[f"selection-step-{step:05d}.summary.json"],
        }
        for step in value.STEPS
    }
    receipt = {field: {"selection_products_sha256": expected}}
    decode_products = {
        "terminal_selection_products_sha256": expected,
        "selector_provenance_caveat": value.SELECTOR_PROVENANCE_CAVEAT,
    }
    value._validate_selector_decode_provenance(decode_products, artifacts)
    write(receipt_path, receipt)
    paths = {"development_supervisor": receipt_path}
    value._validate_terminal_selection_products(paths, artifacts, accepted)
    for product in ("rows", "summary"):
        damaged = copy.deepcopy(receipt)
        damaged[field]["selection_products_sha256"]["256"][product] = "0" * 64
        write(receipt_path, damaged)
        with pytest.raises(ValueError, match="terminal supervisor selection"):
            value._validate_terminal_selection_products(paths, artifacts, accepted)
        corrupted_decode = {
            **decode_products,
            "terminal_selection_products_sha256": damaged[field][
                "selection_products_sha256"
            ],
        }
        with pytest.raises(ValueError, match="selector decode terminal provenance"):
            value._validate_selector_decode_provenance(corrupted_decode, artifacts)
    decode_products.pop("selector_provenance_caveat")
    with pytest.raises(ValueError, match="selector decode terminal provenance"):
        value._validate_selector_decode_provenance(decode_products, artifacts)
    write(receipt_path, {})
    with pytest.raises(ValueError, match="terminal supervisor selection"):
        value._validate_terminal_selection_products(paths, artifacts, accepted)


def metadata_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path]]:
    """Synthetic expanded metadata only; no private-array files are created."""
    value = module()
    paths = value._paths(tmp_path)
    for name in ("registry_reservation", "prepare_reservation", "audit_reservation"):
        write(paths[name], {"fixture": name})
    policy = value.read(paths["candidate_policy"])
    for name, original in (("immediate_config", "hardest-record-color-v1/config.json"),
                           ("immediate_audit", "hardest-record-color-evaluation-v1/independent-development-validation.json"),
                           ("immediate_provenance", "hardest-record-color-evaluation-v1/provenance.json")):
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        paths[name].write_bytes((value.DEFAULT_EVIDENCE / original).read_bytes())
    def h(label: Any) -> str:
        return value.hash_json(label)
    disclosures = {"final_identities_covered_by_test_superset": True, "held_out_text_materialized_by_json_parser": True,
        "held_out_text_fields_inspected": False, "held_out_identities_used_only_for_exclusion": True,
        "held_out_based_ranking": False, "training_on_held_out_examples": False, "final_data_bytes_read": False,
        "final_file_bytes_read": 0, "model_inference_performed": False, "model_outcomes_accessed": False,
        "private_payloads_exported": False, "held_out_development_file_bytes_read_for_exclusion": 200,
        "held_out_test_file_bytes_read_for_exclusion": 400}
    ledger = {f"campaign-v10/data/{split}.json": {"sha256": h(split), "file_bytes": size, "read_passes": 2,
        "bytes_read": size * 2} for split, size in (("dev", 100), ("test", 200))}
    registry = {"status": "complete", "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
        "registry_identities": 1428, "current_identities": 424, "historical_identities": 1004,
        "historical_current_overlap": 0, "reservation_sha256": value.sha(paths["registry_reservation"]),
        "script_sha256": policy["source_files_sha256"]["build_training_identity_registry_v1.py"],
        "registry_sha256": h("registry"), **disclosures, "input_artifacts": ledger,
        "final_file_rehashed": False, "registry_must_remain_on_original_host": True,
        "prefixes_answers_tokens_or_raw_ids_emitted": False}
    write(paths["registry_done"], registry)
    private = {key: h(key) for key in value.ARTIFACT_FIELDS}
    private.update(registry_sha256=registry["registry_sha256"], registry_done_sha256=value.sha(paths["registry_done"]))
    augmentation = {"schema_version": "scale72-record-order-augmentation-audit/v1", "cpu_only": True,
        "augmentation_seed": 202610052, "updates": 512, "total_contexts": 2048, "questions": 16384,
        "supervised_tokens": 32768, "unique_base_ids": 512, "unique_factual_identities": 1024,
        "records_per_context": 8, "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True, "source_target_token_geometry_preserved": True,
        "record_order_augmentations_sha256": private["record_order_augmentations_sha256"],
        "development_or_final_text_used": False, "captures_persisted": False,
        "permutation_draws": {"min": 1, "max": 9}, "augmentation_records_sha256": h("augmentation-records")}
    negative = {"schema_version": "scale72-hardest-record-color-negative-audit/v1", "cpu_only": True,
        "total_contexts": 2048, "updates": 512,
        "context_counts": {name: 512 for name in value.AUGMENTATION_POLICY["context_order"]},
        "eligible_questions": 16384, "min_eligible_per_context": 8, "max_eligible_per_context": 8,
        "contexts_without_eligible_questions": 0, "distinct_string_token_collisions": 0,
        "hardest_color_negatives_sha256": private["hardest_color_negatives_sha256"], "development_or_final_text_used": False,
        "total_negatives": 32768, "min_negatives": 2, "max_negatives": 2, "negative_records_sha256": h("negative-records")}
    write(paths["augmentation_audit"], augmentation)
    write(paths["hardest_color_negative_audit"], negative)
    private.update(record_order_augmentation_audit_sha256=value.sha(paths["augmentation_audit"]),
                   hardest_color_negative_audit_sha256=value.sha(paths["hardest_color_negative_audit"]))
    evidence = policy["input_sha256"]
    order = {"assignment_seed": 202610062, "order_seed": 202610063,
             "base_to_length_assignment_sha256": h("assignment"), "update_order_sha256": h("order")}
    config = {**value.read(paths["immediate_config"]), "schema_version": value.TRAIN_SCHEMA,
        "candidate": value.CANDIDATE, "updates": 512, "checkpoint_steps": list(value.STEPS),
        "policy_path": f"{value.REMOTE_ROOT}/expanded-facts-src-v1/policy.json", "policy_sha256": value.POLICY_SHA256,
        "generation_seed": 202610061, **order, **private,
        **{key: value.COUNTS[key] for key in ("retained_bases", "added_bases", "unique_base_ids", "unique_factual_identities", "assigned_length_counts")},
        "predecessor_config_sha256": evidence["hardest-record-color-v1/config.json"],
        "predecessor_train_done_sha256": evidence["hardest-record-color-v1/train/DONE.json"],
        "retained_schedule_sha256": evidence["hardest-record-color-v1/prepare/schedule.json"],
        "retained_augmentations_sha256": evidence["hardest-record-color-v1/prepare/record-order-augmentations.json"],
        "retained_negatives_sha256": evidence["hardest-record-color-v1/prepare/hardest-color-negatives.json"]}
    write(paths["config"], config)
    common = {**value.COUNTS, **private, **order, "config_sha256": value.sha(paths["config"]),
        "policy_sha256": value.POLICY_SHA256, "source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "validation_passed": True, "cpu_only": True, "cuda_initialized": False, "retained_prefix_unchanged": True,
        "final_data_bytes_read": False, "private_payloads_exported": False, "model_parameters_loaded": False}
    prepared = {**common, "schema_version": value.TRAIN_SCHEMA, "phase": "prepare", "status": "complete",
        "preparer_sha256": value.PREPARER_SHA256, "reservation_sha256": value.sha(paths["prepare_reservation"]),
        "generation": policy["generation"], "held_out_example_files_read_by_preparer": False, "captures_persisted": False}
    write(paths["prepare"], prepared)
    independent = {**common, **disclosures, "registry_input_artifacts": ledger,
        "schema_version": "scale72-expanded-facts-preparation-audit/v1", "candidate": value.CANDIDATE,
        "prepare_done_sha256": value.sha(paths["prepare"]), "auditor_sha256": value.PREPARATION_AUDITOR_SHA256,
        "reservation_sha256": value.sha(paths["audit_reservation"]), "registry_projection_independently_reconstructed": True,
        "additions_independently_regenerated": True, "schedule_independently_reconstructed": True,
        "all_context_boundaries_checked": True, "production_answer_eos_packing_checked": True,
        "nongold_candidate_sets_independently_reconstructed": True, "distinct_string_token_collisions": 0,
        "checkpoint_payloads_loaded": False, "normalized_config_comparison_passed": True,
        "predecessor_input_sha256": evidence, "eligible_questions": 16384, "total_negatives": 32768,
        "minimum_negatives": 2, "maximum_negatives": 2}
    write(paths["prepare_audit"], independent)
    events, coverage = [], []
    for step in range(1, 513):
        length = value.LENGTHS[(step - 1) % 4]
        tokens = length + (7 if step in (8, 12) else 0)
        ids = [h([step, context]) for context in range(4)]
        row = {"step": step, "base_id_sha256": h(["base", step]), "case_id_sha256": ids[0],
            "counterfactual_case_id_sha256": ids[1], "context_id_sha256": ids, "assigned_length": length,
            "context_source_tokens": [tokens + 1] * 4, "context_target_tokens": [tokens] * 4,
            "source_tokens": tokens + 1, "counterfactual_source_tokens": tokens + 1,
            "target_tokens": tokens, "counterfactual_target_tokens": tokens, "augmentation_record_sha256": h(["augmentation", step]),
            "metrics": valid_metrics(), "cuda_peak_memory": {str(i): {"allocated_bytes": 1, "reserved_bytes": 2} for i in range(4)}}
        events.append(row)
        coverage.append({"step": step, "base_id_sha256": row["base_id_sha256"], "assigned_length": length,
                         "contexts": 4, "questions": 32, "supervised_tokens": 64})
    paths["events"].parent.mkdir(parents=True)
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    write(paths["coverage"], coverage)
    frozen = {name: h(name) for name in ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")}
    reports = [{"step": step, "all_floating_state_finite": True, "frozen_state_bit_identical": True,
        "frozen_state_sha256": frozen, "trainable_state_sha256": {name: h([step, name]) for name in ("down", "up")}}
        for step in value.STEPS]
    proof = {"schema_version": value.TRAIN_SCHEMA, "checkpoint_steps": list(value.STEPS), "frozen_fields": list(frozen),
        "all_floating_state_finite": True, "frozen_state_bit_identical_all_checkpoints": True,
        "cross_run_bit_identity_required": False, "reports": reports}
    write(paths["proof"], proof)
    numerical = {"torch_num_threads": 8, "torch_seed": config["seed"], "python_random_seed": config["seed"],
        "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False, "cuda_visible_devices": "0,1,2,3"}
    placement = {"source_input_device": "cuda:0", "mapper_devices": ["cuda:0"], "hf_device_map": {
        **{f"model.layers.{i}": device for i, device in enumerate([1] * 27 + [2] * 27 + [3] * 26)},
        "model.embed_tokens": 1, "model.norm": 3, "lm_head": 3}}
    write(paths["models"], {"source_frozen": True, "target_frozen": True, "placement": placement, "numerical_policy": numerical})
    write(paths["policy"], {"schema_version": "scale72-mapper-training-policy/v1", "stage": "train",
        "config_sha256": value.sha(paths["config"]), **config["mapper_training_policy"]})
    smoke = {**events[7], "schema_version": value.TRAIN_SCHEMA, "phase": "smoke", "hard_gate_passed": True,
        "scratch_runtime_only": True, "state_reused_by_train": False, "residual_state_changed": True,
        "parent_checkpoint_sha256": value.PARENT_CHECKPOINT_SHA256, "config_sha256": value.sha(paths["config"]),
        "policy_sha256": value.POLICY_SHA256, "preparation_audit_sha256": value.sha(paths["prepare_audit"]),
        "no_capture_files_written": True, "development_or_final_evaluated": False, "selected_update": 8,
        "selection_rule": "largest_8k_max_target_tokens_then_earliest_update", "placement": placement,
        "numerical_policy": numerical, "state_before": reports[0], "state_after": reports[1]}
    smoke.pop("step")
    write(paths["smoke_result"], smoke)
    write(paths["smoke"], {"hard_gate_passed": True, "result_sha256": value.sha(paths["smoke_result"]),
        "fresh_checkpoint_load_required_for_train": True})
    value.CHECKPOINT_SHA256 = {f"step-{step:05d}.pt": h(["checkpoint", step]) for step in value.STEPS}
    done = {"schema_version": value.TRAIN_SCHEMA, "updates": 512, "contexts_per_update": 4, "questions_per_update": 32,
        "supervised_tokens_per_update": 64, "unique_training_bases": 512, "total_contexts": 2048,
        "total_questions": 16384, "total_supervised_tokens": 32768, "development_or_final_evaluated": False,
        "captures_persisted": False, "adaptive_candidate": True, "causal_diversity_claim": False,
        "fresh_parent_checkpoint_loaded_after_smoke": True, "config_sha256": value.sha(paths["config"]),
        "policy_sha256": value.POLICY_SHA256, "preparation_audit_sha256": value.sha(paths["prepare_audit"]),
        "checkpoint_sha256": value.CHECKPOINT_SHA256,
        **{key: config[key] for key in value.ARTIFACT_FIELDS if key != "additions_sha256"},
        **{field: value.sha(paths[key]) for field, key in (("events_sha256", "events"), ("coverage_sha256", "coverage"),
            ("state_proof_sha256", "proof"), ("models_sha256", "models"), ("training_policy_sha256", "policy"), ("smoke_done_sha256", "smoke"))}}
    write(paths["train"], done)
    value.CONFIG_SHA256, value.TRAIN_DONE_SHA256 = value.sha(paths["config"]), value.sha(paths["train"])
    stages = []
    terminal_names = dict(zip(value.PHASES, ("registry_done", "prepare", "prepare_audit", "smoke", "train"), strict=True))
    for i, phase in enumerate(value.PHASES):
        row = {"stage": phase, "worker_pid": 100 + i, "exit_code": 0, "started": 10 + i * 2, "finished": 11 + i * 2,
               "terminal_sha256": value.sha(paths[terminal_names[phase]]), "admission": {"cpu_only": True} if i < 3 else {
                   "time": 9 + i * 2, "gpus": [[str(device), f"GPU-{device}", "80000"] for device in range(8)],
                   "compute_processes": "100, GPU-7, protected\n"}}
        stages.append(row)
        write(tmp_path / f"{value.CANDIDATE}-{phase}-exit.json", row)
    write(tmp_path / f"{value.CANDIDATE}-supervisor.json", {"candidate": value.CANDIDATE,
        "source_version": "expanded-facts-src-v1", "source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "policy_sha256": value.POLICY_SHA256, "status": "training_complete_evaluation_pending", "stage": "complete",
        "development_or_final_evaluated": False, "started": 9, "finished": 21, "completed": stages,
        "preparation": {"prepare_done_sha256": value.sha(paths["prepare"]), "independent_audit_sha256": value.sha(paths["prepare_audit"]),
                        "config_sha256": value.sha(paths["config"])}})
    return value, paths


def test_expanded_metadata_admission_never_opens_private_arrays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value, paths = metadata_fixture(tmp_path)
    forbidden = {"schedule.json", "additions.json", "record-order-augmentations.json", "hardest-color-negatives.json", "registry.json", "final.json"}
    original = value.read

    def public_only(path: Path) -> Any:
        assert path.name not in forbidden
        return original(path)

    monkeypatch.setattr(value, "read", public_only)
    config, done = value._validate_training(paths)
    assert config["updates"] == done["updates"] == 512
    assert done["total_questions"] == 16384
    proof = value._expected_augmentation_validation(paths)
    assert proof["training_identity_rows"] == 512 and proof["smoke_selected_update"] == 8
    products = [{"expanded_training_preparation_validation": copy.deepcopy(proof)} for _ in range(4)]
    value._validate_augmentation_rehash(paths, products)
    for name in forbidden:
        assert not (paths["candidate"] / "prepare" / name).exists()


@pytest.mark.parametrize("field,replacement", [("updates", 128), ("lr", .001), ("rank", 32),
                                               ("new_key", True), ("retained_bases", 128.0)])
def test_exact_config_delta_refuses_unrelated_or_typed_changes(tmp_path: Path, field: str, replacement: Any) -> None:
    value, paths = metadata_fixture(tmp_path)
    config = value.read(paths["config"])
    config[field] = replacement
    write(paths["config"], config)
    for name in ("prepare", "prepare_audit"):
        record = value.read(paths[name])
        record["config_sha256"] = value.sha(paths["config"])
        if name == "prepare_audit":
            record["prepare_done_sha256"] = value.sha(paths["prepare"])
        write(paths[name], record)
    with pytest.raises(ValueError, match="config differs"):
        value._validate_candidate_preparation(paths)


@pytest.mark.parametrize("field,bad", [("private_arrays_transferred", True), ("total_questions", 4096),
    ("retained_prefix_unchanged", 1), ("training_identities_sha256", "0" * 64), ("registry_identities", 1004),
    ("smoke_selected_update", 4), ("registry_test_bytes_read_for_exclusion", 0),
    ("held_out_text_materialized_by_json_parser", False), ("final_data_bytes_read", True)])
def test_rehash_proof_recomputed_for_every_cpu_output(tmp_path: Path, field: str, bad: Any) -> None:
    value, paths = metadata_fixture(tmp_path)
    proof = value._expected_augmentation_validation(paths)
    products = [{"expanded_training_preparation_validation": copy.deepcopy(proof)} for _ in range(4)]
    for index in range(4):
        damaged = copy.deepcopy(products)
        damaged[index]["expanded_training_preparation_validation"][field] = bad
        with pytest.raises(ValueError, match="rehash differs"):
            value._validate_augmentation_rehash(paths, damaged)


@pytest.mark.parametrize("mutation", ["partial", "duplicate", "bool_step", "raw_id", "wrong_smoke", "later_tie", "old_tokens_field"])
def test_512_training_and_smoke_mutations_refused(tmp_path: Path, mutation: str) -> None:
    value, paths = metadata_fixture(tmp_path)
    events = value.jsonl(paths["events"])
    if mutation == "partial":
        events.pop()
    elif mutation == "duplicate":
        events[-1] = events[-2]
    elif mutation == "bool_step":
        events[0]["step"] = True
    elif mutation == "raw_id":
        events[0]["case_id"] = "forbidden"
    else:
        smoke = value.read(paths["smoke_result"])
        if mutation == "old_tokens_field":
            smoke["actual_target_tokens"] = smoke.pop("target_tokens")
        else:
            smoke["selected_update"] = 4 if mutation == "wrong_smoke" else 12
        write(paths["smoke_result"], smoke)
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    with pytest.raises(ValueError):
        value._validate_training(paths)


@pytest.mark.parametrize("mutation", ["overlap", "finish", "old_stage", "memory", "busy", "bool_exit"])
def test_single_five_stage_terminal_receipts_are_strict(tmp_path: Path, mutation: str) -> None:
    value, paths = metadata_fixture(tmp_path)
    value._training_receipt_hashes(paths)
    path = tmp_path / f"{value.CANDIDATE}-supervisor.json"
    record = value.read(path)
    row = record["completed"][-1]
    if mutation == "overlap":
        row["started"] = 11
    elif mutation == "finish":
        record["finished"] = 18
    elif mutation == "old_stage":
        record["completed"][2]["stage"] = "independent_preparation"
    elif mutation == "memory":
        row["admission"]["gpus"][0][2] = "73999"
    elif mutation == "busy":
        row["admission"]["compute_processes"] = "44, GPU-0, wrong-job\n"
    else:
        row["exit_code"] = False
    write(tmp_path / f"{value.CANDIDATE}-train-exit.json", row)
    write(path, record)
    with pytest.raises(ValueError):
        value._training_receipt_hashes(paths)


def test_unresolved_pins_refuse_before_artifact_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    monkeypatch.setattr(value, "CONFIG_SHA256", None)
    assert "config" in value.unresolved_pins()
    monkeypatch.setattr(value, "sha", lambda _: pytest.fail("artifact read before completion admission"))
    monkeypatch.setattr(value, "read", lambda _: pytest.fail("artifact read before completion admission"))
    with pytest.raises(ValueError, match="unresolved"):
        value.audit(tmp_path)
    value.ARTIFACT_PINS.pop(next(iter(value.ARTIFACT_PINS)))
    assert "artifact_pin_inventory" in value.unresolved_pins()


def test_actual_completed_training_pins_and_transfer_bindings() -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    assert value.sha(paths["config"]) == value.CONFIG_SHA256
    assert value.sha(paths["train"]) == value.TRAIN_DONE_SHA256
    assert value.read(paths["train"])["checkpoint_sha256"] == value.CHECKPOINT_SHA256
    assert len(value.TRAINING_PROOF_PATHS) == 13
    for relative in value.TRAINING_PROOF_PATHS:
        assert value.sha(value.DEFAULT_EVIDENCE / relative) == value.ARTIFACT_PINS[relative]
    for filename in ("expanded-facts-v1-completed-transfer.json", "expanded-facts-v1-training-aggregates-transfer.json"):
        receipt = value.read(value.DEFAULT_EVIDENCE / filename)
        for relative, digest in receipt["artifact_sha256"].items():
            path = value.DEFAULT_EVIDENCE / relative
            assert value.sha(path) == digest
            assert path.stat().st_size == receipt["artifact_bytes"][relative]
    snapshot = value.read(value.DEFAULT_EVIDENCE / "snapshots/expanded-facts-v1-status-1791280327461351000.json")
    for relative, digest in snapshot["retrieved_sha256"].items():
        assert value.sha(value.DEFAULT_EVIDENCE / relative) == digest
    assert all(value.sha(value.DEFAULT_EVIDENCE / relative) == value.ARTIFACT_PINS[relative]
               for relative in value.RESULT_PATHS[17:])
    assert value.sha(SCRIPT.with_name("evaluate_expanded_facts_v1.py")) == value.EVALUATOR_SHA256
    assert value.sha(SCRIPT.with_name("supervise_expanded_facts_evaluation_v1.py")) == value.EVALUATION_SUPERVISOR_SHA256
    assert value.sha(SCRIPT.with_name("deployment-manifest-expanded-facts-evaluation-v1.json")) == value.EVALUATION_MANIFEST_SHA256
    assert value.sha(SCRIPT.with_name("deployment-manifest-completed-expanded-facts-audits-v1.json")) == value.CPU_SOURCE_MANIFEST_SHA256
    assert all(value.sha(SCRIPT.with_name(name)) == digest for name, digest in value.CPU_SOURCE_SHA256.items())
    assert value.unresolved_pins() == []


def test_actual_development_results_recompute_selection_and_all_79_gates() -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    for relative in value.RESULT_PATHS[:17]:
        assert value.sha(value.DEFAULT_EVIDENCE / relative) == value.ARTIFACT_PINS[relative]
    receipt = value.read(value.DEFAULT_EVIDENCE / "expanded-facts-evaluation-v1-completed-transfer.json")
    snapshot = value.read(value.DEFAULT_EVIDENCE / "snapshots/expanded-facts-evaluation-v1-status-1791320922551245000.json")
    assert len(receipt["artifact_sha256"]) == len(snapshot["retrieved_sha256"]) == 20
    assert receipt["artifact_sha256"] == snapshot["retrieved_sha256"]
    for relative, digest in receipt["artifact_sha256"].items():
        path = value.DEFAULT_EVIDENCE / relative
        assert value.sha(path) == digest
        assert path.stat().st_size == receipt["artifact_bytes"][relative]
    config, training = value._validate_training(paths)
    selection, artifacts = value._validate_selection(paths, training)
    assert selection["step"] == 512 and selection["accuracy"] == 499 / 512
    assert len(artifacts) == 10
    assert value.sha(paths["cases"]) == value.read(paths["parent_audit"])["artifact_sha256"]["paired_cases"]
    cases, rows = value.read(paths["cases"]), value.jsonl(paths["rows"])
    assert len(cases) == 256 and len(rows) == 3840
    value.legacy._require_shared_bases(cases, expected_bases=8, cases_per_base_per_bucket=8, label="development")
    value.contract.CHECKPOINT = selection["checkpoint_sha256"]
    indexed = value.contract.check_rows(rows, cases, stage="development", controls=True)
    metrics = value.legacy._metrics(rows, cases, indexed, bootstrap=False)
    summary = value.read(paths["summary"])
    value.legacy._require_summary(summary, metrics, rows, cases, indexed, label="expanded development")
    gates = value.legacy._acceptance_gates(metrics, rows, cases, indexed,
                                         development_policy=bool(config.get("development_control_policy", True)))
    value._require_complete_gates(gates, "gates")
    assert len(gates) == 79 and all(gates.values())
    verdict_path = paths["evaluation"] / "development/ACCEPTED.json"
    verdict, done = value.read(verdict_path), value.read(paths["development_done"])
    assert not (paths["evaluation"] / "development/REJECTED.json").exists()
    assert verdict["accepted"] is True and verdict["acceptance_gates"] == gates
    assert verdict["selection"] == selection and verdict["paired_gates"] == summary["gates"]
    assert verdict["failed_gates"] == [] and verdict["final_has_not_run"] is True
    assert done["accepted"] is True and type(done["exit_code"]) is int and done["exit_code"] == 0
    assert done["raw_rows"] == 3840 and done["verdict"] == "ACCEPTED.json"
    assert done["verdict_sha256"] == value.sha(verdict_path)
    for field, path in (("selection_sha256", paths["selection"]), ("paired_cases_sha256", paths["cases"]),
                        ("paired_rows_sha256", paths["rows"]), ("paired_summary_sha256", paths["summary"])):
        assert done[field] == value.sha(path)
    value._validate_evaluation_provenance(paths, selection, training, True)
    value._validate_terminal_selection_products(paths, artifacts, True)
    assert [metrics["per_bucket"][str(length)]["arms"]["sparse"]["correct"] for length in value.LENGTHS] == [64, 63, 62, 61]
    assert metrics["arms"]["sparse"]["correct"] == metrics["arms"]["dense"]["correct"] == 250
    assert metrics["arms"]["native"]["correct"] == 254
    assert metrics["arms"]["source_zero"]["correct"] == metrics["arms"]["target_zero"]["correct"] == 0
    changed = [row for row in rows if row["arm"] == "wrong_source" and row["counterfactual_answer_changed"]]
    assert len(changed) == 64 and all(row["counterfactual_correct"] and not row["correct"] for row in changed)


def test_actual_cpu_proofs_reproduce_complete_canonical_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    evidence = value.DEFAULT_EVIDENCE
    receipt = value.read(evidence / "expanded-facts-evaluation-v1-cpu-audits-transfer-v2.json")
    snapshot = value.read(evidence / "snapshots/expanded-facts-cpu-audits-v2-1791321621274697000.json")
    assert len(receipt["artifact_sha256"]) == 15
    assert sorted(receipt["artifact_sha256"]) == snapshot["retrieved_files"]
    for relative, digest in receipt["artifact_sha256"].items():
        path = evidence / relative
        assert value.sha(path) == digest
        assert path.stat().st_size == receipt["artifact_bytes"][relative]
    for field in ("checkpoint_or_tensor_payloads_transferred", "private_training_arrays_transferred",
                  "frozen_dataset_contents_transferred", "final_artifacts_transferred"):
        assert receipt[field] is False
    original_open = Path.open
    forbidden = {"schedule.json", "additions.json", "record-order-augmentations.json",
                 "hardest-color-negatives.json", "registry.json", "final.json"}

    def metadata_only_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name not in forbidden and path.suffix not in {".pt", ".safetensors"}
        assert "final" not in path.parts
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", metadata_only_open)
    canonical = value.read(evidence / value.EVALUATION / "independent-development-validation.json")
    recomputed = value.audit(evidence)
    assert recomputed == canonical
    assert recomputed["protocol_valid"] is True and recomputed["scientific_acceptance_passed"] is True
    assert recomputed["raw_rows"] == 3840 and recomputed["cases"] == 256
    assert len(recomputed["acceptance_gates"]) == 79 and all(recomputed["acceptance_gates"].values())
    assert recomputed["validator_sha256"] == value.sha(SCRIPT)


def test_actual_completed_training_metadata_needs_no_private_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_open = Path.open
    opened: set[str] = set()
    forbidden = {"schedule.json", "additions.json", "record-order-augmentations.json",
                 "hardest-color-negatives.json", "registry.json", "final.json"}

    def metadata_only_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name not in forbidden and path.suffix not in {".pt", ".safetensors"}
        assert "final" not in path.parts
        opened.add(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", metadata_only_open)
    config, done = value._validate_training(paths)
    provenance = value._expected_training_provenance(paths)
    proof = value._expected_augmentation_validation(paths)
    assert config["updates"] == done["updates"] == provenance["training_updates"] == 512
    assert done["total_contexts"] == 2048 and done["total_questions"] == 16384
    assert done["total_supervised_tokens"] == 32768
    assert proof["training_identity_rows"] == 512 and proof["eligible_questions"] == 16384
    assert proof["total_negatives"] == 68960
    assert proof["smoke_selected_update"] == provenance["smoke_selected_update"] == 11
    assert {"events.jsonl", "coverage.json", "models.json", "training-policy.json"} <= opened


def test_scientific_checks_and_call_sites_unchanged() -> None:
    old = ast.parse(SCRIPT.with_name("validate_hardest_record_color_development_v1.py").read_text())
    new = ast.parse(SCRIPT.read_text())
    functions = [{node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)} for tree in (old, new)]
    for name in ("_finite_number", "_decoded_sequence_sha", "_selection_scope", "_validate_selection",
                 "_validate_objective_metrics", "_require_complete_gates", "_validate_teacher_forcing_audit",
                 "_validate_terminal_selection_products", "_validate_selector_decode_provenance"):
        assert ast.dump(functions[0][name]) == ast.dump(functions[1][name]), name
    for method in ("check_rows", "_metrics", "_require_summary", "_acceptance_gates"):
        calls = [[ast.dump(node) for node in ast.walk(mapping["audit"]) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == method] for mapping in functions]
        assert calls[0] == calls[1], method


def test_private_scientific_dependency_tree_does_not_change_other_validator() -> None:
    first, second = module(), module()
    assert first.contract is not second.contract
    before = second.contract.CHECKPOINT
    first.contract.CHECKPOINT = "fixture-only"
    assert second.contract.CHECKPOINT == before


def test_actual_nine_file_local_source_inventory_with_canonical_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    paths = value._paths(tmp_path)
    write(paths["config"], {})
    write(paths["train"], {})
    value.CONFIG_SHA256, value.TRAIN_DONE_SHA256 = value.sha(paths["config"]), value.sha(paths["train"])
    monkeypatch.setattr(value, "_require_resolved_pins", lambda: None)
    monkeypatch.setattr(value, "ARTIFACT_PINS", {})
    directory = tmp_path / "expanded-facts-src-v1"
    directory.mkdir()
    (directory / "deployment-manifest.json").write_bytes(SCRIPT.with_name("deployment-manifest-expanded-facts-v1.json").read_bytes())
    alias = tmp_path / "early-layer-paired-v1/independent-validation.json"
    alias.parent.mkdir()
    alias.write_bytes((value.DEFAULT_EVIDENCE / "early-layer-paired-v1/independent-validation.json").read_bytes())
    for version, files in (
        ("expanded-facts-evaluation-src-v1", ["evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"]),
        ("completed-expanded-facts-audit-src-v1", ["run_completed_expanded_facts_audits_v1.py", "run_completed_expanded_facts_decode_audit_v1.py"]),
    ):
        hashes = {name: value.sha(SCRIPT.with_name(name)) for name in files}
        path = tmp_path / version / "deployment-manifest.json"
        write(path, {"version": version, "files": hashes})
        if version.startswith("completed"):
            value.CPU_SOURCE_MANIFEST_SHA256, value.CPU_SOURCE_SHA256 = value.sha(path), hashes
        else:
            value.EVALUATION_MANIFEST_SHA256 = value.sha(path)
            value.EVALUATOR_SHA256, value.EVALUATION_SUPERVISOR_SHA256 = (hashes[name] for name in files)
    value._validate_sources(paths)
    alias.write_text("{}")
    with pytest.raises(ValueError, match="local source changed"):
        value._validate_sources(paths)
