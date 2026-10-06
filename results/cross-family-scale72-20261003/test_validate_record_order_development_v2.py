from __future__ import annotations

import importlib.util
import ast
import copy
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("validate_record_order_development_v2.py")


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
    checkpoint_hashes, candidates = {}, []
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
    parent_path.write_text("".join(json.dumps(row) + "\n" for row in parent_rows))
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
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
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
    return value, paths, {"checkpoint_sha256": checkpoint_hashes}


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
        "eligible_pairs": 12,
        "active_pairs": 4,
        "neighbor_margin": 1.0,
        "neighbor_margin_weight": 0.1,
        "mse_weight": 0.05,
        "equal_context_weight": 0.25,
    }


def test_selection_recomputes_all_2560_rows(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    selection, products = value._validate_selection(paths, done)
    assert selection["step"] == 128 and len(products) == 10


def test_selection_rejects_correctness_tamper(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    path = paths["evaluation"] / "development/selection-step-00064.jsonl"
    rows = value.jsonl(path)
    rows[0]["correct"] = not rows[0]["correct"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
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
    metrics["neighbor_margin_weight"] = 0.2
    with pytest.raises(ValueError, match="bad objective"):
        value._validate_objective_metrics(metrics, "bad objective")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hinge", -0.1),
        ("gradient_norm", 0.0),
        ("minimum_margin", 0.9),
    ],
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
    metrics["active_pairs"] = 0
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")
    metrics = valid_metrics()
    metrics["hinge"] = 0.0
    metrics["loss"] = metrics["ce"] + 0.05 * metrics["mse"]
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")


def test_negative_summary_requires_nonzero_pairs_and_no_collisions() -> None:
    value = module()
    digest = "1" * 64
    record = {
        "schema_version": "scale72-neighbor-margin-negative-audit/v1",
        "cpu_only": True,
        "total_contexts": 512,
        "updates": 128,
        "context_counts": {
            name: 128 for name in value.AUGMENTATION_POLICY["context_order"]
        },
        "neighbor_negatives_sha256": digest,
        "eligible_pairs": 1024,
        "skipped_first": 512,
        "skipped_same_color": 2560,
        "negative_records_sha256": "a" * 64,
        "min_eligible_per_context": 2,
        "max_eligible_per_context": 7,
        "contexts_without_eligible_pairs": 0,
        "distinct_string_token_collisions": 0,
        "development_or_final_text_used": False,
    }
    value._validate_negative_summary(record, negatives_sha256=digest)
    record["distinct_string_token_collisions"] = 1
    with pytest.raises(ValueError, match="negative summary differs"):
        value._validate_negative_summary(record, negatives_sha256=digest)


def test_negative_summary_rejects_wrong_artifact_hash() -> None:
    value = module()
    record = {
        "schema_version": "scale72-neighbor-margin-negative-audit/v1",
        "cpu_only": True,
        "total_contexts": 512,
        "updates": 128,
        "context_counts": {
            name: 128 for name in value.AUGMENTATION_POLICY["context_order"]
        },
        "neighbor_negatives_sha256": "1" * 64,
        "eligible_pairs": 512,
        "skipped_first": 512,
        "skipped_same_color": 3072,
        "negative_records_sha256": "a" * 64,
        "min_eligible_per_context": 1,
        "max_eligible_per_context": 4,
        "contexts_without_eligible_pairs": 0,
        "distinct_string_token_collisions": 0,
        "development_or_final_text_used": False,
    }
    with pytest.raises(ValueError, match="negative summary differs"):
        value._validate_negative_summary(record, negatives_sha256="2" * 64)


def test_real_predecessor_rejection_is_bound() -> None:
    value = module()
    result = value._validate_predecessor(value._paths(value.DEFAULT_EVIDENCE))
    assert result["audit"] == value.PREDECESSOR_AUDIT_SHA256


def test_predecessor_hash_pin_rejects_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    monkeypatch.setattr(value, "PREDECESSOR_AUDIT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="predecessor rejection differs"):
        value._validate_predecessor(value._paths(value.DEFAULT_EVIDENCE))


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
    return value, cases, rows, stage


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
    source_version = "completed-record-order-audit-src-v2"
    local = tmp_path / "synthetic-cpu-source"
    local.mkdir()
    for name in value.CPU_SOURCE_SHA256:
        (local / name).write_text("# synthetic source binding fixture\n")
    value.HERE = local
    files = {
        name: value.sha(local / name)
        for name in (
            "run_completed_record_order_audits_v2.py",
            "run_completed_record_order_decode_audit_v2.py",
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
        ("completed-cpu-audits", "scale72-record-order-cpu-audit-attempt/v2"),
        (
            "generated-token-decode-audit",
            "scale72-record-order-decode-audit-attempt/v2",
        ),
    ):
        path = paths["evaluation"] / "audits-v2" / f"{name}-RESERVED.json"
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
    return value, paths, products


def test_cpu_attempt_source_and_reservation_bindings(tmp_path):
    value, paths, products = cpu_source_fixture(tmp_path)
    hashes = value._validate_cpu_attempts(paths, products)
    assert len(hashes) == 3
    products["checkpoint_audit"]["source_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source/attempt binding"):
        value._validate_cpu_attempts(paths, products)


@pytest.mark.parametrize(
    "name", ["completed-cpu-audits", "generated-token-decode-audit"]
)
def test_cpu_failed_attempt_cannot_be_admitted(tmp_path, name):
    value, paths, products = cpu_source_fixture(tmp_path)
    write(paths["evaluation"] / "audits-v2" / f"{name}-FAILED.json", {"failed": True})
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


def test_scientific_helpers_are_preserved_verbatim():
    old = ast.parse(
        SCRIPT.with_name("validate_neighbor_margin_development_v3.py").read_text()
    )
    new = ast.parse(SCRIPT.read_text())
    old_nodes = {
        node.name: node for node in old.body if isinstance(node, ast.FunctionDef)
    }
    new_nodes = {
        node.name: node for node in new.body if isinstance(node, ast.FunctionDef)
    }
    for name in (
        "_finite_number",
        "_decoded_sequence_sha",
        "_selection_scope",
        "_validate_parent_data",
        "_validate_selection",
        "_validate_predecessor",
    ):
        assert ast.dump(old_nodes[name]) == ast.dump(new_nodes[name]), name
    for method in ("check_rows", "_metrics", "_require_summary", "_acceptance_gates"):
        calls = []
        for tree in (old_nodes["audit"], new_nodes["audit"]):
            calls.append(
                [
                    ast.dump(node)
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == method
                ]
            )
        assert calls[0] == calls[1], method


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
        damaged[field]["selection_products_sha256"]["64"][product] = "0" * 64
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


def augmentation_fixture(tmp_path):
    value = module()
    paths = value._paths(tmp_path)
    private = {
        "neighbor_negatives_sha256": "a" * 64,
        "record_order_augmentations_sha256": "b" * 64,
    }
    aggregate = {
        "schema_version": "scale72-record-order-augmentation-audit/v1",
        "cpu_only": True,
        "augmentation_seed": 202610052,
        "updates": 128,
        "total_contexts": 512,
        "questions": 4096,
        "supervised_tokens": 8192,
        "unique_base_ids": 128,
        "unique_factual_identities": 256,
        "records_per_context": 8,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True,
        "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "record_order_augmentations_sha256": private[
            "record_order_augmentations_sha256"
        ],
        "development_or_final_text_used": False,
        "captures_persisted": False,
        "permutation_draws": {"min": 1, "max": 40},
        "augmentation_records_sha256": "c" * 64,
    }
    write(paths["augmentation_audit"], aggregate)
    paths["candidate_policy"] = tmp_path / "synthetic-policy.json"
    write(
        paths["candidate_policy"],
        {
            "augmentation": value.AUGMENTATION_POLICY,
            "training_data_policy": value.TRAINING_DATA_POLICY,
        },
    )
    common = {
        **private,
        "augmentation": value.AUGMENTATION_POLICY,
        "record_order_augmentation_audit_sha256": value.sha(
            paths["augmentation_audit"]
        ),
    }
    write(paths["config"], common)
    write(
        paths["prepare"],
        {
            **common,
            "contexts_per_update": 4,
            "total_contexts": 512,
            "total_questions": 4096,
            "unique_factual_identities": 256,
        },
    )
    claims = {
        "augmentation_seed": 202610052,
        "permutations_checked": 128,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True,
        "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "production_teacher_forcing_supervision_checked": True,
        "context_order": value.AUGMENTATION_POLICY["context_order"],
        "contexts_per_update": 4,
        "equal_context_weight": 0.25,
        "augmentation_policy_sha256": value.hash_json(value.AUGMENTATION_POLICY),
        "augmentation_records_sha256": aggregate["augmentation_records_sha256"],
    }
    write(paths["prepare_audit"], {**common, **claims})
    return value, paths


def test_private_array_metadata_proof_does_not_require_private_files(
    tmp_path, monkeypatch
):
    value, paths = augmentation_fixture(tmp_path)
    original_read, original_sha = value.read, value.sha
    forbidden = {
        "schedule.json",
        "neighbor-negatives.json",
        "record-order-augmentations.json",
        "final.json",
    }

    def read(path):
        assert path.name not in forbidden
        return original_read(path)

    def sha(path):
        assert path.name not in forbidden
        return original_sha(path)

    monkeypatch.setattr(value, "read", read)
    monkeypatch.setattr(value, "sha", sha)
    value._validate_augmentation_preparation(paths)
    assert value._private_preparation_hashes(paths) == {
        "neighbor_negatives_sha256": "a" * 64,
        "record_order_augmentations_sha256": "b" * 64,
    }


@pytest.mark.parametrize("artifact", ["config", "prepare", "prepare_audit"])
@pytest.mark.parametrize(
    "field", ["neighbor_negatives_sha256", "record_order_augmentations_sha256"]
)
def test_private_array_proof_requires_matching_digest_in_every_receipt(
    tmp_path, artifact, field
):
    value, paths = augmentation_fixture(tmp_path)
    data = value.read(paths[artifact])
    data[field] = "d" * 64
    write(paths[artifact], data)
    with pytest.raises(ValueError, match="private preparation array digest"):
        value._validate_augmentation_preparation(paths)


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("fixed_positions", 1),
        ("preserved_directed_adjacencies", 1),
        ("augmentation_seed", 202610041),
        ("updates", 127),
        ("unique_factual_identities", 512),
        ("total_contexts", 256),
        ("supervised_tokens", 4096),
        ("non_fact_bytes_preserved", 1),
        ("qa_mapping_preserved", False),
        ("source_target_token_geometry_preserved", False),
        ("permutation_draws", {"min": 0, "max": 20}),
        ("permutation_draws", {"min": 2, "max": 1}),
        ("permutation_draws", {"min": True, "max": 20}),
        ("permutation_draws", {"min": 1, "max": 100001}),
        ("augmentation_records_sha256", None),
    ],
)
def test_augmentation_aggregate_mutations_refused(tmp_path, field, replacement):
    value, paths = augmentation_fixture(tmp_path)
    data = value.read(paths["augmentation_audit"])
    data[field] = replacement
    write(paths["augmentation_audit"], data)
    with pytest.raises(ValueError, match="augmentation aggregate"):
        value._validate_augmentation_preparation(paths)


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("contexts_per_update", 2),
        ("equal_context_weight", 0.5),
        ("permutations_checked", 127),
        ("production_teacher_forcing_supervision_checked", False),
        ("augmentation_policy_sha256", "d" * 64),
        (
            "context_order",
            ["original", "permuted", "counterfactual", "permuted_counterfactual"],
        ),
        ("augmentation_records_sha256", "d" * 64),
    ],
)
def test_independent_augmentation_claims_mandatory(tmp_path, field, replacement):
    value, paths = augmentation_fixture(tmp_path)
    data = value.read(paths["prepare_audit"])
    data[field] = replacement
    write(paths["prepare_audit"], data)
    with pytest.raises(ValueError, match="independent augmentation proof"):
        value._validate_augmentation_preparation(paths)


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("contexts", 2),
        ("questions", 16),
        ("supervised_tokens", 32),
        ("equal_context_weight", 0.5),
        ("neighbor_margin", True),
        ("eligible_pairs", 3),
        ("eligible_pairs", 29),
        ("gradient_norm", float("nan")),
    ],
)
def test_four_context_metric_contract_has_no_attention_term(field, replacement):
    value = module()
    metrics = valid_metrics()
    value._validate_objective_metrics(metrics, "metric failure")
    with pytest.raises(ValueError, match="metric failure"):
        value._validate_objective_metrics(
            {**metrics, field: replacement}, "metric failure"
        )
    with pytest.raises(ValueError, match="metric failure"):
        value._validate_objective_metrics(
            {**metrics, "loss": metrics["loss"] + 0.05}, "metric failure"
        )


def test_current_source_policy_and_45_historical_bindings_are_independent(monkeypatch):
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    old_read, old_sha = value.read, value.sha

    def read(path):
        assert path.name not in {
            "schedule.json",
            "neighbor-negatives.json",
            "record-order-augmentations.json",
            "final.json",
        }
        return old_read(path)

    def sha(path):
        assert path.name not in {
            "schedule.json",
            "neighbor-negatives.json",
            "record-order-augmentations.json",
            "final.json",
        }
        return old_sha(path)

    monkeypatch.setattr(value, "read", read)
    monkeypatch.setattr(value, "sha", sha)
    digests = value._validate_completed_evidence(paths)
    assert (
        len(digests) == 45
        and digests["attention_audit_sha256"] == value.ATTENTION_AUDIT_SHA256
    )
    policy = value.read(paths["candidate_policy"])
    assert policy["objective"] == value.OBJECTIVE_POLICY
    assert policy["augmentation"] == value.AUGMENTATION_POLICY
    assert policy["training_data_policy"] == value.TRAINING_DATA_POLICY
    assert value.sha(paths["config"]) == value.CONFIG_SHA256


def test_unresolved_future_pins_refuse_before_any_evidence_read(tmp_path, monkeypatch):
    value = module()
    monkeypatch.setattr(value, "EVALUATION_MANIFEST_SHA256", "a" * 64)
    monkeypatch.setattr(value, "EVALUATOR_SHA256", "b" * 64)
    monkeypatch.setattr(value, "CPU_SOURCE_MANIFEST_SHA256", None)
    monkeypatch.setattr(value, "CPU_SOURCE_SHA256", {name: None for name in value.CPU_SOURCE_SHA256})
    assert value.unresolved_pins() == sorted(
        [
            "CPU_SOURCE_MANIFEST_SHA256",
            "run_completed_record_order_audits_v2.py",
            "run_completed_record_order_decode_audit_v2.py",
        ]
    )
    monkeypatch.setattr(
        value,
        "read",
        lambda path: pytest.fail("read evidence before future pins resolved"),
    )
    monkeypatch.setattr(
        value,
        "sha",
        lambda path: pytest.fail("hashed evidence before future pins resolved"),
    )
    with pytest.raises(ValueError, match="pins unresolved"):
        value.audit(tmp_path)


def test_v2_routes_only_new_evaluation_and_audits_while_preserving_training():
    value = module()
    prior_path = SCRIPT.with_name("validate_record_order_development_v1.py")
    spec = importlib.util.spec_from_file_location("preserved_record_order_validator", prior_path)
    assert spec and spec.loader
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    assert value.CANDIDATE == prior.CANDIDATE == "record-order-v1"
    assert value.EVALUATION == "record-order-evaluation-v2"
    for name in ("TRAINING_MANIFEST_SHA256", "TRAINER_SHA256", "OBJECTIVE_SHA256",
                 "POLICY_SHA256", "CONFIG_SHA256", "EVIDENCE_POLICY_PATHS",
                 "OBJECTIVE_POLICY", "AUGMENTATION_POLICY", "TRAINING_DATA_POLICY"):
        assert getattr(value, name) == getattr(prior, name), name
    paths = value._paths(Path("/fixture"))
    for name in ("tokenizer_audit", "checkpoint_audit", "completed_audits", "decode_audit"):
        assert paths[name].parent == Path("/fixture/record-order-evaluation-v2/audits-v2")
    assert set(value.CPU_SOURCE_SHA256) == {
        "run_completed_record_order_audits_v2.py", "run_completed_record_order_decode_audit_v2.py"}


def test_context_geometry_requires_order_four_equal_lengths_and_record_digest():
    value = module()
    row = {
        "case_id": "base",
        "context_ids": [
            "base",
            "base-counterfactual",
            "base-record-order",
            "base-record-order-counterfactual",
        ],
        "source_tokens": 1048,
        "counterfactual_source_tokens": 1048,
        "target_tokens": 1024,
        "counterfactual_target_tokens": 1024,
        "context_source_tokens": [1048] * 4,
        "context_target_tokens": [1024] * 4,
        "augmentation_record_sha256": "a" * 64,
    }
    value._validate_context_geometry(row)
    for field, replacement in [
        ("context_ids", row["context_ids"][::-1]),
        ("context_source_tokens", [1048] * 3),
        ("context_target_tokens", [1024, 1024, 1025, 1024]),
        ("augmentation_record_sha256", None),
    ]:
        with pytest.raises(ValueError):
            value._validate_context_geometry({**row, field: replacement})


def rehash_fixture(tmp_path):
    value, paths = augmentation_fixture(tmp_path)
    prepared = value.read(paths["prepare"])
    prepared["schedule_sha256"] = "9" * 64
    write(paths["prepare"], prepared)
    write(paths["neighbor_negative_audit"], {"negative_records_sha256": "8" * 64})
    expected = value._expected_augmentation_validation(paths)
    products = [
        {"record_order_augmentation_validation": copy.deepcopy(expected)}
        for _ in range(4)
    ]
    return value, paths, products


def test_all_four_cpu_outputs_require_original_host_rehash_proof(tmp_path, monkeypatch):
    value, paths, products = rehash_fixture(tmp_path)
    original_read = value.read

    def read(path):
        assert path.name not in {
            "schedule.json",
            "neighbor-negatives.json",
            "record-order-augmentations.json",
            "final.json",
        }
        return original_read(path)

    monkeypatch.setattr(value, "read", read)
    value._validate_augmentation_rehash(paths, products)
    for index in range(4):
        broken = copy.deepcopy(products)
        broken[index].pop("record_order_augmentation_validation")
        with pytest.raises(ValueError, match="private-array augmentation proof"):
            value._validate_augmentation_rehash(paths, broken)
    with pytest.raises(ValueError, match="four completed"):
        value._validate_augmentation_rehash(paths, products[:3])


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("private_arrays_rehashed_on_original_host", 1),
        ("private_arrays_transferred", True),
        ("private_arrays_emitted", True),
        ("final_data_bytes_read", True),
        ("permutations_checked", 127),
        ("total_contexts", 256),
        ("supervised_tokens", 4096),
        ("neighbor_negatives_sha256", "0" * 64),
        ("record_order_augmentations_sha256", "0" * 64),
        ("augmentation_records_sha256", "0" * 64),
        ("schedule_sha256", "0" * 64),
        ("preparation_audit_sha256", "0" * 64),
    ],
)
def test_completed_private_array_proof_mutations_refused(tmp_path, field, replacement):
    value, paths, products = rehash_fixture(tmp_path)
    products[0]["record_order_augmentation_validation"][field] = replacement
    with pytest.raises(ValueError, match="private-array augmentation proof"):
        value._validate_augmentation_rehash(paths, products)


def runtime_recovery_fixture(tmp_path):
    value = module()
    paths = value._paths(tmp_path)
    for name in value.RUNTIME_RECOVERY["artifact_sha256"]:
        (tmp_path / name).write_bytes((value.DEFAULT_EVIDENCE / name).read_bytes())
    return value, paths


def test_independent_runtime_recovery_matches_original_preflight_receipts(tmp_path):
    value, paths = runtime_recovery_fixture(tmp_path)
    expected = value._expected_runtime_recovery(paths)
    assert expected == value.read(SCRIPT.with_name("record-order-runtime-recovery-v2.json"))
    products = [{"runtime_recovery": copy.deepcopy(expected)} for _ in range(4)]
    value._validate_runtime_recovery_products(paths, products)
    for index in range(4):
        broken = copy.deepcopy(products)
        broken[index].pop("runtime_recovery")
        with pytest.raises(ValueError, match="runtime recovery proof"):
            value._validate_runtime_recovery_products(paths, broken)
    with pytest.raises(ValueError, match="four completed CPU runtime"):
        value._validate_runtime_recovery_products(paths, products[:3])


@pytest.mark.parametrize("artifact", [
    "record-order-evaluation-v1-deployment.json",
    "record-order-evaluation-v1-preflight-reserved.json",
    "record-order-evaluation-v1-preflight-FAILED.json",
])
def test_independent_runtime_recovery_rejects_changed_receipt(tmp_path, artifact):
    value, paths = runtime_recovery_fixture(tmp_path)
    with (tmp_path / artifact).open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="runtime recovery receipt hash"):
        value._expected_runtime_recovery(paths)


@pytest.mark.parametrize("field,replacement", [
    ("validation_passed", 1), ("predecessor_gpu_evaluation_started", 0),
    ("training_reused_without_modification", False), ("failure_error", "other"),
    ("artifact_sha256", {}), ("extra", True),
])
def test_independent_runtime_recovery_rejects_changed_claims(tmp_path, field, replacement):
    value, paths = runtime_recovery_fixture(tmp_path)
    expected = value._expected_runtime_recovery(paths)
    products = [{"runtime_recovery": copy.deepcopy(expected)} for _ in range(4)]
    products[0]["runtime_recovery"][field] = replacement
    with pytest.raises(ValueError, match="runtime recovery proof"):
        value._validate_runtime_recovery_products(paths, products)


@pytest.mark.parametrize("artifact", ["record-order-evaluation-v1",
                                      "record-order-evaluation-v1-final-launch-reserved.json"])
def test_independent_runtime_recovery_refuses_prior_gpu_attempt(tmp_path, artifact):
    value, paths = runtime_recovery_fixture(tmp_path)
    (tmp_path / artifact).touch()
    with pytest.raises(ValueError, match="v1 evaluation never"):
        value._expected_runtime_recovery(paths)
