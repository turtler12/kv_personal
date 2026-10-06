from __future__ import annotations

import importlib.util
import ast
import copy
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("validate_attention_response_development_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "attention_response_validator_v1_tested", SCRIPT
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
        "loss": 1.2 + 0.05 * 0.4 + 0.1 * 0.3 + 0.05 * 0.25,
        "mean_margin": 0.8,
        "minimum_margin": -0.2,
        "gradient_norm": 0.9,
        "questions": 16,
        "supervised_tokens": 32,
        "eligible_pairs": 12,
        "active_pairs": 4,
        "neighbor_margin": 1.0,
        "neighbor_margin_weight": 0.1,
        "mse_weight": 0.05,
        "equal_context_weight": 0.5,
        "attention_response": 0.25,
        "attention_weight": 0.05,
        "attention_cosine_eps": 1e-8,
        "attention_layers": 80,
        "attention_supervised_positions": 32,
        "teacher_prefix_forwards": 2,
        "teacher_suffix_forwards": 16,
        "teacher_layer_position_vectors": 2560,
        "teacher_attention_finite": True,
        "teacher_attention_detached": True,
        "native_cache_retained": False,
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
        "total_contexts": 256,
        "updates": 128,
        "context_counts": {"counterfactual": 128, "original": 128},
        "neighbor_negatives_sha256": digest,
        "eligible_pairs": 1024,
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
        "total_contexts": 256,
        "updates": 128,
        "context_counts": {"counterfactual": 128, "original": 128},
        "neighbor_negatives_sha256": "1" * 64,
        "eligible_pairs": 512,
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


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("attention_response", float("nan")),
        ("attention_response", -0.01),
        ("attention_response", 2.01),
        ("attention_weight", 0.1),
        ("attention_cosine_eps", 1e-6),
        ("attention_layers", 79),
        ("attention_supervised_positions", 16),
        ("teacher_prefix_forwards", 1),
        ("teacher_suffix_forwards", 8),
        ("teacher_layer_position_vectors", 1280),
        ("teacher_attention_finite", False),
        ("teacher_attention_detached", False),
        ("teacher_attention_detached", 1),
        ("native_cache_retained", True),
    ],
)
def test_attention_metrics_reject_invalid_teacher_or_objective(field, replacement):
    value = module()
    metrics = valid_metrics()
    metrics[field] = replacement
    with pytest.raises(ValueError, match="attention metrics"):
        value._validate_objective_metrics(metrics, "attention metrics")


def test_attention_term_is_required_and_fp32_roundoff_is_allowed():
    value = module()
    metrics = valid_metrics()
    metrics["loss"] -= 0.05 * metrics["attention_response"]
    with pytest.raises(ValueError, match="attention metrics"):
        value._validate_objective_metrics(metrics, "attention metrics")
    metrics = valid_metrics()
    metrics["attention_response"] = -1e-7
    metrics["loss"] = (
        metrics["ce"] + 0.05 * metrics["mse"] + 0.1 * metrics["hinge"] - 0.05e-7
    )
    value._validate_objective_metrics(metrics, "attention metrics")


def test_actual_preparation_and_training_without_schedule_or_checkpoint_reads(
    monkeypatch,
):
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_read, original_sha = value.read, value.sha

    def allowed(path):
        assert path.name not in {"schedule.json", "final.json"}
        assert "checkpoints" not in path.parts

    def guarded_read(path):
        allowed(path)
        return original_read(path)

    def guarded_sha(path):
        allowed(path)
        return original_sha(path)

    monkeypatch.setattr(value, "read", guarded_read)
    monkeypatch.setattr(value, "sha", guarded_sha)
    config, done = value._validate_training(paths)
    assert config["candidate"] == "attention-response-v1" and done["updates"] == 128
    assert (
        original_sha(paths["train"])
        == "a7cf6b8383c24425509e49988b10ca90aec771c73da9ddd7fee2afba56f43ad6"
    )
    provenance = value._expected_training_provenance(paths)
    assert len(provenance["completed_neighbor_hybrid_evidence_sha256"]) == 24
    assert paths["cases"] == paths["parent"] / "development/paired-cases.json"
    assert (
        paths["neighbor_negatives"]
        != paths["candidate"] / "prepare/neighbor-negatives.json"
    )


def test_actual_frozen_source_pins_and_parent_firewall():
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    value._validate_sources(paths)
    value._validate_parent_data(paths)
    policy = value.read(paths["candidate_policy"])
    assert policy["objective"] == value.OBJECTIVE_POLICY
    assert policy["objective"]["attention_response_layers"] == list(range(80))
    assert (
        value.sha(paths["cases"])
        == value.read(paths["parent_audit"])["artifact_sha256"]["paired_cases"]
    )


@pytest.mark.parametrize(
    "field",
    [
        "minimum_eligible_per_context",
        "maximum_eligible_per_context",
        "completed_neighbor_hybrid_evidence_sha256",
        "objective_sha256",
    ],
)
def test_actual_preparation_claims_remain_mandatory(field, monkeypatch):
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original = value.read

    def altered(path):
        record = original(path)
        if path == paths["prepare_audit"]:
            record[field] = {} if isinstance(record[field], dict) else "invalid"
        return record

    monkeypatch.setattr(value, "read", altered)
    with pytest.raises(ValueError, match="independent preparation audit differs"):
        value._validate_candidate_preparation(paths)


def test_original_adaptation_lineage_and_new_evidence_are_separately_bound():
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    lineage = value._expected_training_provenance(paths)
    policy = value.read(paths["candidate_policy"])
    assert (
        lineage["predecessor_rejection_sha256"]
        == policy["parent_length_adaptation_audit_sha256"]
    )
    assert lineage["predecessor_rejection_sha256"] != value.PREDECESSOR_AUDIT_SHA256
    assert (
        lineage["completed_neighbor_hybrid_evidence_sha256"][
            "neighbor_margin_audit_sha256"
        ]
        == value.NEIGHBOR_AUDIT_SHA256
    )
    assert (
        lineage["completed_neighbor_hybrid_evidence_sha256"]["hybrid_audit_sha256"]
        == value.HYBRID_AUDIT_SHA256
    )


@pytest.mark.parametrize(
    "relative",
    [
        "attention-response-v1-train-exit.json",
        "attention-response-v1-smoke-exit.json",
        "audit-attention-response-v1-supervisor.json",
    ],
)
def test_actual_training_receipts_cannot_be_changed(relative, monkeypatch):
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original = value.read

    def altered(path):
        record = original(path)
        if path == paths["evidence"] / relative:
            record["status"] = "running"
        return record

    monkeypatch.setattr(value, "read", altered)
    with pytest.raises(ValueError, match="terminal"):
        value._training_receipt_hashes(paths)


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
    source_version = "completed-attention-response-audit-src-v1"
    files = {
        name: value.sha(SCRIPT.with_name(name))
        for name in (
            "run_completed_attention_response_audits_v1.py",
            "run_completed_attention_response_decode_audit_v1.py",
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
    write(paths["development_supervisor"], {"synthetic": "source-binding-unit-test"})
    binding = {
        "source_version": source_version,
        "source_manifest_sha256": value.sha(manifest),
        "audit_source_sha256": files,
    }
    reservations = {}
    for name, schema in (
        ("completed-cpu-audits", "scale72-attention-response-cpu-audit-attempt/v1"),
        (
            "generated-token-decode-audit",
            "scale72-attention-response-decode-audit-attempt/v1",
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


@pytest.mark.parametrize("accepted", [False, True])
def test_prospective_receipt_adapter_supports_both_terminal_verdicts(
    tmp_path, accepted
):
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    train_done = value.read(paths["train"])
    expected = value._expected_training_provenance(paths)
    selection = {"checkpoint_sha256": train_done["checkpoint_sha256"]["step-00064.pt"]}
    for field in (
        "development_done",
        "development_exit",
        "development_supervisor",
        "provenance",
    ):
        paths[field] = tmp_path / f"{field}.json"
    write(paths["development_done"], {"synthetic": "receipt-adapter-only"})
    exit_record = {
        "stage": "development",
        "exit_code": 0 if accepted else 2,
        "done_sha256": value.sha(paths["development_done"]),
    }
    write(paths["development_exit"], exit_record)
    verified = {
        "candidate": value.CANDIDATE,
        "config_sha256": value.sha(paths["config"]),
        "train_done_sha256": value.sha(paths["train"]),
        "prepare_done_sha256": value.sha(paths["prepare"]),
        "preparation_audit_sha256": value.sha(paths["prepare_audit"]),
        "smoke_done_sha256": value.sha(paths["smoke"]),
        "checkpoint_sha256": train_done["checkpoint_sha256"],
        "evaluator_training_provenance": expected,
        **{
            field: expected[target]
            for field, target in {
                "prepare_supervisor_sha256": "preparation_supervisor_sha256",
                "independent_preparation_supervisor_sha256": "independent_preparation_supervisor_sha256",
                "training_supervisor_sha256": "training_supervisor_sha256",
                "prepare_exit_sha256": "training_prepare_exit_sha256",
                "smoke_exit_sha256": "training_smoke_exit_sha256",
                "train_exit_sha256": "training_exit_sha256",
            }.items()
        },
    }
    receipt = {
        "campaign": value.EVALUATION,
        "source_version": "attention-response-evaluation-src-v1",
        "training_campaign": value.CANDIDATE,
        "phase": "development",
        "status": "development_complete_independent_audit_pending"
        if accepted
        else "development_rejected",
        "evaluation_source_manifest_sha256": value.EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": value.EVALUATOR_SHA256,
        "completed": [exit_record],
        "verified_training": verified,
    }
    write(paths["development_supervisor"], receipt)
    write(
        paths["provenance"],
        {
            **expected,
            "schema_version": "scale72-length-adaptation-evaluation/v1",
            "selected_checkpoint_sha256": selection["checkpoint_sha256"],
            "parent_paired_cases_sha256": value.sha(paths["cases"]),
            "development_or_final_data_used_for_training": False,
            "placement": value.read(paths["smoke_result"])["placement"],
            "measurement_policy": {
                "fresh_source_prefill": True,
                "cold_metadata": True,
                "native_receiver_h100s": 3,
                "transfer_total_h100s": 4,
                "latency_endpoint": "first-logit",
            },
            "numerical_policy": {
                "torch_num_threads": 8,
                "float32_matmul_precision": "highest",
                "cuda_matmul_allow_tf32": False,
                "cuda_visible_devices": "0,1,2,3",
                "seed": value.read(paths["config"])["seed"],
            },
        },
    )
    value._validate_evaluation_provenance(paths, selection, train_done, accepted)
    receipt["verified_training"]["train_exit_sha256"] = "0" * 64
    write(paths["development_supervisor"], receipt)
    with pytest.raises(ValueError, match="supervisor/exit provenance differs"):
        value._validate_evaluation_provenance(paths, selection, train_done, accepted)
