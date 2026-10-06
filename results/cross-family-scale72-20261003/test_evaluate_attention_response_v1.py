from __future__ import annotations

import importlib.util
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("evaluate_attention_response_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("evaluate_length_adaptation_v1_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def frozen_trainer() -> Any:
    path = SCRIPT.with_name("train_attention_response_v1.py")
    spec = importlib.util.spec_from_file_location("frozen_attention_trainer_tested", path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def metrics() -> dict[str, Any]:
    return {
        "loss": 1.0125, "ce": .9, "mse": 2.0, "hinge": 0.0, "gradient_norm": .5,
        "questions": 16, "supervised_tokens": 32, "eligible_pairs": 8, "active_pairs": 0,
        "mean_margin": 1.5, "minimum_margin": 1.1, "attention_response": .25,
        "attention_weight": .05, "attention_cosine_eps": 1e-8, "attention_layers": 80,
        "attention_supervised_positions": 32, "teacher_prefix_forwards": 2,
        "teacher_suffix_forwards": 16, "teacher_layer_position_vectors": 2560,
        "teacher_attention_finite": True, "teacher_attention_detached": True,
        "native_cache_retained": False,
    }


def complete_admission_fixture(value: Any, root: Path) -> None:
    """Use synthetic receipts; only this isolated test module receives fixture pins."""
    paths = value._paths(root)
    source = root / "attention-response-src-v1"
    candidate = paths["candidate"]
    policy = value.read(source / "policy.json")
    config = value.read(paths["config"])
    evidence_paths = frozen_trainer().EVIDENCE_POLICY_PATHS
    for field, relative in evidence_paths.items():
        write(root / relative, {"fixture": field})
    neighbor_schedule = root / evidence_paths["neighbor_margin_schedule_sha256"]
    neighbor_schedule.write_bytes(paths["schedule"].read_bytes())
    evidence = {field: value.sha(root / relative) for field, relative in evidence_paths.items()}
    policy.update(evidence)
    policy.update({
        "lower_lr_audit_sha256": "1" * 64, "lower_lr_selection_sha256": "2" * 64,
        "lower_lr_rows_sha256": "3" * 64, "lower_lr_train_done_sha256": "4" * 64,
        "lower_lr_prepare_done_sha256": "5" * 64,
        "lower_lr_schedule_sha256": value.sha(paths["schedule"]),
        "plan_sha256": "6" * 64, "rationale_sha256": "6" * 64,
        "production_source_sha256": {"frozen.py": "7" * 64},
    })
    write(root / "campaign-v10/data/train.json", {"fixture": "train-only"})
    negative = {
        "negative_records_sha256": "8" * 64, "eligible_pairs": 1000,
        "skipped_first": 256, "skipped_same_color": 792,
        "min_eligible_per_context": 2, "max_eligible_per_context": 7,
    }
    write(candidate / "prepare/neighbor-negative-audit.json", negative)
    write(candidate / "prepare/neighbor-negatives.json", [])
    for name in value.TRAINING_SOURCE_FILES - {"policy.json", "train_attention_response_v1.py"}:
        (source / name).write_text(f"# synthetic {name}\n")
    value.TRAINER_SHA256 = value.sha(source / "train_attention_response_v1.py")
    value.OBJECTIVE_SHA256 = value.sha(source / "attention_response_objective_v1.py")
    policy["objective_script_sha256"] = value.OBJECTIVE_SHA256
    write(source / "policy.json", policy)
    write(source / "deployment-manifest.json", {
        "version": source.name,
        "files": {name: value.sha(source / name) for name in value.TRAINING_SOURCE_FILES},
    })
    value.TRAINING_SOURCE_SHA256 = value.sha(source / "deployment-manifest.json")
    production = root / "src-v10"
    production.mkdir()
    (production / "frozen.py").write_text("# immutable production fixture\n")
    write(production / "deployment-manifest.json", {
        "files": {"frozen.py": value.sha(production / "frozen.py")},
    })
    value.PRODUCTION_MANIFEST_SHA256 = value.sha(production / "deployment-manifest.json")
    config["policy_sha256"] = value.sha(source / "policy.json")
    write(paths["config"], config)
    value.TRAINING_CONFIG_SHA256 = value.sha(paths["config"])
    prepared = value.read(paths["prepare_done"])
    prepared["config_sha256"] = value.TRAINING_CONFIG_SHA256
    write(paths["prepare_done"], prepared)
    training_policy = value.read(paths["training_policy"])
    training_policy["config_sha256"] = value.TRAINING_CONFIG_SHA256
    write(paths["training_policy"], training_policy)
    torch = pytest.importorskip("torch")
    train_done = value.read(paths["train_done"])
    for name in train_done["checkpoint_sha256"]:
        path = candidate / "train/checkpoints" / name
        payload = torch.load(path, weights_only=True)
        payload["config"] = config
        torch.save(payload, path)
        train_done["checkpoint_sha256"][name] = value.sha(path)
    train_done["training_policy_sha256"] = value.sha(paths["training_policy"])
    write(paths["train_done"], train_done)
    lower_lr = {key: val for key, val in policy.items() if key.startswith("lower_lr_")}
    audit = {
        "schema_version": "scale72-attention-response-preparation-audit/v1",
        "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
        "candidate": candidate.name, "source_version": source.name,
        "script_sha256": value.sha(source / "audit_attention_response_preparation_v1.py"),
        "policy_sha256": value.sha(source / "policy.json"),
        "config_sha256": value.sha(paths["config"]),
        "prepare_done_sha256": value.sha(paths["prepare_done"]),
        "schedule_sha256": value.sha(paths["schedule"]),
        "predecessor_schedule_sha256": value.sha(paths["schedule"]),
        "predecessor_rejection_sha256": {
            key: val for key, val in lower_lr.items() if key != "lower_lr_schedule_sha256"
        },
        "completed_neighbor_hybrid_evidence_sha256": evidence,
        "trainer_sha256": value.TRAINER_SHA256, "objective_sha256": value.OBJECTIVE_SHA256,
        "plan_sha256": policy["plan_sha256"], "rationale_sha256": policy["rationale_sha256"],
        "neighbor_negatives_sha256": value.sha(candidate / "prepare/neighbor-negatives.json"),
        "neighbor_negative_audit_sha256": value.sha(candidate / "prepare/neighbor-negative-audit.json"),
        "negative_records_sha256": negative["negative_records_sha256"],
        "total_contexts": 256, "contexts_without_eligible_pairs": 0,
        "distinct_string_token_collisions": 0,
        "production_source_sha256": policy["production_source_sha256"],
        "production_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "frozen_train_sha256": value.sha(root / "campaign-v10/data/train.json"),
        "schedule_rows": 128, "unique_base_ids": 128, "unique_factual_identities": 256,
        "length_counts": {str(length): 32 for length in value.LENGTHS},
        "assignment_seed": config["assignment_seed"], "order_seed": config["order_seed"],
        "base_to_length_assignment_sha256": config["base_to_length_assignment_sha256"],
        "update_order_sha256": config["update_order_sha256"],
        "questions_per_update": 16, "supervised_tokens_per_update": 32,
        "total_questions": 2048, "total_supervised_tokens": 4096,
        "development_or_final_text_used": False, "captures_or_tensors_written": False,
        "eligible_pairs": 1000, "skipped_first": 256, "skipped_same_color": 792,
        "minimum_eligible_per_context": 2, "maximum_eligible_per_context": 7,
    }
    write(candidate / "prepare/independent-audit.json", audit)
    for index, (prefix, phase, stages, status) in enumerate((
        ("prepare-attention-response-v1", "prepare", ("prepare",), "complete"),
        ("audit-attention-response-v1", "audit", ("independent_preparation",), "complete"),
        ("attention-response-v1", "gpu", ("smoke", "train"), "training_complete_evaluation_pending"),
    )):
        start = 100.0 * (index + 1)
        receipt = {
            "pid": index + 1, "lock_inode": 100, "started": start, "finished": start + 50,
            "phase": phase, "status": status, "candidate": candidate.name,
            "source_version": source.name, "source_manifest_sha256": value.TRAINING_SOURCE_SHA256,
            "production_source_version": "src-v10",
            "production_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
            "policy_sha256": value.sha(source / "policy.json"),
            "predecessor_rejection_sha256": lower_lr | evidence,
            "development_or_final_evaluated": False, "completed": [],
        }
        for position, stage in enumerate(stages):
            record = {"stage": stage, "exit_code": 0, "finished": start + 10 * (position + 1)}
            if phase == "audit":
                record["audit_sha256"] = value.sha(candidate / "prepare/independent-audit.json")
            else:
                record.update(started=start + 10 * position + 1, worker_pid=10 + position,
                              done_sha256=value.sha(candidate / stage / "DONE.json"))
                write(root / f"attention-response-v1-{stage}-exit.json", record)
            receipt["completed"].append(record)
        if phase != "audit":
            receipt.update(stage=stages[-1], worker_pid=receipt["completed"][-1]["worker_pid"],
                           command=[str(root / "runtime-v2/bin/python"), "-u",
                                    str(source / "train_attention_response_v1.py"), "--root", str(root),
                                    "--output", str(candidate), "--policy", str(source / "policy.json"),
                                    "--stage", stages[-1]])
        write(root / f"{prefix}-supervisor.json", receipt)


def training_fixture(tmp_path: Path) -> tuple[Any, Path]:
    torch = pytest.importorskip("torch")
    value = module()
    root = tmp_path
    paths = value._paths(root)
    policy_path = root / "attention-response-src-v1/policy.json"
    trainer_path = root / "attention-response-src-v1/train_attention_response_v1.py"
    trainer_path.parent.mkdir(parents=True)
    trainer_source = SCRIPT.with_name("train_attention_response_v1.py").read_text()
    finite_metrics = next(node for node in ast.parse(trainer_source).body
                          if isinstance(node, ast.FunctionDef) and node.name == "_finite_metrics")
    metric_source = ast.get_source_segment(trainer_source, finite_metrics)
    assert metric_source is not None
    trainer_path.write_text(
        "import json, math\nfrom typing import Any\n"
        f"EVIDENCE_POLICY_PATHS = {frozen_trainer().EVIDENCE_POLICY_PATHS!r}\n"
        "def _load_bound(root, output, policy_path):\n"
        "    return json.loads((output / 'config.json').read_text()), {}\n"
        + metric_source + "\n"
    )
    frozen_names = ["weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale"]
    parent_state = {name: torch.tensor([float(position)])
                    for position, name in enumerate(frozen_names)}
    parent_state.update({"down": torch.tensor([0.0]), "up": torch.tensor([1.0])})
    parent_checkpoint = root / "campaign-v11/train/checkpoints/step-01024.pt"
    parent_checkpoint.parent.mkdir(parents=True)
    torch.save({"state_dict": parent_state, "step": 1024}, parent_checkpoint)
    parent_checkpoint_hash = value.sha(parent_checkpoint)
    config = {
        "schema_version": value.TRAIN_SCHEMA, "candidate": "attention-response-v1",
        "parent_campaign": value.PARENT, "adaptive_candidate": True,
        "causal_length_claim": False, "checkpoint_steps": list(value.STEPS),
        "development_or_final_evaluated": False, "source": "/models/source",
        "target": "/models/target", "rank": 64, "seed": 11,
        "parent_checkpoint_sha256": parent_checkpoint_hash,
        "lr": 3.75e-6,
        "objective_policy": dict(value.OBJECTIVE_POLICY),
        "assignment_seed": 202610041, "order_seed": 202610042,
        "base_to_length_assignment_sha256": "a" * 64, "update_order_sha256": "b" * 64,
        "optimizer_policy": {
            "name": "AdamW", "lr": 3.75e-6, "eps": 1e-6,
            "weight_decay": 0.001, "foreach": False,
        },
    }
    parent = paths["parent"]
    inherited = {}
    for name in ("data/dev.json", "data/final.json", "data/warmup.json"):
        write(parent / name, {"artifact": name})
        inherited[name] = value.sha(parent / name)
    write(paths["adoption"], {"inherited_artifacts": inherited})
    write(parent / "development/paired-cases.json", [{"id": "paired"}])
    write(paths["audit"], {
        "protocol_valid": True, "scientific_acceptance_passed": False,
        "verdict": "REJECTED.json",
        "artifact_sha256": {"paired_cases": value.sha(parent / "development/paired-cases.json")},
    })
    write(parent / "config.json", {"campaign": value.PARENT})
    write(parent / "development/selection.json", {
        "step": 1024, "checkpoint": str(parent_checkpoint),
        "checkpoint_sha256": parent_checkpoint_hash,
    })
    policy = {
        "schema_version": value.POLICY_SCHEMA,
        "scientific_change": (
            "add fixed train-only native attention-response cosine loss; all other protocol fields unchanged"
        ),
        "updates": 128, "checkpoint_steps": list(value.STEPS),
        "lengths": list(value.LENGTHS), "cases_per_length": 32,
        "optimizer": config["optimizer_policy"], "objective": config["objective_policy"],
        "candidate_script_sha256": value.sha(trainer_path),
        "selected_checkpoint_sha256": parent_checkpoint_hash,
        "parent_audit_sha256": value.sha(paths["audit"]),
        "parent_adoption_sha256": value.sha(paths["adoption"]),
        "parent_config_sha256": value.sha(parent / "config.json"),
    }
    public = {
        "source": {"path": config["source"]}, "target": {"path": config["target"]},
    }
    write(paths["public"], public)
    write(paths["staging"], {"models": public})
    write(paths["smoke_result"], {
        "hard_gate_passed": True, "state_reused_by_train": False,
        "metrics": metrics(),
        "state_before": {
            "all_floating_state_finite": True,
            "frozen_state_sha256": {
                name: value.tensor_hash(parent_state[name]) for name in frozen_names
            },
            "trainable_state_sha256": {
                name: value.tensor_hash(parent_state[name]) for name in ("down", "up")
            },
        },
        "state_after": {
            "all_floating_state_finite": True, "frozen_state_bit_identical": True,
        },
        "residual_state_changed": True,
        "parent_checkpoint_sha256": parent_checkpoint_hash,
    })
    write(paths["smoke_done"], {
        "hard_gate_passed": True, "result_sha256": value.sha(paths["smoke_result"]),
    })
    schedule, events, coverage = [], [], []
    for step in range(1, 129):
        length = value.LENGTHS[(step - 1) // 32]
        base_id = f"base-{step:03d}"
        case_id = f"case-{step:03d}"
        schedule.append({
            "update": step, "base_id": base_id, "assigned_length": length,
            "case": {"id": case_id},
        })
        events.append({
            "step": step, "base_id": base_id, "case_id": case_id, "assigned_length": length,
            "metrics": metrics(),
            "cuda_peak_memory": {
                str(index): {"allocated_bytes": 1, "reserved_bytes": 1}
                for index in range(4)
            },
        })
        coverage.append({
            "step": step, "base_id": base_id, "assigned_length": length,
            "questions": 16, "supervised_tokens": 32,
        })
    write(paths["schedule"], schedule)
    predecessor = paths["predecessor_candidate"]
    predecessor_schedule = predecessor / "prepare/schedule.json"
    predecessor_schedule.parent.mkdir(parents=True, exist_ok=True)
    predecessor_schedule.write_bytes(paths["schedule"].read_bytes())
    predecessor_files = {
        "parent_length_adaptation_audit_sha256": paths["predecessor_audit"],
        "parent_length_adaptation_selection_sha256": (
            paths["predecessor_evaluation"] / "development/selection.json"),
        "parent_length_adaptation_rows_sha256": (
            paths["predecessor_evaluation"] / "development/paired-rows.jsonl"),
        "parent_length_adaptation_train_done_sha256": predecessor / "train/DONE.json",
        "parent_length_adaptation_prepare_done_sha256": predecessor / "prepare/DONE.json",
        "parent_length_adaptation_schedule_sha256": predecessor_schedule,
    }
    write(paths["predecessor_audit"], {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": "length-adaptation-evaluation-v1", "protocol_valid": True,
        "scientific_acceptance_passed": False, "verdict": "REJECTED.json",
    })
    write(predecessor_files["parent_length_adaptation_selection_sha256"], {})
    predecessor_files["parent_length_adaptation_rows_sha256"].parent.mkdir(
        parents=True, exist_ok=True)
    predecessor_files["parent_length_adaptation_rows_sha256"].write_text("{}\n")
    write(predecessor_files["parent_length_adaptation_train_done_sha256"], {})
    write(predecessor_files["parent_length_adaptation_prepare_done_sha256"], {})
    policy.update({name: value.sha(path) for name, path in predecessor_files.items()})
    write(policy_path, policy)
    config.update(
        policy_path=str(policy_path), policy_sha256=value.sha(policy_path),
        predecessor_schedule_sha256=value.sha(predecessor_schedule),
    )
    write(paths["config"], config)
    predecessor_config = {
        **config,
        "schema_version": "scale72-length-adaptation/v1",
        "candidate": "length-adaptation-v1", "lr": 3.75e-6,
        "optimizer_policy": {**config["optimizer_policy"], "lr": 3.75e-6},
        "policy_path": str(root / "length-adaptation-src-v1/policy.json"),
        "policy_sha256": "0" * 64,
    }
    write(paths["predecessor_config"], predecessor_config)
    paths["events"].parent.mkdir(parents=True, exist_ok=True)
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    write(paths["coverage"], coverage)
    write(paths["prepare_done"], {
        "config_sha256": value.sha(paths["config"]),
        "schedule_sha256": value.sha(paths["schedule"]),
        "development_or_final_text_used": False, "captures_persisted": False,
        "predecessor_schedule_sha256": value.sha(predecessor_schedule),
    })
    checkpoint_dir = paths["candidate"] / "train/checkpoints"
    reports, checkpoint_hashes = [], {}
    for index, step in enumerate(value.STEPS):
        state = {name: torch.tensor([float(position)])
                 for position, name in enumerate(frozen_names)}
        state.update({"down": torch.tensor([float(index)]), "up": torch.tensor([float(index + 1)])})
        path = checkpoint_dir / f"step-{step:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": state, "step": step, "source": config["source"],
            "target": config["target"], "rank": config["rank"], "config": config,
        }, path)
        checkpoint_hashes[path.name] = value.sha(path)
        reports.append({
            "step": step, "all_floating_state_finite": True,
            "frozen_state_bit_identical": True,
            "frozen_state_sha256": {name: value.tensor_hash(state[name]) for name in frozen_names},
            "trainable_state_sha256": {
                name: value.tensor_hash(state[name]) for name in ("down", "up")
            },
        })
    write(paths["state_proof"], {
        "schema_version": value.TRAIN_SCHEMA, "checkpoint_steps": list(value.STEPS),
        "frozen_fields": frozen_names, "reports": reports,
        "all_floating_state_finite": True,
        "frozen_state_bit_identical_all_checkpoints": True,
        "cross_run_bit_identity_required": False,
    })
    write(paths["models"], {
        "source_frozen": True, "target_frozen": True,
        "placement": {"participating_cuda_devices": ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]},
    })
    write(paths["training_policy"], {
        "schema_version": "scale72-mapper-training-policy/v1", "mode": "residual-only",
        "stage": "train", "config_sha256": value.sha(paths["config"]),
    })
    write(paths["train_done"], {
        "schema_version": value.TRAIN_SCHEMA, "updates": 128,
        "development_or_final_evaluated": False, "captures_persisted": False,
        "checkpoint_sha256": checkpoint_hashes,
        "state_proof_sha256": value.sha(paths["state_proof"]),
        "smoke_done_sha256": value.sha(paths["smoke_done"]),
        "events_sha256": value.sha(paths["events"]),
        "coverage_sha256": value.sha(paths["coverage"]),
        "fresh_parent_checkpoint_loaded_after_smoke": True,
        "models_sha256": value.sha(paths["models"]),
        "training_policy_sha256": value.sha(paths["training_policy"]),
    })
    complete_admission_fixture(value, root)
    return value, root


def test_selection_tie_breaks_by_nll_then_earliest():
    value = module()
    records = [
        {"step": 0, "accuracy": .9, "mean_gold_first_token_nll": .2, "validation_errors": []},
        {"step": 32, "accuracy": .9, "mean_gold_first_token_nll": .1, "validation_errors": []},
        {"step": 64, "accuracy": .9, "mean_gold_first_token_nll": .1, "validation_errors": []},
        {"step": 96, "accuracy": 1.0, "mean_gold_first_token_nll": .5,
         "validation_errors": ["invalid"]},
    ]
    assert value.select_candidate(records)["step"] == 32


def test_verify_training_rehashes_all_checkpoints_and_state(tmp_path):
    value, root = training_fixture(tmp_path)
    (root / value.PARENT / "data/final.json").unlink()
    config, checkpoints, provenance = value.verify_training(root)
    assert config["candidate"] == "attention-response-v1"
    assert [path.name for path in checkpoints] == [f"step-{step:05d}.pt" for step in value.STEPS]
    assert provenance["state_proof_sha256"] == value.sha(value._paths(root)["state_proof"])


def test_verify_training_rejects_checkpoint_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    checkpoint = root / "attention-response-v1/train/checkpoints/step-00064.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checkpoint hash differs"):
        value.verify_training(root)


def test_verify_training_rejects_event_metric_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    events = value.jsonl(paths["events"])
    events[17]["metrics"]["loss"] = float("nan")
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    done = value.read(paths["train_done"])
    done["events_sha256"] = value.sha(paths["events"])
    write(paths["train_done"], done)
    with pytest.raises(ValueError, match="training event differs"):
        value.verify_training(root)


def test_verify_training_rejects_learning_rate_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    config = value.read(paths["config"])
    config["lr"] = 7.5e-6
    write(paths["config"], config)
    prepared = value.read(paths["prepare_done"])
    prepared["config_sha256"] = value.sha(paths["config"])
    write(paths["prepare_done"], prepared)
    with pytest.raises(ValueError, match="candidate/parent provenance differs"):
        value.verify_training(root)


def test_verify_training_rejects_predecessor_schedule_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    schedule = value.read(paths["schedule"])
    schedule[0]["assigned_length"] = 8192
    write(paths["schedule"], schedule)
    prepared = value.read(paths["prepare_done"])
    prepared["schedule_sha256"] = value.sha(paths["schedule"])
    write(paths["prepare_done"], prepared)
    with pytest.raises(ValueError, match="predecessor schedule differs"):
        value.verify_training(root)


def test_verify_training_rejects_predecessor_acceptance_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    audit = value.read(paths["predecessor_audit"])
    audit["scientific_acceptance_passed"] = True
    write(paths["predecessor_audit"], audit)
    policy_path = Path(value.read(paths["config"])["policy_path"])
    policy = value.read(policy_path)
    policy["parent_length_adaptation_audit_sha256"] = value.sha(paths["predecessor_audit"])
    write(policy_path, policy)
    config = value.read(paths["config"])
    config["policy_sha256"] = value.sha(policy_path)
    write(paths["config"], config)
    prepared = value.read(paths["prepare_done"])
    prepared["config_sha256"] = value.sha(paths["config"])
    write(paths["prepare_done"], prepared)
    with pytest.raises(ValueError, match="source/policy binding differs"):
        value.verify_training(root)


def test_verify_training_rejects_non_objective_config_change(tmp_path):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    config = value.read(paths["config"])
    config["mse_weight"] = 0.06
    write(paths["config"], config)
    prepared = value.read(paths["prepare_done"])
    prepared["config_sha256"] = value.sha(paths["config"])
    write(paths["prepare_done"], prepared)
    with pytest.raises(ValueError, match="non-objective config"):
        value.verify_training(root)


def test_final_admission_rejects_any_rejected_verdict_without_final_data(tmp_path):
    value = module()
    output = tmp_path / "attention-response-evaluation-v1"
    stage = output / "development"
    rows = stage / "paired-rows.jsonl"
    rows.parent.mkdir(parents=True)
    rows.write_text("{}\n" * 3840)
    selection = {"checkpoint": "/missing", "checkpoint_sha256": "0" * 64}
    write(stage / "selection.json", selection)
    accepted = {"accepted": True, "acceptance_gates": {"gate": True}, "selection": selection}
    write(stage / "ACCEPTED.json", accepted)
    write(stage / "REJECTED.json", {"accepted": False})
    write(stage / "DONE.json", {
        "exit_code": 0, "accepted": True, "acceptance_gates_nonempty": True,
        "raw_rows": 3840, "verdict": "ACCEPTED.json",
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "paired_rows_sha256": value.sha(rows),
    })
    assert not (tmp_path / value.PARENT / "data/final.json").exists()
    with pytest.raises(ValueError, match="intact accepted development"):
        value.verify_final_admission(tmp_path, output)


@pytest.mark.parametrize("mutation", ["artifact_hash", "integer_gate"])
def test_independent_audit_binds_every_completed_development_artifact(tmp_path, mutation):
    value = module()
    root, output = tmp_path, tmp_path / "attention-response-evaluation-v1"
    stage = output / "development"
    for name in ("selection.json", "paired-cases.json", "paired-summary.json", "ACCEPTED.json"):
        write(stage / name, {"name": name})
    (stage / "paired-rows.jsonl").write_text("{}\n")
    write(output / "provenance.json", {"valid": True})
    write(root / "attention-response-v1/train/DONE.json", {"complete": True})
    accepted = {"selection": {"checkpoint_sha256": "a" * 64}}
    gates = {f"gate-{index}": True for index in range(79)}
    audit = {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": "attention-response-evaluation-v1", "protocol_valid": True,
        "scientific_acceptance_passed": True, "acceptance_gates": gates,
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_rows_sha256": value.sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": "a" * 64,
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "provenance_sha256": value.sha(output / "provenance.json"),
        "candidate_train_done_sha256": value.sha(root / "attention-response-v1/train/DONE.json"),
    }
    write(output / "independent-development-validation.json", audit)
    assert value.require_independent_audit(root, output, accepted, gates) == audit
    if mutation == "artifact_hash":
        audit["paired_rows_sha256"] = "0" * 64
        message = "independent development audit differs"
    else:
        audit["acceptance_gates"] = {**gates, "gate-0": 1}
        message = "all 79 boolean"
    write(output / "independent-development-validation.json", audit)
    with pytest.raises(ValueError, match=message):
        value.require_independent_audit(root, output, accepted, gates)


def test_development_honors_production_summary_contract(tmp_path, monkeypatch):
    value = module()
    root = tmp_path
    output = root / "attention-response-evaluation-v1"
    parent = root / value.PARENT
    (parent / "data").mkdir(parents=True)
    checkpoints = []
    for step in value.STEPS:
        path = root / f"step-{step:05d}.pt"
        path.write_bytes(str(step).encode())
        checkpoints.append(path)
    config = {"source": "/source", "target": "/target", "rank": 64, "seed": 7}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(value, "verify_training", lambda _root: (config, checkpoints, {}))
    monkeypatch.setattr(value, "_configure", lambda _torch, seed: {"seed": seed})
    monkeypatch.setattr(value, "_load_checkpoint", lambda _torch, _path, step, _config: {
        "step": step, "state_dict": {"step": step},
    })

    class Mapper:
        def load_state_dict(self, state, strict):
            assert strict is True and "step" in state

    runtime = SimpleNamespace(mapper=Mapper(), target_tokenizer=object())

    def load_cases(path):
        assert path.name == "dev.json"
        return [{"id": f"dev-{index}"} for index in range(64)]

    def expand(cases):
        if len(cases) == 64:
            return [{"id": f"short-{index}"} for index in range(512)]
        return [{"id": f"paired-{index}"} for index in range(256)]

    def write_json(path, payload):
        value.write_exclusive(path, payload)

    class Closable:
        def close(self):
            return None

    scale72 = SimpleNamespace(
        _load_runtime=lambda args: runtime,
        _runtime_placement=lambda _runtime: {"hf_device_map": {"layers": "cuda:1"}},
        _load_cases=load_cases, expand_questions=expand,
        build_length_diagnostics=lambda cases, tokenizer, lengths, count_per_length: [
            {"id": f"base-{index}"} for index in range(32)
        ],
        DEVELOPMENT_BASES_PER_LENGTH=8,
        _write_json=write_json,
        _run_unrecorded_8k_warmup=lambda runtime, args, path: write_json(path, {"rows": []}),
        _optimized_pair=lambda runtime, args: (object(), object(), Closable(), Closable()),
        _development_acceptance=lambda summary, rows: {
            f"gate-{index}": len(rows) == 3840 for index in range(79)
        },
    )

    def evaluate(runtime, questions, rows_path, arms, instrument):
        assert len(questions) == 512 and arms == ("mapped",) and instrument is False
        rows_path.write_text("{}\n")
        step = int(rows_path.stem.rsplit("-", 1)[1])
        summary = {"arms": {"mapped": {
            "accuracy": step / 1280, "mean_gold_first_token_nll": 1 - step / 2048,
        }}}
        write_json(rows_path.with_suffix(".summary.json"), summary)
        return summary

    scale = SimpleNamespace(
        evaluate=evaluate,
        metric=lambda summary, field: summary["arms"]["mapped"][field],
    )

    def paired(dense, sparse, cases, rows_path, **kwargs):
        assert len(cases) == 256 and kwargs["repeats"] == 3 and kwargs["include_controls"] is True
        rows_path.write_text("{}\n" * 3840)
        return {"gates": {"producer": True}}

    monkeypatch.setattr(value, "production", lambda _root: (
        scale72, scale, SimpleNamespace(run_paired_rows=paired),
    ))
    paired_cases = [{"id": f"paired-{index}"} for index in range(256)]
    write_json(parent / "development/paired-cases.json", paired_cases)
    assert value.development(root, output) == 0
    assert len(list((output / "development").glob("selection-step-*.summary.json"))) == 5
    assert value.read(output / "development/selection.json")["step"] == 128


@pytest.mark.parametrize("field,replacement", [
    ("neighbor_margin_weight", .2), ("attention_response_weight", .1),
    ("attention_response_metric", "mse"), ("attention_response_positions", ["answer"]),
    ("attention_response_layers", list(range(79))), ("attention_response_epsilon", 1e-6),
    ("attention_response_teacher_precision", "float32"),
    ("attention_response_compare_precision", "bf16"),
])
def test_objective_policy_cannot_change(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    config["objective_policy"][field] = replacement
    with pytest.raises(ValueError, match="objective changed"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


def test_attention_helper_rejects_unbound_trainer(tmp_path):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    trainer = root / "attention-response-src-v1/train_attention_response_v1.py"
    trainer.write_text(trainer.read_text() + "# mutation\n")
    with pytest.raises(ValueError, match="trainer hash differs"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("field,replacement", [
    ("attention_response", float("nan")), ("attention_response", 2.01),
    ("attention_response", -.01), ("attention_weight", .1), ("attention_cosine_eps", 1e-6),
    ("attention_layers", 79), ("attention_supervised_positions", 16),
    ("teacher_prefix_forwards", 1), ("teacher_suffix_forwards", 8),
    ("teacher_layer_position_vectors", 1280), ("teacher_attention_finite", False),
    ("teacher_attention_detached", False), ("native_cache_retained", True),
    ("teacher_attention_detached", 1), ("loss", 1.0),
])
@pytest.mark.parametrize("stage", ["smoke", "train"])
def test_teacher_metrics_gate_every_smoke_and_training_update(tmp_path, field, replacement, stage):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    config = value.read(paths["config"])
    if stage == "smoke":
        result = value.read(paths["smoke_result"])
        result["metrics"][field] = replacement
        write(paths["smoke_result"], result)
    else:
        records = value.jsonl(paths["events"])
        records[-1]["metrics"][field] = replacement
        paths["events"].write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="training update metrics differ"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("field,replacement", [
    ("validation_passed", False), ("cpu_only", False), ("cuda_initialized", True),
    ("development_or_final_text_used", True), ("captures_or_tensors_written", True),
    ("total_contexts", 255), ("schedule_rows", 127), ("unique_factual_identities", 255),
    ("total_questions", 1024), ("total_supervised_tokens", 2048),
    ("contexts_without_eligible_pairs", 1), ("distinct_string_token_collisions", 1),
    ("completed_neighbor_hybrid_evidence_sha256", {}), ("predecessor_rejection_sha256", {}),
    ("minimum_eligible_per_context", 1), ("trainer_sha256", "0" * 64),
])
def test_cpu_preparation_claims_are_mandatory(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    path = root / "attention-response-v1/prepare/independent-audit.json"
    audit = value.read(path)
    audit[field] = replacement
    write(path, audit)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="independent attention-response preparation audit differs"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("receipt_name,field,replacement", [
    ("prepare-attention-response-v1", "status", "running"),
    ("audit-attention-response-v1", "status", "failed"),
    ("attention-response-v1", "status", "running"),
    ("attention-response-v1", "completed", []),
    ("attention-response-v1", "source_manifest_sha256", "0" * 64),
    ("attention-response-v1", "predecessor_rejection_sha256", {}),
    ("attention-response-v1", "production_manifest_sha256", "0" * 64),
    ("attention-response-v1", "development_or_final_evaluated", True),
    ("attention-response-v1", "started", 110.0),
    ("attention-response-v1", "finished", float("nan")),
    ("attention-response-v1", "command", []),
])
def test_terminal_receipt_rejects_incomplete_or_unbound_training(
        tmp_path, receipt_name, field, replacement):
    value, root = training_fixture(tmp_path)
    path = root / f"{receipt_name}-supervisor.json"
    receipt = value.read(path)
    receipt[field] = replacement
    write(path, receipt)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="terminal"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("stage", ["prepare", "smoke", "train"])
def test_terminal_exit_receipt_cannot_be_replaced(tmp_path, stage):
    value, root = training_fixture(tmp_path)
    path = root / f"attention-response-v1-{stage}-exit.json"
    receipt = value.read(path)
    receipt["done_sha256"] = "0" * 64
    write(path, receipt)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="terminal exit binding"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


def test_terminal_cpu_audit_hash_cannot_be_rebound(tmp_path):
    value, root = training_fixture(tmp_path)
    path = root / "audit-attention-response-v1-supervisor.json"
    receipt = value.read(path)
    receipt["completed"][0]["audit_sha256"] = "0" * 64
    write(path, receipt)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="terminal audit binding"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("artifact", ["source", "config", "objective", "production", "hybrid"])
def test_pinned_inputs_cannot_be_mutated(tmp_path, artifact):
    value, root = training_fixture(tmp_path)
    paths = {
        "source": root / "attention-response-src-v1/deployment-manifest.json",
        "config": root / "attention-response-v1/config.json",
        "objective": root / "attention-response-src-v1/attention_response_objective_v1.py",
        "production": root / "src-v10/frozen.py",
        "hybrid": root / "neighbor-kv-hybrid-v1/independent-validation.json",
    }
    paths[artifact].write_bytes(paths[artifact].read_bytes() + b" ")
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="binding differs|source differs|evidence differs"):
        value.verify_attention_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("count", [0, 1, 78, 80])
def test_all_79_gates_are_required(count):
    value = module()
    with pytest.raises(ValueError, match="all 79 boolean"):
        value._require_acceptance_gates({f"gate-{index}": True for index in range(count)})


def test_gates_require_booleans():
    value = module()
    gates: dict[str, Any] = {f"gate-{index}": True for index in range(79)}
    value._require_acceptance_gates(gates)
    gates["gate-0"] = 1
    with pytest.raises(ValueError, match="all 79 boolean"):
        value._require_acceptance_gates(gates)


def test_final_verdict_rejects_integer_truth_claim_before_reading_cases(tmp_path):
    value = module()
    output = tmp_path / "attention-response-evaluation-v1"
    stage = output / "development"
    stage.mkdir(parents=True)
    gates = {f"gate-{index}": True for index in range(79)} | {"gate-0": 1}
    selection = {"checkpoint": "/missing", "checkpoint_sha256": "0" * 64}
    accepted = {"accepted": True, "acceptance_gates": gates, "selection": selection}
    for name, payload in (("selection.json", selection), ("ACCEPTED.json", accepted),
                          ("paired-cases.json", []), ("paired-summary.json", {})):
        write(stage / name, payload)
    (stage / "paired-rows.jsonl").write_text("{}\n" * 3840)
    write(stage / "DONE.json", {
        "exit_code": 0, "accepted": True, "acceptance_gates_nonempty": True,
        "raw_rows": 3840, "verdict": "ACCEPTED.json",
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
        "paired_rows_sha256": value.sha(stage / "paired-rows.jsonl"),
    })
    with pytest.raises(ValueError, match="all 79 boolean"):
        value.verify_final_admission(tmp_path, output)


def test_actual_frozen_source_and_config_pins():
    value = module()
    base = SCRIPT.parent
    evidence = base / "remote-evidence"
    assert value.TRAINER_SHA256 == value.sha(base / "train_attention_response_v1.py")
    assert value.OBJECTIVE_SHA256 == value.sha(base / "attention_response_objective_v1.py")
    assert value.TRAINING_SOURCE_SHA256 == value.sha(
        evidence / "attention-response-src-v1/deployment-manifest.json")
    assert value.TRAINING_CONFIG_SHA256 == value.sha(evidence / "attention-response-v1/config.json")
    assert value.OBJECTIVE_POLICY == frozen_trainer().OBJECTIVE_POLICY
    assert value.OBJECTIVE_POLICY == value.read(evidence / "attention-response-v1/config.json")[
        "objective_policy"]
    smoke = value.read(evidence / "attention-response-v1/smoke/result.json")
    frozen_trainer()._finite_metrics(smoke["metrics"])


def test_actual_cpu_audit_schema_without_private_dataset_transfer(monkeypatch):
    value = module()
    base = SCRIPT.parent
    root = base / "remote-evidence"
    source = root / "attention-response-src-v1"
    candidate = root / "attention-response-v1"
    policy = value.read(base / "attention-response-policy-v1.json")
    config = value.read(candidate / "config.json")
    aliases = {
        source / "policy.json": base / "attention-response-policy-v1.json",
        source / "audit_attention_response_preparation_v1.py": base / "audit_attention_response_preparation_v1.py",
        candidate / "prepare/neighbor-negatives.json": root / "neighbor-margin-v1/prepare/neighbor-negatives.json",
        candidate / "prepare/neighbor-negative-audit.json": root / "neighbor-margin-v1/prepare/neighbor-negative-audit.json",
    }
    # These files remain on the original host. This schema test uses their already-bound
    # metadata hashes and makes no assertion that local file rehashing has occurred.
    metadata_only = {
        candidate / "prepare/schedule.json": policy["neighbor_margin_schedule_sha256"],
        root / "campaign-v10/data/train.json": value.read(root / "campaign-v13/adoption.json")[
            "inherited_artifacts"]["data/train.json"],
    }
    original_sha, original_read = value.sha, value.read

    def snapshot_sha(path):
        if path in metadata_only:
            return metadata_only[path]
        return original_sha(aliases.get(path, path))

    monkeypatch.setattr(value, "sha", snapshot_sha)
    monkeypatch.setattr(value, "read", lambda path: original_read(aliases.get(path, path)))
    evidence = {field: policy[field] for field in frozen_trainer().EVIDENCE_POLICY_PATHS}
    value._verify_preparation_audit(root, config, policy, evidence)


def test_scientific_evaluation_functions_remain_identical():
    original = ast.parse(SCRIPT.with_name("evaluate_neighbor_margin_v1.py").read_text())
    successor = ast.parse(SCRIPT.read_text())
    old = {node.name: node for node in original.body if isinstance(node, ast.FunctionDef)}
    new = {node.name: node for node in successor.body if isinstance(node, ast.FunctionDef)}
    for name in ("production", "_configure", "select_candidate", "_args", "_load_checkpoint",
                 "_paired_cases", "final"):
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    # The only development-body addition is the exact gate-count/type guard.
    new["development"].body = [node for node in new["development"].body
                               if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                                       and isinstance(node.value.func, ast.Name)
                                       and node.value.func.id == "_require_acceptance_gates")]
    assert ast.dump(old["development"]) == ast.dump(new["development"])
