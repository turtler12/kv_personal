from __future__ import annotations

import importlib.util
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("evaluate_hardest_record_color_v1.py")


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
    path = SCRIPT.with_name("train_hardest_record_color_v1.py")
    spec = importlib.util.spec_from_file_location("frozen_record_order_trainer_tested", path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def metrics() -> dict[str, Any]:
    return {
        "loss": 1.0, "ce": .9, "mse": 2.0, "hinge": 0.0, "gradient_norm": .5,
        "contexts": 4, "questions": 32, "supervised_tokens": 64,
        "eligible_questions": 32, "active_questions": 0, "mean_margin": 1.5, "minimum_margin": 1.1,
        "hardest_color_margin": 1.0, "hardest_color_margin_weight": .1,
        "mse_weight": .05, "equal_context_weight": .25,
        "target_forwards": 32, "total_negatives": 160, "min_negatives": 5, "max_negatives": 5,
    }




def augmented_fixture(value: Any, root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths = value._paths(root)
    schedule, events = value.read(paths["schedule"]), value.jsonl(paths["events"])
    records, negatives = [], []
    for item, event in zip(schedule, events, strict=True):
        step, length, case = item["update"], item["assigned_length"], item["case"]["id"]
        record = {
            "update": step, "base_id_sha256": value.hashlib.sha256(item["base_id"].encode()).hexdigest(),
            "assigned_length": length, "context_order": value.AUGMENTATION_POLICY["context_order"],
            "source_tokens": [length + 1] * 4, "target_tokens": [length] * 4,
        }
        records.append(record)
        for context in value.AUGMENTATION_POLICY["context_order"]:
            negatives.append({"update": step, "base_id_sha256": record["base_id_sha256"],
                              "context": context, "eligible_count": 8,
                              "total_negatives": 40, "min_negatives": 5, "max_negatives": 5})
        event.update({
            "context_id_sha256": [value.hashlib.sha256(identifier.encode()).hexdigest() for identifier in
                                  [case, case + "-counterfactual", case + "-record-order",
                                   case + "-record-order-counterfactual"]],
            "counterfactual_case_id_sha256": value.hashlib.sha256((case + "-counterfactual").encode()).hexdigest(),
            "context_source_tokens": record["source_tokens"], "context_target_tokens": record["target_tokens"],
            "source_tokens": length + 1, "target_tokens": length,
            "counterfactual_source_tokens": length + 1, "counterfactual_target_tokens": length,
            "augmentation_record_sha256": value.hash_json(record),
        })
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    event = next(row for row in events if row["assigned_length"] == 8192)
    smoke = value.read(paths["smoke_result"])
    smoke.update({key: event[key] for key in (
        "context_id_sha256", "context_source_tokens", "context_target_tokens", "case_id_sha256", "base_id_sha256", "assigned_length")})
    smoke.update(counterfactual_case_id_sha256=event["context_id_sha256"][1], actual_target_tokens=8192,
                 counterfactual_target_tokens=8192)
    write(paths["smoke_result"], smoke)
    done = value.read(paths["smoke_done"])
    done["result_sha256"] = value.sha(paths["smoke_result"])
    write(paths["smoke_done"], done)
    return records, negatives


def complete_admission_fixture(value: Any, root: Path) -> None:
    """Use synthetic receipts; only this isolated test module receives fixture pins."""
    paths = value._paths(root)
    source = root / "hardest-record-color-src-v1"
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
        "negative_records_sha256": "8" * 64, "eligible_questions": 4096,
        "total_negatives": 20480, "min_negatives": 5, "max_negatives": 5,
        "min_eligible_per_context": 8, "max_eligible_per_context": 8,
    }
    write(candidate / "prepare/hardest-color-negative-audit.json", negative)
    augmentations, negatives = augmented_fixture(value, root)
    write(candidate / "prepare/hardest-color-negatives.json", negatives)
    write(candidate / "prepare/record-order-augmentations.json", augmentations)
    write(candidate / "prepare/record-order-augmentation-audit.json", {"fixture": "augmentation"})
    augmentation_hashes = {
        "record_order_augmentations_sha256": value.sha(candidate / "prepare/record-order-augmentations.json"),
        "record_order_augmentation_audit_sha256": value.sha(candidate / "prepare/record-order-augmentation-audit.json"),
        "hardest_color_negatives_sha256": value.sha(candidate / "prepare/hardest-color-negatives.json"),
        "hardest_color_negative_audit_sha256": value.sha(candidate / "prepare/hardest-color-negative-audit.json"),
    }
    config.update(augmentation_hashes)
    prior = {**config, "schema_version": "scale72-record-order/v1", "candidate": "record-order-v1",
             "objective_policy": {"function": "record_order_objective_v1.train_update"},
             "policy_path": str(root / "record-order-src-v1/policy.json"), "policy_sha256": "0" * 64,
             "neighbor_negatives_sha256": "1" * 64, "neighbor_negative_audit_sha256": "2" * 64}
    del prior["hardest_color_negatives_sha256"], prior["hardest_color_negative_audit_sha256"]
    write(root / "record-order-v1/config.json", prior)
    value.PREDECESSOR_CONFIG_SHA256 = value.sha(root / "record-order-v1/config.json")
    for name in ("schedule.json", "record-order-augmentations.json", "record-order-augmentation-audit.json"):
        (root / "record-order-v1/prepare" / name).write_bytes((candidate / "prepare" / name).read_bytes())
    evidence = {field: value.sha(root / relative) for field, relative in evidence_paths.items()}
    policy.update(evidence)
    for name in value.TRAINING_SOURCE_FILES - {"policy.json", "train_hardest_record_color_v1.py"}:
        if name in {"hardest_record_color_objective_v1.py", "neighbor_margin_objective_v1.py"}:
            (source / name).write_bytes(SCRIPT.with_name(name).read_bytes())
        else:
            (source / name).write_text(f"# synthetic {name}\n")
    value.TRAINER_SHA256 = value.sha(source / "train_hardest_record_color_v1.py")
    value.OBJECTIVE_SHA256 = value.sha(source / "hardest_record_color_objective_v1.py")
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
    train_done.update(augmentation_hashes)
    train_done.update(contexts_per_update=4, questions_per_update=32, supervised_tokens_per_update=64)
    train_done["events_sha256"] = value.sha(paths["events"])
    train_done["smoke_done_sha256"] = value.sha(paths["smoke_done"])
    write(paths["train_done"], train_done)
    value.TRAINING_DONE_SHA256 = value.sha(paths["train_done"])
    value.TRAINING_CHECKPOINT_SHA256 = dict(train_done["checkpoint_sha256"])
    lower_lr = {key: val for key, val in policy.items() if key.startswith("lower_lr_")}
    audit = {
        "schema_version": "scale72-hardest-record-color-preparation-audit/v1",
        "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
        "candidate": candidate.name, "source_version": source.name,
        "script_sha256": value.sha(source / "audit_hardest_record_color_preparation_v1.py"),
        "policy_sha256": value.sha(source / "policy.json"),
        "config_sha256": value.sha(paths["config"]),
        "prepare_done_sha256": value.sha(paths["prepare_done"]),
        "schedule_sha256": value.sha(paths["schedule"]),
        "predecessor_schedule_sha256": value.sha(paths["schedule"]),
        "predecessor_rejection_sha256": {
            key: val for key, val in lower_lr.items() if key != "lower_lr_schedule_sha256"
        },
        "completed_predecessor_evidence_sha256": evidence,
        "trainer_sha256": value.TRAINER_SHA256, "objective_sha256": value.OBJECTIVE_SHA256,
        "plan_sha256": policy["plan_sha256"], "rationale_sha256": policy["rationale_sha256"],
        "hardest_color_negatives_sha256": value.sha(candidate / "prepare/hardest-color-negatives.json"),
        "hardest_color_negative_audit_sha256": value.sha(candidate / "prepare/hardest-color-negative-audit.json"),
        "negative_records_sha256": negative["negative_records_sha256"],
        "total_contexts": 512, "contexts_without_eligible_questions": 0,
        "distinct_string_token_collisions": 0,
        "production_source_sha256": policy["production_source_sha256"],
        "production_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "frozen_train_sha256": value.sha(root / "campaign-v10/data/train.json"),
        "schedule_rows": 128, "unique_base_ids": 128, "unique_factual_identities": 256,
        "length_counts": {str(length): 32 for length in value.LENGTHS},
        "assignment_seed": config["assignment_seed"], "order_seed": config["order_seed"],
        "base_to_length_assignment_sha256": config["base_to_length_assignment_sha256"],
        "update_order_sha256": config["update_order_sha256"],
        "questions_per_update": 32, "supervised_tokens_per_update": 64,
        "total_questions": 4096, "total_supervised_tokens": 8192,
        "development_or_final_text_used": False, "captures_or_tensors_written": False,
        "eligible_questions": 4096, "total_negatives": 20480, "min_negatives": 5, "max_negatives": 5,
        "minimum_eligible_per_context": 8, "maximum_eligible_per_context": 8,
        **augmentation_hashes,
        "augmentation_records_sha256": value.hash_json(augmentations),
        "augmentation_policy_sha256": value.hash_json(value.AUGMENTATION_POLICY),
        "augmentation_seed": 202610052, "permutations_checked": 128,
        "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "production_teacher_forcing_supervision_checked": True,
        "contexts_per_update": 4, "equal_context_weight": .25,
        "context_order": value.AUGMENTATION_POLICY["context_order"],
    }
    audit.update({
        "record_order_config_comparison": value._record_order_config_comparison(root, config, source / "policy.json"),
        "prior_record_order_preparation_sha256": {key: evidence[key] for key in (
            "record_order_schedule_sha256", "record_order_augmentations_sha256", "record_order_augmentation_audit_sha256")},
        "prior_schedule_and_augmentation_byte_identity": True,
        "all_record_colors_checked_per_suffix": True, "gold_excluded_from_candidates": True,
        "candidate_token_ids_sorted_unique": True,
    })
    write(candidate / "prepare/independent-audit.json", audit)
    for index, (prefix, phase, stages, status) in enumerate((
        ("prepare-hardest-record-color-v1", "prepare", ("prepare",), "complete"),
        ("audit-hardest-record-color-v1", "audit", ("independent_preparation",), "complete"),
        ("hardest-record-color-v1", "gpu", ("smoke", "train"), "training_complete_evaluation_pending"),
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
                write(root / f"hardest-record-color-v1-{stage}-exit.json", record)
            receipt["completed"].append(record)
        if phase != "audit":
            receipt.update(stage=stages[-1], worker_pid=receipt["completed"][-1]["worker_pid"],
                           command=[str(root / "runtime-v2/bin/python"), "-u",
                                    str(source / "train_hardest_record_color_v1.py"), "--root", str(root),
                                    "--output", str(candidate), "--policy", str(source / "policy.json"),
                                    "--stage", stages[-1]])
        write(root / f"{prefix}-supervisor.json", receipt)


def training_fixture(tmp_path: Path) -> tuple[Any, Path]:
    torch = pytest.importorskip("torch")
    value = module()
    root = tmp_path
    paths = value._paths(root)
    policy_path = root / "hardest-record-color-src-v1/policy.json"
    trainer_path = root / "hardest-record-color-src-v1/train_hardest_record_color_v1.py"
    trainer_path.parent.mkdir(parents=True)
    trainer_source = SCRIPT.with_name("train_hardest_record_color_v1.py").read_text()
    finite_metrics = next(node for node in ast.parse(trainer_source).body
                          if isinstance(node, ast.FunctionDef) and node.name == "_finite_metrics")
    metric_source = ast.get_source_segment(trainer_source, finite_metrics)
    assert metric_source is not None
    import_sources = []
    for name in ("sha", "objective_module"):
        node = next(node for node in ast.parse(trainer_source).body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
        source = ast.get_source_segment(trainer_source, node)
        assert source is not None
        import_sources.append(source)
    trainer_path.write_text(
        "import hashlib, importlib, json, math, sys\nfrom pathlib import Path\nfrom typing import Any\n"
        f"EVIDENCE_POLICY_PATHS = {frozen_trainer().EVIDENCE_POLICY_PATHS!r}\n"
        f"NEIGHBOR_OBJECTIVE_SHA256 = {value.sha(SCRIPT.with_name('neighbor_margin_objective_v1.py'))!r}\n"
        + "\n".join(import_sources) + "\n"
        "def _load_bound(root, output, policy_path):\n"
        "    objective_module()\n"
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
        "schema_version": value.TRAIN_SCHEMA, "candidate": "hardest-record-color-v1",
        "parent_campaign": value.PARENT, "adaptive_candidate": True,
        "causal_length_claim": False, "checkpoint_steps": list(value.STEPS),
        "development_or_final_evaluated": False, "source": "/models/source",
        "target": "/models/target", "rank": 64, "seed": 11,
        "parent_checkpoint_sha256": parent_checkpoint_hash,
        "lr": 3.75e-6,
        "objective_policy": dict(value.OBJECTIVE_POLICY),
        "augmentation": dict(value.AUGMENTATION_POLICY),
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
            value.SCIENTIFIC_CHANGE
        ),
        "updates": 128, "checkpoint_steps": list(value.STEPS),
        "lengths": list(value.LENGTHS), "cases_per_length": 32,
        "optimizer": config["optimizer_policy"], "objective": config["objective_policy"],
        "augmentation": config["augmentation"],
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
            "case": {"id": case_id}, "counterfactual": {"id": case_id + "-counterfactual"},
        })
        events.append({
            "step": step, "base_id_sha256": value.hashlib.sha256(base_id.encode()).hexdigest(),
            "case_id_sha256": value.hashlib.sha256(case_id.encode()).hexdigest(), "assigned_length": length,
            "metrics": metrics(),
            "cuda_peak_memory": {
                str(index): {"allocated_bytes": 1, "reserved_bytes": 1}
                for index in range(4)
            },
        })
        coverage.append({
            "step": step, "base_id_sha256": value.hashlib.sha256(base_id.encode()).hexdigest(), "assigned_length": length,
            "contexts": 4, "questions": 32, "supervised_tokens": 64,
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
    assert config["candidate"] == "hardest-record-color-v1"
    assert [path.name for path in checkpoints] == [f"step-{step:05d}.pt" for step in value.STEPS]
    assert provenance["state_proof_sha256"] == value.sha(value._paths(root)["state_proof"])


def test_verify_training_rejects_checkpoint_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    checkpoint = root / "hardest-record-color-v1/train/checkpoints/step-00064.pt"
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
    value.TRAINING_DONE_SHA256 = value.sha(paths["train_done"])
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
    value.TRAINING_CONFIG_SHA256 = value.sha(paths["config"])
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
    value.TRAINING_CONFIG_SHA256 = value.sha(paths["config"])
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
    value.TRAINING_CONFIG_SHA256 = value.sha(paths["config"])
    with pytest.raises(ValueError, match="non-objective config"):
        value.verify_training(root)


def test_final_admission_rejects_any_rejected_verdict_without_final_data(tmp_path):
    value = module()
    output = tmp_path / "hardest-record-color-evaluation-v1"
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
    root, output = tmp_path, tmp_path / "hardest-record-color-evaluation-v1"
    stage = output / "development"
    for name in ("selection.json", "paired-cases.json", "paired-summary.json", "ACCEPTED.json"):
        write(stage / name, {"name": name})
    (stage / "paired-rows.jsonl").write_text("{}\n")
    write(output / "provenance.json", {"valid": True})
    write(root / "hardest-record-color-v1/train/DONE.json", {"complete": True})
    accepted = {"selection": {"checkpoint_sha256": "a" * 64}}
    gates = {f"gate-{index}": True for index in range(79)}
    audit = {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": "hardest-record-color-evaluation-v1", "protocol_valid": True,
        "scientific_acceptance_passed": True, "acceptance_gates": gates,
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_rows_sha256": value.sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": "a" * 64,
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "provenance_sha256": value.sha(output / "provenance.json"),
        "candidate_train_done_sha256": value.sha(root / "hardest-record-color-v1/train/DONE.json"),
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
    output = root / "hardest-record-color-evaluation-v1"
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
    ("hardest_color_margin_weight", .2), ("mse_weight", .1), ("contexts_per_update", 2),
    ("ce_questions_per_update", 16), ("supervised_tokens_per_update", 32),
    ("equal_context_weight", .5), ("optimizer_steps_per_update", 4),
    ("sequential_capture_backward", False),
])
def test_objective_policy_cannot_change(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    config["objective_policy"][field] = replacement
    with pytest.raises(ValueError, match="objective changed"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


def test_record_order_helper_rejects_unbound_trainer(tmp_path):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    trainer = root / "hardest-record-color-src-v1/train_hardest_record_color_v1.py"
    trainer.write_text(trainer.read_text() + "# mutation\n")
    with pytest.raises(ValueError, match="trainer hash differs"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("field,replacement", [
    ("ce", float("nan")), ("mse", -.01), ("hinge", -.01), ("loss", 1.0125),
    ("contexts", 2), ("questions", 16), ("supervised_tokens", 32),
    ("equal_context_weight", .5), ("mse_weight", .1), ("hardest_color_margin_weight", .2),
    ("eligible_questions", 0), ("active_questions", 29), ("gradient_norm", 0.0),
    ("contexts", True), ("hardest_color_margin", 2.0),
])
@pytest.mark.parametrize("stage", ["smoke", "train"])
def test_four_context_metrics_gate_every_smoke_and_training_update(tmp_path, field, replacement, stage):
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
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("field,replacement", [
    ("validation_passed", False), ("cpu_only", False), ("cuda_initialized", True),
    ("development_or_final_text_used", True), ("captures_or_tensors_written", True),
    ("total_contexts", 255), ("schedule_rows", 127), ("unique_factual_identities", 255),
    ("total_questions", 1024), ("total_supervised_tokens", 2048),
    ("contexts_without_eligible_questions", 1), ("distinct_string_token_collisions", 1),
    ("completed_predecessor_evidence_sha256", {}), ("predecessor_rejection_sha256", {}),
    ("minimum_eligible_per_context", 1), ("trainer_sha256", "0" * 64),
    ("augmentation_seed", 202610053), ("permutations_checked", 127),
    ("fixed_positions", 1), ("preserved_directed_adjacencies", 1),
    ("non_fact_bytes_preserved", False), ("qa_mapping_preserved", False),
    ("source_target_token_geometry_preserved", False),
    ("production_teacher_forcing_supervision_checked", False),
    ("contexts_per_update", 2), ("equal_context_weight", .5),
    ("augmentation_records_sha256", "0" * 64), ("augmentation_policy_sha256", "0" * 64),
    ("record_order_augmentations_sha256", "0" * 64),
    ("record_order_augmentation_audit_sha256", "0" * 64),
])
def test_cpu_preparation_claims_are_mandatory(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    path = root / "hardest-record-color-v1/prepare/independent-audit.json"
    audit = value.read(path)
    audit[field] = replacement
    write(path, audit)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="independent record-order preparation audit differs"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("receipt_name,field,replacement", [
    ("prepare-hardest-record-color-v1", "status", "running"),
    ("audit-hardest-record-color-v1", "status", "failed"),
    ("hardest-record-color-v1", "status", "running"),
    ("hardest-record-color-v1", "completed", []),
    ("hardest-record-color-v1", "source_manifest_sha256", "0" * 64),
    ("hardest-record-color-v1", "predecessor_rejection_sha256", {}),
    ("hardest-record-color-v1", "production_manifest_sha256", "0" * 64),
    ("hardest-record-color-v1", "development_or_final_evaluated", True),
    ("hardest-record-color-v1", "started", 110.0),
    ("hardest-record-color-v1", "finished", float("nan")),
    ("hardest-record-color-v1", "command", []),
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
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("stage", ["prepare", "smoke", "train"])
def test_terminal_exit_receipt_cannot_be_replaced(tmp_path, stage):
    value, root = training_fixture(tmp_path)
    path = root / f"hardest-record-color-v1-{stage}-exit.json"
    receipt = value.read(path)
    receipt["done_sha256"] = "0" * 64
    write(path, receipt)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="terminal exit binding"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


def test_terminal_cpu_audit_hash_cannot_be_rebound(tmp_path):
    value, root = training_fixture(tmp_path)
    path = root / "audit-hardest-record-color-v1-supervisor.json"
    receipt = value.read(path)
    receipt["completed"][0]["audit_sha256"] = "0" * 64
    write(path, receipt)
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="terminal audit binding"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("artifact", ["source", "config", "objective", "production", "hybrid"])
def test_pinned_inputs_cannot_be_mutated(tmp_path, artifact):
    value, root = training_fixture(tmp_path)
    paths = {
        "source": root / "hardest-record-color-src-v1/deployment-manifest.json",
        "config": root / "hardest-record-color-v1/config.json",
        "objective": root / "hardest-record-color-src-v1/hardest_record_color_objective_v1.py",
        "production": root / "src-v10/frozen.py",
        "hybrid": root / "neighbor-kv-hybrid-v1/independent-validation.json",
    }
    paths[artifact].write_bytes(paths[artifact].read_bytes() + b" ")
    config = value.read(value._paths(root)["config"])
    with pytest.raises(ValueError, match="binding differs|source differs|evidence differs|hash pins differ"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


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
    output = tmp_path / "hardest-record-color-evaluation-v1"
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


def test_actual_frozen_source_and_prepared_config_pins():
    value = module()
    base = SCRIPT.parent
    assert value.TRAINER_SHA256 == value.sha(base / "train_hardest_record_color_v1.py")
    assert value.OBJECTIVE_SHA256 == value.sha(base / "hardest_record_color_objective_v1.py")
    assert value.TRAINING_SOURCE_SHA256 == value.sha(base / "deployment-manifest-hardest-record-color-v1.json")
    assert value.TRAINING_CONFIG_SHA256 == value.sha(base / "remote-evidence/hardest-record-color-v1/config.json")
    config = value.read(base / "remote-evidence/hardest-record-color-v1/config.json")
    trainer = frozen_trainer()
    assert value.OBJECTIVE_POLICY == config["objective_policy"] == trainer.OBJECTIVE_POLICY
    assert value.AUGMENTATION_POLICY == config["augmentation"] == trainer.AUGMENTATION_POLICY
    assert value.SCIENTIFIC_CHANGE == trainer.SCIENTIFIC_CHANGE
    done_path = base / "remote-evidence/hardest-record-color-v1/train/DONE.json"
    assert value.TRAINING_DONE_SHA256 == value.sha(done_path)
    assert value.TRAINING_CHECKPOINT_SHA256 == value.read(done_path)["checkpoint_sha256"]


@pytest.mark.parametrize("pin", ["TRAINING_CONFIG_SHA256", "TRAINING_DONE_SHA256", "TRAINING_CHECKPOINT_SHA256"])
def test_unresolved_training_pin_is_fail_closed_before_file_or_model_access(tmp_path, monkeypatch, pin):
    value = module()
    value.TRAINING_CONFIG_SHA256 = value.TRAINING_DONE_SHA256 = "a" * 64
    value.TRAINING_CHECKPOINT_SHA256 = {f"step-{step:05d}.pt": "b" * 64 for step in value.STEPS}
    setattr(value, pin, None)
    monkeypatch.setattr(value, "read", lambda path: pytest.fail("unresolved admission read a file"))
    monkeypatch.setattr(value, "sha", lambda path: pytest.fail("unresolved admission hashed a file"))
    with pytest.raises(ValueError, match="pins are unresolved"):
        value.verify_training(tmp_path)


@pytest.mark.parametrize("field,replacement", [
    ("seed", 202610053), ("same_permutation_for_counterfactual", False),
    ("fixed_positions_allowed", 1), ("original_directed_adjacent_pairs_allowed", 1),
    ("token_or_outcome_based_retries", True), ("equal_context_weight", .5),
])
def test_frozen_augmentation_policy_cannot_change(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    config["augmentation"][field] = replacement
    with pytest.raises(ValueError, match="augmentation changed"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("stage,field,replacement,message", [
    ("train", "context_id_sha256", ["wrong"] * 4, "observed contexts"),
    ("train", "context_source_tokens", [1] * 4, "observed contexts"),
    ("train", "context_target_tokens", [1] * 4, "observed contexts"),
    ("train", "augmentation_record_sha256", "0" * 64, "augmentation record"),
    ("train", "counterfactual_target_tokens", 1, "augmentation record"),
    ("smoke", "context_id_sha256", ["wrong"] * 4, "observed contexts"),
    ("smoke", "context_target_tokens", [1] * 4, "observed contexts"),
    ("smoke", "counterfactual_case_id_sha256", "wrong", "observed contexts"),
    ("smoke", "actual_target_tokens", 1, "smoke context"),
])
def test_live_contexts_must_match_audited_augmentation(tmp_path, stage, field, replacement, message):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    if stage == "train":
        rows = value.jsonl(paths["events"])
        rows[63][field] = replacement
        paths["events"].write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        smoke = value.read(paths["smoke_result"])
        smoke[field] = replacement
        write(paths["smoke_result"], smoke)
    with pytest.raises(ValueError, match=message):
        value._verify_augmented_training(root, value.read(paths["config"]))


@pytest.mark.parametrize("field,replacement", [
    ("loss", 1.0125), ("eligible_questions", 9), ("equal_context_weight", .5),
])
def test_loss_and_eligible_counts_independently_recompute(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    rows = value.jsonl(paths["events"])
    rows[0]["metrics"][field] = replacement
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="loss/metric proof differs"):
        value._verify_augmented_training(root, value.read(paths["config"]))


@pytest.mark.parametrize("field,replacement", [
    ("contexts_per_update", 2), ("questions_per_update", 16),
    ("supervised_tokens_per_update", 32), ("record_order_augmentations_sha256", "0" * 64),
    ("record_order_augmentation_audit_sha256", "0" * 64),
])
def test_train_done_requires_four_context_proofs(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    done = value.read(paths["train_done"])
    done[field] = replacement
    write(paths["train_done"], done)
    with pytest.raises(ValueError, match="training augmentation binding differs"):
        value._verify_augmented_training(root, value.read(paths["config"]))


def test_scientific_evaluation_functions_remain_identical():
    original = ast.parse(SCRIPT.with_name("evaluate_attention_response_v1.py").read_text())
    successor = ast.parse(SCRIPT.read_text())
    old = {node.name: node for node in original.body if isinstance(node, ast.FunctionDef)}
    new = {node.name: node for node in successor.body if isinstance(node, ast.FunctionDef)}
    for name in ("production", "_configure", "select_candidate", "_args", "_load_checkpoint",
                 "_paired_cases", "final"):
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    assert ast.dump(old["development"]) == ast.dump(new["development"])












def test_verified_trainer_sibling_lookup_works_without_path_change(tmp_path, monkeypatch):
    value, root = training_fixture(tmp_path)
    source = root / "hardest-record-color-src-v1"
    names = ("hardest_record_color_objective_v1", "neighbor_margin_objective_v1")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    isolated = [entry for entry in sys.path
                if Path(entry or ".").resolve() not in {SCRIPT.parent.resolve(), source.resolve()}]
    monkeypatch.setattr(sys, "path", isolated)
    torch = pytest.importorskip("torch")
    assert not torch.cuda.is_initialized()
    _, _, provenance = value.verify_training(root)
    assert "runtime_recovery" not in provenance
    assert provenance["hardest_record_color_objective_sha256"] == value.OBJECTIVE_SHA256
    assert len(provenance["completed_predecessor_evidence_sha256"]) == 53
    assert sys.path == isolated and all(name not in sys.modules for name in names)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("name", ["hardest_record_color_objective_v1", "neighbor_margin_objective_v1"])
@pytest.mark.parametrize("wrong_field", ["file", "spec", "both"])
def test_wrong_cached_sibling_origin_is_refused(tmp_path, monkeypatch, name, wrong_field):
    value, root = training_fixture(tmp_path)
    source = root / "hardest-record-color-src-v1"
    path = source / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec
    cached = importlib.util.module_from_spec(spec)
    if wrong_field in {"file", "both"}:
        cached.__file__ = str(tmp_path / "unrelated.py")
    if wrong_field in {"spec", "both"}:
        spec.origin = str(tmp_path / "unrelated.py")
    monkeypatch.setitem(sys.modules, name, cached)
    config = value.read(value._paths(root)["config"])
    before = list(sys.path)
    with pytest.raises(ValueError, match="unrelated origin"):
        value.verify_hardest_record_color_training(root, config, Path(config["policy_path"]))
    assert sys.modules[name] is cached and sys.path == before


def sibling_fixture(value, root, monkeypatch):
    source = root / "siblings"
    source.mkdir()
    names = ("neighbor_margin_objective_v1", "hardest_record_color_objective_v1")
    (source / f"{names[0]}.py").write_text("VALUE = 17\n")
    (source / f"{names[1]}.py").write_text("from neighbor_margin_objective_v1 import VALUE\n")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    hashes = {f"{name}.py": value.sha(source / f"{name}.py") for name in names}
    return source, names, hashes


@pytest.mark.parametrize("failure", ["import", "body", "hash"])
def test_verified_sibling_import_state_is_restored_on_failure(tmp_path, monkeypatch, failure):
    value = module()
    source, names, hashes = sibling_fixture(value, tmp_path, monkeypatch)
    if failure == "import":
        path = source / f"{names[1]}.py"
        path.write_text("raise RuntimeError('fixture import failure')\n")
        hashes[path.name] = value.sha(path)
    elif failure == "hash":
        hashes[f"{names[1]}.py"] = "0" * 64
    before = list(sys.path)
    with pytest.raises((RuntimeError, ValueError)):
        with value._verified_training_siblings(source, hashes):
            raise RuntimeError("fixture body failure")
    assert sys.path == before and all(name not in sys.modules for name in names)


def test_correct_cached_siblings_are_refreshed_temporarily_and_restored(tmp_path, monkeypatch):
    value = module()
    source, names, hashes = sibling_fixture(value, tmp_path, monkeypatch)
    prior = {}
    for name in names:
        spec = importlib.util.spec_from_file_location(name, source / f"{name}.py")
        assert spec
        prior[name] = importlib.util.module_from_spec(spec)
        prior[name].VALUE = -1
        monkeypatch.setitem(sys.modules, name, prior[name])
    before = list(sys.path)
    with value._verified_training_siblings(source, hashes):
        for name in names:
            assert sys.modules[name] is not prior[name]
            assert sys.modules[name].VALUE == 17
    assert all(sys.modules[name] is prior[name] for name in names) and sys.path == before




@pytest.mark.parametrize("field,replacement", [
    ("target_forwards", 31), ("eligible_questions", 31), ("total_negatives", 159),
    ("min_negatives", 4), ("max_negatives", 6),
])
def test_hardest_color_update_counts_match_private_preparation(tmp_path, field, replacement):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    events = value.jsonl(paths["events"])
    events[77]["metrics"][field] = replacement
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    with pytest.raises(ValueError, match="loss/metric proof differs"):
        value._verify_augmented_training(root, value.read(paths["config"]))


@pytest.mark.parametrize("field", ["case_id", "base_id", "counterfactual_case_id", "context_ids"])
@pytest.mark.parametrize("stage", ["smoke", "train"])
def test_raw_training_identity_fields_are_refused(tmp_path, field, stage):
    value, root = training_fixture(tmp_path)
    paths = value._paths(root)
    if stage == "train":
        events = value.jsonl(paths["events"])
        events[0][field] = "private-fixture-identifier"
        paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    else:
        smoke = value.read(paths["smoke_result"])
        smoke[field] = "private-fixture-identifier"
        write(paths["smoke_result"], smoke)
    with pytest.raises(ValueError, match="observed contexts"):
        value._verify_augmented_training(root, value.read(paths["config"]))


@pytest.mark.parametrize("mutation", ["unknown_key", "missing_key", "nested_bool", "scalar"])
def test_full_record_order_config_delta_is_strict(tmp_path, mutation):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    if mutation == "unknown_key":
        config["new_unapproved_parameter"] = 1
    elif mutation == "missing_key":
        del config["rank"]
    elif mutation == "nested_bool":
        config["optimizer_policy"]["foreach"] = 0
    else:
        config["rank"] = 32
    with pytest.raises(ValueError, match="non-objective config"):
        value._record_order_config_comparison(root, config, Path(config["policy_path"]))


@pytest.mark.parametrize("artifact", ["train_done", "checkpoint_map"])
def test_completed_training_hash_pins_reject_coherent_rebinding(tmp_path, artifact):
    value, root = training_fixture(tmp_path)
    path = value._paths(root)["train_done"]
    done = value.read(path)
    if artifact == "train_done":
        done["extra"] = True
    else:
        done["checkpoint_sha256"]["step-00032.pt"] = "0" * 64
    write(path, done)
    if artifact == "checkpoint_map":
        value.TRAINING_DONE_SHA256 = value.sha(path)
    with pytest.raises(ValueError, match="hash pins differ"):
        value._verify_training_hash_pins(root)


def test_actual_config_changes_only_approved_objective_and_artifact_fields():
    value = module()
    root = SCRIPT.parent / "remote-evidence"
    current = value.read(root / "hardest-record-color-v1/config.json")
    prior = value.read(root / "record-order-v1/config.json")
    changed = {"schema_version", "candidate", "objective_policy", "policy_path", "policy_sha256"}
    removed = {"neighbor_negatives_sha256", "neighbor_negative_audit_sha256"}
    added = {"hardest_color_negatives_sha256", "hardest_color_negative_audit_sha256"}
    assert set(current) == (set(prior) - removed) | added
    assert all(json.dumps(current[key], sort_keys=True) == json.dumps(prior[key], sort_keys=True)
               for key in set(prior) - changed - removed)
    assert value.PREDECESSOR_CONFIG_SHA256 == value.sha(root / "record-order-v1/config.json")
