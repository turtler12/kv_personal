from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("evaluate_neighbor_margin_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("evaluate_length_adaptation_v1_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def training_fixture(tmp_path: Path) -> tuple[Any, Path]:
    torch = pytest.importorskip("torch")
    value = module()
    root = tmp_path
    paths = value._paths(root)
    policy_path = root / "neighbor-margin-src-v1/policy.json"
    trainer_path = root / "neighbor-margin-src-v1/train_neighbor_margin_v1.py"
    trainer_path.parent.mkdir(parents=True)
    trainer_path.write_text(
        "import json\n"
        "def _load_bound(root, output, policy_path):\n"
        "    return json.loads((output / 'config.json').read_text()), {}\n"
        "def _finite_metrics(metrics):\n"
        "    assert metrics['questions'] == 16 and metrics['supervised_tokens'] == 32\n"
        "    assert abs(metrics['loss'] - metrics['ce'] - .05 * metrics['mse'] - .1 * metrics['hinge']) < 1e-8\n"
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
        "schema_version": value.TRAIN_SCHEMA, "candidate": "neighbor-margin-v1",
        "parent_campaign": value.PARENT, "adaptive_candidate": True,
        "causal_length_claim": False, "checkpoint_steps": list(value.STEPS),
        "development_or_final_evaluated": False, "source": "/models/source",
        "target": "/models/target", "rank": 64, "seed": 11,
        "parent_checkpoint_sha256": parent_checkpoint_hash,
        "lr": 3.75e-6,
        "objective_policy": {
            "function": "neighbor_margin_objective_v1.train_update", "ce_questions_per_update": 16,
            "supervised_tokens_per_update": 32, "mse_weight": 0.05,
            "neighbor_margin_weight": 0.1, "neighbor_margin": 1.0,
            "equal_context_weight": 0.5, "gradient_clip_norm": 1.0,
        },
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
            "add fixed train-only preceding-record answer margin; all other protocol fields unchanged"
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
        "metrics": {"loss": 1.0, "ce": .9, "mse": 2.0, "hinge": 0.0,
                    "questions": 16, "supervised_tokens": 32},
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
            "metrics": {"loss": 1.0, "ce": .9, "mse": 2.0, "gradient_norm": .5, "hinge": 0.0,
                        "questions": 16, "supervised_tokens": 32},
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
    assert config["candidate"] == "neighbor-margin-v1"
    assert [path.name for path in checkpoints] == [f"step-{step:05d}.pt" for step in value.STEPS]
    assert provenance["state_proof_sha256"] == value.sha(value._paths(root)["state_proof"])


def test_verify_training_rejects_checkpoint_tamper(tmp_path):
    value, root = training_fixture(tmp_path)
    checkpoint = root / "neighbor-margin-v1/train/checkpoints/step-00064.pt"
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
    output = tmp_path / "neighbor-margin-evaluation-v1"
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


def test_independent_audit_binds_every_completed_development_artifact(tmp_path):
    value = module()
    root, output = tmp_path, tmp_path / "neighbor-margin-evaluation-v1"
    stage = output / "development"
    for name in ("selection.json", "paired-cases.json", "paired-summary.json", "ACCEPTED.json"):
        write(stage / name, {"name": name})
    (stage / "paired-rows.jsonl").write_text("{}\n")
    write(output / "provenance.json", {"valid": True})
    write(root / "neighbor-margin-v1/train/DONE.json", {"complete": True})
    accepted = {"selection": {"checkpoint_sha256": "a" * 64}}
    gates = {"gate": True}
    audit = {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": "neighbor-margin-evaluation-v1", "protocol_valid": True,
        "scientific_acceptance_passed": True, "acceptance_gates": gates,
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_rows_sha256": value.sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": "a" * 64,
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "provenance_sha256": value.sha(output / "provenance.json"),
        "candidate_train_done_sha256": value.sha(root / "neighbor-margin-v1/train/DONE.json"),
    }
    write(output / "independent-development-validation.json", audit)
    assert value.require_independent_audit(root, output, accepted, gates) == audit
    audit["paired_rows_sha256"] = "0" * 64
    write(output / "independent-development-validation.json", audit)
    with pytest.raises(ValueError, match="independent development audit differs"):
        value.require_independent_audit(root, output, accepted, gates)


def test_development_honors_production_summary_contract(tmp_path, monkeypatch):
    value = module()
    root = tmp_path
    output = root / "neighbor-margin-evaluation-v1"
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
        _development_acceptance=lambda summary, rows: {"gate": len(rows) == 3840},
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


def test_neighbor_objective_weight_cannot_change(tmp_path):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    config["objective_policy"]["neighbor_margin_weight"] = 0.2
    with pytest.raises(ValueError, match="objective changed"):
        value.verify_neighbor_training(root, config, Path(config["policy_path"]))


def test_neighbor_helper_rejects_unbound_trainer(tmp_path):
    value, root = training_fixture(tmp_path)
    config = value.read(value._paths(root)["config"])
    trainer = root / "neighbor-margin-src-v1/train_neighbor_margin_v1.py"
    trainer.write_text(trainer.read_text() + "# mutation\n")
    with pytest.raises(ValueError, match="trainer hash differs"):
        value.verify_neighbor_training(root, config, Path(config["policy_path"]))
