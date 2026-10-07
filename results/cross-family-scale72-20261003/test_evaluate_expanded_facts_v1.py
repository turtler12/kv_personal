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


SCRIPT = Path(__file__).with_name("evaluate_expanded_facts_v1.py")


def load(path: Path = SCRIPT) -> Any:
    spec = importlib.util.spec_from_file_location("expanded_evaluator_tested", path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def metrics() -> dict[str, Any]:
    return {"loss": 1.0, "ce": .9, "mse": 2.0, "hinge": 0.0, "gradient_norm": .5,
            "contexts": 4, "questions": 32, "supervised_tokens": 64,
            "eligible_questions": 32, "active_questions": 0, "mean_margin": 1.5, "minimum_margin": 1.1,
            "hardest_color_margin": 1.0, "hardest_color_margin_weight": .1,
            "mse_weight": .05, "equal_context_weight": .25, "target_forwards": 32,
            "total_negatives": 160, "min_negatives": 5, "max_negatives": 5}


def augmented_fixture(value: Any, root: Path) -> dict[str, Any]:
    folder = root / value.CANDIDATE
    schedule, augmentations, negatives, events, coverage = [], [], [], [], []
    for step in range(1, 513):
        length = value.LENGTHS[(step - 1) % 4]
        base, case = f"test-base-{step}", f"test-case-{step}"
        item = {"update": step, "base_id": base, "assigned_length": length,
                "case": {"id": case}, "counterfactual": {"id": case + "-counterfactual"}}
        schedule.append(item)
        record = {"update": step, "base_id_sha256": digest(base), "assigned_length": length,
                  "context_order": value.CONTEXT_ORDER, "source_tokens": [length + 1] * 4,
                  "target_tokens": [length] * 4}
        if step in (8, 12):
            record["target_tokens"][2] += 7
        augmentations.append(record)
        for context in value.CONTEXT_ORDER:
            negatives.append({"update": step, "base_id_sha256": digest(base), "context": context,
                              "eligible_count": 8, "min_negatives": 5, "max_negatives": 5,
                              "total_negatives": 40})
        event = {"step": step, "base_id_sha256": digest(base), "case_id_sha256": digest(case),
                 "counterfactual_case_id_sha256": digest(case + "-counterfactual"),
                 "context_id_sha256": [digest(identifier) for identifier in (
                     case, case + "-counterfactual", case + "-record-order", case + "-record-order-counterfactual")],
                 "assigned_length": length, "source_tokens": record["source_tokens"][0],
                 "target_tokens": record["target_tokens"][0],
                 "counterfactual_source_tokens": record["source_tokens"][1],
                 "counterfactual_target_tokens": record["target_tokens"][1],
                 "context_source_tokens": record["source_tokens"], "context_target_tokens": record["target_tokens"],
                 "augmentation_record_sha256": value.hash_json(record), "metrics": metrics(),
                 "cuda_peak_memory": {str(device): {"allocated_bytes": 1, "reserved_bytes": 2} for device in range(4)}}
        events.append(event)
        coverage.append({"step": step, "base_id_sha256": digest(base), "assigned_length": length,
                         "contexts": 4, "questions": 32, "supervised_tokens": 64})
    for name, rows in (("schedule", schedule), ("record-order-augmentations", augmentations),
                       ("hardest-color-negatives", negatives)):
        write(folder / f"prepare/{name}.json", rows)
    write(folder / "prepare/record-order-augmentation-audit.json", {"updates": 512})
    write(folder / "prepare/hardest-color-negative-audit.json", {"eligible_questions": 16384, "total_negatives": 81920})
    write(folder / "train/coverage.json", coverage)
    (folder / "train/events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    smoke = copy.deepcopy(events[7])
    smoke.pop("step")
    smoke.update(selected_update=8, selection_rule="largest_8k_max_target_tokens_then_earliest_update")
    write(folder / "smoke/result.json", smoke)
    return {field: value.sha(folder / "prepare" / name) for field, name in (
        ("schedule_sha256", "schedule.json"), ("record_order_augmentations_sha256", "record-order-augmentations.json"),
        ("record_order_augmentation_audit_sha256", "record-order-augmentation-audit.json"),
        ("hardest_color_negatives_sha256", "hardest-color-negatives.json"),
        ("hardest_color_negative_audit_sha256", "hardest-color-negative-audit.json"))}


def test_draft_refuses_all_unresolved_pins_before_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = load()
    monkeypatch.setattr(value, "TRAINING_CONFIG_SHA256", None)
    monkeypatch.setattr(value, "TRAINING_DONE_SHA256", None)
    monkeypatch.setattr(value, "TRAINING_CHECKPOINT_SHA256", dict.fromkeys(value.TRAINING_CHECKPOINT_SHA256))
    monkeypatch.setattr(value, "TRAINING_PROOF_SHA256", dict.fromkeys(value.TRAINING_PROOF_SHA256))
    assert len(value.unresolved_pins()) == 17
    monkeypatch.setattr(value, "sha", lambda _: pytest.fail("read attempted before pin admission"))
    monkeypatch.setattr(value, "read", lambda _: pytest.fail("read attempted before pin admission"))
    with pytest.raises(ValueError, match="unresolved"):
        value.verify_training(tmp_path)
    with pytest.raises(ValueError, match="unresolved"):
        value.development(tmp_path, tmp_path / value.EVALUATION)
    assert not (tmp_path / value.EVALUATION).exists()


@pytest.mark.parametrize("entry", ["direct", "cli", "training"])
def test_final_disabled_before_reads_or_output_even_after_pins_filled(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    value = load()
    monkeypatch.setattr(value, "_verify_training_hash_pins", lambda _: None)
    monkeypatch.setattr(value, "read", lambda _: pytest.fail("final admission read"))
    output = tmp_path / value.EVALUATION
    with pytest.raises(ValueError, match="final admission is disabled"):
        if entry == "direct":
            value.final(tmp_path, output)
        elif entry == "cli":
            value.main(["--root", str(tmp_path), "--output", str(output), "--stage", "final"])
        else:
            value.verify_training(tmp_path, allow_final_data=True)
    assert not output.exists()


def test_pin_inventory_cannot_drop_an_unresolved_checkpoint_or_receipt() -> None:
    value = load()
    value.TRAINING_CHECKPOINT_SHA256.pop("step-00512.pt")
    value.TRAINING_PROOF_SHA256.pop("expanded-facts-v1-audit-exit.json")
    assert {"checkpoint_inventory", "terminal_proof_inventory"} <= set(value.unresolved_pins())


def test_known_source_pins_match_actual_frozen_local_artifacts() -> None:
    value = load()
    for filename, expected in (
        ("deployment-manifest-expanded-facts-v1.json", value.TRAINING_SOURCE_SHA256),
        ("expanded-facts-policy-v1.json", value.TRAINING_POLICY_SHA256),
        ("prepare_expanded_facts_v1.py", value.PREPARER_SHA256),
        ("train_expanded_facts_v1.py", value.TRAINER_SHA256),
        ("audit_expanded_facts_preparation_v1.py", value.PREPARATION_AUDITOR_SHA256),
        ("hardest_record_color_objective_v1.py", value.OBJECTIVE_SHA256)):
        assert value.sha(SCRIPT.with_name(filename)) == expected


def test_complete_expanded_coverage_and_largest_context_smoke(tmp_path: Path) -> None:
    value = load()
    config = augmented_fixture(value, tmp_path)
    legacy = load(SCRIPT.with_name("train_hardest_record_color_v1.py"))
    result = value._verify_augmented_training(tmp_path, config, legacy)
    assert result["smoke_selected_update"] == 8  # All four contexts count; earliest of two maxima.
    assert result["training_total_questions"] == 16384
    assert result["training_total_supervised_tokens"] == 32768
    assert result["training_total_contexts"] == 2048


@pytest.mark.parametrize("mutation", ["partial", "duplicate", "wrong_smoke", "later_tie", "raw_id",
                                      "wrong_context_id", "old_context_count", "bad_candidates", "missing_gpu",
                                      "bool_step", "rebound_negative_context", "private_hash"])
def test_expanded_product_mutations_refused(tmp_path: Path, mutation: str) -> None:
    value = load()
    config = augmented_fixture(value, tmp_path)
    paths = value._paths(tmp_path)
    events = value.jsonl(paths["events"])
    if mutation == "partial":
        events.pop()
    elif mutation == "duplicate":
        events[-1] = events[-2]
    elif mutation in ("wrong_smoke", "later_tie"):
        smoke = value.read(paths["smoke_result"])
        smoke["selected_update"] = 4 if mutation == "wrong_smoke" else 12
        write(paths["smoke_result"], smoke)
    elif mutation == "raw_id":
        events[0]["base_id"] = "test-base-1"
    elif mutation == "wrong_context_id":
        events[0]["context_id_sha256"][3] = digest("other")
    elif mutation == "old_context_count":
        events[0]["metrics"]["contexts"] = 2
    elif mutation == "bad_candidates":
        events[0]["metrics"]["total_negatives"] -= 1
    elif mutation == "missing_gpu":
        events[0]["cuda_peak_memory"].pop("3")
    elif mutation == "bool_step":
        events[0]["step"] = True
    elif mutation == "rebound_negative_context":
        path = paths["candidate"] / "prepare/hardest-color-negatives.json"
        records = value.read(path)
        records[0]["context"] = "counterfactual"
        write(path, records)
        config["hardest_color_negatives_sha256"] = value.sha(path)
    elif mutation == "private_hash":
        config["schedule_sha256"] = "0" * 64
    paths["events"].write_text("".join(json.dumps(row) + "\n" for row in events))
    with pytest.raises(ValueError):
        value._verify_augmented_training(tmp_path, config, load(SCRIPT.with_name("train_hardest_record_color_v1.py")))


def terminal_fixture(value: Any, root: Path) -> tuple[Path, dict[str, Any]]:
    stages = ("registry", "prepare", "audit", "smoke", "train")
    terminals = ("training-identity-registry-v1/DONE.json", f"{value.CANDIDATE}/prepare/DONE.json",
                 f"{value.CANDIDATE}/prepare/independent-audit.json", f"{value.CANDIDATE}/smoke/DONE.json",
                 f"{value.CANDIDATE}/train/DONE.json")
    rows = []
    for index, (stage, terminal) in enumerate(zip(stages, terminals, strict=True)):
        write(root / terminal, {"fixture_stage": stage})
        row = {"stage": stage, "worker_pid": 100 + index, "exit_code": 0,
               "started": 10 + index * 2, "finished": 11 + index * 2,
               "terminal_sha256": value.sha(root / terminal),
               "admission": {"cpu_only": True} if index < 3 else {
                   "time": 9 + index * 2, "gpus": [[str(gpu), f"GPU-{gpu}", "80000"] for gpu in range(4)],
                   "compute_processes": ""}}
        write(root / f"{value.CANDIDATE}-{stage}-exit.json", row)
        rows.append(row)
    write(root / value.CANDIDATE / "config.json", {"fixture": True})
    receipt = {"candidate": value.CANDIDATE, "source_version": value.SOURCE,
               "pid": 50, "lock_inode": 1, "started": 9, "finished": 20,
               "status": "training_complete_evaluation_pending", "stage": "complete",
               "source_manifest_sha256": value.TRAINING_SOURCE_SHA256,
               "policy_sha256": value.TRAINING_POLICY_SHA256, "development_or_final_evaluated": False,
               "completed": rows, "preparation": {
                   "prepare_done_sha256": value.sha(root / terminals[1]),
                   "independent_audit_sha256": value.sha(root / terminals[2]),
                   "config_sha256": value.sha(root / value.CANDIDATE / "config.json")}}
    path = root / f"{value.CANDIDATE}-supervisor.json"
    write(path, receipt)
    return path, receipt


def test_exact_five_stage_receipts(tmp_path: Path) -> None:
    value = load()
    terminal_fixture(value, tmp_path)
    assert len(value._verify_terminal_receipts(tmp_path)) == 6


def test_other_four_gpu_jobs_are_allowed_in_admission_telemetry(tmp_path: Path) -> None:
    value = load()
    path, receipt = terminal_fixture(value, tmp_path)
    for row in receipt["completed"][-2:]:
        row["admission"]["gpus"].extend([[str(gpu), f"GPU-{gpu}", "1"] for gpu in range(4, 8)])
        row["admission"]["compute_processes"] = "123, GPU-4, protected-job\n456, GPU-7, protected-job\n"
        write(tmp_path / f"{value.CANDIDATE}-{row['stage']}-exit.json", row)
    write(path, receipt)
    assert len(value._verify_terminal_receipts(tmp_path)) == 6


@pytest.mark.parametrize("mutation", ["missing", "old_stage", "changed_terminal", "failure", "bool_exit", "incomplete",
                                      "overlap", "finished_early", "gpu_memory", "gpu_index", "gpu_busy"])
def test_terminal_mutations_refused(tmp_path: Path, mutation: str) -> None:
    value = load()
    path, receipt = terminal_fixture(value, tmp_path)
    if mutation == "missing":
        receipt["completed"].pop(0)
    elif mutation == "old_stage":
        receipt["completed"][2]["stage"] = "independent_preparation"
    elif mutation == "changed_terminal":
        write(tmp_path / value.CANDIDATE / "train/DONE.json", {"changed": True})
    elif mutation == "failure":
        write(tmp_path / value.CANDIDATE / "prepare/audit-FAILED.json", {})
    elif mutation == "bool_exit":
        receipt["completed"][-1]["exit_code"] = False
        write(tmp_path / f"{value.CANDIDATE}-train-exit.json", receipt["completed"][-1])
    elif mutation == "overlap":
        receipt["completed"][-1]["started"] = 16
        write(tmp_path / f"{value.CANDIDATE}-train-exit.json", receipt["completed"][-1])
    elif mutation == "finished_early":
        receipt["finished"] = 18
    elif mutation.startswith("gpu_"):
        admission = receipt["completed"][-1]["admission"]
        if mutation == "gpu_memory":
            admission["gpus"][3][2] = "73999"
        elif mutation == "gpu_index":
            admission["gpus"][3][0] = "4"
        else:
            admission["compute_processes"] = "123, GPU-2, unrelated-job\n"
        write(tmp_path / f"{value.CANDIDATE}-train-exit.json", receipt["completed"][-1])
    else:
        receipt["status"] = "running"
    write(path, receipt)
    with pytest.raises(ValueError):
        value._verify_terminal_receipts(tmp_path)


def checkpoint_fixture(value: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import torch
    frozen = ["weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale"]
    state = {name: torch.tensor([1., 2.]) for name in [*frozen, "down", "up"]}
    parent = root / "parent.pt"
    torch.save({"state_dict": state}, parent)
    monkeypatch.setattr(value, "PARENT_CHECKPOINT_SHA256", value.sha(parent))
    config = {"source": "source", "target": "target", "rank": 64, "parent_checkpoint_sha256": value.sha(parent)}
    write(root / value.PARENT / "development/selection.json", {
        "step": 1024, "checkpoint": str(parent), "checkpoint_sha256": value.sha(parent)})
    reports = []
    pins = {}
    for step in value.STEPS:
        current = {name: tensor.clone() for name, tensor in state.items()}
        current["up"] += step
        path = root / value.CANDIDATE / "train/checkpoints" / f"step-{step:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": current, "step": step, "source": "source", "target": "target", "rank": 64,
                    "alignment": "overlap",
                    "config": config}, path)
        pins[path.name] = value.sha(path)
        reports.append({"step": step, "all_floating_state_finite": True, "frozen_state_bit_identical": True,
                        "frozen_state_sha256": {name: value.tensor_hash(current[name]) for name in frozen},
                        "trainable_state_sha256": {name: value.tensor_hash(current[name]) for name in ("down", "up")}})
    monkeypatch.setattr(value, "TRAINING_CHECKPOINT_SHA256", pins)
    proof = {"schema_version": value.TRAIN_SCHEMA, "checkpoint_steps": list(value.STEPS), "reports": reports,
             "all_floating_state_finite": True, "frozen_state_bit_identical_all_checkpoints": True,
             "cross_run_bit_identity_required": False, "frozen_fields": frozen}
    return config, proof, {"state_before": reports[0]}


def test_all_five_actual_checkpoint_tensors_and_parent_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = load()
    config, proof, smoke = checkpoint_fixture(value, tmp_path, monkeypatch)
    assert [path.name for path in value._verify_checkpoint_states(tmp_path, config, proof, smoke)] == [
        f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)]


@pytest.mark.parametrize("mutation", ["frozen", "nan", "step0", "payload", "proof", "pin", "unchanged",
                                      "shape", "dtype", "alignment"])
def test_checkpoint_mutations_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    import torch
    value = load()
    config, proof, smoke = checkpoint_fixture(value, tmp_path, monkeypatch)
    step = 0 if mutation == "step0" else 128
    path = tmp_path / value.CANDIDATE / "train/checkpoints" / f"step-{step:05d}.pt"
    payload = torch.load(path, weights_only=True)
    if mutation == "frozen":
        payload["state_dict"]["weight"] += 1
    elif mutation == "nan":
        payload["state_dict"]["up"][0] = float("nan")
    elif mutation == "step0":
        payload["state_dict"]["up"] += 1
    elif mutation == "payload":
        payload["config"]["rank"] = 32
    elif mutation == "proof":
        proof["reports"][1]["trainable_state_sha256"]["up"] = "0" * 64
    elif mutation == "shape":
        payload["state_dict"]["weight"] = payload["state_dict"]["weight"].reshape(1, 2)
    elif mutation == "dtype":
        payload["state_dict"]["weight"] = payload["state_dict"]["weight"].view(torch.int32)
    elif mutation == "alignment":
        payload["alignment"] = "identity"
    elif mutation == "unchanged":
        payload["state_dict"]["up"] -= 128
        proof["reports"][1]["trainable_state_sha256"]["up"] = value.tensor_hash(payload["state_dict"]["up"])
    else:
        payload["step"] = 32
    torch.save(payload, path)
    if mutation != "pin":
        value.TRAINING_CHECKPOINT_SHA256[path.name] = value.sha(path)
    with pytest.raises(ValueError):
        value._verify_checkpoint_states(tmp_path, config, proof, smoke)


def test_origin_checks_refuse_unrelated_cached_helpers(tmp_path: Path) -> None:
    value = load()
    path = tmp_path / "prepare_expanded_facts_v1.py"
    for filename, origin in ((tmp_path / "elsewhere.py", path), (path, tmp_path / "elsewhere.py")):
        with pytest.raises(ValueError, match="origin"):
            value._require_module_origin(SimpleNamespace(__file__=str(filename), __spec__=SimpleNamespace(origin=str(origin))), path)


def source_fixture(value: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = root / value.SOURCE
    directory.mkdir()
    names = value.TRAINING_SOURCE_FILES
    for name in names:
        (directory / name).write_text("answer = 42\n" if name.endswith(".py") else "{}\n")
    hashes = {name: value.sha(directory / name) for name in names}
    write(directory / "deployment-manifest.json", {"version": value.SOURCE, "files": hashes})
    for constant, name in (("PREPARER_SHA256", "prepare_expanded_facts_v1.py"),
                           ("TRAINER_SHA256", "train_expanded_facts_v1.py"),
                           ("PREPARATION_AUDITOR_SHA256", "audit_expanded_facts_preparation_v1.py"),
                           ("TRAINING_POLICY_SHA256", "policy.json")):
        monkeypatch.setattr(value, constant, hashes[name])
    monkeypatch.setattr(value, "TRAINING_SOURCE_SHA256", value.sha(directory / "deployment-manifest.json"))
    return directory


def test_bound_preparer_loads_without_search_path_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value = load()
    directory = source_fixture(value, tmp_path, monkeypatch)
    previous = list(sys.path)
    assert value._load_preparer(tmp_path).answer == 42
    assert list(sys.path) == previous
    assert not (directory / "__pycache__").exists()


@pytest.mark.parametrize("mutation", ["source", "manifest", "extra", "wrong_cached_origin"])
def test_bound_preparer_refuses_source_and_origin_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    value = load()
    directory = source_fixture(value, tmp_path, monkeypatch)
    if mutation == "source":
        (directory / "prepare_expanded_facts_v1.py").write_text("raise AssertionError('must not execute')\n")
    elif mutation == "manifest":
        write(directory / "deployment-manifest.json", {})
    elif mutation == "extra":
        (directory / "extra.py").touch()
    else:
        monkeypatch.setitem(sys.modules, "_verified_expanded_facts_preparer",
                            SimpleNamespace(__file__=str(tmp_path / "wrong.py")))
    with pytest.raises(ValueError):
        value._load_preparer(tmp_path)


@pytest.mark.parametrize("name", ["production", "_configure", "select_candidate", "_args", "_load_checkpoint",
                                  "_paired_cases", "_require_acceptance_gates", "development", "verify_final_admission"])
def test_scientific_functions_unchanged_from_reviewed_predecessor(name: str) -> None:
    def body(path: Path) -> str:
        node = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name)
        return ast.dump(node, include_attributes=False)
    assert body(SCRIPT) == body(SCRIPT.with_name("evaluate_hardest_record_color_v1.py"))


def test_gate_count_types_and_selection_rule_remain_frozen() -> None:
    value = load()
    value._require_acceptance_gates({str(i): True for i in range(79)})
    for gates in ({str(i): True for i in range(78)}, {str(i): 1 for i in range(79)}):
        with pytest.raises(ValueError):
            value._require_acceptance_gates(gates)
    records = [{"step": step, "accuracy": 1., "mean_gold_first_token_nll": .1, "validation_errors": []}
               for step in value.STEPS]
    assert value.select_candidate(records)["step"] == 0
    records[3]["accuracy"] = 1.1
    assert value.select_candidate(records)["step"] == 384


def test_stage_result_scientific_schema_remains_v1() -> None:
    value = load()
    assert value.SCHEMA == "scale72-length-adaptation-evaluation/v1"
    assert value.EVALUATION == "expanded-facts-evaluation-v1"
    assert value.STEPS == (0, 128, 256, 384, 512)


def test_completed_admission_contract_without_models_or_final_reads(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real files/tensors and all entrypoint checks; host/import boundary is stubbed."""
    import torch
    value = load()
    terminal_path, receipt = terminal_fixture(value, tmp_path)
    artifacts = augmented_fixture(value, tmp_path)
    config, proof, smoke_state = checkpoint_fixture(value, tmp_path, monkeypatch)
    paths = value._paths(tmp_path)
    policy_path = tmp_path / value.SOURCE / "policy.json"
    policy = json.loads(SCRIPT.with_name("expanded-facts-policy-v1.json").read_text())
    policy["training"].update(source="source", target="target", parent_checkpoint_sha256=value.PARENT_CHECKPOINT_SHA256)
    write(policy_path, policy)
    monkeypatch.setattr(value, "TRAINING_POLICY_SHA256", value.sha(policy_path))
    config.update(policy["training"])
    config.update(schema_version=value.TRAIN_SCHEMA, candidate=value.CANDIDATE, updates=512,
                  checkpoint_steps=list(value.STEPS), adaptive_candidate=True, causal_length_claim=False,
                  development_or_final_evaluated=False, policy_path=str(policy_path), policy_sha256=value.sha(policy_path),
                  **artifacts, **{key: digest(key) for key in ("registry_sha256", "registry_done_sha256",
                      "retained_schedule_sha256", "retained_augmentations_sha256", "retained_negatives_sha256")})
    write(paths["config"], config)
    monkeypatch.setattr(value, "TRAINING_CONFIG_SHA256", value.sha(paths["config"]))
    for name in value.TRAINING_CHECKPOINT_SHA256:
        path = paths["candidate"] / "train/checkpoints" / name
        payload = torch.load(path, weights_only=True)
        payload["config"] = config
        torch.save(payload, path)
        value.TRAINING_CHECKPOINT_SHA256[name] = value.sha(path)
    write(paths["state_proof"], proof)
    write(paths["models"], {"source_frozen": True, "target_frozen": True, "placement": {"fixture": True}})
    write(paths["training_policy"], {"schema_version": "scale72-mapper-training-policy/v1", "stage": "train",
          "config_sha256": value.sha(paths["config"]), **config["mapper_training_policy"]})
    smoke = value.read(paths["smoke_result"])
    smoke.update(schema_version=value.TRAIN_SCHEMA, phase="smoke", hard_gate_passed=True,
                 scratch_runtime_only=True, state_reused_by_train=False, residual_state_changed=True,
                 parent_checkpoint_sha256=value.PARENT_CHECKPOINT_SHA256, config_sha256=value.sha(paths["config"]),
                 policy_sha256=value.sha(policy_path), preparation_audit_sha256=value.sha(
                     paths["candidate"] / "prepare/independent-audit.json"), no_capture_files_written=True,
                 development_or_final_evaluated=False, **smoke_state, state_after=proof["reports"][1])
    write(paths["smoke_result"], smoke)
    write(paths["smoke_done"], {"hard_gate_passed": True, "result_sha256": value.sha(paths["smoke_result"]),
          "fresh_checkpoint_load_required_for_train": True})
    done = {"schema_version": value.TRAIN_SCHEMA, "updates": 512, "contexts_per_update": 4,
            "questions_per_update": 32, "supervised_tokens_per_update": 64, "unique_training_bases": 512,
            "total_contexts": 2048, "total_questions": 16384, "total_supervised_tokens": 32768,
            "development_or_final_evaluated": False, "captures_persisted": False, "adaptive_candidate": True,
            "causal_diversity_claim": False, "fresh_parent_checkpoint_loaded_after_smoke": True,
            "preparation_audit_sha256": value.sha(paths["candidate"] / "prepare/independent-audit.json"),
            "config_sha256": value.sha(paths["config"]), "policy_sha256": value.sha(policy_path),
            "checkpoint_sha256": value.TRAINING_CHECKPOINT_SHA256, **artifacts,
            **{f"{key}_sha256": value.sha(paths[key]) for key in (
                "events", "coverage", "state_proof", "models", "training_policy", "smoke_done")}}
    write(paths["train_done"], done)
    monkeypatch.setattr(value, "TRAINING_DONE_SHA256", value.sha(paths["train_done"]))
    for name in ("data/dev.json", "data/warmup.json", "development/paired-cases.json"):
        write(paths["parent"] / name, [])
    write(paths["adoption"], {"inherited_artifacts": {
        **{name: value.sha(paths["parent"] / name) for name in ("data/dev.json", "data/warmup.json")},
        "data/final.json": digest("declared only; file deliberately does not exist")}})
    write(paths["audit"], {"protocol_valid": True, "scientific_acceptance_passed": False, "verdict": "REJECTED.json",
          "artifact_sha256": {"paired_cases": value.sha(paths["parent"] / "development/paired-cases.json")}})
    public = {"source": {"path": "source"}, "target": {"path": "target"}}
    write(paths["public"], public)
    write(paths["staging"], {"models": public})
    write(paths["predecessor_audit"], {})
    write(paths["predecessor_candidate"] / "prepare/schedule.json", [])
    lineage = {key: value.sha(path) for key, path in {
        "parent_audit_sha256": paths["audit"], "parent_adoption_sha256": paths["adoption"],
        "public_model_manifest_sha256": paths["public"], "staging_done_sha256": paths["staging"],
        "predecessor_rejection_sha256": paths["predecessor_audit"],
        "predecessor_schedule_sha256": paths["predecessor_candidate"] / "prepare/schedule.json"}.items()}
    prior = tmp_path / "hardest-record-color-evaluation-v1"
    write(prior / "provenance.json", lineage)
    write(prior / "independent-development-validation.json", {"protocol_valid": True,
          "scientific_acceptance_passed": False, "provenance_sha256": value.sha(prior / "provenance.json")})
    terminal_files = {"registry": tmp_path / "training-identity-registry-v1/DONE.json", "prepare": paths["prepare_done"],
                      "audit": paths["candidate"] / "prepare/independent-audit.json",
                      "smoke": paths["smoke_done"], "train": paths["train_done"]}
    for row in receipt["completed"]:
        row["terminal_sha256"] = value.sha(terminal_files[row["stage"]])
        write(tmp_path / f"{value.CANDIDATE}-{row['stage']}-exit.json", row)
    receipt["policy_sha256"] = value.TRAINING_POLICY_SHA256
    receipt["preparation"] = {"prepare_done_sha256": value.sha(paths["prepare_done"]),
                              "independent_audit_sha256": value.sha(terminal_files["audit"]),
                              "config_sha256": value.sha(paths["config"])}
    write(terminal_path, receipt)
    monkeypatch.setattr(value, "TRAINING_PROOF_SHA256", {key: value.sha(tmp_path / key) for key in value.TRAINING_PROOF_SHA256})
    legacy = load(SCRIPT.with_name("train_hardest_record_color_v1.py"))
    predecessor = SimpleNamespace(_finite_metrics=legacy._finite_metrics, objective_module=lambda: SimpleNamespace(
        __file__=str(SCRIPT.with_name("hardest_record_color_objective_v1.py"))))
    preparer = SimpleNamespace(load_prepared=lambda *_: (config, {"normalized_config_comparison_passed": True}),
                               load_legacy=lambda *_: predecessor, production=lambda *_: None,
                               artifact_hashes=lambda *_: artifacts)
    monkeypatch.setattr(value, "_load_preparer", lambda _: preparer)
    original_sha = value.sha

    def no_final_sha(path: Path) -> str:
        assert path.name != "final.json" and "final" not in path.parts
        return original_sha(path)

    monkeypatch.setattr(value, "sha", no_final_sha)
    verified_config, checkpoints, provenance = value.verify_training(tmp_path)
    assert verified_config == config and len(checkpoints) == 5
    assert provenance["training_updates"] == 512
    assert provenance["training_total_questions"] == 16384
    assert provenance["smoke_selected_update"] == 8
    assert "test-base-" not in json.dumps(provenance) and "test-case-" not in json.dumps(provenance)
