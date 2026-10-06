from __future__ import annotations

import importlib.util
import ast
import copy
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2] / "research/router/research"
for path in (HERE, RESEARCH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
SCRIPT = HERE / "train_attention_response_v1.py"


def module() -> Any:
    spec = importlib.util.spec_from_file_location("train_attention_response_v1_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def valid_metrics() -> dict[str, Any]:
    return {
        "questions": 16, "supervised_tokens": 32, "eligible_pairs": 10, "active_pairs": 4,
        "ce": 2.0, "mse": 4.0, "hinge": 3.0, "attention_response": 0.4,
        "loss": 2.52, "mean_margin": 0.3, "minimum_margin": -0.5, "gradient_norm": 1.2,
        "neighbor_margin": 1.0, "neighbor_margin_weight": 0.1,
        "mse_weight": 0.05, "equal_context_weight": 0.5,
        "attention_weight": 0.05, "attention_cosine_eps": 1e-8,
        "attention_layers": 80, "attention_supervised_positions": 32,
        "teacher_prefix_forwards": 2, "teacher_suffix_forwards": 16,
        "teacher_layer_position_vectors": 2560,
        "teacher_attention_finite": True, "teacher_attention_detached": True,
        "native_cache_retained": False,
    }


def teacher_capture(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["id"], "source_tokens": 8220, "target_tokens": 8192,
        "teacher_attention": [[None] * 80 for _ in range(8)],
        "teacher_attention_audit": {
            "questions": 8, "layers": 80, "supervised_positions": 16,
            "layer_position_vectors": 1280, "prefix_forwards": 1, "suffix_forwards": 8,
            "finite": True, "detached": True, "stored_device": "cpu",
            "stored_dtype": "torch.float32", "native_cache_retained": False,
            "positions": [[3, 4] for _ in range(8)],
        },
    }


def field_policy(value: Any) -> dict[str, Any]:
    policy = json.loads((HERE / "neighbor-margin-policy-v1.json").read_text())
    policy.update({
        "schema_version": value.POLICY_SCHEMA, "candidate": "attention-response-v1",
        "source_version": "attention-response-src-v1",
        "scientific_change": "add fixed train-only native attention-response cosine loss; all other protocol fields unchanged",
        "candidate_script_sha256": value.sha(SCRIPT), "objective": copy.deepcopy(value.OBJECTIVE_POLICY),
        "neighbor_margin_objective_script_sha256": value.NEIGHBOR_OBJECTIVE_SHA256,
    })
    policy.update({field: "0" * 64 for field in value.EVIDENCE_POLICY_PATHS})
    return policy


def predecessor_fixture(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path, dict[str, Any]]:
    value = module()
    root = HERE / "remote-evidence"
    schedule_path = root / value.EVIDENCE_POLICY_PATHS["neighbor_margin_schedule_sha256"]
    schedule_sha = value.read(root / "neighbor-margin-v1/prepare/DONE.json")["schedule_sha256"]
    assert not schedule_path.exists()  # Frozen schedule contents remain on the original host.
    original_sha = value.sha

    def metadata_schedule_sha(path: Path) -> str:
        return schedule_sha if path == schedule_path else original_sha(path)

    monkeypatch.setattr(value, "sha", metadata_schedule_sha)
    policy = {field: value.sha(root / relative) for field, relative in value.EVIDENCE_POLICY_PATHS.items()}
    policy.update(lower_lr_schedule_sha256=schedule_sha, parent_length_adaptation_schedule_sha256=schedule_sha)
    return value, root, policy


class LengthTokenizer:
    def encode(self, value: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(value.split())))


def fake_length_builder(cases, tokenizer, *, lengths, count_per_length):
    assert len(cases) == count_per_length == len(lengths) == 1
    base, length = cases[0], lengths[0]
    return [{
        **base, "id": f"{base['id']}-t{length}", "bucket": length,
        "target_prefix_tokens": length, "nominal_length": length,
    }]


def test_schedule_is_byte_shape_compatible_and_balanced() -> None:
    value = module()
    cases = [{
        "id": f"case-{index}", "base_id": f"base-{index}",
        "prefix": f"fact {index}", "wrong_prefix": f"wrong {index}",
        "answer": "a", "wrong_answer": "b",
    } for index in range(128)]
    schedule = value.build_schedule(cases, LengthTokenizer(), 91, fake_length_builder)
    assert len(schedule) == 128
    assert all(set(item) == {"update", "assigned_length", "base_id", "case"}
               for item in schedule)
    assert Counter(item["assigned_length"] for item in schedule) == Counter({
        1024: 32, 2048: 32, 4096: 32, 8192: 32,
    })


def test_negative_context_record_emits_only_counts_and_hashes() -> None:
    value = module()

    class Objective:
        @staticmethod
        def neighbor_pairs(context, questions, tokenizer, eos):
            assert context["prefix"] == "active"
            return {1: (12, 11)}, {
                "eligible_count": 1, "skipped_first_count": 1,
                "skipped_same_color_count": 6,
            }

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return [len(text)]

    record = value._negative_context_record(
        update=7, base_id="base", context_name="counterfactual",
        context={"prefix": "active"}, tokenizer=Tokenizer(), eos=2,
        objective=Objective(),
        expand_questions=lambda _: [{"suffix": "first"}, {"suffix": "second"}],
    )
    assert record == {
        "update": 7,
        "base_id_sha256": __import__("hashlib").sha256(b"base").hexdigest(),
        "context": "counterfactual",
        "eligible_count": 1, "skipped_first_count": 1,
        "skipped_same_color_count": 6,
        "ordered_pairs_sha256": value.hash_json([
            [7, "base", "counterfactual", 1, 12, 11, value.hash_json([6])],
        ]),
    }
    assert not ({"gold_token", "negative_token", "suffix"} & set(record))


def test_metric_validation_requires_reconstructable_equal_context_loss() -> None:
    value = module()
    metrics = valid_metrics()
    value._finite_metrics(metrics)
    with pytest.raises(ValueError, match="metrics differ"):
        value._finite_metrics({**metrics, "loss": metrics["loss"] + 0.1})
    with pytest.raises(ValueError, match="metrics differ"):
        value._finite_metrics({**metrics, "eligible_pairs": 0})


def test_frozen_policy_file_binds_local_sources_and_protocol() -> None:
    value = module()
    policy_path = HERE / "attention-response-policy-v1.json"
    if not policy_path.exists():
        pytest.skip("policy is generated after trainer source freezes")
    policy = json.loads(policy_path.read_text())
    assert policy["schema_version"] == value.POLICY_SCHEMA
    assert policy["candidate"] == "attention-response-v1"
    assert policy["objective"] == value.OBJECTIVE_POLICY
    assert policy["candidate_script_sha256"] == value.sha(SCRIPT)
    assert policy["objective_script_sha256"] == value.sha(
        HERE / "attention_response_objective_v1.py")
    assert policy["plan_sha256"] == value.sha(HERE / "dev-next-iteration-analysis-v11.md")
    assert policy["rationale_sha256"] == value.sha(
        HERE / "dev-next-iteration-analysis-v11.md")


def test_cli_refuses_unexpected_output_or_policy(tmp_path: Path) -> None:
    value = module()
    with pytest.raises(ValueError, match="unexpected attention-response"):
        value.main([
            "--root", str(tmp_path), "--output", str(tmp_path / "wrong"),
            "--policy", str(tmp_path / "wrong.json"), "--stage", "prepare",
        ])


def test_policy_requires_exact_fields_and_fresh_original_parent() -> None:
    value = module()
    policy = field_policy(value)
    value._validate_policy_fields(policy)
    assert policy["selected_step"] == 1024
    assert policy["selected_checkpoint_sha256"] == value.PARENT_CHECKPOINT_SHA256
    assert value.PARENT_CHECKPOINT_SHA256 != value.NEIGHBOR_CHECKPOINT_SHA256
    for changed in (
        {**policy, "selected_checkpoint_sha256": value.NEIGHBOR_CHECKPOINT_SHA256},
        {**policy, "selected_step": 64}, {**policy, "seed": value.SEED + 1},
        {**policy, "unreviewed_option": True},
        {key: item for key, item in policy.items() if key != "hybrid_cpu_exit_sha256"},
    ):
        with pytest.raises(ValueError, match="policy|seed"):
            value._validate_policy_fields(changed)


@pytest.mark.parametrize("field,replacement", [
    ("attention_response_weight", 0.1), ("attention_response_metric", "mse"),
    ("attention_response_layers", [79]), ("attention_response_positions", ["answer"]),
    ("attention_response_epsilon", 1e-6), ("attention_response_teacher_precision", "float32"),
    ("attention_response_compare_precision", "bf16"), ("neighbor_margin_weight", 0.0),
])
def test_policy_refuses_scientific_sweeps(field: str, replacement: Any) -> None:
    value = module()
    policy = field_policy(value)
    policy["objective"][field] = replacement
    with pytest.raises(ValueError, match="objective"):
        value._validate_policy_fields(policy)


@pytest.mark.parametrize("field,replacement", [
    ("attention_response", float("nan")), ("attention_response", -0.1),
    ("attention_response", 2.1), ("attention_weight", 0.0), ("attention_cosine_eps", 1e-6),
    ("attention_layers", 79), ("attention_supervised_positions", 16),
    ("teacher_prefix_forwards", 1), ("teacher_suffix_forwards", 8),
    ("teacher_layer_position_vectors", 1280), ("teacher_attention_finite", False),
    ("teacher_attention_detached", False), ("native_cache_retained", True),
    ("gradient_norm", 0.0), ("eligible_pairs", True),
])
def test_attention_metric_hard_gates(field: str, replacement: Any) -> None:
    value = module()
    metrics = valid_metrics()
    metrics[field] = replacement
    if field == "attention_response":
        metrics["loss"] = 2.5 + 0.05 * replacement
    with pytest.raises(ValueError, match="metrics differ"):
        value._finite_metrics(metrics)


def test_cosine_roundoff_tolerance_keeps_loss_reconstruction() -> None:
    value = module()
    metrics = valid_metrics()
    metrics["attention_response"] = -1e-7
    metrics["loss"] = 2.5 + 0.05 * metrics["attention_response"]
    value._finite_metrics(metrics)


@pytest.mark.parametrize("field,replacement", [
    ("questions", 7), ("layers", 79), ("supervised_positions", 8),
    ("suffix_forwards", 7), ("prefix_forwards", 2), ("finite", False),
    ("detached", False), ("stored_device", "cuda:0"), ("stored_dtype", "torch.bfloat16"),
    ("native_cache_retained", True), ("positions", [[3, 5]] * 8),
])
def test_teacher_capture_admission_checks_every_supervised_layer(
    field: str, replacement: Any,
) -> None:
    value = module()
    capture = teacher_capture({"id": "test"})
    value._validate_teacher_capture(capture)
    capture["teacher_attention_audit"][field] = replacement
    with pytest.raises(ValueError, match="teacher capture audit"):
        value._validate_teacher_capture(capture)


def test_teacher_capture_refuses_retained_native_cache_and_missing_layers() -> None:
    value = module()
    capture = teacher_capture({"id": "test"})
    capture["native_cache"] = object()
    with pytest.raises(ValueError, match="teacher capture audit"):
        value._validate_teacher_capture(capture)
    del capture["native_cache"]
    capture["teacher_attention"][0].pop()
    with pytest.raises(ValueError, match="teacher capture audit"):
        value._validate_teacher_capture(capture)


def test_actual_completed_neighbor_and_hybrid_metadata_is_admitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, root, policy = predecessor_fixture(monkeypatch)
    assert value.validate_predecessor_evidence(root, policy) == {
        field: policy[field] for field in value.EVIDENCE_POLICY_PATHS
    }


@pytest.mark.parametrize("field", [
    "neighbor_margin_audit_sha256", "neighbor_margin_selection_sha256",
    "neighbor_margin_rows_sha256", "neighbor_margin_train_done_sha256",
    "neighbor_margin_exit_sha256", "hybrid_audit_sha256", "hybrid_done_sha256",
    "hybrid_rows_sha256", "hybrid_cpu_audit_sha256", "hybrid_cpu_exit_sha256",
])
def test_completed_evidence_hashes_cannot_be_substituted(
    monkeypatch: pytest.MonkeyPatch, field: str,
) -> None:
    value, root, policy = predecessor_fixture(monkeypatch)
    policy[field] = "0" * 64
    with pytest.raises(ValueError, match="evidence binding differs"):
        value.validate_predecessor_evidence(root, policy)


def test_neighbor_schedule_must_equal_both_earlier_schedules(monkeypatch: pytest.MonkeyPatch) -> None:
    value, root, policy = predecessor_fixture(monkeypatch)
    policy["lower_lr_schedule_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="schedule/negative preparation lineage"):
        value.validate_predecessor_evidence(root, policy)


@pytest.mark.parametrize("field,key,replacement,message", [
    ("neighbor_margin_supervisor_sha256", "status", "running", "neighbor-margin rejection"),
    ("neighbor_margin_training_exit_sha256", "exit_code", 1, "neighbor-margin rejection"),
    ("hybrid_supervisor_sha256", "status", "running", "hybrid diagnostic/CPU"),
    ("hybrid_cpu_audit_sha256", "status", "failed", "hybrid diagnostic/CPU"),
    ("hybrid_cpu_exit_sha256", "exit_code", 1, "hybrid diagnostic/CPU"),
])
def test_predecessor_requires_terminal_success_or_preserved_rejection(
    monkeypatch: pytest.MonkeyPatch, field: str, key: str, replacement: Any, message: str,
) -> None:
    value, root, policy = predecessor_fixture(monkeypatch)
    original_read = value.read

    def altered_read(path: Path) -> Any:
        record = original_read(path)
        if path == root / value.EVIDENCE_POLICY_PATHS[field]:
            record[key] = replacement
        return record

    monkeypatch.setattr(value, "read", altered_read)
    with pytest.raises(ValueError, match=message):
        value.validate_predecessor_evidence(root, policy)


def test_schedule_parent_checkpoint_and_numerics_remain_original() -> None:
    def functions(path: Path) -> dict[str, str]:
        return {node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}

    old, new = functions(HERE / "train_neighbor_margin_v1.py"), functions(SCRIPT)
    for name in ("build_schedule", "_base_cases", "_schedule_bindings", "_checkpoint",
                 "_configure_gpu_numerics", "_save_checkpoint", "_state_report"):
        assert old[name] == new[name], name
    value = module()
    assert value.OPTIMIZER_POLICY == {
        "name": "AdamW", "lr": 3.75e-6, "eps": 1e-6, "weight_decay": 0.001, "foreach": False,
    }
    assert value.CHECKPOINT_STEPS == (0, 32, 64, 96, 128)


def test_smoke_and_all_updates_use_teacher_capture_and_fresh_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    value = module()
    output = tmp_path / "attention-response-v1"
    (output / "prepare").mkdir(parents=True)
    schedule = [{"update": step, "assigned_length": 8192, "base_id": f"base-{step}",
                 "case": {"id": f"case-{step}"}, "counterfactual": {"id": f"swap-{step}"}}
                for step in range(1, 129)]
    value.write_exclusive(output / "prepare/schedule.json", schedule)
    value.write_exclusive(output / "config.json", {"fixture": True})
    config = {"seed": value.SEED, "source": "source", "target": "target", "rank": 64}
    monkeypatch.setattr(value, "_load_bound", lambda *_: (config, {}))
    monkeypatch.setattr(value, "_configure_gpu_numerics", lambda *_: {})
    monkeypatch.setattr(value, "_cuda_peaks", lambda _: {
        str(i): {"allocated_bytes": 1, "reserved_bytes": 1} for i in range(4)
    })
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    checkpoint_loads, runtimes, captures, updates, optimizers = [], [], [], [], []
    original_read = value.read
    monkeypatch.setattr(value, "read", lambda path: {} if path == value._paths(tmp_path)["selection"]
                        else original_read(path))

    def checkpoint(*_: Any) -> dict[str, Any]:
        checkpoint_loads.append(value.PARENT_CHECKPOINT_SHA256)
        return {"fixture": True}

    monkeypatch.setattr(value, "_checkpoint", checkpoint)
    frozen_names = ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")

    def load_runtime(*_: Any) -> Any:
        model = SimpleNamespace(config=SimpleNamespace(to_dict=lambda: {}), parameters=lambda: [])
        runtime = SimpleNamespace(source=model, target=model,
                                  mapper=SimpleNamespace(state_dict=lambda: {
                                      name: torch.zeros(1) for name in frozen_names
                                  }))
        runtimes.append(runtime)
        return runtime

    scale = SimpleNamespace(
        _load_runtime=load_runtime, _mapper_optimizer_parameters=lambda *_: [],
        _assert_mapper_training_gradients=lambda *_: None, _runtime_placement=lambda _: {},
        _mapper_training_policy_record=lambda *_, **__: {},
    )
    monkeypatch.setattr(value, "production", lambda _: (scale, None, None))

    def optimizer(parameters: Any, **kwargs: Any) -> object:
        assert parameters == []
        assert kwargs == {name: value.OPTIMIZER_POLICY[name] for name in ("lr", "eps", "weight_decay", "foreach")}
        result = object()
        optimizers.append(result)
        return result

    monkeypatch.setattr(torch.optim, "AdamW", optimizer)

    def capture(runtime: Any, case: dict[str, Any]) -> dict[str, Any]:
        captures.append((runtime, case["id"]))
        return teacher_capture(case)

    def update(runtime: Any, case: Any, captured: Any, opt: Any, mse: Any, **kwargs: Any) -> dict[str, Any]:
        assert mse == 0.05 and kwargs["attention_weight"] == 0.05
        assert kwargs["margin_weight"] == 0.1 and kwargs["margin"] == 1.0
        assert captured["case_id"] == case["id"]
        assert kwargs["counterfactual"][1]["case_id"] == kwargs["counterfactual"][0]["id"]
        updates.append((runtime, opt))
        return valid_metrics()

    monkeypatch.setattr(value, "objective_module", lambda: SimpleNamespace(
        capture_training_case=capture, train_update=update,
    ))
    reports = []

    def state_report(*_: Any) -> dict[str, Any]:
        reports.append(True)
        return {"all_floating_state_finite": True, "frozen_state_bit_identical": True,
                "trainable_state_sha256": {"down": str(len(reports)), "up": str(len(reports))}}

    monkeypatch.setattr(value, "_state_report", state_report)
    monkeypatch.setattr(value, "_save_checkpoint", lambda path, mapper, step, config: path.write_text(str(step)))
    value.smoke(tmp_path, output, tmp_path / "policy.json")
    value.train(tmp_path, output, tmp_path / "policy.json")
    assert checkpoint_loads == [value.PARENT_CHECKPOINT_SHA256] * 2
    assert len(runtimes) == 2 and runtimes[0] is not runtimes[1]
    assert len(optimizers) == 2 and optimizers[0] is not optimizers[1]
    assert len(captures) == 258 and len(updates) == 129
    assert all(runtime is runtimes[1] and opt is optimizers[1] for runtime, opt in updates[1:])
    done = value.read(output / "train/DONE.json")
    assert done["updates"] == 128 and done["fresh_parent_checkpoint_loaded_after_smoke"] is True
    assert set(done["checkpoint_sha256"]) == {f"step-{step:05d}.pt" for step in value.CHECKPOINT_STEPS}
