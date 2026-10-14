from __future__ import annotations

import copy
import gc
import json
import math
from pathlib import Path
from typing import Any
import weakref

import pytest
import torch

import run_public_capacity as capacity
from test_prepare_cases import Tokenizer


def metrics() -> dict[str, Any]:
    return {"contexts": 4, "questions": 32, "supervised_tokens": 64,
            "ce": 2.0, "mse": 3.0, "hinge": 4.0, "loss": 2.55, "gradient_norm": 0.7}


def campaign(tmp_path: Path) -> Path:
    output = tmp_path / "capacity"
    output.mkdir()
    capacity.smoke.write_new(output / "RESERVED.json", {"status": "reserved"})
    return output


def test_scripted_base_four_context_geometry_and_metadata_privacy() -> None:
    tokenizer = Tokenizer()
    base = capacity.scripted_base(tokenizer)
    contexts = capacity.cases_helper._extend_training_base(
        base, 1024, 0, tokenizer, tokenizer, source_capacity=2048, target_capacity=1024)
    report = capacity.safe_geometry(contexts, 1024)
    assert (report["contexts"], report["questions"], report["supervised_tokens"]) == (4, 32, 64)
    assert len(report["factual_identity_sha256"]) == 2
    assert [row["context_name"] for row in report["context_rows"]] == list(capacity.cases_helper.CONTEXT_ORDER)
    for row in report["context_rows"]:
        assert row["target_prefix_tokens"] + row["max_question_suffix_tokens"] + 8 <= 1024
        assert row["unused_budget_tokens"] < row["next_padding_unit_tokens"]
    serialized = json.dumps(report)
    assert base["prefix"] not in serialized and "The cedar box" not in serialized
    assert '"input_ids"' not in serialized and '"answer"' not in serialized
    assert report["case_text_exported"] is False and report["input_token_arrays_exported"] is False
    contexts[0]["target_prefix_tokens"] = 1024
    with pytest.raises(ValueError, match="total budget"):
        capacity.safe_geometry(contexts, 1024)


def test_lazy_capture_has_no_owned_tensor_list_and_is_once_in_order() -> None:
    references: list[weakref.ReferenceType[torch.Tensor]] = []

    def create(index: int) -> dict[str, torch.Tensor]:
        tensor = torch.tensor([index])
        references.append(weakref.ref(tensor))
        return {"source": tensor}

    captures = capacity.LazyCaptures(4, create)
    assert len(captures) == 4
    first = captures[0]
    with pytest.raises(ValueError, match="once in order"):
        captures[0]
    with pytest.raises(ValueError, match="once in order"):
        captures[2]
    with pytest.raises(IndexError):
        captures[-1]
    del first
    gc.collect()
    assert references[0]() is None
    for index in (1, 2, 3):
        value = captures[index]
        assert value["source"].item() == index
        del value
    gc.collect()
    assert captures.visited == [0, 1, 2, 3]
    assert all(reference() is None for reference in references)


def test_ascending_once_only_complete_receipts_hash_actual_bytes(tmp_path: Path) -> None:
    output = campaign(tmp_path)
    seen = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        return {"metrics": metrics()}

    completed = capacity.execute_budgets(output, run_one)
    assert seen == list(capacity.BUDGETS)
    for item in completed:
        folder = output / f"budget-{item['budget']:05d}"
        done = capacity.read(folder / "DONE.json")
        result = capacity.read(folder / "RESULT.json")
        assert item["done_sha256"] == capacity.training.sha(folder / "DONE.json")
        assert done["result_sha256"] == capacity.training.sha(folder / "RESULT.json")
        assert result["reservation_sha256"] == capacity.training.sha(folder / "RESERVED.json")
        assert result["scientific_quality_result"] is False and result["capacity_only"] is True
    before = (output / "budget-08192" / "DONE.json").read_bytes()
    with pytest.raises(FileExistsError):
        capacity.execute_budgets(output, run_one)
    assert (output / "budget-08192" / "DONE.json").read_bytes() == before
    assert seen == list(capacity.BUDGETS)


def test_oom_stops_ladder_and_preserves_first_complete_stage(tmp_path: Path) -> None:
    output = campaign(tmp_path)
    seen = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        if budget == 16384:
            raise torch.OutOfMemoryError("sensitive allocator detail")
        return {"metrics": metrics()}

    with pytest.raises(torch.OutOfMemoryError):
        capacity.execute_budgets(output, run_one)
    assert seen == [8192, 16384]
    first = output / "budget-08192"
    assert capacity.read(first / "DONE.json")["result_sha256"] == capacity.training.sha(first / "RESULT.json")
    failed = output / "budget-16384"
    receipt = capacity.read(failed / "FAILED.json")
    assert receipt["out_of_memory"] is True and receipt["error_type"] == "OutOfMemoryError"
    assert "sensitive allocator detail" not in (failed / "FAILED.json").read_text()
    assert not (failed / "DONE.json").exists() and not (failed / "RESULT.json").exists()
    assert not (output / "budget-32768").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("contexts", True), ("questions", 8), ("supervised_tokens", 16),
    ("ce", float("nan")), ("gradient_norm", 0), ("loss", 2.0),
])
def test_partial_or_nonfinite_update_cannot_complete(tmp_path: Path, field: str, value: Any) -> None:
    output = campaign(tmp_path)
    invalid = {**metrics(), field: value}
    with pytest.raises((ValueError, FloatingPointError)):
        capacity.execute_budgets(output, lambda _budget: {"metrics": invalid})
    assert (output / "budget-08192" / "FAILED.json").exists()
    assert not (output / "budget-08192" / "DONE.json").exists()
    assert not (output / "budget-16384").exists()


def tiny_proof(tmp_path: Path, mutation: str | None = None) -> tuple[Path, str, dict[str, Any]]:
    folder = tmp_path / "tiny"
    folder.mkdir()
    sources = capacity.smoke.source_index()
    reservation = {"machine_sha256": capacity.smoke.MACHINE_SHA256, "started": 1.0,
                   "source_sha256": sources}
    capacity.smoke.write_new(folder / "RESERVED.json", reservation)
    result = {"schema_version": capacity.smoke.SCHEMA, "status": "passed", "validation_passed": True,
        "cuda_sharding_verified": True, "tiny_integration_only": True, "capacity_64k_verified": False,
        "contexts": 4, "questions": 32, "supervised_tokens": 64,
        "source_layers": 3, "target_layers": 2, "head_dim": 128, "vocab_size": 257,
        "source_sha256": sources, "finished": 2.0,
        "reservation_sha256": capacity.training.sha(folder / "RESERVED.json")}
    if mutation == "cpu":
        result["cuda_sharding_verified"] = False
    if mutation == "geometry":
        result["contexts"] = True
    if mutation == "chronology":
        result["finished"] = 0.0
    capacity.smoke.write_new(folder / "RESULT.json", result)
    done = {"schema_version": capacity.smoke.SCHEMA, "status": "complete", "validation_passed": True,
        "source_sha256": sources, "finished": 3.0,
        "result_sha256": capacity.training.sha(folder / "RESULT.json"),
        "reservation_sha256": capacity.training.sha(folder / "RESERVED.json")}
    if mutation == "result-hash":
        done["result_sha256"] = "0" * 64
    capacity.smoke.write_new(folder / "DONE.json", done)
    if mutation == "failed":
        capacity.smoke.write_new(folder / "FAILED.json", {})
    expected_current = copy.deepcopy(sources)
    if mutation == "source":
        expected_current["long_context_runtime.py"]["sha256"] = "0" * 64
    return folder / "DONE.json", capacity.training.sha(folder / "DONE.json"), expected_current


def test_requires_actual_passed_cuda_tiny_proof_and_identical_shared_helpers(tmp_path: Path) -> None:
    path, digest, sources = tiny_proof(tmp_path)
    result = capacity.verify_tiny_parity(path, digest, sources)
    assert result["done_sha256"] == digest
    with pytest.raises(ValueError, match="DONE pin"):
        capacity.verify_tiny_parity(path, "0" * 64, sources)


@pytest.mark.parametrize("mutation", ["cpu", "geometry", "chronology", "result-hash", "failed", "source"])
def test_tiny_proof_rejects_ineligible_or_mutated_bindings(tmp_path: Path, mutation: str) -> None:
    path, digest, sources = tiny_proof(tmp_path, mutation)
    with pytest.raises(ValueError):
        capacity.verify_tiny_parity(path, digest, sources)


def comparison_leaf(kind: str, shape: list[int], *, relative: float = 0.0,
                    mismatch: bool = False) -> dict[str, Any]:
    elementwise, norm = not mismatch, relative <= capacity.smoke.TOLERANCES[kind]["relative_l2"]
    return {"shape": shape, "elements": math.prod(shape), "tolerance": capacity.smoke.TOLERANCES[kind],
            "finite": True, "left_nonfinite": 0, "right_nonfinite": 0,
            "left_l2_norm": 1.0, "reference_l2_norm": 1.0, "error_l2_norm": relative,
            "relative_l2_error": relative, "max_abs_error": relative,
            "mismatched_elements": int(mismatch), "elementwise_passed": elementwise,
            "relative_l2_passed": norm, "original_thresholds_passed": elementwise and norm}


def comparison_record(*, bf16_failure: bool = False) -> dict[str, Any]:
    shapes = {"down": [2, 512, 64], "up": [2, 64, 256]}
    return {
        "metrics": {key: comparison_leaf("metrics", []) for key in ("ce", "mse", "hinge", "loss", "gradient_norm")},
        "clipped_gradients": {key: comparison_leaf("gradient", shape, relative=0.01 if bf16_failure else 0.0,
                                                  mismatch=bf16_failure) for key, shape in shapes.items()},
        "adamw_deltas": {key: comparison_leaf("update", shape) for key, shape in shapes.items()},
        "gradient_by_layer": {key: [comparison_leaf("gradient", shape[1:]) for _ in range(2)]
                              for key, shape in shapes.items()},
    }


def precision_record(config: dict[str, Any], precision: str) -> dict[str, Any]:
    import numerical_qualification_runner as producer
    bf16 = precision == "bf16"
    model_dtype = "torch.bfloat16" if bf16 else "torch.float32"
    streamed = comparison_record(bf16_failure=bf16)
    return {
        "config": copy.deepcopy(config), "precision": precision,
        "capture_checks": [{"context": index, "source_tokens": math.ceil(3 * tokens / 2), "target_tokens": tokens,
            "source_sparse_no_dense_verified": True, "capture_sha256": {"source": "a" * 64, "target": "b" * 64},
            **{name: {"shape": [layers, tokens, 256], "tolerance": capacity.smoke.TOLERANCES["capture"],
                      "max_abs_error": 0.0, "relative_l2_error": 0.0} for name, layers in (("source", 3), ("target", 2))}}
            for index, tokens in enumerate(config["prefix_tokens"])],
        "capture_checks_passed": True,
        "receiver_modules": {name: {"tensor_devices": [f"cuda:{gpu}"], "hook_execution_device": str(gpu),
                                     "hook": "AlignDevicesHook"} for name, gpu in capacity.smoke.RECEIVER_MAP.items()},
        "frozen_models_sha256_before": {"source": "a" * 64, "target": "b" * 64},
        "frozen_models_sha256_after": {"source": "a" * 64, "target": "b" * 64},
        "frozen_model_gradients_absent": True, "frozen_mapper_state_unchanged": True,
        "frozen_mapper_state_sha256": {name: {"before": "c" * 64, "after": "c" * 64}
            for name in ("fresh_full_reference", "fresh_full_control", "streamed")},
        "dtype_evidence": {
            "frozen_source": {"parameter_dtypes": [model_dtype], "buffer_dtypes": ["torch.float32"]},
            "frozen_receiver": {"parameter_dtypes": [model_dtype], "buffer_dtypes": ["torch.float32"]},
            "mapper": {"parameter_dtypes": ["torch.float32"], "buffer_dtypes": ["torch.float32", "torch.int64"]},
            "capture": {"source_dtypes": ["torch.bfloat16"], "target_dtypes": ["torch.bfloat16"], "devices": ["cpu"]},
            "cache_probe": {"layers": 2, "key_dtypes": [model_dtype], "value_dtypes": [model_dtype],
                "key_devices": ["cuda:1", "cuda:7"], "value_devices": ["cuda:1", "cuda:7"],
                "uses_actual_chunked_cache_builder": True, "use_checkpoint": False}, "not_end_to_end_fp32": True},
        "fresh_full_control": comparison_record(), "streamed_vs_fresh_full": streamed,
        "fresh_full_control_original_strict_passed": True,
        "streamed_vs_fresh_full_global_norm_passed": True,
        "streamed_vs_fresh_full_original_strict_passed": not bf16,
        "fresh_full_control_elementwise_failures": [],
        "streamed_vs_fresh_full_elementwise_failures": producer.elementwise_failures(streamed),
    }


def qualification_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                        mutation: str | None = None) -> tuple[Path, str, dict[str, Any]]:
    import numerical_qualification_runner as producer
    folder = tmp_path / "qualification"
    folder.mkdir()
    crossing_folder = tmp_path / "crossing"
    crossing_folder.mkdir()
    for name in ("RESULT.json", "RESERVED.json"):
        capacity.smoke.write_new(crossing_folder / name, {"synthetic_test_fixture": True})
    crossing_done = {"result_sha256": capacity.training.sha(crossing_folder / "RESULT.json"),
                     "reservation_sha256": capacity.training.sha(crossing_folder / "RESERVED.json"), "finished": 1.0}
    capacity.smoke.write_new(crossing_folder / "DONE.json", crossing_done)
    crossing_hash = capacity.training.sha(crossing_folder / "DONE.json")
    monkeypatch.setattr(capacity, "QUALIFICATION_CROSSING_DONE_SHA256", crossing_hash)
    crossing = {**crossing_done, "done_sha256": crossing_hash, "done_path": str(crossing_folder / "DONE.json"),
                "crossing_finished": 1.0,
                "raw_pair_checks": {"B_full_new__versus__A_full_old": True, "D_streamed__versus__C_chunked_old": True}}
    sources = capacity.source_index()
    qualification_sources = producer.source_index()
    records = [{"config": copy.deepcopy(config), "gpu_fp32_mathematical_parity_passed": True,
        "bf16_fresh_full_control_passed": True, "bf16_numerical_qualification_passed": True, "passed": True,
        "fp32": precision_record(config, "fp32"), "bf16": precision_record(config, "bf16")}
        for config in capacity.QUALIFICATION_CONFIGS]
    policy = producer.load_policy()
    common = {"schema_version": capacity.QUALIFICATION_SCHEMA, "policy": policy, "source_sha256": qualification_sources,
              "crossing_evidence": crossing, "runtime": {"torch": "2.7.1", "transformers": "4.57.3", "accelerate": "1.14.0"},
              **producer.FLAGS}
    reservation = {**copy.deepcopy(common), "status": "reserved", "machine_sha256": capacity.smoke.MACHINE_SHA256, "started": 2.0}
    result = {**copy.deepcopy(common), "status": "qualified_one_step_numerically", "finished": 3.0,
              "matrix": {"records": records, "all_predeclared_configurations_passed": True}}
    first = records[0]
    if mutation == "diagnostic-only":
        result["status"] = "diagnostic_complete"
    elif mutation == "missing":
        records.pop()
    elif mutation == "duplicate":
        records[-1] = copy.deepcopy(records[0])
    elif mutation == "wrong-precision":
        first["fp32"]["dtype_evidence"]["frozen_source"]["parameter_dtypes"] = ["torch.bfloat16"]
    elif mutation == "fp32-failed":
        first["fp32"]["streamed_vs_fresh_full"]["clipped_gradients"]["down"] = comparison_leaf("gradient", [2, 512, 64], mismatch=True)
    elif mutation == "fresh-control-failed":
        first["bf16"]["fresh_full_control"]["clipped_gradients"]["down"] = comparison_leaf("gradient", [2, 512, 64], mismatch=True)
    elif mutation == "gradient-bound":
        first["bf16"]["streamed_vs_fresh_full"]["clipped_gradients"]["down"] = comparison_leaf("gradient", [2, 512, 64], relative=0.020001, mismatch=True)
    elif mutation == "update-bound":
        first["bf16"]["streamed_vs_fresh_full"]["adamw_deltas"]["up"] = comparison_leaf("update", [2, 64, 256], relative=0.030001, mismatch=True)
    elif mutation == "nonfinite":
        first["bf16"]["streamed_vs_fresh_full"]["metrics"]["loss"]["relative_l2_error"] = "nan"
    elif mutation == "raw-flag":
        first["bf16"]["streamed_vs_fresh_full"]["clipped_gradients"]["down"]["relative_l2_passed"] = 1
    elif mutation == "empty-gradients":
        first["bf16"]["streamed_vs_fresh_full"]["clipped_gradients"] = {}
    elif mutation == "hidden-elementwise-failures":
        first["bf16"]["streamed_vs_fresh_full_elementwise_failures"] = []
    elif mutation == "frozen-model":
        first["bf16"]["frozen_models_sha256_after"]["target"] = "d" * 64
    elif mutation == "frozen-mapper":
        first["bf16"]["frozen_mapper_state_sha256"]["streamed"]["after"] = "d" * 64
    elif mutation == "placement":
        first["bf16"]["receiver_modules"]["model.layers.1"]["tensor_devices"] = ["cuda:1"]
    elif mutation == "source":
        result["source_sha256"]["long_context_runtime.py"]["sha256"] = "0" * 64
        reservation["source_sha256"] = copy.deepcopy(result["source_sha256"])
    elif mutation == "policy":
        result["policy"]["qualification"]["gradient_relative_l2_max"] = 0.03
        reservation["policy"] = copy.deepcopy(result["policy"])
    elif mutation == "machine":
        reservation["machine_sha256"] = "0" * 64
    elif mutation == "chronology":
        reservation["started"] = 0.0
    elif mutation == "capture-omission":
        first["fp32"]["capture_checks"].pop()
    elif mutation == "matrix-truthy":
        first["passed"] = 1
    for name, value in (("RESULT.json", result), ("RESERVED.json", reservation)):
        capacity.smoke.write_new(folder / name, value)
    done = {"schema_version": capacity.QUALIFICATION_SCHEMA, "status": "qualified_one_step_numerically",
        "all_predeclared_configurations_passed": True, "result_sha256": capacity.training.sha(folder / "RESULT.json"),
        "reservation_sha256": capacity.training.sha(folder / "RESERVED.json"), "finished": 4.0, **producer.FLAGS}
    if mutation == "result-hash":
        done["result_sha256"] = "0" * 64
    capacity.smoke.write_new(folder / "DONE.json", done)
    if mutation == "failed":
        capacity.smoke.write_new(folder / "FAILED.json", {})
    return folder / "DONE.json", capacity.training.sha(folder / "DONE.json"), sources


def test_numerical_qualification_accepts_all_twelve_without_claiming_elementwise_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, expected, sources = qualification_proof(tmp_path, monkeypatch)
    evidence = capacity.verify_integration_evidence(sources, tiny_parity_done=None, tiny_parity_done_sha256=None,
        numerical_qualification_done=path, numerical_qualification_done_sha256=expected)
    assert set(evidence) == {"numerical_qualification"}
    proof = evidence["numerical_qualification"]
    assert proof["configurations"] == 12 and proof["strict_parity_claimed"] is False
    assert proof["bf16_original_strict_failures"] == capacity.QUALIFICATION_CONFIGS
    assert proof["captures_remain_bf16"] is True and proof["cache_dtype_follows_receiver_weights"] is True


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qualification_precision_contract_matches_actual_tiny_cache_dtype(dtype: torch.dtype) -> None:
    import numerical_qualification_runner as producer
    source, target = capacity.smoke.tiny_models(cuda=False)
    with torch.no_grad():
        for model in (source, target):
            for parameter in model.parameters():
                parameter.data = parameter.data.to(dtype)
        mapper = capacity.smoke.fresh_mapper(torch.device("cpu"))
        captures = [{"source": torch.zeros(3, 7, 256, dtype=torch.bfloat16),
                     "target": torch.zeros(2, 7, 256, dtype=torch.bfloat16)}]
        cache = capacity.implementation.build_mapped_cache_chunked(
            mapper, captures[0]["source"], target, token_chunk_size=3, use_checkpoint=False)
    evidence = producer.precision_report(source, target, mapper, captures, cache)
    assert evidence["frozen_source"]["parameter_dtypes"] == [str(dtype)]
    assert evidence["frozen_receiver"]["parameter_dtypes"] == [str(dtype)]
    assert evidence["mapper"] == {"parameter_dtypes": ["torch.float32"], "buffer_dtypes": ["torch.float32", "torch.int64"]}
    assert evidence["cache_probe"]["key_dtypes"] == evidence["cache_probe"]["value_dtypes"] == [str(dtype)]
    assert evidence["capture"]["source_dtypes"] == ["torch.bfloat16"]


@pytest.mark.parametrize("mutation", ["diagnostic-only", "missing", "duplicate", "wrong-precision", "fp32-failed",
    "fresh-control-failed", "gradient-bound", "update-bound", "nonfinite", "raw-flag", "empty-gradients",
    "hidden-elementwise-failures", "frozen-model", "frozen-mapper", "placement", "source", "policy", "machine",
    "chronology", "capture-omission", "matrix-truthy", "result-hash", "failed"])
def test_numerical_qualification_rejects_coherently_rehashed_bad_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    path, expected, sources = qualification_proof(tmp_path, monkeypatch, mutation)
    with pytest.raises(ValueError):
        capacity.verify_numerical_qualification(path, expected, sources)


@pytest.mark.parametrize("constant", ["QUALIFICATION_RUNNER_SHA256", "QUALIFICATION_POLICY_SHA256", "QUALIFICATION_DIAGNOSTIC_SHA256"])
def test_qualification_source_pins_refuse_before_evidence_reads(monkeypatch: pytest.MonkeyPatch, constant: str) -> None:
    monkeypatch.setattr(capacity, constant, None if constant == "QUALIFICATION_RUNNER_SHA256" else "0" * 64)
    with pytest.raises(ValueError, match="trusted numerical qualification"):
        capacity.verify_numerical_qualification(Path("/absent/DONE.json"), "0" * 64, {})


@pytest.mark.parametrize("arguments", [
    {}, {"tiny_parity_done": Path("tiny/DONE.json")}, {"numerical_qualification_done_sha256": "a" * 64},
    {"tiny_parity_done": Path("tiny/DONE.json"), "tiny_parity_done_sha256": "a" * 64,
     "numerical_qualification_done": Path("qualified/DONE.json"), "numerical_qualification_done_sha256": "b" * 64},
])
def test_evidence_paths_are_mutually_exclusive_and_require_complete_pairs(arguments: dict[str, Any]) -> None:
    args = dict(tiny_parity_done=None, tiny_parity_done_sha256=None, numerical_qualification_done=None,
                numerical_qualification_done_sha256=None)
    with pytest.raises(ValueError, match="exactly one complete"):
        capacity.verify_integration_evidence({}, **{**args, **arguments})


def test_existing_strict_parity_admission_is_unchanged_and_never_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, expected, sources = tiny_proof(tmp_path)
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("strict parity must never fall back to norm qualification")
    monkeypatch.setattr(capacity, "verify_numerical_qualification", forbidden)
    arguments: dict[str, Any] = dict(tiny_parity_done=path, tiny_parity_done_sha256=expected,
                     numerical_qualification_done=None, numerical_qualification_done_sha256=None)
    assert capacity.verify_integration_evidence(sources, **arguments) == {
        "tiny_parity": capacity.verify_tiny_parity(path, expected, sources)}
    arguments["tiny_parity_done_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="DONE pin"):
        capacity.verify_integration_evidence(sources, **arguments)


def test_public_admission_delegates_to_both_real_inventory_contracts(monkeypatch, tmp_path: Path) -> None:
    seen = []
    bindings = {"source": {"path": "s"}, "target": {"path": "t"}}

    def metadata(manifest, source, target, eos):
        seen.append(("metadata", manifest, source, target, eos))
        return bindings

    def inventory(manifest, config):
        seen.append(("inventory", manifest, config))
        assert config["tokenizer_bindings"] is bindings
        assert config["target_runtime_config"] == capacity.training.TARGET_RUNTIME_CONFIG
        assert config["target_generation_eos_ids"] == [151645, 151643]
        return {"verified": True}

    monkeypatch.setattr(capacity.preparation, "verify_model_files", metadata)
    monkeypatch.setattr(capacity.training, "verify_public_model_inventory", inventory)
    config, result = capacity.verify_public_inputs(tmp_path / "manifest", tmp_path / "source", tmp_path / "target")
    assert [value[0] for value in seen] == ["metadata", "inventory"]
    assert result == {"verified": True} and config["source"] == str(tmp_path / "source")


def test_post_admission_stat_checks_detect_replaced_same_size_weight(tmp_path: Path) -> None:
    path = tmp_path / "weight.safetensors"
    path.write_bytes(b"abcd")
    inventory = {"source": {"path": str(tmp_path), "files_sha256": {path.name: capacity.training.sha(path)}}}
    before = capacity.file_stamps(inventory)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"efgh")
    replacement.replace(path)
    assert capacity.file_stamps(inventory) != before


def small_mapper() -> Any:
    return capacity.smoke.mapper_module.CacheTranslator(3, 4, 2, 4, rank=2)


def test_random_initialization_repeats_without_parent_and_freezes_affine() -> None:
    mapper = small_mapper()
    report = capacity.initialize_random_mapper(mapper)
    before = {name: value.clone() for name, value in mapper.state_dict().items()}
    mapper.up.grad = torch.ones_like(mapper.up)
    capacity.initialize_random_mapper(mapper)
    assert all(torch.equal(value, before[name]) for name, value in mapper.state_dict().items())
    assert {name for name, value in mapper.named_parameters() if value.requires_grad} == {"down", "up"}
    assert all(value.grad is None for value in mapper.parameters())
    assert bool((mapper.up != 0).any()) and report["parent_checkpoint_loaded"] is False


def test_real_cpu_adamw_state_allocation_finite_and_exact_step() -> None:
    mapper = small_mapper()
    capacity.initialize_random_mapper(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    with pytest.raises(ValueError, match="exactly two"):
        capacity.optimizer_summary(optimizer, mapper)
    (mapper.down.square().sum() + mapper.up.square().sum()).backward()
    optimizer.step()
    report = capacity.optimizer_summary(optimizer, mapper)
    assert report["state_entries"] == 2 and report["moment_bytes"] > 0
    assert set(report["parameters"]) == {"down", "up"}
    optimizer.step()
    with pytest.raises(ValueError, match="optimizer step"):
        capacity.optimizer_summary(optimizer, mapper)
    assert capacity.optimizer_summary(optimizer, mapper, expected_step=2)["parameters"]["down"]["step"] == 2


def test_real_zero_gradient_priming_allocates_zero_moments_and_records_post_decay_hash() -> None:
    mapper = small_mapper()
    capacity.initialize_random_mapper(mapper)
    before = {name: value.detach().clone() for name, value in mapper.named_parameters()}
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    assert not optimizer.state
    priming = capacity.prime_optimizer(optimizer, mapper)
    assert priming["zero_moments_verified"] is True and priming["model_forward_or_backward_performed"] is False
    for name in ("down", "up"):
        parameter = getattr(mapper, name)
        expected = before[name] * (1.0 - capacity.smoke.OPTIMIZER["lr"] * capacity.smoke.OPTIMIZER["weight_decay"])
        assert torch.equal(parameter, expected) and parameter.grad is None
        assert priming["post_priming_parameter_sha256"][name] == capacity.smoke.tensor_hash(parameter)
        state = optimizer.state[parameter]
        assert float(state["step"]) == 1.0
        assert all(torch.count_nonzero(state[key]) == 0 for key in ("exp_avg", "exp_avg_sq"))
    assert torch.equal(mapper.weight, before["weight"]) and torch.equal(mapper.bias, before["bias"])
    with pytest.raises(ValueError, match="fresh optimizer"):
        capacity.prime_optimizer(optimizer, mapper)


def test_full_backward_runs_with_primed_moments_resident_then_advances_to_step_two(monkeypatch: pytest.MonkeyPatch) -> None:
    mapper = small_mapper()
    capacity.initialize_random_mapper(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    storages = capacity.moment_storages(optimizer, mapper)
    backward_observations = []

    def observed_gradient(gradient: torch.Tensor) -> torch.Tensor:
        backward_observations.append(capacity.moment_storages(optimizer, mapper))
        assert all(float(optimizer.state[p]["step"]) == 1.0 for p in (mapper.down, mapper.up))
        return gradient

    handles = [parameter.register_hook(observed_gradient) for parameter in (mapper.down, mapper.up)]

    def update(actual_mapper: Any, target: Any, captures: Any, groups: Any, actual_optimizer: Any, **kwargs: Any) -> Any:
        assert actual_mapper is mapper and actual_optimizer is optimizer
        assert capacity.moment_storages(optimizer, mapper) == storages
        optimizer.zero_grad(set_to_none=True)
        (mapper.down.square().sum() + mapper.up.square().sum()).backward()
        norm = torch.nn.utils.clip_grad_norm_([mapper.down, mapper.up], 1.0)
        optimizer.step()
        return capacity.implementation.StreamedObjectiveResult(**{**metrics(), "gradient_norm": float(norm)})

    monkeypatch.setattr(capacity.implementation, "streamed_four_context_update", update)
    result = capacity.full_update_with_resident_moments(mapper, None, None, None, optimizer, storages)
    assert len(backward_observations) == 2 and all(value == storages for value in backward_observations)
    assert result["moments_resident_during_capture_and_backward"] is True
    for name in ("down", "up"):
        assert result["optimizer_state_before"]["parameters"][name]["step"] == 1
        assert result["optimizer_state_after"]["parameters"][name]["step"] == 2
    for handle in handles:
        handle.remove()


def test_full_update_rejects_absent_or_replaced_moments_before_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    mapper = small_mapper()
    capacity.initialize_random_mapper(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    called = []
    monkeypatch.setattr(capacity.implementation, "streamed_four_context_update", lambda *args, **kwargs: called.append(True))
    with pytest.raises(ValueError, match="exactly two"):
        capacity.full_update_with_resident_moments(mapper, None, None, None, optimizer, ())
    capacity.prime_optimizer(optimizer, mapper)
    storages = capacity.moment_storages(optimizer, mapper)
    optimizer.state[mapper.down]["exp_avg"] = optimizer.state[mapper.down]["exp_avg"].clone()
    with pytest.raises(ValueError, match="replaced before"):
        capacity.full_update_with_resident_moments(mapper, None, None, None, optimizer, storages)
    assert called == []


def test_full_update_oom_preserves_priming_receipt_and_never_retries(tmp_path: Path) -> None:
    output = campaign(tmp_path)
    stage = output / "budget-08192"
    stage.mkdir()
    capacity.smoke.write_new(stage / "RESERVED.json", {"budget": 8192})
    first = capacity.recorded_update(stage, 1, "zero_gradient_optimizer_priming", lambda: {"optimizer_step": 1})
    def fail() -> Any:
        raise torch.OutOfMemoryError("do not emit allocation details")
    with pytest.raises(torch.OutOfMemoryError):
        capacity.recorded_update(stage, 2, "full_four_context_update_with_resident_moments", fail)
    assert first["done_sha256"] == capacity.training.sha(stage / "update-01/DONE.json")
    failure = capacity.read(stage / "update-02/FAILED.json")
    assert failure["update"] == 2 and failure["out_of_memory"] is True
    assert "allocation details" not in (stage / "update-02/FAILED.json").read_text()
    assert not (stage / "update-02/DONE.json").exists()
    with pytest.raises(FileExistsError):
        capacity.recorded_update(stage, 2, "full_four_context_update_with_resident_moments", fail)


def test_source_inventory_is_actual_bytes_and_includes_public_admission_helpers() -> None:
    sources = capacity.source_index()
    assert {"run_public_capacity.py", "run_training.py", "prepare_campaign.py", "prepare_cases.py"} <= set(sources)
    assert all(capacity.training.sha(Path(item["path"])) == item["sha256"] for item in sources.values())
