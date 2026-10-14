from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any
import weakref

import pytest
import torch

import run_public_capacity_v2 as capacity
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


def canonical_precision(config: dict[str, Any], precision: str) -> dict[str, Any]:
    from test_run_public_capacity import precision_record, comparison_leaf
    result = precision_record(config, precision)
    result.update(canonical_block_tokens=1024, contexts=4, questions=32, supervised_tokens=64,
                  cache_checks_passed=True, cache_exact_equal=True)
    for capture in result["capture_checks"]:
        capture["actual_v2_capture_exercised"] = True
    result["dtype_evidence"]["cache_probe"].pop("uses_actual_chunked_cache_builder")
    result["dtype_evidence"]["cache_probe"].update(uses_actual_canonical_cache_builder=True, use_checkpoint=True)
    dtype = "torch.float32" if precision == "fp32" else "torch.bfloat16"
    result["cache_checks"] = [{"context": context, "layers": {str(layer): {kind: {
        **comparison_leaf("cache", [1, 1, tokens, 128]), "exact_equal": True,
        "device": f"cuda:{1 if layer == 0 else 7}", "dtype": dtype}
        for kind in ("key", "value")} for layer in (0, 1)}}
        for context, tokens in enumerate(config["prefix_tokens"])]
    return result


def canonical_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                    mutate: Any = None) -> tuple[Path, str, dict[str, Any]]:
    producer = capacity.qualification
    policy = producer.load_policy()
    old = producer.load_legacy_failure(producer.HERE / "remote-evidence-v1/numerical-qualification-v1/FAILED.json", policy)
    prior = producer.load_prior_canonical_failure(producer.HERE / "remote-evidence-v1/canonical-qualification-v1/FAILED.json", policy, old)
    folder = tmp_path / "canonical-proof"
    (folder / "reports").mkdir(parents=True)
    records = [{"config": copy.deepcopy(config), "fp32": canonical_precision(config, "fp32"),
        "bf16": canonical_precision(config, "bf16"), "gpu_fp32_mathematical_parity_passed": True,
        "bf16_fresh_full_control_passed": True, "bf16_numerical_qualification_passed": True,
        "strict_capture_cache_checks_passed": True, "passed": True} for config in capacity.QUALIFICATION_CONFIGS]
    reserved = {"schema_version": capacity.QUALIFICATION_SCHEMA, "status": "reserved", "started": prior["finished"] + 1,
        "machine_sha256": capacity.smoke.MACHINE_SHA256, "policy": policy, "policy_sha256": capacity.QUALIFICATION_POLICY_SHA256,
        "source_sha256": producer.source_index(policy), "legacy_failure": old, "prior_canonical_failure": prior,
        "reference_source_sha256": capacity.QUALIFICATION_RUNNER_SHA256,
        "runtime": {"python": "3.10.12", "packages": copy.deepcopy(capacity.training.RUNTIME_VERSIONS), "cuda_initialized": False}, **producer.FLAGS}
    result = {**copy.deepcopy(reserved), "status": "qualified_canonical_one_step_numerically", "finished": prior["finished"] + 2,
        "matrix": {"records": records, "all_predeclared_configurations_passed": True}}
    if mutate:
        mutate(reserved, result)
    report_hashes = {}
    for index, record in enumerate(result["matrix"]["records"]):
        path = folder / "reports" / f"configuration-{index:02d}.json"
        capacity.smoke.write_new(path, {"schema_version": capacity.QUALIFICATION_SCHEMA, "report": record, **producer.FLAGS})
        report_hashes[path.name] = capacity.training.sha(path)
    capacity.smoke.write_new(folder / "RESERVED.json", reserved)
    result.update(reports_sha256=report_hashes, reservation_sha256=capacity.training.sha(folder / "RESERVED.json"))
    capacity.smoke.write_new(folder / "RESULT.json", result)
    done = {"schema_version": capacity.QUALIFICATION_SCHEMA, "status": "qualified_canonical_one_step_numerically",
        "all_predeclared_configurations_passed": True, "result_sha256": capacity.training.sha(folder / "RESULT.json"),
        "reservation_sha256": capacity.training.sha(folder / "RESERVED.json"), "reports_sha256": report_hashes,
        "policy_sha256": capacity.QUALIFICATION_POLICY_SHA256, "source_sha256": copy.deepcopy(reserved["source_sha256"]),
        "finished": prior["finished"] + 3, **producer.FLAGS}
    capacity.smoke.write_new(folder / "DONE.json", done)
    done_path = folder / "DONE.json"
    digest = capacity.training.sha(done_path)
    monkeypatch.setattr(capacity, "CANONICAL_QUALIFICATION_DONE_SHA256", digest)
    return done_path, digest, capacity.source_index()


def test_accepts_only_full_corrected_canonical_proof_without_claiming_legacy_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, expected, sources = canonical_proof(tmp_path, monkeypatch)
    proof = capacity.verify_canonical_qualification(path, expected, sources)
    assert proof["configurations"] == 12 and proof["legacy_parity_claimed"] is False
    assert proof["legacy_failure"]["accepted_for_training_or_capacity"] is False
    assert proof["prior_canonical_failure"]["accepted_for_training_or_capacity"] is False
    assert len(proof["reports_sha256"]) == 12 and len(proof["bf16_original_strict_failures"]) == 12


@pytest.mark.parametrize("mutation", ["failed", "partial", "raw-report", "missing-report", "extra-report", "symlink"])
def test_incomplete_failed_or_changed_canonical_proof_is_never_admitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    path, expected, sources = canonical_proof(tmp_path, monkeypatch)
    if mutation in {"failed", "partial"}:
        (path.parent / f"{mutation.upper()}.json").write_text("{}")
    elif mutation == "raw-report":
        (path.parent / "reports/configuration-04.json").unlink()
        (path.parent / "reports/configuration-04.json").write_text("{}")
    elif mutation == "missing-report":
        (path.parent / "reports/configuration-04.json").unlink()
    elif mutation == "extra-report":
        (path.parent / "reports/configuration-12.json").write_text("{}")
    else:
        report = path.parent / "reports/configuration-04.json"
        contents = report.read_bytes()
        report.unlink()
        target = tmp_path / "symlink-target.json"
        target.write_bytes(contents)
        report.symlink_to(target)
    with pytest.raises(ValueError):
        capacity.verify_canonical_qualification(path, expected, sources)


@pytest.mark.parametrize("mutation", ["matrix-missing", "matrix-duplicate", "matrix-truthy", "fp32-failed", "fresh-control-failed",
    "gradient-bound", "update-bound", "cache-failed", "cache-shape", "cache-layer", "cache-dtype", "cache-device", "cache-exact-lie",
    "capture-runtime", "frozen-model", "frozen-mapper", "policy", "source", "machine", "chronology", "legacy-claim",
    "prior-failure-binding", "schema", "status", "reference-source", "flat-runtime", "runtime-version", "runtime-cuda", "python-version"])
def test_rehashing_bad_canonical_content_does_not_bypass_raw_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    from test_run_public_capacity import comparison_leaf
    def mutate(reserved: dict[str, Any], result: dict[str, Any]) -> None:
        records = result["matrix"]["records"]
        record = records[0]
        fp32, bf16 = record["fp32"], record["bf16"]
        cache = bf16["cache_checks"][0]["layers"]["0"]["key"]
        if mutation == "matrix-missing":
            records.pop()
        elif mutation == "matrix-duplicate":
            records[-1] = copy.deepcopy(records[0])
        elif mutation == "matrix-truthy":
            record["passed"] = 1
        elif mutation == "fp32-failed":
            fp32["streamed_vs_fresh_full"]["clipped_gradients"]["down"] = comparison_leaf("gradient", [2, 512, 64], mismatch=True)
        elif mutation == "fresh-control-failed":
            bf16["fresh_full_control"]["clipped_gradients"]["down"] = comparison_leaf("gradient", [2, 512, 64], mismatch=True)
        elif mutation == "gradient-bound":
            bf16["streamed_vs_fresh_full"]["clipped_gradients"]["down"] = comparison_leaf("gradient", [2, 512, 64], relative=.020001, mismatch=True)
        elif mutation == "update-bound":
            bf16["streamed_vs_fresh_full"]["adamw_deltas"]["up"] = comparison_leaf("update", [2, 64, 256], relative=.030001, mismatch=True)
        elif mutation == "cache-failed":
            cache.update(comparison_leaf("cache", [1, 1, 7, 128], relative=.005001, mismatch=True))
        elif mutation == "cache-shape":
            cache["shape"] = [1, 1, 8, 128]
        elif mutation == "cache-layer":
            bf16["cache_checks"][0]["layers"].pop("1")
        elif mutation == "cache-dtype":
            cache["dtype"] = "torch.float16"
        elif mutation == "cache-device":
            cache["device"] = "cuda:2"
        elif mutation == "cache-exact-lie":
            cache.update(comparison_leaf("cache", [1, 1, 7, 128], relative=.000001))
        elif mutation == "capture-runtime":
            fp32["capture_checks"][0]["actual_v2_capture_exercised"] = False
        elif mutation == "frozen-model":
            fp32["frozen_models_sha256_after"]["source"] = "d" * 64
        elif mutation == "frozen-mapper":
            fp32["frozen_mapper_state_sha256"]["streamed"]["after"] = "d" * 64
        elif mutation == "policy":
            for value in (reserved, result):
                value["policy"]["qualification"]["adamw_update_relative_l2_max"] = .09
        elif mutation == "source":
            for value in (reserved, result):
                value["source_sha256"]["canonical_mapper.py"]["sha256"] = "0" * 64
        elif mutation == "machine":
            reserved["machine_sha256"] = result["machine_sha256"] = "0" * 64
        elif mutation == "chronology":
            reserved["started"] = result["started"] = 0.0
        elif mutation == "legacy-claim":
            result["legacy_parity_claimed"] = True
        elif mutation == "prior-failure-binding":
            result["prior_canonical_failure"]["accepted_for_training_or_capacity"] = True
        elif mutation == "flat-runtime":
            for value in (reserved, result):
                value["runtime"] = {"torch": "2.7.0", "transformers": "4.57.3", "accelerate": "1.14.0"}
        elif mutation == "runtime-version":
            for value in (reserved, result):
                value["runtime"]["packages"]["torch"] = "2.7.1"
        elif mutation == "runtime-cuda":
            for value in (reserved, result):
                value["runtime"]["cuda_initialized"] = True
        elif mutation == "python-version":
            for value in (reserved, result):
                value["runtime"]["python"] = "3.11.12"
        elif mutation == "schema":
            result["schema_version"] = "long-context-canonical-qualification/v1"
        elif mutation == "status":
            result["status"] = "diagnostic_complete"
        else:
            reserved["reference_source_sha256"] = result["reference_source_sha256"] = "0" * 64
    path, expected, sources = canonical_proof(tmp_path, monkeypatch, mutate)
    with pytest.raises(ValueError):
        capacity.verify_canonical_qualification(path, expected, sources)


def test_actual_failed_v1_raw_update_is_not_relabelled_success() -> None:
    path = capacity.qualification.HERE / "remote-evidence-v1/canonical-qualification-v1/reports/configuration-04.json"
    report = capacity.read(path)["report"]
    with pytest.raises(ValueError, match="global-norm"):
        capacity._canonical_precision(report["bf16"], report["config"], "bf16")


def test_unresolved_terminal_pin_refuses_before_any_evidence_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capacity, "CANONICAL_QUALIFICATION_DONE_SHA256", None)
    monkeypatch.setattr(capacity, "source_index", lambda: (_ for _ in ()).throw(AssertionError("should not inspect source or evidence")))
    with pytest.raises(ValueError, match="unresolved"):
        capacity.verify_canonical_qualification(Path("/absent/DONE.json"), "a" * 64, {})


def test_capture_dispatches_v2_without_mutating_legacy_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from test_long_context_runtime import ToyReceiver
    class Tokenizer:
        def __call__(self, text: str, **_kwargs: Any) -> dict[str, Any]:
            return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}
    runtime = SimpleNamespace(source=ToyReceiver(), target=ToyReceiver())
    marker = {"source": torch.zeros(2, 3, 8), "target": torch.zeros(2, 3, 8)}
    calls = []
    old = capacity.training.capture_training_pair_cpu
    def capture(source: Any, target: Any, source_ids: Any, target_ids: Any, plan: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        calls.append((source, target, source_ids, target_ids, plan, kwargs))
        return marker
    monkeypatch.setattr(capacity.implementation, "capture_training_pair_cpu", capture)
    assert capacity.capture_case(runtime, Tokenizer(), Tokenizer(), {"prefix": "abc"}, token_chunk_size=1024) is marker
    assert len(calls) == 1 and calls[0][-1] == {"token_chunk_size": 1024}
    assert calls[0][2].shape == (1, 3) and capacity.training.capture_training_pair_cpu is old


def test_v2_exposes_no_legacy_or_failed_qualification_admission() -> None:
    import inspect
    signature = inspect.signature(capacity.run)
    assert set(signature.parameters) == {"output", "public_manifest", "source_model", "target_model",
        "canonical_qualification_done", "canonical_qualification_done_sha256"}
    assert capacity.implementation.__name__ == "long_context_runtime_v2"
    assert not hasattr(capacity, "verify_tiny_parity") and not hasattr(capacity, "verify_numerical_qualification")
    sources = capacity.source_index()
    assert {"run_public_capacity.py", "run_public_capacity_v2.py", "canonical_mapper.py", "long_context_runtime_v2.py",
        "canonical_qualification_runner.py", "canonical_qualification_runner_v2.py", "canonical_qualification_policy_v2.json",
        "hardest_record_color_objective_v1.py", "test_hardest_record_color_objective_v1.py"} <= set(sources)


def test_actual_canonical_four_context_backward_uses_existing_real_adamw_moments() -> None:
    from test_long_context_runtime import ToyReceiver, _capture, _mapper, _questions
    mapper = _mapper()
    capacity.qualification.canonical_mapper.configure_residual_only(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    resident = capacity.moment_storages(optimizer, mapper)
    captures = [_capture(tokens, 901 + index) for index, tokens in enumerate((3, 4, 5, 6))]
    groups: Any = [_questions(index) for index in range(4)]
    result = capacity.full_update_with_resident_moments(mapper, ToyReceiver(), captures, groups, optimizer, resident)
    assert result["metrics"]["questions"] == 32 and result["metrics"]["supervised_tokens"] == 64
    assert result["optimizer_state_before"]["parameters"]["down"]["step"] == 1
    assert result["optimizer_state_after"]["parameters"]["down"]["step"] == 2
    assert capacity.moment_storages(optimizer, mapper) == resident


@pytest.mark.parametrize("changed_digest", [False, True])
def test_qualification_preserves_historical_paths_and_accepts_only_identical_relocated_bytes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_digest: bool) -> None:
    def relocate_history(reserved: dict[str, Any], result: dict[str, Any]) -> None:
        for value in (reserved, result):
            for name, entry in value["source_sha256"].items():
                entry["path"] = f"/root/canonical-qualification-src-v2/{name}"
            if changed_digest:
                value["source_sha256"]["canonical_mapper.py"]["sha256"] = "0" * 64
    path, expected, sources = canonical_proof(tmp_path, monkeypatch, relocate_history)
    current_sources = copy.deepcopy(sources)
    for name, entry in current_sources.items():
        entry["path"] = f"/root/public-capacity-src-v2/{name}"
    qualification_names = capacity.qualification.source_index(capacity.qualification.load_policy())
    current_qualification_sources = {name: current_sources[name] for name in qualification_names}
    # Isolate relocation from the separate real module-origin/source-byte tests.
    monkeypatch.setattr(capacity, "source_index", lambda: current_sources)
    monkeypatch.setattr(capacity.qualification, "source_index", lambda _policy: current_qualification_sources)
    if changed_digest:
        with pytest.raises(ValueError, match="historical source digests"):
            capacity.verify_canonical_qualification(path, expected, current_sources)
    else:
        proof = capacity.verify_canonical_qualification(path, expected, current_sources)
        assert proof["source_sha256"] == capacity.read(path)["source_sha256"]
        assert all(value["path"].startswith("/root/canonical-qualification-src-v2/") for value in proof["source_sha256"].values())
        assert proof["current_runtime_source_sha256"] == current_qualification_sources


def test_current_canonical_module_origin_remains_independently_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capacity.implementation, "__file__", "/other/untrusted/long_context_runtime_v2.py")
    with pytest.raises(ValueError, match="origin"):
        capacity.source_index()


def test_actual_completed_canonical_v2_reports_admit_after_source_relocation(monkeypatch: pytest.MonkeyPatch) -> None:
    producer = capacity.qualification
    folder = producer.HERE / "remote-evidence-v1/canonical-qualification-v2"
    done_path = folder / "DONE.json"
    assert capacity.training.sha(done_path) == capacity.CANONICAL_QUALIFICATION_DONE_SHA256
    assert capacity.training.sha(folder / "RESULT.json") == "923810c41c6f5a1909be2613ac3f49fe161b73b023d9aa45a316d55651d7b005"
    assert capacity.training.sha(folder / "RESERVED.json") == "0f30d0cbe27f398042f3b0e72b649f212396e45934d29bea2b4c70568b9ae276"
    actual_old_loader = producer.load_legacy_failure
    actual_prior_loader = producer.load_prior_canonical_failure
    # Retrieved evidence preserves original-host absolute provenance. Resolve only
    # the two read paths locally; still execute each complete hash/raw verifier.
    def local_old(path: Path, policy: dict[str, Any]) -> dict[str, Any]:
        assert path.parent.name == "numerical-qualification-v1" and path.name == "FAILED.json"
        proof = actual_old_loader(producer.HERE / "remote-evidence-v1/numerical-qualification-v1/FAILED.json", policy)
        return {**proof, "failed_path": str(path)}
    def local_prior(path: Path, policy: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
        assert path.parent.name == "canonical-qualification-v1" and path.name == "FAILED.json"
        proof = actual_prior_loader(producer.HERE / "remote-evidence-v1/canonical-qualification-v1/FAILED.json", policy, old)
        return {**proof, "failed_path": str(path)}
    monkeypatch.setattr(producer, "load_legacy_failure", local_old)
    monkeypatch.setattr(producer, "load_prior_canonical_failure", local_prior)
    proof = capacity.verify_canonical_qualification(done_path, capacity.training.sha(done_path), capacity.source_index())
    assert proof["configurations"] == 12 and proof["bf16_original_strict_failures"] == []
    assert proof["source_sha256"] == capacity.read(done_path)["source_sha256"]
    assert proof["source_sha256"]["canonical_qualification_runner_v2.py"]["path"] != proof["current_runtime_source_sha256"]["canonical_qualification_runner_v2.py"]["path"]
    assert proof["legacy_failure"]["failed_configuration_indices"] == [4, 5]
    assert proof["prior_canonical_failure"]["failed_configuration_indices"] == [4, 5]
