from __future__ import annotations
# pyright: reportMissingImports=false

import json
import importlib.util
from pathlib import Path
import sys
import weakref

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("cuda_native_parity_runner_v3", HERE / "runner-v3.py")
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)
PROTOCOL = HERE / "protocol-v3.json"


def _tiny_phi(dtype: torch.dtype) -> Phi3ForCausalLM:
    config = Phi3Config(
        vocab_size=32064,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=512,
        original_max_position_embeddings=512,
        sliding_window=512,
        bos_token_id=1,
        eos_token_id=32007,
        pad_token_id=32000,
        use_cache=True,
        attn_implementation="eager",
    )
    return Phi3ForCausalLM(config).to(dtype=dtype).eval().requires_grad_(False)


def _tiny_tokens() -> dict:
    return {
        "teachers": {
            "original": {"content_ids": [31, 34], "labels": [31, 34, runner.PRIMARY_EOS_ID]},
            "counterfactual": {"content_ids": [32, 33, 35], "labels": [32, 33, 35, runner.PRIMARY_EOS_ID]},
        }
    }


def test_protocol_is_portable_and_exact() -> None:
    protocol, resolved = runner.validate_protocol(PROTOCOL)
    assert protocol["inventory"]["physical_forwards"] == 24
    assert protocol["inventory"]["saved_vocabulary_vectors"] == 56
    assert protocol["inventory"]["prefix_kv_bytes_by_arm"] == {"fp16": 173_801_472, "fp32": 347_602_944}
    assert len(protocol["events"]) == 24
    assert all(not Path(record["path"]).is_absolute() for record in protocol["bindings"].values())
    assert len(resolved) == 11


def test_exact_schedule_has_16_scores_and_8_live_preparations() -> None:
    events = runner._event_schedule()
    assert [event["index"] for event in events] == list(range(1, 25))
    assert sum(event["kind"] == "teacher-score" for event in events) == 16
    assert sum(event["kind"] == "prefix-preparation" for event in events) == 8
    for index, event in enumerate(events):
        if event["kind"] == "prefix-preparation":
            following = events[index + 1]
            assert following["path"] == "B"
            assert (following["dtype"], following["teacher"], following["repeat"]) == (
                event["dtype"], event["teacher"], event["repeat"]
            )


def test_pretorch_environment_rejects_precision_overrides() -> None:
    with pytest.raises(runner.DiagnosticError, match="forbidden"):
        runner.validate_pretorch_environment({"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})
    with pytest.raises(runner.DiagnosticError, match="NVIDIA_TF32_OVERRIDE"):
        runner.validate_pretorch_environment({"NVIDIA_TF32_OVERRIDE": "1"})
    with pytest.raises(runner.DiagnosticError, match="CUBLAS_WORKSPACE_CONFIG"):
        runner.validate_pretorch_environment({"CUBLAS_WORKSPACE_CONFIG": ":16:8"})
    assert runner.validate_pretorch_environment({})["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_nvidia_inventory_and_conflict_gate() -> None:
    devices = runner.parse_nvidia_smi("0, NVIDIA GH200 480GB, GPU-abc, 550.54, 97871, 70000\n")
    processes = runner.parse_compute_processes("25085, service, 1024\n")
    snapshot = {"gpu": devices[0], "processes": processes}
    runner.validate_gpu_admission(snapshot, 999)
    snapshot["processes"].append({"pid": 7, "name": "peer", "used_bytes": 1})
    with pytest.raises(runner.DiagnosticError, match="conflicting"):
        runner.validate_gpu_admission(snapshot, 999)
    with pytest.raises(runner.DiagnosticError, match="unavailable"):
        runner.parse_compute_processes("999, python, N/A\n")


def test_runtime_memory_requires_own_process_telemetry() -> None:
    class FakeCuda:
        @staticmethod
        def memory_allocated(_device: object) -> int:
            return 1

        @staticmethod
        def memory_reserved(_device: object) -> int:
            return 2

        @staticmethod
        def max_memory_allocated(_device: object) -> int:
            return 3

        @staticmethod
        def max_memory_reserved(_device: object) -> int:
            return 4

    class FakeTorch:
        cuda = FakeCuda()

    snapshot = {"gpu": {"free_bytes": 80 << 30}, "processes": []}
    with pytest.raises(runner.DiagnosticError, match="own-process"):
        runner._memory_record(FakeTorch(), object(), snapshot)


def test_checkpoint_header_requires_exact_bf16_inventory(tmp_path: Path) -> None:
    tensors = {
        f"p{index}": {"dtype": "BF16", "shape": [1], "data_offsets": [index * 2, index * 2 + 2]}
        for index in range(195)
    }
    header = json.dumps(tensors).encode()
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(len(header).to_bytes(8, "little") + header)
    manifest = {"checkpoint_tensor_count": 195, "files": [{"path": shard.name}]}
    assert runner.checkpoint_header_inventory(tmp_path, manifest) == {"tensor_count": 195, "dtypes": {"BF16": 195}}
    tensors["p0"]["dtype"] = "F16"
    header = json.dumps(tensors).encode()
    shard.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(runner.DiagnosticError, match="195 BF16"):
        runner.checkpoint_header_inventory(tmp_path, manifest)


def test_cpu_fp32_difference_uses_fp64_rms() -> None:
    left = torch.tensor([1.0, 2.0], dtype=torch.float16)
    right = torch.tensor([0.0, 4.0], dtype=torch.float16)
    result = runner.compare_cpu_tensors(torch, left, right)
    assert result["max_abs"] == 2.0
    assert result["rms"] == pytest.approx((2.5) ** 0.5)
    assert result["bitwise_equal"] is False


def test_tiny_phi_executes_portable_24_call_shape(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(20260928)
    prefix, suffix = [11, 12, 13, 14], [21, 22]
    tokens = _tiny_tokens()
    stages = []
    for dtype_name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        model = _tiny_phi(dtype)
        events = [event for event in runner._event_schedule() if event["dtype"] == dtype_name]
        stage = runner.run_dtype_stage(
            torch, model, dtype_name, events, tokens, prefix, suffix, tmp_path,
            _test_device_type="cpu",
        )
        assert len(stage["rows"]) == 12
        assert len(stage["prefix_comparisons"]) == 4
        assert sum(len(row["forward"]["layers"]) for row in stage["rows"]) == 24
        stages.append(stage)
    score = runner.score_saved_logits(torch, stages, tmp_path, tokens)
    assert score["saved_logit_files"] == 16
    assert score["saved_vocabulary_vectors"] == 56
    assert len(score["comparisons"]) == 8
    assert len(score["repeat_comparisons"]) == 8
    assert len(score["preference_comparisons"]) == 4
    assert len(list((tmp_path / "logits").glob("*.pt"))) == 16
    (tmp_path / "logits" / "extra.pt").write_bytes(b"extra")
    with pytest.raises(runner.DiagnosticError, match="inventory"):
        runner.score_saved_logits(torch, stages, tmp_path, tokens)
    (tmp_path / "logits" / "extra.pt").unlink()
    stages[0]["rows"].append(next(row for row in stages[0]["rows"] if row["kind"] == "teacher-score"))
    with pytest.raises(runner.DiagnosticError, match="inventory"):
        runner.score_saved_logits(torch, stages, tmp_path, tokens)
    stages[0]["rows"].pop()
    missing = next((tmp_path / "logits").glob("*.pt"))
    missing.unlink()
    with pytest.raises(runner.DiagnosticError, match="inventory"):
        runner.score_saved_logits(torch, stages, tmp_path, tokens)


def test_real_phi_geometry_and_dtype_aware_prefix_bytes() -> None:
    config = Phi3Config(
        hidden_size=3072,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
    )
    assert not hasattr(config, "head_dim")
    assert runner._validate_phi_geometry(config)["head_dim"] == 96
    assert runner._expected_prefix_bytes(torch.float16) == 173_801_472
    assert runner._expected_prefix_bytes(torch.float32) == 347_602_944


def test_selected_token_validation_hashes_actual_arrays() -> None:
    protocol, resolved = runner.validate_protocol(PROTOCOL)
    tokenization = json.loads(resolved["tokenization-v1.json"].read_text())
    case = next(item for item in tokenization["cases"] if item["case_id"] == protocol["tokens"]["case_id"])
    runner._validated_selected_tokens(case, protocol["tokens"])
    case["suffix"]["ids"][0] += 1
    with pytest.raises(runner.DiagnosticError, match="prefix or suffix"):
        runner._validated_selected_tokens(case, protocol["tokens"])


@pytest.mark.parametrize("fault", ["hash", "shape", "dtype", "nonfinite"])
def test_saved_logits_fail_closed(tmp_path: Path, fault: str) -> None:
    labels = [1, 2]
    tensor = torch.zeros((2, runner.TARGET_VOCAB_SIZE), dtype=torch.float32)
    path = tmp_path / "logits"
    path.mkdir()
    artifact = path / "row.pt"
    record = runner._save_logits(torch, artifact, tensor)
    logps = torch.log_softmax(tensor, -1).gather(-1, torch.tensor(labels)[:, None])[:, 0]
    row = {
        "labels": labels,
        "selected_token_logits": [0.0, 0.0],
        "token_logps": [float(value) for value in logps],
        "sum_logp": runner.math.fsum(float(value) for value in logps),
        "logits": record,
    }
    if fault == "hash":
        row["logits"]["sha256"] = "0" * 64
    elif fault == "shape":
        row["logits"]["shape"] = [1, runner.TARGET_VOCAB_SIZE]
    elif fault == "dtype":
        torch.save(tensor.half(), artifact)
        row["logits"]["sha256"] = runner.file_sha256(artifact)
        row["logits"]["dtype"] = "torch.float16"
    else:
        tensor[0, 0] = float("nan")
        torch.save(tensor, artifact)
        row["logits"]["sha256"] = runner.file_sha256(artifact)
    with pytest.raises(runner.DiagnosticError, match="saved logit"):
        runner._load_verified_logits(torch, tmp_path, row, labels)


def test_tensor_domain_rejects_dtype_mismatch() -> None:
    with pytest.raises(runner.DiagnosticError, match="dtype or device"):
        runner._validate_tensor_domain(torch.zeros(1, dtype=torch.float32), torch.float16, torch.device("cpu"), "test tensor")


def test_forward_capture_rejects_mask_shape_mismatch() -> None:
    model = _tiny_phi(torch.float32)
    capture = runner.ForwardCapture(torch, model, {}, torch.float32, torch.device("cpu"), 3, 2)
    try:
        kwargs = {
            "position_ids": torch.tensor([[3, 4]]),
            "cache_position": torch.tensor([3, 4]),
            "attention_mask": torch.zeros((1, 1, 2, 4), dtype=torch.float32),
        }
        with pytest.raises(runner.DiagnosticError, match="mask shape"):
            capture._layer(None, (), kwargs)
    finally:
        capture.close()


def test_model_scope_releases_model_and_rejects_tensor_evidence() -> None:
    reference: list[weakref.ReferenceType[torch.nn.Module]] = []

    def loader() -> torch.nn.Module:
        model = torch.nn.Linear(2, 2)
        reference.append(weakref.ref(model))
        return model

    result = runner._model_scope(loader, lambda model: {"shape": list(model.weight.shape)})
    assert result == {"shape": [2, 2]}
    runner.gc.collect()
    assert reference[0]() is None
    runner._assert_tensor_free(torch, result)
    with pytest.raises(runner.DiagnosticError, match="retained a tensor"):
        runner._assert_tensor_free(torch, {"bad": torch.zeros(1)})


def test_lifecycle_error_preserves_allocator_evidence() -> None:
    error = runner.LifecycleError(32 << 20, 123, 456)
    assert (error.allocated_before_workspace_clear, error.allocated, error.reserved) == (32 << 20, 123, 456)
    assert "allocated=123 reserved=456" in str(error)


def test_workspace_cleanup_is_explicit_and_preserves_measurements(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    allocations = iter([32 << 20, 0])

    class FakeCuda:
        @staticmethod
        def synchronize(_device: object) -> None:
            events.append("synchronize")

        @staticmethod
        def memory_allocated(_device: object) -> int:
            return next(allocations)

        @staticmethod
        def empty_cache() -> None:
            events.append("empty_cache")

        @staticmethod
        def memory_reserved(_device: object) -> int:
            return 4096

    class FakeC:
        @staticmethod
        def _cuda_clearCublasWorkspaces() -> None:
            events.append("clear_cublas")

    class FakeTorch:
        cuda = FakeCuda()
        _C = FakeC()

    monkeypatch.setattr(runner.gc, "collect", lambda: 0)
    record = runner._clear_cuda_workspaces_and_cache(FakeTorch(), object())
    assert events == ["synchronize", "clear_cublas", "empty_cache", "synchronize"]
    assert record == {
        "allocated_before_cublas_workspace_clear": 32 << 20,
        "allocated_after_cublas_workspace_clear_and_empty_cache": 0,
        "reserved_after_cleanup": 4096,
    }


def test_parameter_manifest_matches_fp16_values_upcast_to_fp32() -> None:
    fp16 = _tiny_phi(torch.float16)
    names = sorted(fp16.state_dict())
    first = runner.canonical_parameter_manifest(torch, fp16, names)
    fp32 = _tiny_phi(torch.float16)
    fp32.load_state_dict(fp16.state_dict())
    fp32.float()
    second = runner.canonical_parameter_manifest(torch, fp32, names)
    assert first == second


def test_run_rejects_existing_output_before_environment_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(runner, "validate_protocol", lambda _path: ({"protocol_sha256": "x", "bindings": {}}, {}))
    monkeypatch.setattr(runner, "validate_launch_review", lambda *_args: None)
    monkeypatch.setattr(runner, "validate_pretorch_environment", lambda *_args: pytest.fail("environment gate reached"))
    with pytest.raises(runner.DiagnosticError, match="output already exists"):
        runner.run(tmp_path / "protocol", tmp_path / "review", tmp_path / "model", output, 0)


def test_launch_review_requires_exact_approval_and_binding_map(tmp_path: Path) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}")
    protocol = {"protocol_sha256": "a" * 64, "bindings": {"runner.py": {"sha256": "b" * 64}}}
    review = tmp_path / "review.json"
    review.write_text(json.dumps({
        "schema": runner.REVIEW_SCHEMA, "decision": "approved", "independent_review": True,
        "gpu_launch_authorized": True, "private_code_upload_authorized": False,
        "protocol_file_sha256": runner.file_sha256(protocol_path), "protocol_sha256": "a" * 64,
        "reviewed_binding_sha256": {"runner.py": "b" * 64},
    }))
    with pytest.raises(runner.DiagnosticError, match="review"):
        runner.validate_launch_review(protocol_path, protocol, review)
