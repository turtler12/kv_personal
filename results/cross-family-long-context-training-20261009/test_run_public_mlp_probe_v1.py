"""Public-only CPU regression probes; no model downloads, private data, or CUDA."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import run_public_mlp_probe_v1 as probe


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_model():
    torch.manual_seed(15)
    config = Qwen2Config(vocab_size=31, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=65536,
        rope_scaling={"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768},
        attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(config).eval().requires_grad_(False)
    for parameter in model.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    return model


def test_fixed_order_native_scope_and_qualification_stays_unresolved() -> None:
    assert probe.POLICY["capture_budget"] == 65536
    assert probe.POLICY["capture_contexts"] == [0, 1, 2, 3]
    assert probe.POLICY["parity_budgets"] == [8192, 16384, 32768]
    assert probe.POLICY["variant_order"] == ["native_unchunked", "mlp_chunked"]
    assert probe.POLICY["tolerances"] == {
        kind: probe.numerical.POLICY["tolerances"][kind] for kind in ("cache", "logits")}
    assert probe.MLP_QUALIFICATION_DONE_SHA256 is None
    assert probe.FLAGS["training_admissible"] is False
    assert probe.FLAGS["full_training_capacity_proven"] is False


@pytest.mark.parametrize("length", [9, 1024, 1025])
def test_actual_content_capture_tiling_checks_every_layer_and_last_token(length: int) -> None:
    target = tiny_model()
    ids = torch.arange(length)[None] % 31
    with torch.no_grad():
        output = probe.prefill(target, ids)
        reference = probe.implementation.capture_cache_content_cpu(output.past_key_values, target, token_chunk_size=1024)
        report = probe.compare_cache(output.past_key_values, target, reference)
    assert report["summary"]["passed"] is True
    assert report["summary"]["exact_equal"] is True
    assert report["all_elements_checked"] is True
    assert report["summary"]["elements"] == reference.numel()
    assert report["second_full_cpu_capture_created"] is False
    assert [item["layer"] for item in report["layers"]] == [0, 1]
    assert report["layers"][-1]["tiles"][-1]["stop"] == length
    reference[-1, -1, -1] += 1.0
    bad = probe.compare_cache(output.past_key_values, target, reference)
    assert bad["summary"]["passed"] is False
    assert bad["layers"][-1]["tiles"][-1]["mismatched_elements"] == 1
    json.dumps(bad, allow_nan=False)


@pytest.mark.parametrize("mutate_reference", [False, True])
def test_actual_reversible_hooked_target_pair_restores_wrapper_even_on_numerical_failure(monkeypatch, mutate_reference: bool) -> None:
    target = probe.numerical.dispatch_model(tiny_model(), device_map={name: "cpu" for name in probe.numerical.DEVICE_MAP},
                                           skip_keys=["past_key_values"], force_hooks=True)
    binding = probe.mlp.install_qwen_mlp_chunking(target)
    before = probe.hash_json(probe.capacity.tensor_metadata(target))
    seen = []
    monkeypatch.setattr(probe, "cleanup", lambda: seen.append("cleanup"))
    monkeypatch.setattr(probe, "start_peaks", lambda: None)
    monkeypatch.setattr(probe.capacity, "peaks", lambda: {})
    def small_counters(model, tokens):
        result = probe.mlp.qwen_mlp_chunk_counters(model)
        probe.numerical.validate_chunk_counters(result, length=tokens, layers=2, grad=False)
        return result
    monkeypatch.setattr(probe, "counters", small_counters)
    capture = probe.implementation.capture_cache_content_cpu
    def changed_reference(*args, **kwargs):
        content = capture(*args, **kwargs)
        if mutate_reference:
            content[-1, -1, -1] += 1
        return content
    monkeypatch.setattr(probe.implementation, "capture_cache_content_cpu", changed_reference)
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [i % 31 for i in range(1025)])
    progress = {}
    report = probe.parity_budget(SimpleNamespace(target=target), tokenizer,
        {"prefix": "public synthetic input", "target_prefix_tokens": 1025}, 8192, binding, progress)
    assert report["comparisons_passed"] is (not mutate_reference)
    assert probe.mlp.verify_qwen_mlp_chunking(target) == binding
    assert probe.hash_json(probe.capacity.tensor_metadata(target)) == before
    assert seen == ["cleanup", "cleanup"]
    assert report["mlp_counters"]["chunked_no_grad_calls"] == 2
    assert progress["native_capture_complete"] is True
    json.dumps(report, allow_nan=False)


def test_tiled_norms_match_full_comparison_and_do_not_invent_a_tile_l2_gate() -> None:
    reference = torch.tensor([1e-8, 1.0])
    actual = torch.tensor([0.0, 1.0])
    tiles = [probe.numerical.comparison(actual[i:i + 1], reference[i:i + 1], "cache") for i in range(2)]
    assert tiles[0]["relative_l2_passed"] is False
    aggregate = probe.aggregate(tiles, kind="cache")
    whole = probe.numerical.comparison(actual, reference, "cache")
    for key in ("elements", "mismatched_elements", "relative_l2_error", "error_l2_norm", "reference_l2_norm", "passed"):
        assert aggregate[key] == whole[key]
    assert aggregate["passed"] is True
    actual[1] += 0.1
    bad = probe.aggregate([probe.numerical.comparison(actual, reference, "cache")], kind="cache")
    assert bad["passed"] is False and bad["elementwise_passed"] is False


def test_nonfinite_and_empty_tiled_comparisons_refuse() -> None:
    failed = probe.aggregate([probe.numerical.comparison(torch.tensor([float("nan")]), torch.ones(1), "cache")], kind="cache")
    assert failed["finite"] is False and failed["passed"] is False
    json.dumps(failed, allow_nan=False)
    with pytest.raises(ValueError, match="empty"):
        probe.aggregate([], kind="cache")


@pytest.mark.parametrize("bad", [torch.zeros(2, 4, 3), torch.zeros(2, 4, 3, dtype=torch.bfloat16).requires_grad_(True),
                                  torch.full((2, 4, 3), float("nan"), dtype=torch.bfloat16)])
def test_capture_shape_precision_grad_and_finite_contract(bad: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        probe.capture_metadata(bad, (2, 4, 3))
    good = probe.capture_metadata(torch.zeros(2, 4, 3, dtype=torch.bfloat16), (2, 4, 3))
    assert good["finite"] is True and good["bytes"] == 48


def test_pointer_digest_is_portable_only_after_explicit_removal() -> None:
    one = {"schema": "same", "modules": 80, "parameter_metadata_sha256": "a" * 64}
    two = {**one, "parameter_metadata_sha256": "b" * 64}
    assert one != two
    assert probe.portable_mlp_policy(one) == probe.portable_mlp_policy(two)
    assert probe.portable_mlp_policy(one) != probe.portable_mlp_policy({**two, "modules": 79})


def test_pin_and_qualification_failure_precede_any_gpu_or_public_model_read(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(probe, "MLP_QUALIFICATION_DONE_SHA256", None)
    monkeypatch.setattr(probe.capacity, "source_index", lambda: pytest.fail("source before unresolved pin"))
    with pytest.raises(ValueError, match="unresolved"):
        probe.source_index()
    monkeypatch.setattr(probe.verifier, "verify_mlp_qualification", lambda *a, **kw: pytest.fail("verifier before unresolved pin"))
    with pytest.raises(ValueError, match="unresolved"):
        probe.qualification(tmp_path / "DONE.json", "a" * 64)


def test_actual_prospective_source_closure_is_hash_bound_without_reading_future_proof(monkeypatch) -> None:
    monkeypatch.setattr(probe, "MLP_QUALIFICATION_DONE_SHA256", "a" * 64)
    sources = probe.source_index()
    assert sources["verify_qwen_mlp_qualification_v1.py"]["sha256"] == probe.VERIFIER_SHA256
    assert sources["long_context_runtime_v4.py"]["sha256"] == probe.RUNTIME_SHA256
    assert sources["qwen_mlp_chunk_v1.py"]["sha256"] == probe.HELPER_SHA256
    assert probe.torch.cuda.is_initialized() is False
    monkeypatch.setattr(probe, "VERIFIER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="source origin or bytes"):
        probe.source_index()


def test_shared_verifier_receives_frozen_success_pin_and_failed_receipt_refuses(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(probe, "MLP_QUALIFICATION_DONE_SHA256", "a" * 64)
    calls = []
    def verify(path, expected, *, frozen_done_sha256):
        calls.append((path, expected, frozen_done_sha256))
        raise ValueError("actual qualification contains FAILED.json")
    monkeypatch.setattr(probe.verifier, "verify_mlp_qualification", verify)
    done = tmp_path / "DONE.json"
    with pytest.raises(ValueError, match="FAILED"):
        probe.qualification(done, "a" * 64)
    assert calls == [(done, "a" * 64, "a" * 64)]


@pytest.fixture
def admitted(tmp_path: Path, monkeypatch):
    seen = []
    real_sha = probe.sha
    manifest = tmp_path / "public.json"
    manifest.write_text("{}")
    monkeypatch.setattr(probe, "sha", lambda path: probe.smoke.MACHINE_SHA256
                        if path == Path("/etc/machine-id") else real_sha(path))
    monkeypatch.setattr(probe.training, "PUBLIC_MANIFEST_SHA256", real_sha(manifest))
    monkeypatch.setattr(probe.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(probe.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(probe.torch.cuda, "get_device_name", lambda index: "A100 mock")
    monkeypatch.setattr(probe.smoke, "verify_leases", lambda env: {"nine_leases": True})
    monkeypatch.setattr(probe.smoke, "validate_output", lambda output: output)
    monkeypatch.setattr(probe, "source_index", lambda: {})
    monkeypatch.setattr(probe.capacity, "source_index", lambda: {})
    monkeypatch.setattr(probe.training, "verify_runtime_versions", lambda: {"mock": True})
    monkeypatch.setattr(probe.training, "configure_numerical_policy", lambda: {"mock": True})
    monkeypatch.setattr(probe.capacity, "verify_canonical_qualification", lambda *args: {"canonical": True})
    monkeypatch.setattr(probe, "qualification", lambda *args: {"shared_replay": True})
    def verify_public(*args):
        seen.append("rehash")
        return {}, {}
    monkeypatch.setattr(probe.capacity, "verify_public_inputs", verify_public)
    monkeypatch.setattr(probe.capacity, "file_stamps", lambda *args: {})
    monkeypatch.setattr(probe.capacity.preparation, "load_tokenizers", lambda *args: (None, None))
    monkeypatch.setattr(probe.capacity, "scripted_base", lambda *args: {})
    monkeypatch.setattr(probe.capacity.cases_helper, "extend_training_base", lambda base, budget, *args: [
        {"context": index, "budget": budget} for index in range(4)])
    monkeypatch.setattr(probe.capacity, "safe_geometry", lambda cases, budget: {"budget": budget})
    runtime = SimpleNamespace(source=object(), target=object())
    monkeypatch.setattr(probe.implementation.LongContextRuntime, "from_pretrained", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(probe.mlp, "verify_qwen_mlp_chunking", lambda target: {"binding": True})
    monkeypatch.setattr(probe, "check_runtime", lambda *args: {"runtime": True})
    monkeypatch.setattr(probe.capacity, "tensor_metadata", lambda *args: {})
    monkeypatch.setattr(probe, "cleanup", lambda: seen.append("cleanup"))
    def capture(runtime, source_tokenizer, target_tokenizer, case):
        seen.append(("capture", case["budget"], case["context"]))
        return {"context": case["context"]}
    def parity(runtime, tokenizer, case, budget, binding, progress):
        seen.append(("parity", budget, case["context"]))
        return {"comparisons_passed": True}
    monkeypatch.setattr(probe, "capture_context", capture)
    monkeypatch.setattr(probe, "parity_budget", parity)
    for key, value in {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
        monkeypatch.setenv(key, value)
    arguments = {"output": tmp_path / "probe", "public_manifest": manifest,
        "source_model": tmp_path, "target_model": tmp_path,
        "canonical_qualification_done": tmp_path / "canonical", "canonical_qualification_done_sha256": "a" * 64,
        "mlp_qualification_done": tmp_path / "mlp", "mlp_qualification_done_sha256": "b" * 64}
    return arguments, seen


def test_complete_mocked_probe_has_exact_order_rehash_and_seven_bound_records(admitted) -> None:
    arguments, seen = admitted
    done = probe.run(**arguments)
    assert seen == ["rehash", "cleanup", *[("capture", 65536, index) for index in range(4)],
                    *[("parity", budget, 0) for budget in (8192, 16384, 32768)], "rehash"]
    assert done["status"] == "native_probe_complete" and len(done["records_sha256"]) == 7
    output = arguments["output"]
    for name, digest in done["records_sha256"].items():
        assert digest == probe.sha(output / name)
    assert done["result_sha256"] == probe.sha(output / "RESULT.json")
    assert done["training_admissible"] is False and done["full_training_capacity_proven"] is False
    with pytest.raises(FileExistsError):
        probe.run(**arguments)


def test_numerical_failure_keeps_all_short_budget_metrics_without_retries(admitted, monkeypatch) -> None:
    arguments, seen = admitted
    def fail_numerical(runtime, tokenizer, case, budget, binding, progress):
        seen.append(("parity", budget, 0))
        return {"comparisons_passed": budget != 8192, "raw_error": 123.0 if budget == 8192 else 0.0}
    monkeypatch.setattr(probe, "parity_budget", fail_numerical)
    with pytest.raises(AssertionError, match="comparisons failed"):
        probe.run(**arguments)
    output = arguments["output"]
    failed = json.loads((output / "FAILED.json").read_bytes())
    assert len(failed["records_sha256"]) == 7
    assert failed["result_sha256"] == probe.sha(output / "RESULT.json")
    assert not (output / "DONE.json").exists()
    assert [item for item in seen if isinstance(item, tuple) and item[0] == "parity"] == [
        ("parity", budget, 0) for budget in (8192, 16384, 32768)]


def test_runtime_oom_retains_prefix_without_attempting_later_work(admitted, monkeypatch) -> None:
    arguments, seen = admitted
    def capture(runtime, source, target, case):
        seen.append(("capture", 65536, case["context"]))
        if case["context"] == 1:
            raise torch.OutOfMemoryError("public synthetic OOM")
        return {"context": 0}
    monkeypatch.setattr(probe, "capture_context", capture)
    with pytest.raises(torch.OutOfMemoryError):
        probe.run(**arguments)
    failed = json.loads((arguments["output"] / "FAILED.json").read_bytes())
    assert list(failed["records_sha256"]) == ["capture-65536-0.json"]
    assert failed["error_type"] == "OutOfMemoryError" and "error" not in failed
    assert not any(isinstance(item, tuple) and item[0] == "parity" for item in seen)


def test_failed_qualification_never_loads_public_models_or_creates_output(admitted, monkeypatch) -> None:
    arguments, seen = admitted
    def rejected(*args):
        raise ValueError("tiny MLP qualification failed")
    monkeypatch.setattr(probe, "qualification", rejected)
    with pytest.raises(ValueError, match="qualification failed"):
        probe.run(**arguments)
    assert seen == [] and not arguments["output"].exists()
