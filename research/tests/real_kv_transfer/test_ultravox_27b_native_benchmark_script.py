from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "benchmark_ultravox_27b_native.py"
)


def source() -> str:
    value = SCRIPT.read_text()
    ast.parse(value)
    return value


def test_pins_models_quality_slice_and_generation_length() -> None:
    value = source()
    assert 'WRAPPER_MODEL_ID = "fixie-ai/ultravox-v0_6-gemma-3-27b"' in value
    assert 'WRAPPER_REVISION = "17a79bc5441ef09916cce45aae525dc6a8b0c031"' in value
    assert 'BACKBONE_MODEL_ID = "callgg/gemma-3-27b-it-bf16"' in value
    assert 'BACKBONE_REVISION = "6ecf55db7d368d1eca849ac467838a77083aa50a"' in value
    assert 'DECLARED_BACKBONE_MODEL_ID = "google/gemma-3-27b-it"' in value
    assert '"runtime_backbone_identity_caveat"' in value
    assert "EVALUATION_START = 384" in value
    assert "EVALUATION_STOP = 455" in value
    assert "EVALUATION_COUNT = 71" in value
    assert "QUALITY_TOKENS = 16" in value
    assert '"content": "<|audio|>"' in value
    assert 'f"<|audio|>' not in value
    assert "eos_token_id=eos_token_id" in value
    assert '"audio_sha256"' in value
    assert '"dataset_sha256": sha256_file(DATA_PATH)' in value
    for field in ('"prompt"', '"reference"', '"output"', '"prediction"', '"correct"'):
        assert field in value


def test_latency_contract_preserves_every_raw_trial_and_excludes_load() -> None:
    value = source()
    assert "TIMING_INDEX = 386" in value
    assert "PAIRED_WARMUPS = 1" in value
    assert "TTFT_REPEATS = 5" in value
    assert "FORCED_REPEATS = 5" in value
    assert "FORCED_TOKENS = 128" in value
    assert '"paired_warmup_trials": [paired_warmup]' in value
    assert '"ttft_trials": ttft_trials' in value
    assert '"forced_128_trials": forced_trials' in value
    assert '"total_seconds": elapsed' in value
    assert '"decode_seconds": float(rollout.decode_seconds)' in value
    assert '"model_loading_excluded_from_timings": True' in value
    assert '"model_loading_seconds": load_seconds' in value


def test_two_h100_load_is_balanced_bf16_patched_and_fail_closed() -> None:
    value = source()
    assert 'os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1"' in value
    assert "torch.cuda.device_count() != 2" in value
    assert "MINIMUM_FREE_MIB = 76_000" in value
    assert '"H100" not in item["name"].upper()' in value
    assert "competing compute PIDs on benchmark GPUs" in value
    assert "range(EVALUATION_START + len(quality_rows), EVALUATION_STOP)" in value
    assert value.count("assert_exclusive_gpus()") >= 5
    assert "patch_nested_device_map=True" in value
    assert "torch_dtype=torch.bfloat16" in value
    assert 'device_map="balanced"' in value
    assert 'enable_thinking=False' in value


def test_provenance_and_no_overwrite_contract() -> None:
    value = source()
    assert 'raise FileExistsError(f"refusing to overwrite raw artifact: {destination}")' in value
    assert '"snapshot_paths"' in value
    assert '"gpu_inventory_before_load": inventory' in value
    assert "path.name != revision" in value
    assert "temporary.exists()" in value
    assert "temporary.replace(path)" in value
    assert '"ultravox-27b-native-quality-checkpoint/v1"' in value
    assert 'f"resuming after {len(quality_rows)}/{EVALUATION_COUNT} quality rows"' in value
