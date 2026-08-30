from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "benchmark_ultravox_1b_native.py"
)


def test_benchmark_pins_public_models_and_measurement_contract() -> None:
    source = SCRIPT.read_text()

    assert 'WRAPPER_MODEL_ID = "fixie-ai/ultravox-v0_5-llama-3_2-1b"' in source
    assert 'WRAPPER_REVISION = "b95bec8ab291eeb04b5cd600dd473377f6b79026"' in source
    assert 'BACKBONE_MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"' in source
    assert 'BACKBONE_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"' in source
    assert "DEFAULT_WARMUPS = 3" in source
    assert "DEFAULT_REPEATS = 12" in source
    assert "DEFAULT_FORCED_TOKENS = 128" in source
    ast.parse(source)


def test_benchmark_fails_closed_on_final_indices_and_non_gpu0_execution() -> None:
    source = SCRIPT.read_text()

    assert "FINAL_UNTOUCHED_START = 384" in source
    assert "if not 0 <= sample_index < FINAL_UNTOUCHED_START:" in source
    assert 'if visible != "0":' in source
    assert "torch.cuda.device_count() != 1" in source
    assert "MINIMUM_FREE_GPU_BYTES = 12 * 1024**3" in source
    assert "def assert_exclusive_gpu0() -> None:" in source
    assert "physical GPU0 has competing compute processes" in source


def test_benchmark_preserves_raw_trials_and_excludes_loading_from_ttft() -> None:
    source = SCRIPT.read_text()

    assert 'raise FileExistsError(f"refusing to overwrite raw artifact: {destination}")' in source
    assert '"seconds": ttft_seconds' in source
    assert '"tokens_per_second": decode_tps' in source
    assert "model loading excluded" in source
    assert "temporary.replace(destination)" in source
