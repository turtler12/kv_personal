"""Protect numerical comparisons used to interpret GPU endpoint evidence."""

import sys
from pathlib import Path

import pytest
import torch
import json
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1]))
from benchmark_chat import compare_logits, compare_tokens  # noqa: E402


def test_shifted_logits_have_identical_probabilities_but_nonzero_error():
    reference = torch.arange(64, dtype=torch.float32)
    result = compare_logits(reference, reference + 2)
    assert result["mae"] == 2
    assert result["kl_reference_to_candidate"] == pytest.approx(0, abs=1e-6)
    assert result["first_token_agreement"]
    assert result["top_k_overlap"] == {"5": 1, "10": 1, "50": 1}


def test_token_comparison_penalizes_unmatched_tails():
    result = compare_tokens([1, 2, 3, 4], [1, 2])
    assert result == {
        "identical": False,
        "common_prefix_tokens": 2,
        "positional_agreement": 0.5,
    }


def test_entire_benchmark_with_tiny_real_qwen_models(tmp_path, monkeypatch):
    """Exercise the actual CLI flow, reports, controls and original API together."""
    import benchmark_chat as benchmark
    from test_engine import _runtime, TransferEngine, MapperRuntime

    source, target = _runtime("qwen3-8b", 1), _runtime("qwen3-32b", 2)

    def template(messages, **kwargs):
        assert kwargs["tokenize"] and kwargs["enable_thinking"] is False
        return target.tokenizer.encode(
            messages[0]["content"] + "\nassistant:", add_special_tokens=False
        )

    target.tokenizer.apply_chat_template = template
    edge = ("qwen3-8b", "qwen3-32b")
    engine = TransferEngine(
        specs={runtime.spec.alias: runtime.spec for runtime in (source, target)},
        runtimes={source.spec.alias: source, target.spec.alias: target},
        mapper_paths={edge: tmp_path / "test-mapper.pt"},
        dtype="float32",
        max_context_tokens=512,
        max_total_cache_bytes=8 * 1024**2,
    )
    engine._mappers[edge] = MapperRuntime(
        *edge,
        tmp_path / "test-mapper.pt",
        None,
        SimpleNamespace(
            map=lambda pairs: tuple((k.clone(), v.clone()) for k, v in pairs)
        ),
        engine.V4_MAPPER_SHA256,
        "learned-cache-translator-v1",
        {},
    )
    monkeypatch.setattr(benchmark, "TransferEngine", lambda: engine)
    dataset, output = tmp_path / "dataset.json", tmp_path / "evidence.json"
    dataset.write_text(
        json.dumps(
            {
                "splits": {
                    "test": [
                        {
                            "id": "tiny-smoke",
                            "context": "The owner is Ari.",
                            "questions": [
                                {"query": "Name the owner.", "answer": "Ari"}
                            ],
                            "control": {
                                "wrong_context": "The owner is Bo.",
                                "wrong_context_question0_answer": "Bo",
                            },
                        }
                    ]
                }
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_chat.py",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--documents",
            "1",
            "--max-tokens",
            "2",
            "--lengths",
        ],
    )
    benchmark.main()
    result = json.loads(output.read_text())
    assert result["passed_mechanics"] is True
    assert result["summary"]["questions"] == 1
    assert result["rows"][0]["arms"]["mapped"]["target_forward_lengths"] == [1, 1]
    assert result["rows"][0]["split_native_control"]["tokens"]["identical"]
    assert "correct" in result["rows"][0]["original_interface"]
    assert "teacher_forced" in result["rows"][0]
