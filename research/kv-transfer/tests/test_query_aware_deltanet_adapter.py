import json
import os
import subprocess
import sys

import pytest
import torch

from experimental.query_aware_deltanet_adapter import (
    AdapterConfig,
    LongBenchDeltaNetAdapter,
    answer_chunk_targets,
    save_checkpoint,
    text_chunks,
    train,
)
from experimental.query_aware_deltanet_selector import QueryAwareDeltaNetSelector, SelectorConfig


def tiny_selector():
    torch.manual_seed(0)
    return QueryAwareDeltaNetSelector(SelectorConfig(vocab_size=64, model_dim=8, chunk_size=2))


def test_original_text_reconstruction_budget_and_forced_chunks():
    context = "  zero one\nTWO three  four five\tSIX seven  "
    chunks = text_chunks(context, 2)
    assert "".join(chunks) == context
    adapter = LongBenchDeltaNetAdapter(tiny_selector(), AdapterConfig(.5, 1, 1))
    result = adapter.select(context, "three")
    assert len(result.selected_indices) == 2
    assert result.selected_indices[0] == 0
    assert result.selected_indices[-1] == len(chunks) - 1
    assert result.text == "".join(chunks[index] for index in result.selected_indices)
    assert result.selector_latency_ms >= 0
    assert adapter.select("  \n ", "query").text == "  \n "


def test_answer_supervision_and_cpu_training():
    chunks = text_chunks("alpha beta GOLD answer omega tail", 2)
    assert answer_chunk_targets(chunks, ["gold ANSWER"]) == [1]
    selector = tiny_selector()
    metrics = train(selector, [{"context": "alpha beta GOLD answer omega tail", "input": "what?", "answers": ["gold answer"]}], epochs=1, learning_rate=1e-3)
    assert metrics["examples_used"] == 1
    assert metrics["examples_without_answer_chunk"] == 0
    assert metrics["mean_loss"] is not None


def test_checkpoint_callable_and_compression_cli(tmp_path):
    checkpoint = tmp_path / "selector.pt"
    source = tmp_path / "rows.jsonl"
    output = tmp_path / "compressed.jsonl"
    selector = tiny_selector()
    save_checkpoint(checkpoint, selector, AdapterConfig(.5, 1, 0))
    row = {"_id": "x", "context": "aa bb cc dd ee ff gg hh", "input": "cc", "answers": ["cc"]}
    source.write_text(json.dumps(row) + "\n")

    loaded = LongBenchDeltaNetAdapter.load(checkpoint)
    assert isinstance(loaded(row["context"], row["input"]), str)

    env = dict(os.environ, PYTHONPATH=os.environ["PYTHONPATH"])
    subprocess.run([
        sys.executable, "-m", "experimental.query_aware_deltanet_adapter", "compress",
        "--source", str(source), "--output", str(output), "--checkpoint", str(checkpoint),
    ], check=True, env=env)
    compressed = json.loads(output.read_text())
    assert isinstance(compressed["compressed_context"], str)
    assert compressed["selector"]["selected_indices"]
    assert compressed["selector"]["latency_ms"] >= 0


def test_train_cli_rejects_overlapping_offsets(tmp_path):
    source = tmp_path / "rows.jsonl"
    source.write_text("\n".join(json.dumps({"context": "a answer", "input": "q", "answers": ["answer"]}) for _ in range(3)))
    result = subprocess.run([
        sys.executable, "-m", "experimental.query_aware_deltanet_adapter", "train",
        "--source", str(source), "--checkpoint", str(tmp_path / "x.pt"),
        "--train-offset", "0", "--train-count", "2", "--heldout-offset", "1", "--heldout-count", "1",
    ], text=True, capture_output=True, env=dict(os.environ, PYTHONPATH=os.environ["PYTHONPATH"]))
    assert result.returncode != 0
    assert "offset ranges overlap" in result.stderr


def test_invalid_bm25_weight_is_rejected():
    with pytest.raises(ValueError, match="bm25_weight"):
        LongBenchDeltaNetAdapter(tiny_selector(), AdapterConfig(bm25_weight=1.1))


def test_bm25_fusion_recovers_query_marker_at_fixed_budget():
    selector = tiny_selector()
    context = "head words middle filler unique_record answer_value tail words"
    pure = LongBenchDeltaNetAdapter(selector, AdapterConfig(.25, 0, 0, 0.0)).select(
        context, "unique_record"
    )
    lexical = LongBenchDeltaNetAdapter(selector, AdapterConfig(.25, 0, 0, 1.0)).select(
        context, "unique_record"
    )
    assert len(pure.selected_indices) == len(lexical.selected_indices)
    assert "unique_record" in lexical.text
