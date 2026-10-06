from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")


PATH = Path(__file__).parents[1] / "demos" / "onetriangle-transfer" / "train_mapper.py"
SPEC = importlib.util.spec_from_file_location("onetriangle_train_mapper", PATH)
assert SPEC and SPEC.loader
trainer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trainer
SPEC.loader.exec_module(trainer)


class ByteTokenizer:
    eos_token_id = 255
    pad_token_id = 255

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, ids, *, skip_special_tokens: bool) -> str:
        values = [
            int(value)
            for value in ids
            if not (skip_special_tokens and int(value) == self.eos_token_id)
        ]
        return bytes(values).decode("utf-8")


def _tiny_model(seed: int, layers: int):
    import transformers

    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        eos_token_id=255,
        pad_token_id=255,
    )
    return transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False)


def test_cpu_tiny_qwen_behavioral_step_updates_only_mapper_and_has_real_kl() -> None:
    tokenizer = ByteTokenizer()
    source = _tiny_model(1, 2)
    target = _tiny_model(2, 3)
    document = {
        "id": "tiny",
        "context": "Service alpha uses revision r7.",
        "questions": [
            {"query": "Return only the revision.", "answer": "r7", "category": "lookup"}
        ],
    }
    capture = trainer._capture_document(
        source, target, tokenizer, tokenizer, document, torch.device("cpu")
    )
    with pytest.raises(ValueError, match="refusing to truncate"):
        trainer._capture_document(
            source,
            target,
            tokenizer,
            tokenizer,
            document,
            torch.device("cpu"),
            token_limit=16,
        )
    calibration = {"id": "cal", "context": document["context"], "questions": []}
    truncated = trainer._capture_document(
        source,
        target,
        tokenizer,
        tokenizer,
        calibration,
        torch.device("cpu"),
        token_limit=16,
    )
    assert truncated["tokens"] == 16
    assert truncated["original_tokens"] == capture["tokens"] > 16
    assert truncated["source"].shape[1] == truncated["target"].shape[1] == 16
    mapper = trainer._runtime_imports()[0](
        capture["source"].shape[0],
        capture["source"].shape[-1],
        capture["target"].shape[0],
        capture["target"].shape[-1],
        rank=4,
    )
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=1e-3)
    before = {name: value.detach().clone() for name, value in mapper.named_parameters()}
    metrics = trainer.behavioral_step(
        mapper,
        target,
        tokenizer,
        capture,
        optimizer,
        auxiliary_capture=capture,
        auxiliary_mse_weight=0.1,
    )
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["teacher_kl"] > 0
    assert metrics["auxiliary_norm_mse"] > 0
    assert any(
        not torch.equal(before[name], value)
        for name, value in mapper.named_parameters()
    )
    assert all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in source.parameters()
    )
    assert all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in target.parameters()
    )


def test_prompt_helpers_are_the_engine_canonical_wire_format() -> None:
    tokenizer = ByteTokenizer()
    assert trainer._context_ids(tokenizer, "facts", torch.device("cpu")).tolist()[
        0
    ] == trainer._canonical_context_ids(tokenizer, "facts")
    expected, _ = trainer._decode_suffix_ids(
        tokenizer, "question", thinking=True, close_thinking=True
    )
    assert (
        tokenizer.encode(
            trainer._suffix(tokenizer, "question"), add_special_tokens=False
        )
        == expected
    )


def test_checkpoint_is_atomic_pinned_and_dev_selection_is_accuracy_then_nll(
    tmp_path: Path,
) -> None:
    mapper = trainer._runtime_imports()[0](2, 8, 3, 8, rank=2)
    args = SimpleNamespace(
        source_revision=trainer.SOURCE_REVISION,
        target_revision=trainer.TARGET_REVISION,
        source_layers=2,
        kl_weight=0.5,
        mse_weight=0.02,
        lr=1e-5,
        ridge_documents=64,
        ridge_tokens=256,
        effective_ridge_documents=64,
        target_split_layer=32,
        calibration_mse_weight=0.1,
        effective_train_documents=1,
        effective_train_sha256="train-hash",
        effective_calibration_documents=0,
        calibration_sha256=None,
        calibration_file_sha256=None,
        calibration_provenance_sha256=None,
        calibration_token_limit=512,
        estimated_capture_bytes=123,
        initial_checkpoint=None,
        native_dev_metrics={"accuracy": 1.0},
    )
    splits = {"train": [{"id": "train"}], "dev": [{"id": "dev"}]}
    dev = {"accuracy": 0.25, "nll": 3.0, "correct": 1, "questions": 4, "documents": 1}
    metadata = trainer._metadata(args, mapper, splits, 32, dev)
    checkpoint = tmp_path / "best.pt"
    trainer.save_checkpoint(checkpoint, mapper, metadata)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["metadata"]["schema"] == "onetriangle.qwen-cache-translator.v1"
    assert payload["metadata"]["dataset"]["test_accessed"] is False
    assert payload["metadata"]["geometry"]["mapper_feature_width"] == 16
    assert payload["metadata"]["training_dtype"] == "float32"
    assert payload["metadata"]["inference_dtype"] == "bfloat16"
    assert not list(tmp_path.glob("*.tmp"))
    assert trainer._is_better({"accuracy": 0.5, "nll": 99}, dev)
    assert trainer._is_better({"accuracy": 0.25, "nll": 2}, dev)
    assert not trainer._is_better({"accuracy": 0.25, "nll": 4}, dev)


def test_production_device_map_splits_exactly_at_layer_32() -> None:
    mapping = trainer._target_device_map(64, ("cuda:1", "cuda:2"), 32)
    assert mapping["model.layers.31"] == "cuda:1"
    assert mapping["model.layers.32"] == "cuda:2"
    assert mapping["lm_head"] == "cuda:2"


def test_ridge_initialization_solves_in_float64(monkeypatch) -> None:
    mapper = trainer._runtime_imports()[0](2, 4, 3, 4, rank=2)
    captures = [
        {"source": torch.randn(2, 5, 4), "target": torch.randn(3, 5, 4)}
        for _ in range(2)
    ]
    original = torch.linalg.solve
    observed = []

    def recording_solve(left, right):
        observed.append((left.dtype, right.dtype))
        return original(left, right)

    monkeypatch.setattr(torch.linalg, "solve", recording_solve)
    trainer.fit_ridge_fp64(mapper, captures, 0.01, torch.device("cpu"))
    assert observed == [(torch.float64, torch.float64)] * 3
    assert all(torch.isfinite(parameter).all() for parameter in mapper.parameters())


def test_calibration_records_are_plain_unique_contexts(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps([{"id": "a", "context": "natural text"}]))
    assert trainer.load_calibration_records(path) == [
        {"id": "a", "context": "natural text", "questions": []}
    ]
    path.write_text(
        json.dumps([{"id": "a", "context": "x"}, {"id": "a", "context": "y"}])
    )
    with pytest.raises(ValueError, match="unique"):
        trainer.load_calibration_records(path)


def test_initial_checkpoint_loads_strictly_and_rejects_geometry_mismatch(
    tmp_path: Path,
) -> None:
    mapper = trainer._runtime_imports()[0](2, 8, 3, 8, rank=2)
    args = SimpleNamespace(
        source_revision=trainer.SOURCE_REVISION,
        target_revision=trainer.TARGET_REVISION,
        source_layers=2,
    )
    metadata = {
        "schema": "onetriangle.qwen-cache-translator.v1",
        "source_model_id": trainer.SOURCE_ID,
        "source_revision": trainer.SOURCE_REVISION,
        "target_model_id": trainer.TARGET_ID,
        "target_revision": trainer.TARGET_REVISION,
        "source_layers": 2,
        "source_width": 8,
        "target_layers": 3,
        "target_width": 8,
        "rank": 2,
        "step": 7,
    }
    checkpoint = tmp_path / "good.pt"
    trainer.save_checkpoint(checkpoint, mapper, metadata)
    restored = trainer._runtime_imports()[0](2, 8, 3, 8, rank=2)
    assert trainer.load_initial_checkpoint(checkpoint, restored, args) == 7
    for name, value in mapper.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])

    metadata["target_width"] = 999
    checkpoint = tmp_path / "bad.pt"
    trainer.save_checkpoint(checkpoint, mapper, metadata)
    with pytest.raises(ValueError, match="metadata mismatch"):
        trainer.load_initial_checkpoint(checkpoint, mapper, args)
