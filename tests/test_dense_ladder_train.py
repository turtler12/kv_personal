from __future__ import annotations

import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from research.dense_ladder import train
from dense_latent_replication.modeling import (
    DenseLatentAdapter,
    DenseLatentGeometry,
)


def _geometry() -> DenseLatentGeometry:
    return DenseLatentGeometry(
        source_layers=1,
        target_layers=1,
        source_kv_groups=1,
        target_kv_groups=1,
        source_head_dim=2,
        target_head_dim=2,
    )


def _content(value: float, length: int = 3):
    key = torch.full((1, 1, length, 2), value)
    return ((key, key.clone()),)


def _provenance(*, phase2: bool = False) -> dict[str, object]:
    value: dict[str, object] = {
        "source_model_revision": "source-rev",
        "target_model_revision": "target-rev",
        "prompt_protocol": "test-prompts-v1",
        "source_cache_manifest_sha256": "a" * 64,
        "target_cache_manifest_sha256": "b" * 64,
    }
    if phase2:
        value.update(
            phase1_checkpoint_sha256="c" * 64,
            phase1_steps_actual=2,
        )
    return value


def test_phase1_trains_from_staged_caches_and_is_resumable(tmp_path: Path) -> None:
    rows = [{"id": "row-a", "text_sha256": "d" * 64}]

    def source_loader(_row):
        return {"content": _content(0.25), "token_ids": [1, 2, 3]}

    def target_loader(_row):
        return {
            "content": _content(0.5),
            "token_ids": [1, 2, 3],
            "cos": torch.ones(1, 3, 2),
            "sin": torch.zeros(1, 3, 2),
        }

    checkpoint = train.train_phase1(
        _geometry(), source_loader, target_loader, rows, tmp_path,
        steps=2, device="cpu", warmup_steps=1, checkpoint_every=1,
        provenance=_provenance(),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["stage"] == "phase1"
    assert payload["step"] == 2
    assert payload["metadata"]["study_class"].startswith("bounded_pilot")
    assert payload["metadata"]["budget"]["steps"] == 2
    assert payload["metadata"]["provenance"]["target_model_revision"] == "target-rev"
    metrics = [json.loads(line) for line in (tmp_path / "phase1-metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2
    assert all(item["grad_norm"] > 0 for item in metrics)
    export_sha = hashlib.sha256((tmp_path / "phase1-adapter.pt").read_bytes()).hexdigest()

    # A completed run restores and returns without appending duplicate updates.
    assert train.train_phase1(
        _geometry(), source_loader, target_loader, rows, tmp_path,
        steps=2, device="cpu", warmup_steps=1, checkpoint_every=1,
        provenance=_provenance(), resume=True,
    ) == checkpoint
    assert len((tmp_path / "phase1-metrics.jsonl").read_text().splitlines()) == 2

    export = torch.load(tmp_path / "phase1-adapter.pt", map_location="cpu", weights_only=False)
    assert export["schema"] == "dense-ladder-staged-pilot-adapter.v1"
    assert "optimizer" not in export
    adapter, metadata = train.load_adapter_checkpoint(checkpoint)
    assert adapter.geometry == _geometry()
    assert metadata["sample_count"] == 1
    assert hashlib.sha256((tmp_path / "phase1-adapter.pt").read_bytes()).hexdigest() == export_sha


def test_phase1_requires_saved_receiver_rope(tmp_path: Path) -> None:
    rows = [{"id": "row-a"}]
    with pytest.raises(ValueError, match="requires exact receiver RoPE"):
        train.train_phase1(
            _geometry(), lambda _row: _content(0.25),
            lambda _row: {"content": _content(0.5)}, rows, tmp_path,
            steps=1, device="cpu", checkpoint_every=1,
            provenance=_provenance(),
        )


class _Config:
    def to_dict(self):
        return {"model_type": "fake-qwen", "num_hidden_layers": 1}


class _Target(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = _Config()


def test_phase2_uses_target_only_and_seeded_prompt_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = DenseLatentAdapter(_geometry(), layer_chunk_size=1)
    target = _Target()
    tokenizer = SimpleNamespace(
        name_or_path="fake-tokenizer", vocab_size=32, eos_token_id=0
    )
    traces = [{
        "id": "trace-a",
        "prompt_ids_aware": [11, 12],
        "prompt_ids_unaware": [21],
        "trace_ids": [5, 6],
    }]
    observed_teacher_ids: list[list[int]] = []

    monkeypatch.setattr(train, "content_to_cache", lambda _target, mapped: mapped)

    def fake_suffix(_target, ids, cache, *, checkpoint_layers):
        assert checkpoint_layers is True
        observed_teacher_ids.append(ids[0].tolist())
        total = sum(tensor.mean() for pair in cache for tensor in pair)
        return total.reshape(1, 1, 1).expand(1, ids.shape[1], 1)

    monkeypatch.setattr(train, "suffix_hidden", fake_suffix)
    monkeypatch.setattr(
        train,
        "trace_cross_entropy",
        lambda _target, hidden, _prompt_length, _trace, reduction: hidden.square().sum(),
    )

    checkpoint = train.train_phase2(
        target, tokenizer, adapter, lambda _row: {"content": _content(0.25)},
        traces, tmp_path, steps=8, device="cpu", checkpoint_every=4, seed=4,
        provenance=_provenance(phase2=True),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["step"] == 8
    assert payload["metadata"]["receiver_layer_checkpointing"] is True
    assert payload["metadata"]["optimizer"]["foreach"] is False
    assert payload["metadata"]["provenance"]["phase1_steps_actual"] == 2
    assert {ids[0] for ids in observed_teacher_ids} == {11, 21}
    assert all(ids[-1] == 5 for ids in observed_teacher_ids)
    metrics = [json.loads(line) for line in (tmp_path / "phase2-metrics.jsonl").read_text().splitlines()]
    assert {item["aware"] for item in metrics} == {True, False}


def test_phase2_rejects_unbound_phase1_provenance(tmp_path: Path) -> None:
    adapter = DenseLatentAdapter(_geometry(), layer_chunk_size=1)
    with pytest.raises(ValueError, match="phase1_checkpoint_sha256"):
        train.train_phase2(
            _Target(), SimpleNamespace(), adapter,
            lambda _row: {"content": _content(0.25)},
            [{"prompt_ids": [1], "trace_ids": [2]}], tmp_path,
            steps=1, device="cpu", provenance=_provenance(),
        )


def test_checkpointed_adapter_matches_direct_forward_and_gradients() -> None:
    torch.manual_seed(7)
    direct = DenseLatentAdapter(_geometry(), layer_chunk_size=1)
    recomputed = DenseLatentAdapter(_geometry(), layer_chunk_size=1)
    recomputed.load_state_dict(direct.state_dict())
    source = _content(0.25)

    direct_output = direct(source)
    direct_loss = sum(tensor.square().sum() for pair in direct_output for tensor in pair)
    direct_loss.backward()
    checkpointed_output = train._checkpointed_adapter_forward(recomputed, source)
    checkpointed_loss = sum(
        tensor.square().sum() for pair in checkpointed_output for tensor in pair
    )
    checkpointed_loss.backward()

    for direct_pair, checkpointed_pair in zip(
        direct_output, checkpointed_output, strict=True
    ):
        for direct_tensor, checkpointed_tensor in zip(
            direct_pair, checkpointed_pair, strict=True
        ):
            torch.testing.assert_close(direct_tensor, checkpointed_tensor)
    for direct_parameter, checkpointed_parameter in zip(
        direct.parameters(), recomputed.parameters(), strict=True
    ):
        torch.testing.assert_close(direct_parameter.grad, checkpointed_parameter.grad)
