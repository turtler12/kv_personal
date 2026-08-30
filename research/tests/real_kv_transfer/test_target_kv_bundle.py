from __future__ import annotations

import json

import pytest
import torch

from router.research.real_kv_transfer.target_kv_bundle import (
    _capture_file_for_sample,
    _load_capture_file,
    capture_positions,
    read_samples,
)
from router.research.real_kv_transfer.target_kv_proposer import _bundle_rows, _collate


def test_sample_ids_and_exact_stride_positions(tmp_path) -> None:
    path = tmp_path / "sample_ids.json"
    path.write_text(json.dumps({
        "selection": [{"exact_id": "a", "token_ids": list(range(10))}],
        "train": [{"exact_id": "b", "token_ids": [10, 11]}],
    }))
    assert read_samples(path)[0]["token_ids"][-1] == 9
    assert read_samples(path, "train")[0]["exact_id"] == "b"
    assert capture_positions(10, 3, 1).tolist() == [1, 4, 7]
    with pytest.raises(ValueError, match="stride"):
        capture_positions(10, 0)


def test_streamed_collation_pads_multiple_examples_and_masks(tmp_path) -> None:
    rows = []
    for index, length in enumerate((2, 4, 3)):
        path = tmp_path / f"example-{index}.pt"
        torch.save({
            "draft_hidden": torch.randn(1, length, 16),
            "target_kv": torch.randn(1, 2, 2, 2, length + 1, 4),
            "teacher_logits": torch.randn(1, length, 11),
            "block_mask": torch.ones(1, length, dtype=torch.bool),
        }, path)
        rows.append({"path": path.name, "split": "train" if index < 2 else "heldout"})
    (tmp_path / "manifest.json").write_text(json.dumps({
        "format_version": 2, "rope_stripped": True, "examples": rows,
    }))
    root, train = _bundle_rows(tmp_path, "train")
    batch = _collate([root / row["path"] for row in train], torch.device("cpu"))
    assert batch["draft_hidden"].shape == (2, 4, 16)
    assert batch["target_kv"].shape == (2, 2, 2, 2, 5, 4)
    assert batch["block_mask"].tolist() == [[True, True, False, False], [True] * 4]
    assert batch["kv_mask"].tolist() == [[True, True, True, False, False], [True] * 5]
    _, heldout = _bundle_rows(tmp_path / "manifest.json", "heldout")
    assert len(heldout) == 1


def test_loads_and_identity_maps_campaign_capture_file(tmp_path) -> None:
    from safetensors.torch import save_file

    path = tmp_path / "00007.safetensors"
    tensors = {}
    for layer in range(2):
        tensors[f"layers.{layer}.key"] = torch.full((1, 2, 3, 4), float(layer))
        tensors[f"layers.{layer}.value"] = torch.full((1, 2, 3, 4), float(layer + 10))
    save_file(tensors, path, metadata={"exact_id": "sample-b", "token_hash": "hash-b"})

    sample = {"exact_id": "sample-b", "token_hash": "hash-b"}
    assert _capture_file_for_sample(tmp_path, 0, sample) == path
    layers = _load_capture_file(path, expected_layers=2)
    assert len(layers) == 2
    assert layers[1].keys.shape == (1, 2, 3, 4)
    assert layers[1].values[0, 0, 0, 0].item() == 11

    with pytest.raises(ValueError, match="token hash mismatch"):
        _capture_file_for_sample(tmp_path, 0, {"exact_id": "sample-b", "token_hash": "wrong"})
