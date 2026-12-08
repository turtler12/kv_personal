import json

import pytest
import torch

from kvt_vllm.inkling_residual import FORMAT, ResidentResidual, correction
from scripts.inkling_residual_fit import merge, split_documents, train_tensors
from scripts.inkling_ridge_fit import file_digest


@pytest.fixture
def learned():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(14)
    x = torch.randn(256, 3, generator=generator)
    y = torch.stack((torch.relu(x[:, 0]).square(), torch.sin(x[:, 1])), 1)
    base = torch.zeros(3, 2)
    ranges = {"train": (0, 192), "validation": (192, 256)}
    weights, metrics = train_tensors(x, y, base, ranges, ["train"], ["validation"],
                                    rank=16, epochs=60, batch=64, lr=0.02, seed=2)
    return x, y, base, weights, metrics


def test_learns_nonlinear_residual_and_uses_train_only_normalization(learned):
    x, y, base, weights, metrics = learned
    assert torch.equal(weights["mean"], x[:192].mean(0))
    val = metrics["documents"]["validation"]
    assert val["residual_mse"] < val["baseline_mse"] * 0.1
    predicted = (x @ base + correction(x, weights)).bfloat16().float()
    assert (predicted[192:] - y[192:]).square().mean().item() == pytest.approx(val["residual_mse"], rel=1e-5)
    assert 0 < metrics["gate"] <= 1


def test_partition_rejects_leakage():
    docs = {f"inkling-day1-{family}-{i:02d}": {"split": "train" if i < 4 else "selection"}
            for family in range(6) for i in range(5)}
    train, validation = split_documents(docs)
    assert len(train) == 18 and len(validation) == 6
    assert not set(train).intersection(validation)
    assert not any(k.endswith("-04") for k in train + validation)
    x = torch.ones(4, 2)
    with pytest.raises(ValueError, match="overlap"):
        train_tensors(x, x, torch.eye(2), {"same": (0, 4)}, ["same"], ["same"], epochs=1)


def write_checkpoint(tmp_path, weights):
    base = tmp_path / "base"
    base.mkdir()
    original = {"run": {"provenance": {"fixture": "pinned"}}, "maps": {
        "0.cached_k": {"sha256": "base-map-hash"}, "0.conv_k": {"sha256": "untouched"}}}
    (base / "index.json").write_text(json.dumps(original))
    run = {"format": FORMAT, "baseline_index_sha256": file_digest(base / "index.json"), "provenance": original["run"]["provenance"],
           "adapted_map_ids": ["0.cached_k"], "rank": weights["down"].shape[1]}
    output = tmp_path / "adapter"
    output.mkdir()
    torch.save({"run": run, "map_id": "0.cached_k", "weights": weights, "baseline_map_sha256": "base-map-hash"}, output / "0.cached_k.pt")
    index = {"complete": True, "run": run, "maps": {"0.cached_k": {"path": "0.cached_k.pt", "sha256": file_digest(output / "0.cached_k.pt")}}}
    (output / "index.json").write_text(json.dumps(index))
    return base, output, original["run"]["provenance"]


def test_saved_adapter_is_explicit_and_preserves_other_maps(tmp_path, learned):
    x, _, base_weights, weights, _ = learned
    base, output, provenance = write_checkpoint(tmp_path, weights)
    resident = ResidentResidual(output, base, provenance)
    prediction = x @ base_weights
    assert torch.equal(resident.predict("0.cached_k", x, prediction), prediction + correction(x, weights))
    assert resident.predict("0.conv_k", x, prediction) is prediction
    with pytest.raises(ValueError, match="unknown"):
        resident.predict("typo", x, prediction)
    resident.close()
    (base / "index.json").write_text('{}')
    with pytest.raises(ValueError, match="baseline checkpoint"):
        ResidentResidual(output, base, provenance)


def test_merge_requires_complete_disjoint_workers(tmp_path, learned):
    _, _, _, weights, _ = learned
    _, part, _ = write_checkpoint(tmp_path, weights)
    merge([part], tmp_path / "merged")
    assert json.loads((tmp_path / "merged/index.json").read_text())["complete"]
    with pytest.raises(ValueError, match="duplicate"):
        merge([part, part], tmp_path / "bad")
