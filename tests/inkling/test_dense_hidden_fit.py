import json

import pytest
import torch

from scripts.inkling_dense_hidden_fit import Moments, best_method, declare, predictions


def test_streamed_standardized_primal_matches_materialized_ridge():
    torch.manual_seed(19)
    x = torch.randn(43, 12, dtype=torch.float64) * torch.arange(1, 13)
    x[:, 2] = 0
    y = torch.randn(43, 7, dtype=torch.float64)
    base = torch.randn_like(y)
    m = Moments(12, 7, "cpu")
    for start in range(0, len(x), 9):
        m.add(x[start : start + 9], y[start : start + 9], base[start : start + 9])
    scale = x.square().mean(0).sqrt().clamp_min(1e-4)
    z = x / scale
    gram = z.T @ z
    reg = 0.01 * gram.diagonal().mean()
    expected = torch.linalg.solve(gram + reg * torch.eye(12, dtype=torch.float64), z.T @ y) / scale[:, None]
    torch.testing.assert_close(m.solve(m.cross, 0.01), expected, rtol=1e-10, atol=1e-10)
    residual = m.solve(m.residual, 0.1)
    zgram = z.T @ z
    expected_r = (
        torch.linalg.solve(zgram + 0.1 * zgram.diagonal().mean() * torch.eye(12, dtype=torch.float64), z.T @ (y - base))
        / scale[:, None]
    )
    torch.testing.assert_close(residual, expected_r, rtol=1e-10, atol=1e-10)
    assert m.rows == 43


def test_rank_restricted_residual_and_zero_gain_reproduce_joint_exactly():
    torch.manual_seed(21)
    x = torch.randn(33, 9)
    y = torch.randn(33, 5)
    b = torch.randn_like(y).bfloat16().float()
    m = Moments(9, 5, "cpu")
    m.add(x, y, b)
    w = m.candidates(2)
    assert w["left"].shape == (9, 2) and w["right"].shape == (2, 5)
    assert torch.linalg.matrix_rank(w["left"] @ w["right"]).item() <= 2
    result = predictions(w, x, b, 0)
    assert torch.equal(result["residual"], result["joint"])
    assert torch.isfinite(result["linear"]).all()
    assert best_method(dict(joint=1, linear=1, residual=1)) == "joint"
    assert best_method(dict(joint=2, linear=1, residual=3)) == "linear"


def test_frozen_document_split_has_exact_18_6_6_and_full_length(tmp_path):
    rows = [
        dict(id=f"family{f}-{i:02d}", split="select" if i == 4 else "train", input_ids=[f + i] * 32768)
        for i in range(5)
        for f in range(6)
    ]
    path = tmp_path / "documents.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    joint = {"design": {"fit": [r["id"] for r in rows[:18]], "hold": [r["id"] for r in rows[18:24]]}}
    result = declare(path, joint)
    assert result["source_visits"] == [0, 24, 46]
    assert result["fit_rows"] == 36864 and result["final_fit_rows"] == 49152
    assert len(result["excluded"]) == 6
    joint["design"]["hold"][0] = rows[24]["id"]
    with pytest.raises(ValueError, match="leak"):
        declare(path, joint)


def test_fit_freezes_tuning_before_excluded_and_refits_all24(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from scripts import inkling_dense_hidden_fit as dense

    fit_ids = [f"fit{i}" for i in range(18)]
    tune_ids = [f"tune{i}" for i in range(6)]
    excluded = [f"excluded{i}" for i in range(6)]
    design = dict(
        format=dense.FORMAT_DENSE,
        target_visits=dense.VISITS,
        fit=fit_ids,
        tune=tune_ids,
        excluded=excluded,
        residual_rank=2,
        fit_rows=36,
        final_fit_rows=48,
    )
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design))
    for name in ("train.json", "hold.json"):
        (tmp_path / name).write_text("{}")
    for name in ("hidden", "joint"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "index.json").write_text("{}")
    output = tmp_path / "output"
    seen = []

    class Fixture:
        def __init__(self, *args):
            pass

        def rows(self, key, ids):
            if any(uid in excluded for uid in ids):
                assert (output / "selection.json").exists()
            seen.append((key, tuple(ids)))
            for i, uid in enumerate(ids):
                g = torch.Generator().manual_seed(i + 101)
                x = torch.randn(2, 5, generator=g)
                y = x[:, :3]
                yield uid, x, y, torch.zeros_like(y)

    monkeypatch.setattr(dense, "Dataset", Fixture)
    dense.fit(
        NS(
            design=path,
            train=tmp_path / "train.json",
            hold=tmp_path / "hold.json",
            hidden=tmp_path / "hidden",
            joint=tmp_path / "joint",
            output=output,
            threads=1,
            device="cpu",
        )
    )
    report = json.loads((output / "index.json").read_text())
    assert report["complete"] and report["overlay_eligible"]
    assert len(report["maps"]) == 6
    assert all(m["training_rows"] == 48 for m in report["maps"].values())
    assert report["selection"]["excluded_labels_used"] is False
    assert report["selected_ratio_to_joint"] < 1
    assert all(not (set(ids) & set(excluded) and set(ids) & set(fit_ids + tune_ids)) for _, ids in seen)
