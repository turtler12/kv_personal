from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rank4 = load("pair_train_rank4")
stage = load("rank4_training_stage")


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_stage_derives_only_named_schedule_alias() -> None:
    prepared = {
        "schema": "x", "prepared_sha256": "p",
        "schedules": {"broad": ["a"] * 116, "repetition": ["b"] * 116},
    }
    seen = {}

    class Coverage:
        @staticmethod
        def run_training_stage(*args):
            view = args[5]
            seen["iterated"] = dict(view.items())
            seen["rank4"] = view["schedules"]["rank4"]
            return {"arm": args[-1], "updates": 116, "quality_certified": False}

    fake_rank4 = SimpleNamespace(rank4_core=lambda base: "rank4-core")
    result = stage.run_rank4_training_stage(
        Path("out"), {}, {"pair_train": object()}, object(), object(), prepared,
        Path("captures"), Path("parent"), coverage_stage=Coverage,
        rank4_train=fake_rank4, canonical_sha256=canonical,
    )
    assert seen["iterated"] == prepared
    assert seen["rank4"] == prepared["schedules"]["broad"]
    assert result["original_prepared_canonical_sha256"] == canonical(prepared)
    assert result["derived_schedule_record"]["only_change"] == (
        "schedules.rank4 aliases schedules.broad"
    )
    assert result["derived_schedule_canonical_sha256"] == canonical(
        result["derived_schedule_record"]
    )


def test_rank4_core_does_not_mutate_frozen_base() -> None:
    base = SimpleNamespace(**{
        name: object() for name in (
            "PairTrainingError", "PairVariant", "PairedCase", "TeacherResult",
            "MappedResult", "PairRuntime", "validate_pairs", "token_normalized_ranking_loss",
            "_variant_backward", "UPDATES", "EPOCHS", "PAIR_COUNT", "LR", "CLIP_NORM",
            "RANKING_MARGIN",
        )
    })
    base.ARMS = {"broad": 1.0}
    core = rank4.rank4_core(base)
    assert core.ARMS == {"rank4": 4.0}
    assert base.ARMS == {"broad": 1.0}


def test_rank4_reports_preclip_and_actual_clip_configuration(monkeypatch) -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    adapter = torch.nn.Linear(1, 1, bias=False)
    adapter.weight = parameter
    pair = SimpleNamespace(case_id="case", category="lookup", original=object(), counterfactual=object())
    base = SimpleNamespace(
        validate_pairs=lambda *_: None, PairTrainingError=RuntimeError, UPDATES=116,
        EPOCHS=4, PAIR_COUNT=29, LR=3e-5, CLIP_NORM=1.0, RANKING_MARGIN=1.0,
    )

    def backward(*args, **kwargs):
        del args, kwargs
        parameter.grad = torch.tensor([2.0])
        return {"loss": 1.0, "ranking": 1.0}

    base._variant_backward = backward
    result = rank4.run_matched_arm(
        torch, base, object(), adapter, [pair], arm="rank4", schedule=["case"] * 116,
    )
    first = result["records"][0]
    assert first["ranking_coefficient"] == 4.0
    assert first["pre_clip_grad_norm"] > 1.0
    assert first["clip_applied"] is True
    assert first["clip_norm"] == 1.0
    assert 0 < first["clip_scale"] < 1
    assert result["mapped_forward_count"] == 464
    assert result["teacher_forward_count"] == 232


def test_rank4_rejects_other_arm() -> None:
    base = SimpleNamespace(validate_pairs=lambda *_: None, PairTrainingError=ValueError)
    with pytest.raises(ValueError, match="only the rank4"):
        rank4.run_matched_arm(torch, base, object(), object(), [], arm="broad", schedule=[])
