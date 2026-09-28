from __future__ import annotations

# pyright: reportMissingImports=false

import importlib.util
import io
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SCRIPT = HERE / "run.py"
SPEC = importlib.util.spec_from_file_location("functional_span_run", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RUN = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN
SPEC.loader.exec_module(RUN)


def test_sealed_heldout_loader_runs_only_after_every_fit_is_frozen() -> None:
    events: list[str] = []
    jobs = ["a", "b", "c"]

    def fit(job: str) -> str:
        assert "load-heldout" not in events
        events.append(f"fit-{job}")
        return job.upper()

    def freeze(fitted: list[str]) -> None:
        assert fitted == ["A", "B", "C"]
        events.append("freeze")

    def load_heldout() -> str:
        assert events == ["fit-a", "fit-b", "fit-c", "freeze"]
        events.append("load-heldout")
        return "sealed"

    result = RUN.run_fit_then_evaluate(
        jobs, fit, freeze, load_heldout, lambda fitted, heldout: (fitted, heldout)
    )
    assert result == (["A", "B", "C"], "sealed")
    assert events[-1] == "load-heldout"


def test_production_heldout_loader_requires_complete_frozen_inventory(tmp_path: Path) -> None:
    case_ids = {f"case-{index}" for index in range(12)}
    records = [
        {"case_id": case_id, "arm": arm}
        for case_id in case_ids
        for arm in RUN.FIT_ARMS
    ]
    frozen = {
        "schema": "mesh-functional-fits-frozen/v1",
        **RUN.ORACLE_FLAGS,
        "records": records,
    }
    (tmp_path / "FITS_FROZEN.json").write_text(json.dumps(frozen))

    class FakeBase:
        called = False

        @classmethod
        def load_cases(cls, _selection: Path, _exact: Path, _natural: Path):
            cls.called = True
            return {"selection_sha256": "frozen"}, [{"id": case_id} for case_id in case_ids]

    args = Namespace(selection=Path("selection"), exact=Path("exact"), natural=Path("natural"))
    selection, heldout, loaded = RUN.load_heldout_after_fits(
        tmp_path, FakeBase, args, case_ids
    )
    assert FakeBase.called is True
    assert selection["selection_sha256"] == "frozen"
    assert len(heldout) == 12 and len(loaded) == 24

    (tmp_path / "FITS_FROZEN.json").unlink()
    FakeBase.called = False
    try:
        RUN.load_heldout_after_fits(tmp_path, FakeBase, args, case_ids)
    except RuntimeError:
        pass
    else:
        raise AssertionError("held-out files loaded before fits freeze")
    assert FakeBase.called is False

    frozen["records"] = records[:-1]
    (tmp_path / "FITS_FROZEN.json").write_text(json.dumps(frozen))
    try:
        RUN.load_heldout_after_fits(tmp_path, FakeBase, args, case_ids)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete frozen fit inventory was accepted")
    assert FakeBase.called is False


def test_optimized_artifact_is_reloaded_with_hash_and_content_validation(tmp_path: Path) -> None:
    content = torch.randn(2, 3, 4)
    record = RUN.save_optimized(tmp_path / "fit.pt", "case", RUN.FIT_ARMS[0], content)
    assert torch.equal(RUN.load_optimized(tmp_path / "fit.pt", record), content)
    bad = {**record, "case_id": "other"}
    try:
        RUN.load_optimized(tmp_path / "fit.pt", bad)
    except ValueError:
        pass
    else:
        raise AssertionError("artifact case tampering was accepted")
    torch.save({"schema": "mesh-functional-content/v1", **RUN.ORACLE_FLAGS,
                "case_id": "case", "arm": RUN.FIT_ARMS[0],
                "content": torch.full((2, 3, 4), float("nan"))}, tmp_path / "fit.pt")
    nan_record = {**record, "file_sha256": RUN.file_digest(tmp_path / "fit.pt")}
    try:
        RUN.load_optimized(tmp_path / "fit.pt", nan_record)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite optimized cache was accepted")


def test_mps_memory_fraction_is_applied_to_mps_runtime(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(RUN, "initialize_runtime", lambda *args: calls.append(args))
    RUN.initialize_device("mps", 0.75)
    RUN.initialize_device("cpu", 0.75)
    assert calls == [("mps", 0.75, 0.75), ("cpu", 0.75)]


def test_training_stream_preserves_completed_step_before_later_failure(monkeypatch) -> None:
    class TinyParameterization(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor([[[0.2, -0.1]]]))

        def forward(self) -> torch.Tensor:
            return self.value

    class FakeRuntime:
        eos_ids = {2}

    calls = 0

    def fake_logits(_runtime, content, _ids, _keep, _prefix):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("later-step failure")
        total = content.sum()
        return torch.stack((total, -total, total * 0)).unsqueeze(0), [{
            "used_native_prefix": False,
            "generated_native_prefix": False,
            "prefix_tokens_forwarded": 0,
            "cache_present": True,
            "cache_seq_length": 1,
            "input_tokens": 1,
        }]

    monkeypatch.setattr(RUN, "runtime_logits", fake_logits)
    stream = io.StringIO()
    teachers = [{
        "probe_id": "probe",
        "suffix_ids": [7],
        "generated_ids": [2],
        "teacher_logits": torch.zeros(1, 3),
    }]
    try:
        RUN.fit_parameterization(
            TinyParameterization(),
            FakeRuntime(),
            teachers,
            "case",
            RUN.FIT_ARMS[0],
            3,
            "cpu",
            stream,
        )
    except RuntimeError as error:
        assert "later-step" in str(error)
    else:
        raise AssertionError("later failure did not occur")
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(rows) == 1
    assert rows[0]["step"] == 1 and rows[0]["case_id"] == "case"
    assert "allocator_before_step" in rows[0] and "allocator_after_cleanup" in rows[0]


def test_teacher_kl_scores_generated_eos_and_ignores_everything_after_it() -> None:
    teacher = torch.tensor([[4.0, 0.0, -2.0], [0.0, 3.0, -1.0], [9.0, -9.0, 0.0]])
    candidate = torch.tensor([[3.0, 1.0, -2.0], [1.0, 2.0, -1.0], [-9.0, 9.0, 0.0]])
    ids = [7, 2, 9]
    loss = RUN.teacher_kl(candidate, teacher, ids, eos_ids={2, 8})
    candidate_after_eos_changed = candidate.clone()
    candidate_after_eos_changed[2] = torch.tensor([100.0, -100.0, 0.0])
    same = RUN.teacher_kl(candidate_after_eos_changed, teacher, ids, eos_ids={2, 8})
    assert torch.equal(loss, same)
    assert loss > 0
    assert RUN.generated_extent(ids, {2, 8}) == 2
    assert RUN.generated_extent([7, 8, 2], {2, 8}) == 2


def test_trace_contract_requires_cache_and_no_prefix_replay() -> None:
    trace = [
        {
            "used_native_prefix": False,
            "generated_native_prefix": False,
            "prefix_tokens_forwarded": 0,
            "cache_present": True,
            "cache_seq_length": 5,
            "input_tokens": 3,
        },
        {
            "used_native_prefix": False,
            "generated_native_prefix": False,
            "prefix_tokens_forwarded": 0,
            "cache_present": True,
            "cache_seq_length": 8,
            "input_tokens": 1,
        },
    ]
    RUN.validate_suffix_trace(trace, 5)
    broken = [{**trace[0], "prefix_tokens_forwarded": 5}]
    try:
        RUN.validate_suffix_trace(broken, 5)
    except AssertionError:
        pass
    else:
        raise AssertionError("prefix replay was accepted")


def test_span_and_full_initialization_share_projected_cache_with_recorded_error() -> None:
    torch.manual_seed(4)
    basis, _ = torch.linalg.qr(torch.randn(9, 3), mode="reduced")
    basis = basis.T.expand(2, -1, -1).contiguous()
    center = torch.randn(2, 9)
    scale = torch.rand(2, 9) + 0.2
    coefficients = torch.randn(2, 4, 3)
    mapped = RUN.PARAM.decode_span(coefficients, basis, center, scale)
    span, span_metrics = RUN.make_parameterization(
        "oracle_functional_span", mapped, basis, center, scale, "cpu"
    )
    full, full_metrics = RUN.make_parameterization(
        "oracle_functional_full_cache", mapped, basis, center, scale, "cpu"
    )
    assert span_metrics["mapped_reconstruction_relative_error"] < 1e-6
    assert full_metrics["full_vs_span_initial_relative_error"] < 1e-6
    assert torch.allclose(span(), full(), atol=1e-6, rtol=1e-6)
