from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


MODULE_PATH = Path(__file__).with_name("benchmark_gpu.py")
SPEC = importlib.util.spec_from_file_location("cache_alignment_benchmark_gpu", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gpu)


def test_execution_args_enforce_source_dtype_and_all_runtime_settings():
    contract = dict(source_dtype="bfloat16", target_dtype="float16", max_new_tokens=8,
                    source_attention="sdpa", target_attention="eager")
    length = {"models": {"source": {"path": "/source"}, "target": {"path": "/target"}}, "seed": 42}
    args = SimpleNamespace(device="mps", source="/source", target="/target", seed=42,
                           alignment="overlap", normalize_keys=False, rank=64,
                           target_dtype="float16", max_new_tokens=8, attention="eager", source_attention="sdpa")
    gpu.validate_execution_args(args, {"execution_contract": contract}, length)
    with pytest.raises(ValueError, match="bfloat16"):
        gpu.validate_execution_args(args, {"execution_contract": {**contract, "source_dtype": "float16"}}, length)
    for name in vars(args):
        changed = SimpleNamespace(**{**vars(args), name: "changed"})
        with pytest.raises(ValueError, match="runtime arguments"):
            gpu.validate_execution_args(changed, {"execution_contract": contract}, length)


def test_prepare_binds_all_inputs_and_is_immutable(tmp_path: Path) -> None:
    bindings = {}
    for name in gpu.DEFAULT_BINDINGS:
        path = tmp_path / name
        if name == "length_cases":
            path.write_text(json.dumps({"cases": [{"id": f"l{i}"} for i in range(64)],
                                        "warmups": [{"id": "w"}]}))
        elif name == "heldout_cases":
            path.write_text(json.dumps([{"id": f"h{i}"} for i in range(192)]))
        elif name == "heldout_protocol":
            path.write_text(json.dumps({"source_dtype": "bfloat16",
                                        "target_dtype": "float16",
                                        "source_attention": "sdpa",
                                        "target_attention": "eager"}))
        elif name in {"length_rows", "heldout_rows"}:
            path.write_text("")
        else:
            path.write_text(name)
        bindings[name] = path
    output = tmp_path / "prepared.json"
    protocol = gpu.prepare_protocol(output, bindings)
    assert len(protocol["orders"]) == 256
    assert all(set(order) == set(gpu.ARMS) for order in protocol["orders"])
    assert gpu.validate_prepared(output)["bindings"] == protocol["bindings"]
    bindings["checkpoint"].write_text("changed")
    with pytest.raises(ValueError, match="checkpoint"):
        gpu.validate_prepared(output)


def _protocol() -> dict:
    cases = [{"id": f"case-{bucket}", "bucket_target_tokens": bucket,
              "answer": "blue", "wrong_answer": "red"} for bucket in gpu.BUCKETS]
    return {"length_cases": cases, "heldout_cases": [],
            "historic_outputs": [],
            "historic_baselines": {"length_long": "11/16", "long_qualified": False}}


def _rows() -> list[dict]:
    rows = []
    for bucket in gpu.BUCKETS:
        case_id = f"case-{bucket}"
        for control in gpu.CONTROLS:
            for arm in gpu.ARMS:
                counterfactual = control in {"wrongsource", "wrong_native"}
                rows.append({"case_id": case_id, "bucket": -1, "control": control,
                             "arm": arm, "generated_ids": [1, 2], "eos": True,
                             "answer": "red" if counterfactual else "blue",
                             "normalized": "red" if counterfactual else "blue",
                             "gold": "red" if counterfactual else "blue",
                             "correct_original": not counterfactual,
                             "correct_counterfactual": counterfactual,
                             "control_classification": (
                                 "counterfactual" if counterfactual
                                 else "original"
                             ), "first_logits": [0.0, 1.0],
                             "raw": [1.0, 2.0], "aligned": [2.0], "mapped": [3.0],
                             "suffix_tokens": 3, "target_forward_lengths": [3, 1, 1],
                             "target_prefix_forwarded": control in {
                                 "native", "split_native", "wrong_native"
                             },
                             "pipeline_ms": 90.0 if arm == "sparse-overlap-cold" else 100.0})
    return rows


def test_score_requires_exact_outputs_controls_and_speed() -> None:
    rows = _rows()
    report = gpu.score_rows(rows, _protocol())
    assert report["passed"] is True
    assert all(value["median_paired_ratio"] == pytest.approx(0.9)
               for value in report["speed"].values())
    rows[-1]["generated_ids"] = [9]
    failed = gpu.score_rows(rows, _protocol())
    assert failed["passed"] is False
    assert any("generated_ids" in error for error in failed["errors"])
    duplicate = gpu.score_rows(_rows() + [_rows()[0]], _protocol())
    assert duplicate["passed"] is False
    assert "duplicate benchmark rows" in duplicate["errors"]


def test_score_compares_new_dense_to_frozen_original_rows() -> None:
    protocol = _protocol()
    protocol["historic_outputs"] = [{
        "case_id": "case-256", "control": "mapped", "generated_ids": [1, 2],
        "eos": True, "answer": "blue",
    }]
    assert gpu.score_rows(_rows(), protocol)["passed"] is True
    protocol["historic_outputs"][0]["generated_ids"] = [99]
    report = gpu.score_rows(_rows(), protocol)
    assert report["passed"] is False
    assert any("frozen row" in error for error in report["errors"])


def test_exclusive_job_guard_fails_for_training_pid_and_model_marker() -> None:
    gpu.assert_exclusive_gpu_job("10 harmless\n")
    with pytest.raises(RuntimeError, match="24431"):
        gpu.assert_exclusive_gpu_job("24431 python training.py\n")
    with pytest.raises(RuntimeError, match="mesh_campaign"):
        gpu.assert_exclusive_gpu_job("99 python mesh_campaign.py\n")
    with pytest.raises(RuntimeError, match="benchmark_gpu.py --run"):
        gpu.assert_exclusive_gpu_job("98 1 python benchmark_gpu.py --run\n")
    with pytest.raises(RuntimeError, match="benchmark_gpu.py"):
        gpu.assert_exclusive_gpu_job("98 1 python benchmark_gpu.py --protocol x --run\n")


def test_kl_and_vector_errors_are_fail_closed() -> None:
    assert gpu._kl([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert gpu._errors([1.0, 2.0], [1.0, 4.0]) == pytest.approx((2.0, 2**0.5))
    with pytest.raises(ValueError):
        gpu._errors([], [])
    assert gpu._kl([10000.0, -10000.0], [10000.0, -10000.0]) == 0.0
    with pytest.raises(ValueError, match="finite"):
        gpu._kl([0.0, float("nan")], [0.0, 1.0])


def test_exclusive_file_lock_is_non_reentrant_and_released(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gpu, "HERE", tmp_path)
    output = tmp_path / "run"
    with gpu.exclusive_run_lock(output):
        with pytest.raises(BlockingIOError):
            with gpu.exclusive_run_lock(tmp_path / "different-output"):
                pass
    with gpu.exclusive_run_lock(output):
        pass


def test_cpu_evidence_roundtrip_records_tensor_errors_and_hash(tmp_path: Path) -> None:
    dense = (torch.tensor([0.0, 1.0]), torch.tensor([1.0]),
             torch.tensor([2.0]), torch.tensor([3.0]))
    actual = (torch.tensor([0.0, 1.0]), torch.tensor([1.25]),
              torch.tensor([2.5]), torch.tensor([3.75]))
    row = gpu._finalize_evidence({}, actual, dense, tmp_path, "logits.pt")
    assert gpu._row_logits(row) == [0.0, 1.0]
    assert row["raw_max_abs"] == pytest.approx(0.25)
    assert row["aligned_rms"] == pytest.approx(0.5)
    assert row["mapped_max_abs"] == pytest.approx(0.75)
