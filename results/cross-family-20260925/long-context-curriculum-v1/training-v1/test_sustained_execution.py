from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).with_name("sustained_execution.py")
SPEC = importlib.util.spec_from_file_location("sustained_execution_tested", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def checkpoint(path: Path, value: float, *, step: int, nonfinite: bool = False) -> None:
    tensor = torch.tensor([float("nan") if nonfinite else value])
    torch.save(
        {
            "state_dict": {
                "weight": tensor,
                "bias": torch.tensor([0.0]),
                "down": torch.tensor([0.0]),
                "up": torch.tensor([0.0]),
                "y_scale": torch.tensor([1.0]),
            },
            "step": step,
            "shape": [22, 512, 36, 2048],
            "rank": 64,
            "source": "source-model",
            "target": "target-model",
            "alignment": "overlap",
        },
        path,
    )


def fixture(tmp_path: Path) -> tuple[Path, list[str], Path]:
    output = tmp_path / "training"
    output.mkdir()
    expected = [f"case-{index:03d}" for index in range(128)] + ["case-005"]
    gradients = []
    memory = []
    for step, case_id in enumerate(expected, 1):
        gradients.append(
            {
                "step": step,
                "case_id": case_id,
                "questions": 8,
                "target_forwards": 8,
                "optimizer_steps": 1,
                "finite_grad_norm": True,
                "grad_norm": 1.0,
                "loss": 0.5,
                "ce_mean": 0.4,
                "mse_mean": 2.0,
                "forwards": [{"batch_size": 1} for _ in range(8)],
            }
        )
        events = [("update:after-zero-grad-cleanup", None)]
        events += [
            (event, microbatch)
            for microbatch in range(8)
            for event in AUDIT.MICRO_EVENTS
        ]
        events.append(("update:after-step", None))
        memory.extend(
            {
                "step": step,
                "case_id": case_id,
                "stage": f"update-{step:05d}",
                "event": event,
                "microbatch": microbatch,
                "current_allocated_bytes": 100 + step,
                "driver_allocated_bytes": 200 + step,
                "recommended_max_bytes": 1000,
                "memory_fraction": 0.75,
            }
            for event, microbatch in events
        )
    write_jsonl(output / "gradient-records.jsonl", gradients)
    counts = Counter(expected)
    (output / "training-progress.json").write_text(
        json.dumps(
            {
                "step": 129,
                "total_supervised_questions": 1032,
                "coverage": {case_id: count * 8 for case_id, count in counts.items()},
            }
        )
        + "\n"
    )
    memory.extend(
        {
            "step": step,
            "case_id": None,
            "stage": stage,
            "event": event,
            "microbatch": None,
            "current_allocated_bytes": 90,
            "driver_allocated_bytes": 190,
            "recommended_max_bytes": 1000,
            "memory_fraction": 0.75,
        }
        for step, stage, event in AUDIT.STAGE_MEMORY_EVENTS
    )
    write_jsonl(output / "memory-events.jsonl", memory)
    mapped = [
        {
            "case": f"dev-{index:03d}",
            "arm": "mapped",
            "target_context_prefilled": False,
            "source_tokens": 90,
            "target_input_tokens": 2,
            "target_forward_lengths": [2, 1],
        }
        for index in range(256)
    ]
    write_jsonl(output / "selection-baseline-v8-mapped-rows.jsonl", mapped)
    write_jsonl(output / "selection-step-00128-mapped-rows.jsonl", mapped)
    (output / "selection-candidates.json").write_text(
        json.dumps(
            [
                {"step": 0, "accuracy": 0.5, "mean_gold_first_token_nll": 1.0},
                {"step": 128, "accuracy": 0.6, "mean_gold_first_token_nll": 0.9},
            ]
        )
        + "\n"
    )
    original = tmp_path / "v8.pt"
    checkpoint(original, 0.0, step=512)
    checkpoint(output / "step-00128.pt", 0.1, step=128)
    return output, expected, original


def test_valid_update_129_receipt(tmp_path):
    output, expected, original = fixture(tmp_path)
    dev_ids = [f"dev-{index:03d}" for index in range(256)]
    receipt = AUDIT.audit_sustained_execution(output, original, expected, dev_ids)
    assert receipt["completed_update"] == 129
    assert receipt["supervised_questions"] == 1032
    assert receipt["memory_events"] == 4392
    assert receipt["mapped_rows"] == {"baseline": 256, "step128": 256}
    assert receipt["changed_trainable_tensors"] == 1
    assert receipt["max_current_allocated_bytes"] == 229
    assert receipt["max_driver_allocated_bytes"] == 329
    assert receipt["max_recommended_max_bytes"] == 1000
    assert receipt["quality_certified"] is False


def test_missing_microevent_fails(tmp_path):
    output, expected, original = fixture(tmp_path)
    rows = (output / "memory-events.jsonl").read_text().splitlines()
    (output / "memory-events.jsonl").write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="34 events/update"):
        AUDIT.audit_sustained_execution(output, original, expected)


def test_old_memory_field_names_are_rejected(tmp_path):
    output, expected, original = fixture(tmp_path)
    rows = [
        json.loads(line)
        for line in (output / "memory-events.jsonl").read_text().splitlines()
    ]
    rows[0]["current_allocated_memory"] = rows[0].pop("current_allocated_bytes")
    write_jsonl(output / "memory-events.jsonl", rows)
    with pytest.raises(ValueError, match="invalid allocation"):
        AUDIT.audit_sustained_execution(output, original, expected)


def test_zero_finite_gradient_is_allowed(tmp_path):
    output, expected, original = fixture(tmp_path)
    rows = [
        json.loads(line)
        for line in (output / "gradient-records.jsonl").read_text().splitlines()
    ]
    rows[0]["grad_norm"] = 0.0
    write_jsonl(output / "gradient-records.jsonl", rows)
    assert (
        AUDIT.audit_sustained_execution(output, original, expected)["completed_update"]
        == 129
    )


def test_duplicate_microevent_pair_is_rejected(tmp_path):
    output, expected, original = fixture(tmp_path)
    rows = [
        json.loads(line)
        for line in (output / "memory-events.jsonl").read_text().splitlines()
    ]
    row = next(
        value
        for value in rows
        if value["step"] == 1
        and value["event"] == "microbatch:before-forward"
        and value["microbatch"] == 0
    )
    row["microbatch"] = 1
    write_jsonl(output / "memory-events.jsonl", rows)
    with pytest.raises(ValueError, match="memory event coverage"):
        AUDIT.audit_sustained_execution(output, original, expected)


def test_missing_update_fails(tmp_path):
    output, expected, original = fixture(tmp_path)
    rows = (output / "gradient-records.jsonl").read_text().splitlines()
    (output / "gradient-records.jsonl").write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="sequential updates"):
        AUDIT.audit_sustained_execution(output, original, expected)


@pytest.mark.parametrize(
    "value,nonfinite,error", [(0.0, False, "no changed"), (0.1, True, "nonfinite")]
)
def test_unchanged_or_nonfinite_checkpoint_fails(tmp_path, value, nonfinite, error):
    output, expected, original = fixture(tmp_path)
    checkpoint(output / "step-00128.pt", value, step=128, nonfinite=nonfinite)
    with pytest.raises(ValueError, match=error):
        AUDIT.audit_sustained_execution(output, original, expected)
