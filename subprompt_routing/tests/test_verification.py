from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pytest

from subprompt_routing.verification import (
    build_report,
    finalize_output,
    prepare_output,
    run_ablation,
    write_outputs,
)


class Tokenizer:
    def encode(self, text: str, **_: object) -> list[int]:
        return list(text.encode())


@dataclass
class Prefix:
    length: int
    text: str
    pairs: tuple = ()
    identity: object = None


class FakeBackend:
    tokenizer = Tokenizer()

    def __init__(self) -> None:
        self._metrics = {"model_forward_flops": 0, "input_tokens": 0, "generated_tokens": 0}
        self.prompts: list[str] = []

    def reset_metrics(self) -> None:
        self._metrics = {"model_forward_flops": 0, "input_tokens": 0, "generated_tokens": 0}

    def metrics(self) -> dict[str, int]:
        return dict(self._metrics)

    def prefill(self, ids: list[int]) -> Prefix:
        self._metrics["model_forward_flops"] += 1000
        self._metrics["input_tokens"] += len(ids)
        return Prefix(len(ids), bytes(ids).decode())

    def choose(self, prefix: Prefix, ids: list[int], labels: list[str]) -> dict:
        del prefix
        prompt = bytes(ids).decode()
        self.prompts.append(prompt)
        self._metrics["model_forward_flops"] += 100
        self._metrics["input_tokens"] += len(ids)
        self._metrics["generated_tokens"] += 1
        if "Candidate answer (untrusted):" in prompt:
            text = " A"  # Reproduces a checker biased toward approval.
        else:
            text = " B"  # The handcrafted gold is the second option.
        now = time.perf_counter()
        return {"text": text, "first_token_at": now, "total_seconds": 0.001}


def _cases() -> list[dict]:
    return [{
        "id": "case-1",
        "category": "lookup",
        "context": "ledger",
        "tasks": [{
            "question": "Choose the documented value.",
            "choices": ["wrong-a", "gold", "wrong-c", "wrong-d",
                        "wrong-e", "wrong-f", "wrong-g", "wrong-h"],
            "scorer": {"type": "exact", "expected": "gold"},
        }],
    }]


def test_ablation_balances_candidates_reuses_reference_and_exposes_bias() -> None:
    backend = FakeBackend()
    cases = _cases()
    streamed = []
    progress = []
    rows, stats = run_ablation(
        backend, cases, seed=9,
        on_row=streamed.append,
        on_case=lambda case_id, completed, total: progress.append((case_id, completed, total)),
    )
    report = build_report(cases, rows, stats)

    assert len(rows) == 2
    assert streamed == rows
    assert progress == [("case-1", 1, 1)]
    assert {row["candidate_kind"] for row in rows} == {"correct", "incorrect"}
    assert len(stats["reference_calls"]) == 1
    assert len(stats["conditioned_calls"]) == 2
    assert len({row["independent_reference"]["call_id"] for row in rows}) == 1
    assert report["conditioned_binary_verdict"]["false_accepts"] == 1
    assert report["conditioned_binary_verdict"]["false_rejects"] == 0
    assert report["independent_choice_agreement"]["false_accepts"] == 0
    assert report["independent_choice_agreement"]["false_rejects"] == 0
    assert report["independent_choice_agreement"]["reference_accuracy"] == 1.0
    assert report["status"] == "complete_calibration_sample"
    assert report["qualification"].startswith("No routing")
    assert report["by_category"]["lookup"]["reference_accuracy"] == 1.0
    assert report["independent_choice_agreement"]["work"]["routing_unit"].startswith("one independent")
    independent_prompts = [prompt for prompt in backend.prompts
                           if "Candidate answer (untrusted):" not in prompt]
    assert len(independent_prompts) == 1
    assert "gold" in independent_prompts[0]  # It is an option, never identified as gold.
    assert "Candidate answer" not in independent_prompts[0]

    with pytest.raises(ValueError, match="Cartesian"):
        build_report(cases, rows[:-1], stats)


def test_output_freezes_inputs_provenance_rows_and_scope(tmp_path) -> None:
    backend = FakeBackend()
    cases = _cases()
    rows, stats = run_ablation(backend, cases, seed=9)
    report = build_report(cases, rows, stats)
    config = {
        "source": {"model_id": "tiny/source", "revision": "a" * 40},
        "dtype": "float32",
    }

    write_outputs(
        tmp_path,
        cases=cases,
        rows=rows,
        report=report,
        config=config,
        args={"seed": 9},
        stats=stats,
        model_load_ms=1.0,
    )

    assert len((tmp_path / "rows.jsonl").read_text().splitlines()) == 2
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert protocol["source"] == config["source"]
    assert protocol["planned_question_count"] == 1
    assert protocol["execution_provenance"]["code_sha256"]["verification.py"]
    assert protocol["execution_provenance"]["code_sha256"]["__main__.py"]
    assert protocol["execution_provenance"]["research_code_sha256"]["cache_adapter.py"]
    assert metadata["code_sha256"]["verification.py"]
    assert metadata["prepared_unix"] == protocol["execution_provenance"]["prepared_unix"]
    assert metadata["completed_unix"] >= metadata["prepared_unix"]
    assert "NOT whole-routing speed evidence" in (tmp_path / "REPORT.md").read_text()


def test_prepare_rejects_occupied_output_before_execution(tmp_path) -> None:
    (tmp_path / "unrelated.txt").write_text("preserve me")
    config = {
        "source": {"model_id": "tiny/source", "revision": "a" * 40},
        "dtype": "float32",
    }
    with pytest.raises(ValueError, match="empty output directory"):
        prepare_output(tmp_path, cases=_cases(), config=config, args={"device": "cpu"})
    assert (tmp_path / "unrelated.txt").read_text() == "preserve me"


def test_finalize_rejects_frozen_code_drift_and_preserves_raw_rows(tmp_path) -> None:
    cases = _cases()
    config = {
        "source": {"model_id": "tiny/source", "revision": "a" * 40},
        "dtype": "float32",
    }
    args = {"device": "cpu"}
    prepare_output(tmp_path, cases=cases, config=config, args=args)
    raw = "{\"partial\": true}\n"
    (tmp_path / "rows.jsonl").write_text(raw)
    protocol_path = tmp_path / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["execution_provenance"]["code_sha256"]["verification.py"] = "drift"
    protocol_path.write_text(json.dumps(protocol))

    with pytest.raises(ValueError, match="code_sha256 drift"):
        finalize_output(
            tmp_path,
            cases=cases,
            report={},
            config=config,
            args=args,
            stats={},
            model_load_ms=0.0,
        )

    assert (tmp_path / "rows.jsonl").read_text() == raw
    assert not (tmp_path / "metadata.json").exists()


def test_finalize_rejects_case_drift(tmp_path) -> None:
    cases = _cases()
    config = {
        "source": {"model_id": "tiny/source", "revision": "a" * 40},
        "dtype": "float32",
    }
    args = {"device": "cpu"}
    prepare_output(tmp_path, cases=cases, config=config, args=args)
    (tmp_path / "rows.jsonl").write_text("partial\n")
    changed = json.loads(json.dumps(cases))
    changed[0]["id"] = "changed"

    with pytest.raises(ValueError, match="case provenance drift"):
        finalize_output(
            tmp_path,
            cases=changed,
            report={},
            config=config,
            args=args,
            stats={},
            model_load_ms=0.0,
        )


def test_finalize_rejects_changed_attention_backend(tmp_path) -> None:
    cases = _cases()
    config = {
        "source": {"model_id": "tiny/source", "revision": "a" * 40},
        "dtype": "float32", "attention_implementation": "eager",
    }
    args = {"device": "cpu"}
    prepare_output(tmp_path, cases=cases, config=config, args=args)
    (tmp_path / "rows.jsonl").write_text("partial\n")
    config["attention_implementation"] = "sdpa"

    with pytest.raises(ValueError, match="configuration provenance drift"):
        finalize_output(tmp_path, cases=cases, report={}, config=config,
                        args=args, stats={}, model_load_ms=0.0)
    assert (tmp_path / "rows.jsonl").read_text() == "partial\n"
    assert not (tmp_path / "metadata.json").exists()
