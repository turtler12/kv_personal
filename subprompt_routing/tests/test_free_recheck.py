from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pytest

from subprompt_routing.data import case_hash
from subprompt_routing.free_recheck import (
    build_report,
    finalize_output,
    load_completed_input,
    prepare_output,
    run_recheck,
)


class Tokenizer:
    def encode(self, text: str, **_: object) -> list[int]:
        return list(text.encode())


@dataclass
class Prefix:
    length: int
    pairs: tuple = ()
    identity: object = None


class FakeBackend:
    tokenizer = Tokenizer()

    def __init__(self, answer: str = "reasoning</think>\n42") -> None:
        self.answer = answer
        self._metrics = {}
        self.prefills = 0
        self.generates = 0
        self.prompts = []

    def reset_metrics(self) -> None:
        self._metrics = {"model_forward_flops": 0, "input_tokens": 0, "generated_tokens": 0}

    def metrics(self) -> dict[str, int]:
        return dict(self._metrics)

    def prefill(self, ids: list[int]) -> Prefix:
        self.prefills += 1
        self._metrics["model_forward_flops"] += 1000
        self._metrics["input_tokens"] += len(ids)
        return Prefix(len(ids))

    def generate(self, prefix: Prefix, ids: list[int], max_new_tokens: int) -> dict:
        del prefix, max_new_tokens
        self.generates += 1
        self.prompts.append(bytes(ids).decode())
        self._metrics["model_forward_flops"] += 100
        self._metrics["generated_tokens"] += 1
        return {"text": self.answer, "token_ids": [1, 2], "generated_tokens": 2,
                "truncated": False, "stopped_on_eos": True, "pending_token_id": 2,
                "first_token_at": time.perf_counter(), "total_seconds": 0.01}


def _case() -> dict:
    return {"id": "case-1", "category": "lookup", "context": "item: 42",
            "tasks": [{"question": "Value?", "scorer": {"type": "exact", "expected": "42"}}]}


def _saved_rows() -> list[dict]:
    def row(arm: str, text: str, checked: bool, passed: bool) -> dict:
        return {"case_id": "case-1", "category": "lookup", "arm": arm, "repeat": 0,
                "task_modes": ["free_generation"], "checker_mode": "binary_verdict",
                "answers": [{"text": text,
                "truncated": False, "format_complete": True, "verified": checked,
                "checker_pass": passed, "checker_text": "PASS" if passed else "FAIL"}]}
    return [row("mapped", "42", True, False), row("native_cached", "bad", True, True),
            row("singleB", "42", False, False)]


def _write_input(path, *, complete: bool = True, reader_briefing: bool = False) -> None:
    cases = [_case()]
    rows = _saved_rows()
    config = {"source": {"model_id": "tiny", "revision": "a" * 40},
              "target": {"model_id": "target", "revision": "b" * 40},
              "reader": "source", "worker": "target", "checker": "source",
              "dtype": "float32", "reader_briefing": reader_briefing,
              "checker_mode": "binary_verdict"}
    protocol = {"config": config, "case_sha256": case_hash(cases),
                "arms": ["mapped", "native_cached", "singleB"],
                "args": {"arms": "mapped,native_cached,singleB", "repeats": 1,
                         "choice_mode": False}}
    metadata = {"case_sha256": case_hash(cases), "case_count": 1,
                "task_modes": ["free_generation"], "config": config}
    report = {"completeness": {"complete": complete, "observed_rows": len(rows)},
              "case_manifest": {"verified": True, "computed_sha256": case_hash(cases),
                                "protocol_sha256": case_hash(cases),
                                "metadata_sha256": case_hash(cases)}}
    path.mkdir()
    (path / "cases.json").write_text(json.dumps(cases))
    (path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (path / "protocol.json").write_text(json.dumps(protocol))
    (path / "metadata.json").write_text(json.dumps(metadata))
    (path / "report.json").write_text(json.dumps(report))


def test_recheck_prefills_once_reuses_reference_and_fails_closed(tmp_path) -> None:
    input_path = tmp_path / "input"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    backend = FakeBackend()
    streamed = []
    rows, work = run_recheck(backend, bundle, on_row=streamed.append)
    report = build_report(bundle, rows, work)

    assert backend.prefills == backend.generates == 1
    assert streamed == rows
    assert report["reference_summary"]["accuracy"] == 1.0
    assert work["references"][0]["raw_text"].startswith("reasoning")
    assert work["references"][0]["text"] == "42"
    assert work["references"][0]["format_complete"] is True
    assert work["references"][0]["token_ids"] == [1, 2]
    assert report["candidate_summary"]["good_candidate_rejections"] == 0
    assert report["candidate_summary"]["bad_candidate_approvals"] == 0
    assert report["candidate_summary"]["original_checker_good_rejections"] == 1
    assert report["candidate_summary"]["original_checker_bad_approvals"] == 1
    assert report["candidate_summary"]["unchecked_singleB"] == 1
    assert report["by_category"]["lookup"]["reference_truncations"] == 0
    assert report["candidate_summary"]["good_candidate_count"] == 2
    assert report["candidate_summary"]["bad_candidate_count"] == 1
    assert report["candidate_summary"]["good_candidate_rejection_rate"] == 0
    assert "not live checker latency" in report["fixture_amortization"]

    invalid_backend = FakeBackend("")
    invalid_rows, invalid_work = run_recheck(invalid_backend, bundle)
    invalid_report = build_report(bundle, invalid_rows, invalid_work)
    assert invalid_report["candidate_summary"]["good_candidate_rejections"] == 2
    assert not any(row["recheck_accepted"] for row in invalid_rows)


def test_input_must_be_complete_free_generation(tmp_path) -> None:
    input_path = tmp_path / "input"
    _write_input(input_path, complete=False)
    with pytest.raises(ValueError, match="complete benchmark"):
        load_completed_input(input_path)


def test_input_rejects_unreproducible_briefing_and_duplicate_coverage(tmp_path) -> None:
    briefing_path = tmp_path / "briefing"
    _write_input(briefing_path, reader_briefing=True)
    with pytest.raises(ValueError, match="reader_briefing"):
        load_completed_input(briefing_path)

    duplicate_path = tmp_path / "duplicate"
    _write_input(duplicate_path)
    rows_path = duplicate_path / "rows.jsonl"
    first = rows_path.read_text().splitlines()[0]
    rows_path.write_text(rows_path.read_text() + first + "\n")
    report = json.loads((duplicate_path / "report.json").read_text())
    report["completeness"]["observed_rows"] += 1
    (duplicate_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="case/arm/repeat"):
        load_completed_input(duplicate_path)


def test_freeze_and_finalize_detect_input_drift_preserving_raw(tmp_path) -> None:
    input_path = tmp_path / "input"
    output = tmp_path / "output"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    args = {"input": str(input_path), "output": str(output), "device": "cpu", "cap": 32}
    prepare_output(output, bundle, args=args)
    raw = "{\"partial\": true}\n"
    (output / "rows.jsonl").write_text(raw)
    (input_path / "rows.jsonl").write_text((input_path / "rows.jsonl").read_text() + "{}\n")

    with pytest.raises(ValueError, match="input benchmark drift"):
        finalize_output(output, bundle, rows=[], report={}, work={}, model_load_ms=0.0)
    assert (output / "rows.jsonl").read_text() == raw
    assert not (output / "metadata.json").exists()


def test_successful_finalize_copies_frozen_provenance(tmp_path) -> None:
    input_path = tmp_path / "input"
    output = tmp_path / "output"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    args = {"input": str(input_path), "output": str(output), "device": "cpu", "cap": 32}
    prepare_output(output, bundle, args=args)
    rows, work = run_recheck(FakeBackend(), bundle)
    with (output / "rows.jsonl").open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    report = build_report(bundle, rows, work)
    finalize_output(
        output, bundle, rows=rows, report=report, work=work, model_load_ms=1.0
    )

    protocol = json.loads((output / "protocol.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["code_sha256"] == protocol["execution_provenance"]["code_sha256"]
    assert metadata["completed_unix"] >= metadata["prepared_unix"]
    assert metadata["attention_implementation"] == protocol["attention_implementation"] == "sdpa"
    assert report["scope"].startswith("Source-only checker")


def test_finalize_rejects_changed_attention_backend(tmp_path) -> None:
    input_path = tmp_path / "input"
    output = tmp_path / "output"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    prepare_output(output, bundle, args={"cap": 32})
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["attention_implementation"] = "eager"
    protocol_path.write_text(json.dumps(protocol))
    (output / "rows.jsonl").write_text("partial\n")

    with pytest.raises(ValueError, match="attention implementation drift"):
        finalize_output(output, bundle, rows=[], report={}, work={}, model_load_ms=0.0)
    assert (output / "rows.jsonl").read_text() == "partial\n"
    assert not (output / "metadata.json").exists()


def test_ledger_mode_uses_two_fact_calls_for_one_logical_addition_reference(tmp_path) -> None:
    input_path = tmp_path / "input"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    task = bundle["cases"][0]["tasks"][0]
    bundle["cases"][0]["category"] = "addition"
    task["question"] = (
        "Add the values of item-deadbeef and item-0012abef. Return only the integer sum."
    )
    task["scorer"]["expected"] = "50"
    for saved in bundle["rows"]:
        saved["answers"][0]["text"] = "50" if saved["arm"] != "native_cached" else "bad"

    class EvidenceBackend(FakeBackend):
        def generate(self, prefix: Prefix, ids: list[int], max_new_tokens: int) -> dict:
            prompt = bytes(ids).decode()
            self.answer = "41" if "item-deadbeef" in prompt else "9"
            return super().generate(prefix, ids, max_new_tokens)

    backend = EvidenceBackend()
    rows, work = run_recheck(backend, bundle, mode="ledger_evidence")
    report = build_report(bundle, rows, work)

    assert backend.generates == 2
    assert len(work["references"]) == 1
    assert len(work["reference_calls"]) == 2
    assert work["references"][0]["text"] == "50"
    assert "token_ids" not in work["references"][0]
    assert len(work["references"][0]["evidence"]) == 2
    assert report["cost_telemetry"]["logical_reference_count"] == 1
    assert report["cost_telemetry"]["source_generation_calls"] == 2
    assert report["recheck_mode"] == "ledger_evidence"
    assert all("Candidate" not in prompt for prompt in backend.prompts)

    output = tmp_path / "ledger-output"
    args = {"input": str(input_path), "output": str(output), "device": "cpu",
            "cap": 32, "mode": "ledger_evidence"}
    prepare_output(output, bundle, args=args)
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["recheck_profile"] == {
        "checker_mode": "ledger_evidence",
        "canonical_answers": True,
        "reader_briefing": False,
        "max_new_tokens": 32,
    }


def test_ledger_mode_retains_wrong_model_facts_and_can_false_approve(tmp_path) -> None:
    input_path = tmp_path / "input"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    task = bundle["cases"][0]["tasks"][0]
    bundle["cases"][0]["category"] = "addition"
    task["question"] = (
        "Add the values of item-deadbeef and item-0012abef. Return only the integer sum."
    )
    task["scorer"]["expected"] = "50"
    for saved in bundle["rows"]:
        saved["answers"][0]["text"] = "49" if saved["arm"] == "mapped" else "50"

    class WrongFactBackend(FakeBackend):
        def generate(self, prefix: Prefix, ids: list[int], max_new_tokens: int) -> dict:
            prompt = bytes(ids).decode()
            self.answer = "40" if "item-deadbeef" in prompt else "9"
            return super().generate(prefix, ids, max_new_tokens)

    rows, work = run_recheck(WrongFactBackend(), bundle, mode="ledger_evidence")
    report = build_report(bundle, rows, work)

    assert work["references"][0]["text"] == "49"
    assert [item["result"]["text"] for item in work["references"][0]["evidence"]] == ["40", "9"]
    assert report["reference_summary"]["accuracy"] == 0
    assert report["candidate_summary"]["bad_candidate_approvals"] == 1
    approved = [row for row in rows if row["bad_candidate_approved"]]
    assert len(approved) == 1
    assert approved[0]["candidate_text"] == "49"


def test_finalize_rejects_mode_binding_drift_and_preserves_raw(tmp_path) -> None:
    input_path = tmp_path / "input"
    output = tmp_path / "output"
    _write_input(input_path)
    bundle = load_completed_input(input_path)
    args = {"input": str(input_path), "output": str(output), "device": "cpu",
            "cap": 32, "mode": "source_answer_agreement"}
    prepare_output(output, bundle, args=args)
    rows, work = run_recheck(FakeBackend(), bundle)
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    (output / "rows.jsonl").write_text(raw)
    report = build_report(bundle, rows, work)
    report["recheck_mode"] = "ledger_evidence"

    with pytest.raises(ValueError, match="mode binding drift"):
        finalize_output(
            output, bundle, rows=rows, report=report, work=work, model_load_ms=0.0
        )

    assert (output / "rows.jsonl").read_text() == raw
    assert not (output / "metadata.json").exists()
