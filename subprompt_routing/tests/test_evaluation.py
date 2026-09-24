import json
import hashlib
from pathlib import Path

import pytest

import subprompt_routing.evaluation as evaluation_module
from subprompt_routing.data import case_hash
from subprompt_routing.evaluation import write_report


def test_partial_run_cannot_pass_even_with_forty_good_pairs(tmp_path):
    cases = [{"id": str(i)} for i in range(60)]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "protocol.json").write_text(json.dumps({"arms": ["native_cached", "mapped"],
                                                     "args": {"repeats": 1}}))
    rows = []
    for i in range(40):
        for arm in ("native_cached", "mapped"):
            rows.append({"case_id": str(i), "arm": arm, "repeat": 0, "quality": 1.,
                         "total_ms": 100. if arm == "native_cached" else 50., "ttft_ms": 10.,
                         "generated_tokens": 5, "estimated_flops": 100, "peak_memory_bytes": 100,
                         "accepted": True, "fallback_count": 0, "truncated": False,
                         "answers": [{"correct": True, "checker_pass": True, "text": "ok"}]})
    report = write_report(tmp_path, rows)
    assert report["status"] == "inconclusive"
    assert len(report["completeness"]["missing"]) == 40
    assert report["comparisons"]["mapped_vs_native_cached"]["status"] == "inconclusive"
    assert not report["case_manifest"]["verified"]


def _complete_rows(cases):
    rows = []
    for case in cases:
        for arm in ("native_cached", "mapped"):
            rows.append({"case_id": case["id"], "arm": arm, "repeat": 0, "quality": 1.,
                         "total_ms": 100. if arm == "native_cached" else 50., "ttft_ms": 10.,
                         "generated_tokens": 5, "estimated_flops": 100,
                         "peak_memory_bytes": 100, "accepted": True, "fallback_count": 0,
                         "truncated": False,
                         "answers": [{"correct": True, "checker_pass": True, "text": "ok"}]})
    return rows


def _write_verified_manifest(tmp_path, cases):
    frozen_hash = case_hash(cases)
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "protocol.json").write_text(json.dumps({
        "arms": ["native_cached", "mapped"],
        "args": {"repeats": 1, "suite": "ledger", "device": "cpu"},
        "config": {"transfer": "direct_approximate"},
        "case_sha256": frozen_hash,
    }))
    (tmp_path / "metadata.json").write_text(json.dumps({
        "case_sha256": frozen_hash,
        "case_count": len(cases),
        "code_sha256": {"runtime.py": "execution-runtime-hash"},
        "research_code_sha256": {"mapper.py": "execution-mapper-hash"},
    }))
    return frozen_hash


def test_verified_report_separates_execution_and_report_builder_provenance(tmp_path):
    cases = [{"id": str(index), "category": "lookup", "tasks": [{"choices": ["x", "y"]}]}
             for index in range(40)]
    frozen_hash = _write_verified_manifest(tmp_path, cases)

    report = write_report(tmp_path, _complete_rows(cases))

    assert report["status"] == "pass"
    assert report["case_manifest"] == {
        "verified": True,
        "computed_sha256": frozen_hash,
        "protocol_sha256": frozen_hash,
        "metadata_sha256": frozen_hash,
        "metadata_present": True,
    }
    assert report["execution_provenance"]["code_sha256"] == {
        "runtime.py": "execution-runtime-hash"
    }
    assert report["report_builder"]["generated_unix"] > 0
    expected_paths = {
        "data.py": Path(evaluation_module.__file__).with_name("data.py"),
        "evaluation.py": Path(evaluation_module.__file__),
        "report.py": Path(evaluation_module.__file__).with_name("report.py"),
    }
    assert report["report_builder"]["code_sha256"] == {
        filename: hashlib.sha256(path.read_bytes()).hexdigest()
        for filename, path in expected_paths.items()
    }


def test_complete_legacy_manifest_without_hashes_is_inconclusive(tmp_path):
    cases = [{"id": str(index), "category": "lookup", "tasks": []}
             for index in range(40)]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "protocol.json").write_text(json.dumps({
        "arms": ["native_cached", "mapped"],
        "args": {"repeats": 1},
    }))

    report = write_report(tmp_path, _complete_rows(cases))

    assert report["completeness"]["complete"]
    assert not report["case_manifest"]["verified"]
    assert report["status"] == "inconclusive"
    assert report["comparisons"]["mapped_vs_native_cached"]["status"] == "inconclusive"


def test_report_counts_incomplete_formats_across_retained_attempts(tmp_path):
    cases = [{"id": str(index), "category": "lookup", "tasks": []}
             for index in range(40)]
    _write_verified_manifest(tmp_path, cases)
    rows = _complete_rows(cases)
    rows[0]["answers"][0]["attempts"] = [
        {"correct": False, "checker_pass": False, "format_complete": False},
        {"correct": True, "checker_pass": True, "format_complete": True},
    ]

    report = write_report(tmp_path, rows)

    assert report["arms"]["native_cached"]["all_attempt_incomplete_formats"] == 1
    assert report["arms"]["mapped"]["all_attempt_incomplete_formats"] == 0
    assert "1 incomplete formats" in (tmp_path / "REPORT.md").read_text()


@pytest.mark.parametrize("location", ["protocol", "metadata"])
def test_case_manifest_mismatch_is_rejected_before_writing_report(tmp_path, location):
    cases = [{"id": str(index), "category": "lookup", "tasks": []} for index in range(40)]
    _write_verified_manifest(tmp_path, cases)
    path = tmp_path / f"{location}.json"
    payload = json.loads(path.read_text())
    payload["case_sha256"] = "0" * 64
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=f"{location} case_sha256"):
        write_report(tmp_path, _complete_rows(cases))

    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("row_mode", [None, "binary_verdict"])
def test_checker_mode_must_match_frozen_protocol(tmp_path, row_mode):
    cases = [{"id": "case-1", "category": "lookup", "tasks": []}]
    _write_verified_manifest(tmp_path, cases)
    path = tmp_path / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol["config"]["checker_mode"] = "source_choice_agreement"
    path.write_text(json.dumps(protocol))
    rows = _complete_rows(cases)
    if row_mode is not None:
        for row in rows:
            row["checker_mode"] = row_mode
    with pytest.raises(ValueError, match="checker_mode"):
        write_report(tmp_path, rows)
    assert not (tmp_path / "report.json").exists()
