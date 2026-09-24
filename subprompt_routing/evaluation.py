"""Bind reports to the frozen experiment manifest, including interrupted runs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .data import case_hash
from .report import build_report, render_markdown


def write_report(directory: Path, rows: list[dict]) -> dict:
    protocol = json.loads((directory / "protocol.json").read_text())
    cases = json.loads((directory / "cases.json").read_text())
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    computed_case_hash = case_hash(cases)
    protocol_case_hash = protocol.get("case_sha256")
    metadata_case_hash = metadata.get("case_sha256") if metadata is not None else None
    if protocol_case_hash is not None and protocol_case_hash != computed_case_hash:
        raise ValueError(
            "frozen cases do not match protocol case_sha256: "
            f"computed={computed_case_hash} protocol={protocol_case_hash}"
        )
    if metadata_case_hash is not None and metadata_case_hash != computed_case_hash:
        raise ValueError(
            "frozen cases do not match metadata case_sha256: "
            f"computed={computed_case_hash} metadata={metadata_case_hash}"
        )
    if metadata is not None and metadata.get("case_count") is not None:
        if int(metadata["case_count"]) != len(cases):
            raise ValueError(
                "frozen case count does not match metadata: "
                f"cases={len(cases)} metadata={metadata['case_count']}"
            )
    case_manifest_verified = bool(
        protocol_case_hash is not None
        and metadata_case_hash is not None
        and protocol_case_hash == metadata_case_hash == computed_case_hash
    )
    expected = {(c["id"], arm, repeat) for c in cases for arm in protocol["arms"]
                for repeat in range(protocol["args"]["repeats"])}
    actual = {(r["case_id"], r["arm"], r["repeat"]) for r in rows}
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    frozen_config = protocol.get("config", {})
    checker_mode = frozen_config.get("checker_mode", "binary_verdict")
    for index, row in enumerate(rows):
        row_mode = row.get("checker_mode")
        if row_mode is None and "checker_mode" not in frozen_config:
            row_mode = "binary_verdict"
        if row_mode != checker_mode:
            raise ValueError(f"row {index} checker_mode does not match frozen protocol")
    report = build_report(rows)
    task_modes = sorted(
        {
            "closed_choice" if task.get("choices") else "free_generation"
            for case in cases
            for task in case.get("tasks", [])
        }
    )
    report["benchmark_scope"] = {
        "task_modes": task_modes,
        "categories": sorted({str(case.get("category", "unspecified")) for case in cases}),
        "suite": protocol.get("args", {}).get("suite"),
        "device": protocol.get("args", {}).get("device"),
        "transfer": protocol.get("config", {}).get("transfer"),
        "checker_mode": checker_mode,
        "choice_count": sorted(
            {
                len(task["choices"])
                for case in cases
                for task in case.get("tasks", [])
                if task.get("choices")
            }
        ),
    }
    report["case_manifest"] = {
        "verified": case_manifest_verified,
        "computed_sha256": computed_case_hash,
        "protocol_sha256": protocol_case_hash,
        "metadata_sha256": metadata_case_hash,
        "metadata_present": metadata is not None,
    }
    report["execution_provenance"] = {
        "metadata_present": metadata is not None,
        "code_sha256": metadata.get("code_sha256") if metadata is not None else None,
        "research_code_sha256": (
            metadata.get("research_code_sha256") if metadata is not None else None
        ),
    }
    report["report_builder"] = {
        "generated_unix": time.time(),
        "code_sha256": {
            "data.py": _file_sha256(Path(__file__).with_name("data.py")),
            "evaluation.py": _file_sha256(Path(__file__)),
            "report.py": _file_sha256(Path(__file__).with_name("report.py")),
        },
    }
    report["completeness"] = {"complete": not missing and not extra,
                              "expected_rows": len(expected), "observed_rows": len(rows),
                              "missing": missing, "extra": extra}
    if missing or extra or not case_manifest_verified:
        report["status"] = "inconclusive"
        for comparison in report["comparisons"].values():
            comparison["status"] = "inconclusive"
    for arm, values in report["arms"].items():
        arm_rows = [r for r in rows if r["arm"] == arm]
        attempts = [a for r in arm_rows for answer in r["answers"] for a in answer.get("attempts", [])]
        values["all_attempt_truncations"] = sum(a.get("truncated", False) for a in attempts)
        values["all_attempt_incomplete_formats"] = sum(
            not a.get("format_complete", True) for a in attempts
        )
        values["all_attempt_false_accepts"] = sum(a.get("checker_pass", False) and not a.get("correct", False)
                                                  for a in attempts)
        values["all_attempt_false_rejects"] = sum(a.get("checker_text") is not None
            and not a.get("checker_pass", False) and a.get("correct", False) for a in attempts)
        values["verified_correct_fraction"] = sum(
            sum(a.get("checker_pass", False) and a["correct"] for a in r["answers"]) / len(r["answers"])
            for r in arm_rows) / len(arm_rows)
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    notes = ("\n\nCoverage: " + ("complete" if not missing and not extra else "INCOMPLETE; no pass is valid")
             + f" ({len(rows)}/{len(expected)} rows).\n")
    notes += (
        "\nFrozen case manifest: "
        + ("verified against protocol and execution metadata.\n" if case_manifest_verified else
           "UNVERIFIED; no pass is valid.\n")
    )
    notes += "\nThe singleB arm is an unchecked answer-only control. Its time is not time to a checked result.\n"
    for arm, values in report["arms"].items():
        notes += (f"\n{arm}: across all retained attempts, "
                  f"{values['all_attempt_truncations']} truncations and "
                  f"{values['all_attempt_incomplete_formats']} incomplete formats; "
                  f"{values['all_attempt_false_accepts']} checker false approvals; "
                  f"{values['all_attempt_false_rejects']} false rejections; "
                  f"verified-correct fraction {values['verified_correct_fraction']:.1%}.\n")
    (directory / "REPORT.md").write_text(render_markdown(report) + notes)
    return report


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
