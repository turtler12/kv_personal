#!/usr/bin/env python3
"""Fail-closed validation for the packaged Qwen3-4B confirmation result."""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    summary = json.loads((HERE / "summary-v2.json").read_text())
    assert summary["status"] == "complete"
    assert summary["prompt_count"] == 8
    assert summary["timing_repetitions"] == 3
    assert summary["tokens_per_continuation"] == 256
    assert summary["method"]["mapping_mode"] == "direct"
    assert summary["method"]["repair_suffix_tokens"] == 0
    assert summary["method"]["authoritative_target_revalidation"] is False

    for record in summary["provenance"].values():
        path = ROOT / record["path"]
        assert path.is_file(), path
        assert path.stat().st_size == record["bytes"], path
        assert sha256(path) == record["sha256"], path

    run = json.loads((HERE / "4b-three-arm-r3.json").read_text())
    assert run["status"] == "complete"
    assert run["prompt_count"] == 8
    assert run["repetitions"] == 3 and run["warmups"] == 1
    assert run["max_new_tokens"] == 256
    assert run["mapping_mode"] == "direct" and run["repair_suffix_tokens"] == 0
    assert run["proposal_schedule"] == "adaptive"
    assert run["minimum_proposal_length"] == 8 and run["proposal_length"] == 32
    assert run["draft_model"]["model_id"] == "Qwen/Qwen3-4B"
    assert run["target_model"]["model_id"] == "Qwen/Qwen3-32B"
    assert run["draft_device"] == "cuda:0" and run["target_device"] == "cuda:1"
    assert len(run["results"]) == 72
    prompt_lines = (ROOT / "prompts/4b-confirmation-8k-prompts.txt").read_text().splitlines()
    assert len(prompt_lines) == 8 and len(set(prompt_lines)) == 8
    prompt_hashes = [hashlib.sha256(line.encode()).hexdigest() for line in prompt_lines]
    for row in run["results"]:
        assert row["prompt_sha256"] == prompt_hashes[row["prompt_index"]]
        assert len(row["token_ids"]) == 256
    for arm in run["arms"]:
        rows = [row for row in run["results"] if row["arm"] == arm]
        assert len(rows) == 24
        for prompt in range(8):
            tokens = {
                tuple(row["token_ids"])
                for row in rows
                if row["prompt_index"] == prompt
            }
            assert len(tokens) == 1

    quality = json.loads((HERE / "4b-mc-quality-128.json").read_text())
    assert quality["case_count"] == 128 and len(quality["rows"]) == 128
    assert quality["arm_semantics"]["native_8b"]["model_id"] == "Qwen/Qwen3-4B"
    assert quality["arm_semantics"]["mapped_32b_fp8"]["role"] == "mapped_target_cache"
    assert quality["arm_semantics"]["native_32b_fp8"]["model_id"] == "Qwen/Qwen3-32B"
    assert quality["aggregate"]["overall"]["native_8b"]["correct"] == 86
    assert quality["aggregate"]["overall"]["mapped_32b_fp8"]["correct"] == 78
    assert quality["aggregate"]["overall"]["native_32b_fp8"]["correct"] == 96
    provenance = json.loads((HERE / "provenance.json").read_text())
    assert provenance["result_generation"]["repeated_benchmark_code_revision"] == run["code_revision"]
    assert provenance["result_generation"]["quality_interface_commit"] == "4b3ad23"
    assert "unnormalized full-choice log likelihood" in provenance["notes"][2]
    for record in provenance["files"].values():
        path = HERE.parents[4] / record["path"]
        assert path.is_file(), path
        assert path.stat().st_size == record["bytes"], path
        assert sha256(path) == record["sha256"], path

    figures = sorted((HERE / "figures").glob("figure*.svg"))
    assert len(figures) == 3
    for path in figures:
        text = path.read_text()
        root = ET.fromstring(text)
        assert root.attrib["width"] == "900" and root.attrib["height"] == "520"
        assert 'fill="white"' in text
        assert "<title>" in text
        assert "#000000" not in text and "background:black" not in text

    report = (HERE / "RESULTS.md").read_text()
    for statement in (
        "not native-32B-authoritative",
        "0/24 runs",
        "60.94%",
        "6.25 percentage points below native 4B",
        "Mapped inference uses two GPUs versus one GPU",
    ):
        assert statement in report, statement
    print("4B confirmation package validation passed")


if __name__ == "__main__":
    main()
