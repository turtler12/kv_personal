from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import assemble_runpod_recovery, merge_overlay_specs
from campaigns.qwen38_flagship_hillclimb_20261122 import post_tp2_conductor as tool
from campaigns.qwen38_flagship_hillclimb_20261122.prepare_high_context_scoring import (
    CELLS,
    _result_relative,
)


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _header(eval_id: str, arm: str, result_key: str) -> dict[str, object]:
    header: dict[str, object] = {"format": "kvt-result-v1", "eval_id": eval_id,
                                 "arm_label": arm if arm != "native:receiver" else "native:qwen3.8-27b",
                                 "result_key": result_key}
    if arm == "native:receiver":
        header["arm"] = {"kind": "native", "model": {"hf_id": "Qwen/Qwen3.8-27B"}}
    return header


def _lock(path: Path) -> Path:
    path.write_text(json.dumps({
        "schema_version": 2,
        "selection": {"kind": "pair_items_of", "pipeline": "pipeline.toml", "pair": "flagship"},
        "evals": {
            "parity_mrcr200@off": {"n": 3, "items": [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}]},
            "parity_longbench2_200@off": {"n": 3, "items": [{"id": "l1"}, {"id": "l2"}, {"id": "l3"}]},
        },
    }))
    return path


def _inputs(tmp_path: Path) -> dict[str, Path]:
    recovery = {name: tmp_path / f"recovery-{name.lower()}" for name in "ABC"}
    tp2_base = tmp_path / "tp2-base"
    tp1 = tmp_path / "tp1-shards"
    tp2_shards = tmp_path / "tp2-shards"
    high = {(eval_id, arm): result_key for eval_id, arm, result_key, _scorer, _lane in CELLS}
    for index, (root_name, eval_id, arm) in enumerate(assemble_runpod_recovery.owned_cells()):
        result_key = high.get((eval_id, arm), f"{index + 1:016x}")
        relative = _result_relative(eval_id, arm, result_key)
        base = recovery[root_name] / relative
        base.parent.mkdir(parents=True, exist_ok=True)
        item_prefix = "m" if eval_id.startswith("parity_mrcr") else "l"
        base.write_bytes(
            _line({"header": _header(eval_id, arm, result_key)})
            + _line({"rid": f"base-{index}", "id": f"{item_prefix}1", "pass": "first"})
        )
        shard = base.with_name(f"{result_key}.shard2.jsonl")
        shard.write_bytes(_line({"header": {**_header(eval_id, arm, result_key), "shard": 2}})
                          + _line({"rid": f"legacy-{index}", "id": f"{item_prefix}2", "pass": "first"}))
        score = base.parent / f"{result_key}.scores" / "exact@v1.jsonl"
        score.parent.mkdir()
        score.write_bytes(_line({"header": {"format": "kvt-scores-v1", "result_key": result_key}}))
        if (eval_id, arm) in high:
            replacement = tp2_base / relative
            replacement.parent.mkdir(parents=True, exist_ok=True)
            replacement.write_bytes(_line({"header": _header(eval_id, arm, result_key)}))
            tp1_shard = (tp1 / relative).with_name(f"{result_key}.shard1.jsonl")
            tp1_shard.parent.mkdir(parents=True, exist_ok=True)
            tp1_shard.write_bytes(_line({"header": {**_header(eval_id, arm, result_key), "shard": 1}})
                                  + _line({"rid": f"tp1-{index}", "id": f"{item_prefix}2", "pass": "first"}))
            tp2_shard = (tp2_shards / relative).with_name(f"{result_key}.shard0.jsonl")
            tp2_shard.parent.mkdir(parents=True, exist_ok=True)
            tp2_shard.write_bytes(_line({"header": {**_header(eval_id, arm, result_key), "shard": 0}})
                                  + _line({"rid": f"tp2-{index}", "id": f"{item_prefix}3", "pass": "first"}))

    lambda_root = tmp_path / "lambda"
    aux_root = tmp_path / "runpod-aux"
    for root in (lambda_root, aux_root):
        (root / "results").mkdir(parents=True)
        (root / "results" / "preserved.txt").write_text("preserved\n")

    preliminary = tmp_path / "preliminary.json"
    preliminary.write_text(json.dumps({
        "format": merge_overlay_specs.FORMAT,
        "cells": [
            {
                "provider": "runpod",
                "mode": "exact",
                "eval_id": eval_id,
                "arm": arm,
                "root": f"/immutable/preliminary/{index:02d}",
                "result_key": f"{index + 1:016x}",
            }
            for index, (eval_id, arm) in enumerate(merge_overlay_specs.PRELIMINARY_IDENTITIES)
        ],
    }))
    return {
        "item_lock": _lock(tmp_path / "item-lock.json"),
        "lambda_root": lambda_root,
        "runpod_aux_root": aux_root,
        "recovery_a": recovery["A"],
        "recovery_b": recovery["B"],
        "recovery_c": recovery["C"],
        "tp2_base_root": tp2_base,
        "tp1_root": tp1,
        "tp2_shard_root": tp2_shards,
        "preliminary_exact_spec": preliminary,
    }


def test_prepares_preservation_assembly_merge_scoring_and_exact_audit(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    workspace = tmp_path / "prepared"
    destination = tmp_path / "final-runpod"

    report = tool.prepare(**inputs, workspace=workspace, destination=destination)

    assert report["status"] == "prepared"
    assert report["remote_actions"] == 0
    assert report["published"] is False
    assert report["runpod_owned_cells"] == 19
    assert report["replaced_high_context_cells"] == 6
    assert report["high_context_cells"] == 6
    assert report["merged_overlay_cells"] == 16
    assert not destination.exists()

    preservation = json.loads((workspace / "preservation.json").read_text())
    assert set(preservation["inputs"]) == set(tool.INPUT_LABELS)
    assert all(entry["file_count"] > 0 for entry in preservation["inputs"].values())
    merged = json.loads((workspace / "merged-overlay-spec.json").read_text())
    assert [cell["mode"] for cell in merged["cells"]] == ["exact"] * 10 + ["shard"] * 6

    script = (workspace / "run-reviewed-post-tp2.sh").read_text()
    assert script.count("exact_score_recovery") == 6
    assert script.count("overlay_provider_results") == 1
    assert script.count("audit_provider_results") == 1
    assert "--runpod-root" in script and str(destination.resolve()) in script
    assert "ssh " not in script
    assert "curl " not in script
    assert "--execute" not in script

    checksums = (workspace / "prepared.sha256").read_text().splitlines()
    assert any(line.endswith("  conductor.json") for line in checksums)
    assert any(line.endswith("  merged-overlay-spec.json") for line in checksums)
    before = hashlib.sha256((workspace / "preservation.json").read_bytes()).hexdigest()
    assert before in {line.split()[0] for line in checksums}

    lane_manifests = [
        json.loads((workspace / f"recovery-{lane}" / "high-context-lane-manifest.json").read_text())
        for lane in "abc"
    ]
    cells = [cell for manifest in lane_manifests for cell in manifest["cells"]]
    assert all({source["source"] for source in cell["sources"]} == {"tp1", "tp2"} for cell in cells)
    merged_rows = []
    for lane in "abc":
        for shard in (workspace / f"recovery-{lane}" / "results").rglob("*.shard0.jsonl"):
            merged_rows.extend(json.loads(line) for line in shard.read_text().splitlines()[1:])
    assert sum(str(row["rid"]).startswith("tp1-") for row in merged_rows) == 6
    assert sum(str(row["rid"]).startswith("tp2-") for row in merged_rows) == 6
    assert not any(str(row["rid"]).startswith("legacy-") for row in merged_rows)


def _tree_inventory(root: Path) -> dict[str, tuple[int, str]]:
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def test_inventory_is_deterministic_and_source_roots_remain_unchanged(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    before = {
        label: _tree_inventory(path) if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
        for label, path in inputs.items()
    }

    first = tmp_path / "prepared-first"
    second = tmp_path / "prepared-second"
    tool.prepare(**inputs, workspace=first, destination=tmp_path / "final-first")
    tool.prepare(**inputs, workspace=second, destination=tmp_path / "final-second")

    first_inventory = json.loads((first / "preservation.json").read_text())
    second_inventory = json.loads((second / "preservation.json").read_text())
    assert first_inventory == second_inventory
    assert list(first_inventory["inputs"]) == sorted(tool.INPUT_LABELS)
    assert all(
        entry["files"] == sorted(entry["files"], key=lambda item: item["path"])
        for entry in first_inventory["inputs"].values()
    )
    after = {
        label: _tree_inventory(path) if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
        for label, path in inputs.items()
    }
    assert after == before


@pytest.mark.parametrize("mutation,match", [
    ("bad_overlay", "invalid result key"),
    ("symlink", "refusing symlink"),
    ("extra_tp2_shard", "exactly the six canonical shard0"),
    ("duplicate_tp1_input", "all inputs, workspace, and final destination must be distinct"),
    ("existing_destination", "final destination must not exist"),
])
def test_fails_closed_without_partial_workspace_or_destination(
    tmp_path: Path, mutation: str, match: str
) -> None:
    inputs = _inputs(tmp_path)
    workspace = tmp_path / "prepared"
    destination = tmp_path / "final-runpod"
    if mutation == "bad_overlay":
        payload = json.loads(inputs["preliminary_exact_spec"].read_text())
        payload["cells"][0]["result_key"] = "bad"
        inputs["preliminary_exact_spec"].write_text(json.dumps(payload))
    elif mutation == "symlink":
        (inputs["tp2_shard_root"] / "results" / "link").symlink_to(inputs["item_lock"])
    elif mutation == "extra_tp2_shard":
        (inputs["tp2_shard_root"] / "results" / "extra.jsonl").write_bytes(
            _line({"header": {"format": "kvt-result-v1", "result_key": "extra"}})
        )
    elif mutation == "duplicate_tp1_input":
        inputs["tp1_root"] = inputs["tp2_shard_root"]
    else:
        destination.mkdir()

    with pytest.raises((tool.ConductorError, tool.build_stripped_runpod_root.StrippedRootError,
                        merge_overlay_specs.MergeError), match=match):
        tool.prepare(**inputs, workspace=workspace, destination=destination)

    assert not workspace.exists()
    if mutation != "existing_destination":
        assert not destination.exists()


def test_cli_reports_error_and_preserves_existing_workspace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inputs = _inputs(tmp_path)
    workspace = tmp_path / "prepared"
    workspace.mkdir()
    marker = workspace / "keep.txt"
    marker.write_text("keep")
    argv = []
    for name, path in inputs.items():
        argv.extend(["--" + name.replace("_", "-"), str(path)])
    argv.extend(["--workspace", str(workspace), "--destination", str(tmp_path / "final")])

    assert tool.main(argv) == 2
    assert "workspace must not exist" in capsys.readouterr().out
    assert marker.read_text() == "keep"
