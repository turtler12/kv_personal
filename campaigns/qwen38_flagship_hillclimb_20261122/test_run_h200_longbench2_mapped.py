from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import run_h200_longbench2_mapped as tool
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import ExecutorError

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"
MANIFEST = ROOT / "h200_longbench2_mapped_manifest_20261124.json"


def test_shipped_manifest_pins_exact_245_ordered_longbench2_ids() -> None:
    manifest = json.loads(MANIFEST.read_text())
    plan = json.loads(PLAN.read_text())
    assert tool.validate_manifest(manifest, plan) == (1, 2)
    assert manifest["total_id_count"] == 245
    assert [target["id_count"] for target in manifest["targets"]] == [96, 149]


def test_manifest_rejects_identity_and_ordered_id_drift() -> None:
    manifest = json.loads(MANIFEST.read_text())
    plan = json.loads(PLAN.read_text())
    changed = deepcopy(manifest)
    changed["targets"][0]["result_key"] = "wrong"
    with pytest.raises(ExecutorError, match="identity mismatch"):
        tool.validate_manifest(changed, plan)
    changed = deepcopy(plan)
    changed["cells"][1]["units"] = list(reversed(changed["cells"][1]["units"]))
    with pytest.raises(ExecutorError, match="ordered-ID checksum"):
        tool.validate_manifest(manifest, changed)


def test_next_batch_is_bounded_single_cell_and_resumable() -> None:
    units = [
        tool.Unit(1, 0, "a", "first", 1),
        tool.Unit(1, 1, "b", "first", 1),
        tool.Unit(2, 0, "c", "first", 1),
    ]
    assert [unit.item_id for unit in tool.next_batch(units, 1)] == ["a"]
    assert [unit.item_id for unit in tool.next_batch(units[1:], 8)] == ["b"]
    with pytest.raises(ExecutorError, match="between 1 and 32"):
        tool.next_batch(units, 33)


def test_status_path_does_not_require_gpu_or_protected_checks() -> None:
    args = tool._parse_args([
        "status", "--expected-manifest-sha256", "0" * 64,
        "--plan", str(PLAN), "--item-lock", "lock.json",
        "--blocked-manifest", "blocked.json", "--preserved-native-root", "native",
        "--preservation-record", "record.json", "--kvt-root", "kvt",
    ])
    assert args.action == "status"
    assert args.authorized_gpu is None
    assert args.protected_check_json == []


def test_probe_and_execute_require_explicit_host_guards() -> None:
    common = [
        "--expected-manifest-sha256", "0" * 64, "--plan", str(PLAN),
        "--item-lock", "lock.json", "--blocked-manifest", "blocked.json",
        "--preserved-native-root", "native", "--preservation-record", "record.json",
        "--kvt-root", "kvt",
    ]
    with pytest.raises(SystemExit):
        tool._parse_args(["probe", *common])
    parsed = tool._parse_args([
        "execute", *common, "--authorized-gpu", "0", "--protected-check-json", '["true"]',
    ])
    assert parsed.action == "execute"
