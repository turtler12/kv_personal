from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvt.config.load import load_evals
from kvt.evals.benches import bench
from kvt.evals.benches.core import Record

from campaigns.qwen38_flagship_hillclimb_20261122 import math500_stage_harness as harness


def test_stage_contract_and_guard_argv_compatibility() -> None:
    assert tuple(harness.STAGES) == ("formatting", "thinking", "math_map")
    assert [arm.name for arm in harness.STAGES["formatting"]] == ["frozen_prompt_off", "final_box_off"]
    assert [arm.name for arm in harness.STAGES["math_map"]] == [
        "generic_selected", "math_selected", "native_selected"]
    args = harness.parse_args([
        "execute", "--stage", "thinking", "--plan", "plan.json",
        "--output-root", "out", "--max-items", "8", "--placement",
        "mapped-offload", "--gpu-uuid", "GPU-fixed",
    ])
    assert (args.mode, args.stage, args.placement, args.gpu_uuid) == (
        "execute", "thinking", "mapped-offload", "GPU-fixed")


def test_fixed_inputs_and_panel_lock_are_checksum_pinned(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    plan_path = repo / "campaigns/qwen38_flagship_hillclimb_20261122/math500-promotion-screen-20261124.json"
    _, ids, pins = harness.validate_inputs(plan_path, repo)
    assert len(ids) == len(set(ids)) == 32
    assert pins[str(harness.PIPELINE)] == harness.EXPECTED_HASHES[harness.PIPELINE]
    lock = harness.panel_lock(repo, tmp_path, ids)
    value = json.loads(lock.read_text())
    assert value["selection"] == {"kind": "pair_items_of", "pair": "qwen3.5-4b__qwen3.8-27b"}
    assert all(entry["n"] == 32 for entry in value["evals"].values())
    first = lock.read_bytes()
    assert harness.panel_lock(repo, tmp_path, ids) == lock
    assert lock.read_bytes() == first
    value["evals"]["promotion_math500_format@off"]["n"] = 31
    lock.write_text(json.dumps(value))
    with pytest.raises(harness.HarnessError, match="clobber"):
        harness.panel_lock(repo, tmp_path, ids)


def test_promotion_format_prompt_renders_real_locked_math_row() -> None:
    repo = Path(__file__).resolve().parents[2]
    lock = json.loads((repo / harness.CANONICAL_LOCK).read_text())
    locked = lock["evals"]["parity_math500@off"]["items"][0]
    config_root = repo / "configs"
    spec = load_evals(root=config_root).evals["promotion_math500_format@off"]
    item = bench(spec.bench)._render(
        spec.prompt,
        Record(
            id=locked["id"],
            doc=locked["doc"],
            fields={"problem": "If x + 7 = 25, find x."},
            gold="18",
        ),
    )

    assert item.doc == locked["doc"]
    assert item.context
    assert item.question == (
        "Solve the problem above. End your response with exactly one final line: "
        "Final answer: \\boxed{...}"
    )


def test_recovery_argv_uses_exact_tools_and_placement(tmp_path: Path) -> None:
    repo = Path("/repo")
    lock = tmp_path / "lock.json"
    native = harness.STAGES["formatting"][0]
    argv = harness.recovery_argv(repo, lock, native, 7, "native-1x80")
    assert argv[1:3] == ["-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery"]
    assert argv[argv.index("--chunk-max-items") + 1] == "7"
    assert "--native-cpu-offload" not in argv
    offload = harness.recovery_argv(repo, lock, native, 8, "mapped-offload")
    assert "--native-cpu-offload" in offload
    mapped = harness.recovery_argv(repo, lock, harness.STAGES["math_map"][0], 8, "mapped-offload")
    assert mapped[-3:] == ["--receiver-cpu-offload", "--mapped-source-device", "cuda:0"]


def test_write_once_is_idempotent_but_never_clobbers(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    harness.write_once(path, {"b": 2, "a": 1})
    original = path.read_bytes()
    harness.write_once(path, {"a": 1, "b": 2})
    assert path.read_bytes() == original
    with pytest.raises(harness.HarnessError, match="clobber"):
        harness.write_once(path, {"a": 9})


def test_score_and_eval_keys_are_exact() -> None:
    native = harness.STAGES["thinking"][1]
    assert native.eval_key == "native-qwen3.8-27b/hf/native/promotion_math500_format@on/eval/full"
    assert native.score_key == "score-math500/native/qwen3.8-27b/hf/native/promotion_math500_format@on/eval/full"
    mapped = harness.STAGES["math_map"][1]
    assert mapped.eval_key == (
        "eval-qwen3.5-4b__qwen3.8-27b/map:task_math500_t1024/"
        "promotion_math500_format@off/full")
    assert mapped.score_key == (
        "score-math500/eval/qwen3.5-4b__qwen3.8-27b/map:task_math500_t1024/"
        "promotion_math500_format@off/full")
