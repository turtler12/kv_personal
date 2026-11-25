from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import math500_stage_harness as harness
from kvt.config.load import load_evals
from kvt.evals.benches import bench
from kvt.evals.benches.core import Record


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


def test_prompt_digest_matches_exact_recovery_semantics() -> None:
    item = SimpleNamespace(
        context="π context",
        question="question",
        options=("a", "b"),
        history=(SimpleNamespace(role="user", content="hello"),),
    )
    canonical = {
        "context": item.context,
        "question": item.question,
        "options": list(item.options),
        "history": [{"role": "user", "content": "hello"}],
    }
    encoded = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    assert harness.prompt_digest(item) == hashlib.sha256(encoded).hexdigest()


def test_rendered_eval_lock_uses_exact_eval_prompt_docs_and_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = ("second", "first")
    spec = SimpleNamespace(id="chosen@eval")
    context = SimpleNamespace(evals=SimpleNamespace(evals={spec.id: spec}))
    monkeypatch.setattr(harness, "load_context", lambda _path: context)

    def rendered(_ctx, selected, which):
        assert selected is spec
        assert which == "eval"
        return [
            SimpleNamespace(id=item_id, doc=f"{spec.id}:{item_id}", context=item_id,
                            question=spec.id, options=(), history=())
            for item_id in reversed(ids)
        ]

    monkeypatch.setattr(harness, "eval_items_of", rendered)
    entry = harness.rendered_eval_lock(Path("/repo"), spec.id, ids)
    assert entry["n"] == 2
    assert [row["id"] for row in entry["items"]] == list(ids)
    assert [row["doc"] for row in entry["items"]] == [
        "chosen@eval:second", "chosen@eval:first"]
    assert entry["items_sha256"] == harness.stable_sha(entry["items"])


def test_fixed_inputs_and_panel_lock_are_checksum_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Path(__file__).resolve().parents[2]
    plan_path = repo / "campaigns/qwen38_flagship_hillclimb_20261122/math500-promotion-screen-20261124.json"
    _, ids, pins = harness.validate_inputs(plan_path, repo)
    assert len(ids) == len(set(ids)) == 32
    assert pins[str(harness.PIPELINE)] == harness.EXPECTED_HASHES[harness.PIPELINE]
    eval_ids = sorted({arm.eval_id for arms in harness.STAGES.values() for arm in arms})
    specs = {eval_id: SimpleNamespace(id=eval_id) for eval_id in eval_ids}
    context = SimpleNamespace(evals=SimpleNamespace(evals=specs))
    monkeypatch.setattr(harness, "load_context", lambda _path: context)

    def rendered(_ctx, spec, which):
        assert which == "eval"
        question = "frozen" if "frozen" in spec.id else "format"
        return [SimpleNamespace(id=item_id, doc=f"document:{item_id}", context=f"problem:{item_id}",
                                question=question, options=(), history=()) for item_id in ids]

    monkeypatch.setattr(harness, "eval_items_of", rendered)
    lock = harness.panel_lock(repo, tmp_path, ids)
    value = json.loads(lock.read_text())
    assert value["selection"] == {"kind": "pair_items_of", "pair": "qwen3.5-4b__qwen3.8-27b"}
    assert all(entry["n"] == 32 for entry in value["evals"].values())
    assert all([row["id"] for row in entry["items"]] == list(ids) for entry in value["evals"].values())
    locked_digests: dict[str, dict[str, str]] = {}
    for eval_id, entry in value["evals"].items():
        rendered_by_id = {item.id: item for item in rendered(context, specs[eval_id], "eval")}
        assert entry["items"] == [
            {"id": item_id, "prompt_sha256": harness.prompt_digest(rendered_by_id[item_id]),
             "doc": rendered_by_id[item_id].doc}
            for item_id in ids
        ]
        locked_ids = tuple(row["id"] for row in entry["items"])
        digests = {row["id"]: row["prompt_sha256"] for row in entry["items"]}
        assert locked_ids == ids
        assert len(digests) == entry["n"] == 32
        assert all(len(digest) == 64 for digest in digests.values())
        locked_digests[eval_id] = digests
    frozen = locked_digests["promotion_math500_frozen@off"]
    format_off = locked_digests["promotion_math500_format@off"]
    format_on = locked_digests["promotion_math500_format@on"]
    assert frozen != format_off
    assert format_off == format_on
    assert value["evals"]["promotion_math500_frozen@off"]["items"] is not value["evals"][
        "promotion_math500_format@off"
    ]["items"]
    assert value["evals"]["promotion_math500_format@off"]["items"] is not value["evals"][
        "promotion_math500_format@on"
    ]["items"]
    first = lock.read_bytes()
    assert harness.panel_lock(repo, tmp_path, ids) == lock
    assert lock.read_bytes() == first
    value["evals"]["promotion_math500_format@off"]["n"] = 31
    lock.write_text(json.dumps(value))
    with pytest.raises(harness.HarnessError, match="clobber"):
        harness.panel_lock(repo, tmp_path, ids)


def test_panel_lock_rejects_noncanonical_population(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    with pytest.raises(harness.HarnessError, match="32 unique ordered IDs"):
        harness.panel_lock(repo, tmp_path, ["duplicate"] * 32)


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
