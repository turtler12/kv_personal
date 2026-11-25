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


def test_scoring_lock_reorders_same_32_rows_as_pipeline_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eval_id = "promotion_math500_format@off"
    pipeline_ids = [f"item-{index:03d}" for index in range(500)]
    selected_ids = list(reversed(pipeline_ids[::15][:32]))
    panel_rows = [
        {"id": item_id, "prompt_sha256": hashlib.sha256(item_id.encode()).hexdigest(),
         "doc": f"doc:{item_id}"}
        for item_id in selected_ids
    ]
    panel = {
        "schema_version": 2,
        "selection": {"kind": "pair_items_of", "pair": harness.MODEL_PINS["pair"]},
        "evals": {eval_id: {
            "n": 32, "items": panel_rows, "items_sha256": harness.stable_sha(panel_rows),
        }},
    }
    panel_path = tmp_path / "control" / "math500-panel-lock.json"
    harness.write_once(panel_path, panel)
    spec = SimpleNamespace(id=eval_id)
    context = SimpleNamespace(evals=SimpleNamespace(evals={eval_id: spec}))
    monkeypatch.setattr(harness, "load_context", lambda _path: context)
    monkeypatch.setattr(
        harness, "eval_items_of",
        lambda _ctx, selected, which: [SimpleNamespace(id=item_id) for item_id in pipeline_ids],
    )

    path = harness.scoring_lock(Path("/repo"), tmp_path, panel_path)
    value = json.loads(path.read_text())
    scoring_rows = value["evals"][eval_id]["items"]
    expected_ids = [item_id for item_id in pipeline_ids if item_id in set(selected_ids)]
    assert [row["id"] for row in scoring_rows] == expected_ids
    assert {row["id"] for row in scoring_rows} == set(selected_ids)
    assert {row["id"]: row for row in scoring_rows} == {row["id"]: row for row in panel_rows}
    assert value["evals"][eval_id]["items_sha256"] == harness.stable_sha(scoring_rows)
    assert value["source_panel_lock_sha256"] == harness.sha256_file(panel_path)
    assert harness.scoring_lock(Path("/repo"), tmp_path, panel_path) == path


def test_scoring_lock_fails_closed_when_panel_id_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"id": f"item-{index}", "prompt_sha256": "a" * 64, "doc": str(index)}
        for index in range(31)
    ] + [{"id": "absent", "prompt_sha256": "b" * 64, "doc": "absent"}]
    eval_id = "promotion_math500_format@off"
    panel_path = tmp_path / "panel.json"
    harness.write_once(panel_path, {
        "schema_version": 2, "selection": {},
        "evals": {eval_id: {"n": 32, "items": rows, "items_sha256": harness.stable_sha(rows)}},
    })
    context = SimpleNamespace(evals=SimpleNamespace(evals={eval_id: SimpleNamespace(id=eval_id)}))
    monkeypatch.setattr(harness, "load_context", lambda _path: context)
    monkeypatch.setattr(
        harness, "eval_items_of",
        lambda *_args: [SimpleNamespace(id=f"item-{index}") for index in range(500)],
    )
    with pytest.raises(harness.HarnessError, match="exact subset"):
        harness.scoring_lock(Path("/repo"), tmp_path, panel_path)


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


def test_recovery_argv_uses_exact_tools_and_candidate_placement(tmp_path: Path) -> None:
    repo = Path("/repo")
    lock = tmp_path / "lock.json"
    native = harness.STAGES["formatting"][0]
    argv = harness.recovery_argv(repo, lock, native, 7, "native-1x80")
    assert argv[1:3] == ["-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery"]
    assert argv[argv.index("--chunk-max-items") + 1] == "7"
    assert "--native-cpu-offload" not in argv
    offload = harness.recovery_argv(repo, lock, native, 8, "mapped-offload")
    assert offload[-1:] == ["--native-cpu-offload"]

    for mapped_arm in harness.STAGES["math_map"][:2]:
        full_gpu = harness.recovery_argv(repo, lock, mapped_arm, 8, "native-1x80")
        assert full_gpu[-4:] == [
            "--receiver-devices", "cuda:0", "--mapped-source-device", "cuda:0"]
        offloaded = harness.recovery_argv(repo, lock, mapped_arm, 8, "mapped-offload")
        assert offloaded[-3:] == [
            "--receiver-cpu-offload", "--mapped-source-device", "cuda:0"]


def test_recovery_argv_fails_closed_on_unknown_arm_or_placement(tmp_path: Path) -> None:
    repo = Path("/repo")
    lock = tmp_path / "lock.json"
    mapped = harness.STAGES["math_map"][0]
    with pytest.raises(harness.HarnessError, match="unsupported recovery placement"):
        harness.recovery_argv(repo, lock, mapped, 8, "implicit-default")
    unknown = harness.Arm("unknown", "promotion_math500_format@off", "other:receiver")
    with pytest.raises(harness.HarnessError, match="unsupported recovery arm placement kind"):
        harness.recovery_argv(repo, lock, unknown, 8, "native-1x80")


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


def test_execute_routes_panel_lock_to_recovery_and_scoring_lock_to_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    output = tmp_path / "output"
    plan_path = repo / "campaigns/qwen38_flagship_hillclimb_20261122/plan.json"
    panel = output / "control" / "math500-panel-lock.json"
    scoring = output / "control" / "math500-scoring-lock.json"
    panel.parent.mkdir(parents=True)
    panel.write_text("panel")
    scoring.write_text("scoring")
    ids = tuple(f"item-{index}" for index in range(32))
    monkeypatch.setenv("KVT_NETWORK_FORBIDDEN", "1")
    monkeypatch.setattr(harness, "repo_root", lambda _path: repo)
    monkeypatch.setattr(
        harness, "validate_inputs",
        lambda _path, _repo: ({"prompt_provenance": {}, "scorer_provenance": {}}, ids, {}),
    )
    monkeypatch.setattr(harness, "panel_lock", lambda _repo, _output, _ids: panel)
    monkeypatch.setattr(harness, "scoring_lock", lambda _repo, _output, lock: scoring if lock == panel else None)
    recovery_locks: list[Path] = []
    score_locks: list[Path] = []

    def recovery(_repo, lock, arm, _max_items, _placement):
        recovery_locks.append(lock)
        return [arm.name]

    monkeypatch.setattr(harness, "recovery_argv", recovery)
    monkeypatch.setattr(
        harness, "dry_plan",
        lambda argv, **_kwargs: {
            "format": "kvt-exact-id-continuation-plan-v1", "chunks": [], "planned": 0,
            "result": str(output / f"{argv[0]}.jsonl"), "result_key": argv[0],
        },
    )
    monkeypatch.setattr(
        harness, "score_evidence",
        lambda _repo, lock, _arm, _base, _env: score_locks.append(lock) or {"rows": 32},
    )

    result = harness.execute("execute", "formatting", plan_path, output, 8, "native-1x80", None)

    assert recovery_locks == [panel, panel]
    assert score_locks == [scoring, scoring]
    assert result["panel_lock_sha256"] == harness.sha256_file(panel)
    assert result["scoring_lock_sha256"] == harness.sha256_file(scoring)
