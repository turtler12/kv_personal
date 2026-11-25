from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import (
    math500_full_promotion as promotion,
)
from campaigns.qwen38_flagship_hillclimb_20261122 import (
    math500_stage_harness as screen,
)

REPO = Path(__file__).resolve().parents[2]
PLAN_PATH = REPO / "campaigns/qwen38_flagship_hillclimb_20261122/math500-promotion-screen-20261124.json"


def plan() -> dict:
    return json.loads(PLAN_PATH.read_text())


def evidence(candidate_name: str) -> dict:
    candidate = promotion.CANDIDATES[candidate_name]
    ids = [row["id"] for row in plan()["items"]]
    return {
        "format": screen.FORMAT,
        "outcome": "success",
        "stage": candidate.stage,
        "population_n": 32,
        "ids": ids,
        "ids_sha256": promotion.stable_sha(ids),
        "source_commit": screen.SOURCE_COMMIT,
        "arms": [{
            "name": candidate.evidence_arm,
            "eval_id": candidate.arm.eval_id,
            "arm": candidate.arm.arm,
            "score": {
                "scorer": "math500@v1",
                "rows": 32,
                "correct": 30,
                "accuracy": 0.9375,
                "score_path": "/local/screen.scores/math500@v1.jsonl",
                "score_sha256": "a" * 64,
            },
        }],
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_candidate_contract_covers_five_complete_whole_arms() -> None:
    assert tuple(promotion.CANDIDATES) == (
        "formatting", "thinking", "generic-map", "math-map", "native")
    assert promotion.CANDIDATES["formatting"].evidence_arm == "final_box_off"
    assert promotion.CANDIDATES["thinking"].arm.eval_id == "promotion_math500_format@on"
    assert promotion.CANDIDATES["generic-map"].arm.arm == "map:sup1k_s2_tok"
    assert promotion.CANDIDATES["math-map"].arm.arm == "map:task_math500_t1024"
    assert promotion.CANDIDATES["native"].arm.arm == "native:receiver"


@pytest.mark.parametrize("candidate_name", tuple(promotion.CANDIDATES))
def test_complete_screen_evidence_is_accepted_for_each_candidate(candidate_name: str) -> None:
    candidate = promotion.CANDIDATES[candidate_name]
    selected = promotion.validate_screen_evidence(candidate, evidence(candidate_name), plan())
    assert selected["name"] == candidate.evidence_arm
    assert selected["score"]["rows"] == 32


def test_screen_evidence_fails_closed_on_stage_population_arm_or_score_drift() -> None:
    candidate = promotion.CANDIDATES["math-map"]
    for mutate, match in (
        (lambda value: value.update(stage="thinking"), "stage or population"),
        (lambda value: value.update(population_n=31), "stage or population"),
        (lambda value: value["arms"][0].update(arm="map:sup1k_s2_tok"), "arm identity"),
        (lambda value: value["arms"][0]["score"].update(rows=31), "complete exact 32-row"),
    ):
        value = deepcopy(evidence("math-map"))
        mutate(value)
        with pytest.raises(promotion.PromotionError, match=match):
            promotion.validate_screen_evidence(candidate, value, plan())


def test_selection_requires_checksum_pinned_single_candidate(tmp_path: Path) -> None:
    evidence_path = REPO / "campaigns/qwen38_flagship_hillclimb_20261122" / f".test-evidence-{tmp_path.name}.json"
    try:
        write_json(evidence_path, evidence("native"))
        selection = {
            "format": promotion.SELECTION_FORMAT,
            "schema_version": 1,
            "selected_candidate": "native",
            "candidates": ["native"],
            "screen_evidence": {
                "path": str(evidence_path.relative_to(REPO)),
                "sha256": promotion.sha256_file(evidence_path),
            },
        }
        selection_path = tmp_path / "selection.json"
        write_json(selection_path, selection)
        candidate, resolved, _ = promotion.validate_selection(
            selection_path, promotion.sha256_file(selection_path), REPO)
        assert candidate.name == "native"
        assert resolved == evidence_path.resolve()

        selection["candidates"] = ["native", "math-map"]
        write_json(selection_path, selection)
        with pytest.raises(promotion.PromotionError, match="exactly one"):
            promotion.validate_selection(selection_path, promotion.sha256_file(selection_path), REPO)
    finally:
        evidence_path.unlink(missing_ok=True)


def test_full_lock_materializes_selected_eval_prompts_for_canonical_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = promotion.CANDIDATES["math-map"]
    canonical = json.loads((REPO / screen.CANONICAL_LOCK).read_text())
    canonical_rows = canonical["evals"]["parity_math500@off"]["items"]
    canonical_ids = [row["id"] for row in canonical_rows]
    calls = []

    def render(_repo: Path, eval_id: str, ids: list[str]) -> dict:
        calls.append((eval_id, ids))
        rows = [{"id": item_id, "prompt_sha256": f"{index:064x}",
                 "doc": f"{eval_id}:{item_id}"} for index, item_id in enumerate(ids)]
        return {"n": len(rows), "items": rows, "items_sha256": screen.stable_sha(rows)}

    monkeypatch.setattr(screen, "rendered_eval_lock", render)
    path = promotion.full_lock(REPO, tmp_path, candidate)
    value = json.loads(path.read_text())
    assert set(value["evals"]) == {candidate.arm.eval_id}
    entry = value["evals"][candidate.arm.eval_id]
    assert entry["n"] == len(entry["items"]) == 500
    assert [row["id"] for row in entry["items"]] == canonical_ids
    assert entry["items"][0]["doc"] == f"{candidate.arm.eval_id}:{canonical_ids[0]}"
    assert entry["items"] != canonical_rows
    assert entry["items_sha256"] == promotion.stable_sha(entry["items"])
    assert calls == [(candidate.arm.eval_id, canonical_ids)]
    original = path.read_bytes()
    assert promotion.full_lock(REPO, tmp_path, candidate) == path
    assert path.read_bytes() == original


def test_recovery_plan_requires_exact_500_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    def completed(value: dict) -> object:
        return type("Completed", (), {"stdout": json.dumps(value)})()

    monkeypatch.setattr(promotion, "run_checked", lambda *args: completed({
        "format": "kvt-exact-id-continuation-plan-v1", "locked": 500,
        "chunks": [], "result": "/local/result.jsonl",
    }))
    value = promotion.recovery_plan(["recover"], REPO, {})
    assert value["locked"] == 500

    monkeypatch.setattr(promotion, "run_checked", lambda *args: completed({
        "format": "kvt-exact-id-continuation-plan-v1", "locked": 32, "chunks": [],
    }))
    with pytest.raises(promotion.PromotionError, match="all 500"):
        promotion.recovery_plan(["recover"], REPO, {})


def test_run_checked_preserves_stdout_and_stderr_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed = type("Completed", (), {
        "returncode": 2,
        "stdout": "exact scorer rejected canonical rows\n",
        "stderr": "diagnostic detail\n",
    })()
    monkeypatch.setattr(promotion.subprocess, "run", lambda *args, **kwargs: completed)

    with pytest.raises(promotion.PromotionError) as captured:
        promotion.run_checked(["score", "--exact"], REPO, {})

    message = str(captured.value)
    assert "exact scorer rejected canonical rows" in message
    assert "diagnostic detail" in message


def test_execute_complete_path_emits_immutable_result_and_score_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical_result_path = tmp_path / "kvt" / "results" / "fixed.jsonl"
    result_path = canonical_result_path.with_name("fixed.shard0.jsonl")
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps({"header": {"result_key": "fixed", "shard": 0, "n_shards": 1}}) + "\n"
        + "".join(json.dumps({"id": f"item-{i}"}) + "\n" for i in range(500))
    )
    candidate = promotion.CANDIDATES["native"]
    evidence_path = tmp_path / "evidence.json"
    write_json(evidence_path, evidence("native"))
    selection_path = tmp_path / "selection.json"
    write_json(selection_path, {"selection": "mocked"})

    monkeypatch.setenv("KVT_NETWORK_FORBIDDEN", "1")
    for name in promotion.FORBIDDEN_CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(screen, "repo_root", lambda path: REPO)
    monkeypatch.setattr(screen, "validate_inputs", lambda path, repo: (plan(), tuple(
        row["id"] for row in plan()["items"]), {"fixed": "b" * 64}))
    monkeypatch.setattr(promotion, "validate_selection", lambda *args: (
        candidate, evidence_path, evidence("native")))
    monkeypatch.setattr(promotion, "recovery_plan", lambda *args: {
        "format": "kvt-exact-id-continuation-plan-v1",
        "locked": 500,
        "chunks": [],
        "result": str(canonical_result_path),
        "result_key": "fixed",
    })
    monkeypatch.setattr(screen, "rendered_eval_lock", lambda repo, eval_id, ids: {
        "n": len(ids),
        "items": [{"id": item_id, "prompt_sha256": "c" * 64,
                   "doc": f"{eval_id}:{item_id}"} for item_id in ids],
        "items_sha256": "d" * 64,
    })
    monkeypatch.setattr(screen, "recovery_argv", lambda *args: ["recover"])

    score_argv: list[str] | None = None

    def run_checked(argv: list[str], repo: Path, env: dict[str, str]) -> object:
        nonlocal score_argv
        if any("exact_score_recovery" in arg for arg in argv):
            score_argv = argv
            base_index = argv.index("--base") + 1
            assert argv[base_index] == str(canonical_result_path)
            score = canonical_result_path.with_suffix(".scores") / "math500@v1.jsonl"
            score.parent.mkdir(parents=True, exist_ok=True)
            score.write_text(
                json.dumps({"header": {"result_key": "fixed", "scorer": "math500@v1"}}) + "\n"
                + "".join(json.dumps({"id": f"item-{i}", "correct": True}) + "\n" for i in range(500))
            )
        return type("Completed", (), {"stdout": ""})()

    monkeypatch.setattr(promotion, "run_checked", run_checked)
    result = promotion.execute(
        selection_path, promotion.sha256_file(selection_path), PLAN_PATH,
        tmp_path / "output", 2, 32, "native-1x80")
    assert result["complete"] is True
    result_record = Path(result["result_provenance"])
    score_record = Path(result["score_provenance"])
    assert promotion.sha256_file(result_record) == result["result_provenance_sha256"]
    assert promotion.sha256_file(score_record) == result["score_provenance_sha256"]
    result_provenance = json.loads(result_record.read_text())
    score_provenance = json.loads(score_record.read_text())
    assert score_argv is not None
    assert result_provenance["result_path"] == str(result_path)
    assert score_provenance["score_path"] == str(
        canonical_result_path.with_suffix(".scores") / "math500@v1.jsonl")
    assert score_provenance["score_command"] == score_argv
    assert score_provenance["physical_score_rows"] == 500


def test_resolve_physical_result_rejects_missing_ambiguous_and_symlinked_alternatives(
    tmp_path: Path,
) -> None:
    canonical = tmp_path / "fixed.jsonl"
    shard0 = tmp_path / "fixed.shard0.jsonl"
    with pytest.raises(promotion.PromotionError, match="missing"):
        promotion.resolve_physical_result(canonical, "fixed")

    canonical.write_text('{"header":{"result_key":"fixed","shard":null,"n_shards":1}}\n')
    shard0.write_text('{"header":{"result_key":"fixed","shard":0,"n_shards":1}}\n')
    with pytest.raises(promotion.PromotionError, match="ambiguous"):
        promotion.resolve_physical_result(canonical, "fixed")

    canonical.unlink()
    extra = tmp_path / "fixed.shard1.jsonl"
    extra.write_text('{"header":{"result_key":"fixed","shard":1,"n_shards":2}}\n')
    with pytest.raises(promotion.PromotionError, match="ambiguous"):
        promotion.resolve_physical_result(canonical, "fixed")

    extra.unlink()
    canonical.symlink_to(shard0)
    with pytest.raises(promotion.PromotionError, match="unsafe"):
        promotion.resolve_physical_result(canonical, "fixed")


def test_execute_rejects_canonical_result_path_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = promotion.CANDIDATES["native"]
    evidence_path = tmp_path / "evidence.json"
    write_json(evidence_path, evidence("native"))
    selection_path = tmp_path / "selection.json"
    write_json(selection_path, {"selection": "mocked"})
    plans = iter((
        {"format": "kvt-exact-id-continuation-plan-v1", "locked": 500,
         "chunks": [{"ids": ["item-0"]}], "result": str(tmp_path / "first.jsonl")},
        {"format": "kvt-exact-id-continuation-plan-v1", "locked": 500,
         "chunks": [], "result": str(tmp_path / "drifted.jsonl")},
    ))

    monkeypatch.setenv("KVT_NETWORK_FORBIDDEN", "1")
    for name in promotion.FORBIDDEN_CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(screen, "repo_root", lambda path: REPO)
    monkeypatch.setattr(screen, "validate_inputs", lambda path, repo: (plan(), tuple(
        row["id"] for row in plan()["items"]), {"fixed": "b" * 64}))
    monkeypatch.setattr(promotion, "validate_selection", lambda *args: (
        candidate, evidence_path, evidence("native")))
    monkeypatch.setattr(promotion, "recovery_plan", lambda *args: next(plans))
    monkeypatch.setattr(screen, "rendered_eval_lock", lambda repo, eval_id, ids: {
        "n": len(ids),
        "items": [{"id": item_id, "prompt_sha256": "c" * 64,
                   "doc": f"{eval_id}:{item_id}"} for item_id in ids],
        "items_sha256": "d" * 64,
    })
    monkeypatch.setattr(screen, "recovery_argv", lambda *args: ["recover"])
    monkeypatch.setattr(promotion, "run_checked", lambda *args: type(
        "Completed", (), {"stdout": ""})())

    with pytest.raises(promotion.PromotionError, match="path drifted"):
        promotion.execute(selection_path, promotion.sha256_file(selection_path), PLAN_PATH,
                          tmp_path / "output", 1, 32, "native-1x80")


def test_write_once_is_content_idempotent_and_immutable(tmp_path: Path) -> None:
    path = tmp_path / "provenance.json"
    promotion.write_once(path, {"b": 2, "a": 1})
    original = path.read_bytes()
    promotion.write_once(path, {"a": 1, "b": 2})
    assert path.read_bytes() == original
    with pytest.raises(promotion.PromotionError, match="clobber"):
        promotion.write_once(path, {"a": 9})


def test_rowlog_count_rejects_missing_header_and_counts_physical_rows(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"header":{"result_key":"fixed","shard":null,"n_shards":1}}\n'
        '{"id":"a"}\n{"id":"b"}\n')
    assert promotion.rowlog_count(path) == 2
    path.write_text('{"id":"not-a-header"}\n')
    with pytest.raises(promotion.PromotionError, match="header"):
        promotion.rowlog_count(path)
