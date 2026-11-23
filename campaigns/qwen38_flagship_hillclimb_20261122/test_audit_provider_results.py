from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import audit_provider_results as tool
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import requested_cells
from kvt.config.load import load_evals
from kvt.scoring.base import score_file_name
from kvt.scoring.common import text_sha


def _line(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def _result_row(item_id: str, *, pass_: str = "first", finish: str = "stop") -> dict[str, object]:
    text = f"answer-{item_id}"
    return {
        "rid": f"{item_id}|{pass_}", "id": item_id, "doc": item_id, "arm": "test", "pass": pass_,
        "pred": None, "gold": None, "correct": None, "score": None, "finish": finish, "looped": False,
        "think_closed": False, "think_tokens": 0, "gen_tokens": 1, "prompt_tokens": 1, "context_tokens": 0,
        "max_new": 8, "text": text, "gen_ids": None, "option_nll": None, "option_mass": None,
        "sampler": None,
    }


def _write_cell(
    root: Path, eval_id: str, arm: str, ids: tuple[str, ...], scorer_name: str | None
) -> tuple[Path, Path | None]:
    result_key = f"result-{eval_id}-{arm}".replace(":", "-").replace("@", "-")
    base = root / "results" / eval_id.replace("@", "-") / f"{arm.replace(':', '-')}.jsonl"
    base.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {
        "format": "kvt-result-v1", "eval_id": eval_id, "result_key": result_key,
        "arm_label": arm if arm != "native:receiver" else "native:qwen3.8-27b",
    }
    if arm == "native:receiver":
        header["arm"] = {"kind": "native", "model": {"hf_id": "Qwen/Qwen3.8-27B"}}
    rows = [_result_row(item_id) for item_id in ids]
    if scorer_name is None:
        for row in rows:
            row["correct"] = True
            row["score"] = 1.0
    base.write_text(_line({"header": header}) + "".join(_line(row) for row in rows))

    if scorer_name is None:
        return base, None
    scorer = score_file_name(scorer_name)
    score = base.parent / f"{base.stem}.scores" / f"{scorer}.jsonl"
    score.parent.mkdir()
    score_rows = [
        {
            "rid": f"{row['id']}|{row['pass']}|{text_sha(str(row['text']))}",
            "id": row["id"], "pass": row["pass"], "text_sha": text_sha(str(row["text"])),
            "scorer": scorer, "harness_lock": None, "correct": True, "score": 1.0, "detail": {},
        }
        for row in rows
    ]
    score.write_text(
        _line({"header": {"format": "kvt-scores-v1", "result_key": result_key, "scorer": scorer}})
        + "".join(_line(row) for row in score_rows)
    )
    return base, score


def _fixture(tmp_path: Path) -> tuple[dict[str, Path], Path, dict[tuple[str, str], tuple[Path, Path | None]]]:
    roots = {name: tmp_path / name for name in ("lambda", "runpod_aux", "runpod")}
    eval_ids = sorted({cell.eval_id for cell in requested_cells()})
    specs = load_evals().evals
    ids = {eval_id: (f"{eval_id}-a", f"{eval_id}-b") for eval_id in eval_ids}
    files = {
        (cell.eval_id, cell.arm): _write_cell(
            roots[cell.provider], cell.eval_id, cell.arm, ids[cell.eval_id], specs[cell.eval_id].scorer
        )
        for cell in requested_cells()
    }
    lock = tmp_path / "item-lock.json"
    lock.write_text(json.dumps({
        "schema_version": 2,
        "selection": {"kind": "pair_items_of", "pipeline": "pipeline.toml", "pair": "flagship"},
        "evals": {
            eval_id: {"n": len(item_ids), "items": [{"id": item_id} for item_id in item_ids]}
            for eval_id, item_ids in ids.items()
        },
    }))
    return roots, lock, files


def _audit(roots: dict[str, Path], lock: Path) -> dict[str, object]:
    return tool.audit(
        lambda_root=roots["lambda"], runpod_aux_root=roots["runpod_aux"],
        runpod_root=roots["runpod"], item_lock=lock,
    )


def test_audits_all_52_cells_deterministically(tmp_path: Path) -> None:
    roots, lock, _ = _fixture(tmp_path)

    first = _audit(roots, lock)
    second = _audit(roots, lock)

    assert first == second
    assert first["status"] == "ok"
    assert first["cell_count"] == 52
    assert first["provider_counts"] == {"lambda": 11, "runpod": 19, "runpod_aux": 22}
    assert first["finished_ids"] == first["scores"] == 104
    assert all(cell["status"] == "ok" for cell in first["cells"])


@pytest.mark.parametrize("schema,selection", [(1, "pair_items_of"), (2, "legacy")])
def test_rejects_non_executable_lock(tmp_path: Path, schema: int, selection: str) -> None:
    roots, lock, _ = _fixture(tmp_path)
    payload = json.loads(lock.read_text())
    payload["schema_version"] = schema
    payload["selection"]["kind"] = selection
    lock.write_text(json.dumps(payload))

    with pytest.raises(tool.AuditError, match="schema-v2|pair_items_of"):
        _audit(roots, lock)


def test_accepts_completed_retry_with_historical_first_pass_score(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    base, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    lines = base.read_text().splitlines()
    first = json.loads(lines[1])
    first["finish"] = "length"
    retry = dict(first)
    retry.update({
        "rid": f"{first['id']}|retry", "pass": "retry", "finish": "stop",
        "text": f"retry-answer-{first['id']}",
    })
    base.write_text(lines[0] + "\n" + _line(first) + _line(retry) + lines[2] + "\n")

    score_lines = score.read_text().splitlines()
    retry_score = json.loads(score_lines[1])
    retry_score.update({
        "rid": f"{retry['id']}|retry|{text_sha(str(retry['text']))}",
        "pass": "retry", "text_sha": text_sha(str(retry["text"])),
    })
    score.write_text(
        score_lines[0] + "\n" + score_lines[1] + "\n" + _line(retry_score) + score_lines[2] + "\n"
    )

    report = _audit(roots, lock)
    assert report["status"] == "ok"
    assert report["finished_ids"] == 104
    assert report["scores"] == 105


@pytest.mark.parametrize("mutation", ["unknown_id", "wrong_pass", "wrong_hash", "dangling_retry"])
def test_rejects_score_rows_not_matching_accepted_result_rows(tmp_path: Path, mutation: str) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    _, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    lines = score.read_text().splitlines()
    extra = json.loads(lines[1])
    if mutation == "unknown_id":
        extra.update({"id": "unknown", "rid": f"unknown|first|{extra['text_sha']}"})
    elif mutation == "wrong_pass":
        extra.update({"pass": "other", "rid": f"{extra['id']}|other|{extra['text_sha']}"})
    elif mutation == "wrong_hash":
        extra.update({"text_sha": "bad", "rid": f"{extra['id']}|first|bad"})
    else:
        extra.update({"pass": "retry", "rid": f"{extra['id']}|retry|{extra['text_sha']}"})
    score.write_text("\n".join(lines) + "\n" + _line(extra))

    with pytest.raises(tool.AuditError, match="score completeness mismatch"):
        _audit(roots, lock)


def test_rejects_score_row_with_identity_fields_disagreeing_with_key(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    _, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    lines = score.read_text().splitlines()
    row = json.loads(lines[1])
    row["pass"] = "retry"
    score.write_text(lines[0] + "\n" + _line(row) + lines[2] + "\n")

    with pytest.raises(tool.AuditError, match="wrong result identity"):
        _audit(roots, lock)


def test_rejects_unselected_retry_result_and_score_rows(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    base, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    result_lines = base.read_text().splitlines()
    first = json.loads(result_lines[1])
    retry = dict(first)
    retry.update({"rid": f"{first['id']}|retry", "pass": "retry", "text": "unselected-retry"})
    base.write_text(result_lines[0] + "\n" + result_lines[1] + "\n" + _line(retry) + result_lines[2] + "\n")

    score_lines = score.read_text().splitlines()
    retry_score = json.loads(score_lines[1])
    retry_score.update({
        "rid": f"{retry['id']}|retry|{text_sha(str(retry['text']))}",
        "pass": "retry",
        "text_sha": text_sha(str(retry["text"])),
    })
    score.write_text("\n".join(score_lines) + "\n" + _line(retry_score))

    with pytest.raises(tool.AuditError, match="extra_rows"):
        _audit(roots, lock)


def test_rejects_pending_retry_first_pass(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    base, _ = files[(cell.eval_id, cell.arm)]
    lines = base.read_text().splitlines()
    row = json.loads(lines[1])
    row["finish"] = "length"
    base.write_text(lines[0] + "\n" + _line(row) + lines[2] + "\n")

    with pytest.raises(tool.AuditError, match="still require retry"):
        _audit(roots, lock)


@pytest.mark.parametrize("mutation,match", [("missing", "score completeness"), ("nan", "non-finite")])
def test_rejects_incomplete_or_nonfinite_scores(tmp_path: Path, mutation: str, match: str) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    _, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    lines = score.read_text().splitlines()
    if mutation == "missing":
        score.write_text("\n".join(lines[:-1]) + "\n")
    else:
        row = json.loads(lines[1])
        row["score"] = float("nan")
        score.write_text(lines[0] + "\n" + _line(row) + lines[2] + "\n")

    with pytest.raises(tool.AuditError, match=match):
        _audit(roots, lock)


def test_rejects_wrong_scorer_status(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    _, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    lines = score.read_text().splitlines()
    header = json.loads(lines[0])
    header["header"]["scorer"] = "wrong@v1"
    score.write_text(_line(header) + "\n".join(lines[1:]) + "\n")

    with pytest.raises(tool.AuditError, match="invalid scorer status header"):
        _audit(roots, lock)


def test_accepts_inline_scores_and_rejects_external_artifact(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = next(cell for cell in requested_cells() if cell.eval_id == "parity_contractnli300@off")
    base, score = files[(cell.eval_id, cell.arm)]
    assert score is None

    report = _audit(roots, lock)
    audited = next(row for row in report["cells"] if row["eval_id"] == cell.eval_id and row["arm"] == cell.arm)
    assert audited["scorer"] == "inline"
    assert audited["scores"] == 2

    score_dir = base.parent / f"{base.stem}.scores"
    score_dir.mkdir()
    (score_dir / "unexpected.jsonl").write_text(_line({"header": {"format": "kvt-scores-v1"}}))
    with pytest.raises(tool.AuditError, match="inline-scored eval has external score artifacts"):
        _audit(roots, lock)


def test_rejects_nonfinite_inline_score(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = next(cell for cell in requested_cells() if cell.eval_id == "parity_contractnli300@off")
    base, _ = files[(cell.eval_id, cell.arm)]
    lines = base.read_text().splitlines()
    row = json.loads(lines[1])
    row["score"] = float("nan")
    row["correct"] = None
    base.write_text(lines[0] + "\n" + _line(row) + lines[2] + "\n")

    with pytest.raises(tool.AuditError, match="non-finite"):
        _audit(roots, lock)


def test_external_scorer_rejects_extra_or_inline_score_source(tmp_path: Path) -> None:
    roots, lock, files = _fixture(tmp_path)
    cell = requested_cells()[0]
    base, score = files[(cell.eval_id, cell.arm)]
    assert score is not None
    extra = score.parent / "extra.jsonl"
    extra.write_text(_line({"header": {"format": "kvt-scores-v1"}}))
    with pytest.raises(tool.AuditError, match="expected only canonical score artifact"):
        _audit(roots, lock)

    extra.unlink()
    lines = base.read_text().splitlines()
    row = json.loads(lines[1])
    row["score"] = 1.0
    base.write_text(lines[0] + "\n" + _line(row) + lines[2] + "\n")
    with pytest.raises(tool.AuditError, match="conflicts with inline scores"):
        _audit(roots, lock)
