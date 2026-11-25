from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import (
    math500_thinking_route_integration as integration,
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(
    tmp_path: Path,
    correct: int = 483,
    retries: int = 0,
) -> tuple[Path, Path, dict[str, Path]]:
    inputs = tmp_path / "inputs"
    output = tmp_path / "route-output"
    result = inputs / "gpu-root" / "results" / "thinking.jsonl"
    score = inputs / "gpu-root" / "results" / "thinking.scores" / "math500@v1.jsonl"
    result.parent.mkdir(parents=True)
    score.parent.mkdir(parents=True)
    result_key = "thinking-fixed"
    ids = [f"math-{index:03d}" for index in range(500)]
    result_rows = []
    selected_rows = {}
    for index, item_id in enumerate(ids):
        first = {
            "id": item_id, "pass": "first", "rid": f"{item_id}|first",
            "text": f"first answer {index}", "gold": "1", "looped": False,
            "finish": "length" if index < retries else "stop",
        }
        result_rows.append(first)
        selected_rows[item_id] = first
        if index < retries:
            retry = {
                "id": item_id, "pass": "retry", "rid": f"{item_id}|retry",
                "text": f"retry answer {index}", "gold": "1", "looped": False,
                "finish": "stop",
            }
            result_rows.append(retry)
            selected_rows[item_id] = retry
    result.write_text(
        json.dumps({"header": {"format": "kvt-results-v1", "result_key": result_key,
                                "eval_id": "promotion_math500_format@on"}}) + "\n"
        + "".join(json.dumps(row) + "\n" for row in result_rows)
    )
    score_rows = []
    for index, item_id in enumerate(ids):
        selected = selected_rows[item_id]
        text_sha = integration.text_sha(selected["text"])
        ok = index < correct
        score_rows.append({
            "id": item_id, "pass": selected["pass"], "text_sha": text_sha,
            "scorer": integration.SCORER, "harness_lock": "9899c2d7a885",
            "correct": ok, "score": float(ok), "detail": {"kind": "ok"},
            "rid": f"{item_id}|{selected['pass']}|{text_sha}",
        })
    score_rows.reverse()
    score.write_text(
        json.dumps({"header": {"format": "kvt-scores-v1", "result_key": result_key,
                                "scorer": integration.SCORER, "harness_lock": "9899c2d7a885"}}) + "\n"
        + "".join(json.dumps(row) + "\n" for row in score_rows)
    )
    result_provenance = inputs / "provenance" / "result.json"
    full_lock = inputs / "control" / "math500-full-thinking-lock.json"
    write_json(full_lock, {
        "schema_version": 2,
        "evals": {"promotion_math500_format@on": {
            "n": 500,
            "items": [{"id": item_id, "doc": f"document:{item_id}",
                       "prompt_sha256": f"{index:064x}"}
                      for index, item_id in enumerate(ids)],
        }},
    })
    write_json(result_provenance, {
        "format": integration.RESULT_PROVENANCE_FORMAT,
        "candidate": "thinking", "complete": True, "population_n": 500,
        "result_key": result_key, "result_path": str(result),
        "result_sha256": integration.sha256_file(result),
        "full_lock_path": str(full_lock),
        "full_lock_sha256": integration.sha256_file(full_lock),
    })
    score_provenance = inputs / "provenance" / "score.json"
    write_json(score_provenance, {
        "format": integration.SCORE_PROVENANCE_FORMAT,
        "candidate": "thinking", "scorer": integration.SCORER,
        "population_n": 500, "physical_score_rows": 500,
        "result_provenance_path": str(result_provenance),
        "result_provenance_sha256": integration.sha256_file(result_provenance),
        "score_path": str(score), "score_sha256": integration.sha256_file(score),
    })
    return score_provenance, output, {
        "result": result, "score": score, "result_provenance": result_provenance,
        "full_lock": full_lock,
    }


def test_emits_checksum_pinned_route_and_report_without_mutating_inputs(tmp_path: Path) -> None:
    provenance, output, artifacts = fixture(tmp_path)
    before = {name: (path.read_bytes(), path.stat().st_mtime_ns) for name, path in artifacts.items()}
    result = integration.integrate(provenance, integration.sha256_file(provenance), output)

    assert result["strict_score"] == "483/500"
    route_path, report_path = Path(result["route_input"]), Path(result["report"])
    assert route_path.parent == report_path.parent == output.resolve()
    assert integration.sha256_file(route_path) == result["route_input_sha256"]
    assert integration.sha256_file(report_path) == result["report_sha256"]
    route = json.loads(route_path.read_text())
    report = json.loads(report_path.read_text())
    assert route["candidate"] == "thinking"
    assert route["physical_result_rows"] == 500
    assert route["strictly_exceeds_target"] is True
    for pin in route["evidence"].values():
        copied = route_path.parent / pin["path"]
        assert copied.is_file() and integration.sha256_file(copied) == pin["sha256"]
    assert report["route_input"]["sha256"] == result["route_input_sha256"]
    assert all(report["checks"].values())
    assert before == {name: (path.read_bytes(), path.stat().st_mtime_ns) for name, path in artifacts.items()}

    repeated = integration.integrate(provenance, integration.sha256_file(provenance), output)
    assert repeated == result


def test_accepts_retry_enriched_result_and_binds_scores_to_effective_rows(tmp_path: Path) -> None:
    provenance, output, _ = fixture(tmp_path, correct=484, retries=68)
    result = integration.integrate(provenance, integration.sha256_file(provenance), output)
    route = json.loads(Path(result["route_input"]).read_text())

    assert result["strict_score"] == "484/500"
    assert route["physical_result_rows"] == 568
    assert route["ordered_ids_sha256"] == integration.stable_sha(
        [f"math-{index:03d}" for index in range(500)])


def test_fails_closed_when_score_does_not_exceed_frozen_target(tmp_path: Path) -> None:
    provenance, output, _ = fixture(tmp_path, correct=482)
    with pytest.raises(integration.IntegrationError, match="does not exceed"):
        integration.integrate(provenance, integration.sha256_file(provenance), output)
    assert not output.exists()


@pytest.mark.parametrize("artifact", ("result", "score", "result_provenance", "full_lock"))
def test_fails_closed_on_pinned_artifact_checksum_mismatch(tmp_path: Path, artifact: str) -> None:
    provenance, output, artifacts = fixture(tmp_path)
    artifacts[artifact].write_text(artifacts[artifact].read_text() + "\n")
    with pytest.raises(integration.IntegrationError, match="SHA256 mismatch"):
        integration.integrate(provenance, integration.sha256_file(provenance), output)
    assert not output.exists()


def test_fails_closed_on_score_provenance_checksum_mismatch(tmp_path: Path) -> None:
    provenance, output, _ = fixture(tmp_path)
    with pytest.raises(integration.IntegrationError, match="score provenance SHA256 mismatch"):
        integration.integrate(provenance, "0" * 64, output)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda value: value.update(candidate="native"), "not the final thinking arm"),
        (lambda value: value.update(population_n=499), "exact 500-row"),
        (lambda value: value.update(scorer="math500@v2"), "exact 500-row"),
    ),
)
def test_fails_closed_on_provenance_contract_drift(tmp_path: Path, mutation, message: str) -> None:
    provenance, output, _ = fixture(tmp_path)
    value = json.loads(provenance.read_text())
    mutation(value)
    write_json(provenance, value)
    with pytest.raises(integration.IntegrationError, match=message):
        integration.integrate(provenance, integration.sha256_file(provenance), output)


def test_fails_closed_on_population_schema_order_and_binary_score_drift(tmp_path: Path) -> None:
    mutators = (
        (lambda rows: rows.pop(), "exactly one header and 500 rows"),
        (lambda rows: rows[0].update(extra=True), "exact math500@v1 row schema"),
        (lambda rows: rows[0].update(
            text_sha="0" * 16,
            rid=f"{rows[0]['id']}|{rows[0]['pass']}|{'0' * 16}",
        ), "bind the exact effective"),
        (lambda rows: rows[0].update(score=0.5), "strict binary score"),
    )
    for index, (mutate, message) in enumerate(mutators):
        case = tmp_path / str(index)
        provenance, output, artifacts = fixture(case)
        score_path = artifacts["score"]
        lines = [json.loads(line) for line in score_path.read_text().splitlines()]
        rows = lines[1:]
        mutate(rows)
        score_path.write_text("\n".join(json.dumps(value) for value in [lines[0], *rows]) + "\n")
        score_provenance = json.loads(provenance.read_text())
        score_provenance["score_sha256"] = integration.sha256_file(score_path)
        write_json(provenance, score_provenance)
        with pytest.raises(integration.IntegrationError, match=message):
            integration.integrate(provenance, integration.sha256_file(provenance), output)
        assert not output.exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda rows: rows.append(dict(rows[-1])), "duplicate effective result RID"),
        (lambda rows: rows[0].update(id="foreign", rid="foreign|first"), "foreign or malformed"),
        (lambda rows: rows[0].update(finish="length"), "still requires retry"),
        (lambda rows: rows.append({
            "id": "math-000", "pass": "retry", "rid": "math-000|retry",
            "text": "unexpected", "gold": "1", "looped": False, "finish": "stop",
        }), "unexpected retry"),
    ),
)
def test_fails_closed_on_invalid_retry_enriched_result(tmp_path: Path, mutation, message: str) -> None:
    provenance, output, artifacts = fixture(tmp_path)
    result_path = artifacts["result"]
    lines = [json.loads(line) for line in result_path.read_text().splitlines()]
    rows = lines[1:]
    mutation(rows)
    result_path.write_text("\n".join(json.dumps(value) for value in [lines[0], *rows]) + "\n")
    result_provenance = json.loads(artifacts["result_provenance"].read_text())
    result_provenance["result_sha256"] = integration.sha256_file(result_path)
    write_json(artifacts["result_provenance"], result_provenance)
    score_provenance = json.loads(provenance.read_text())
    score_provenance["result_provenance_sha256"] = integration.sha256_file(
        artifacts["result_provenance"])
    write_json(provenance, score_provenance)
    with pytest.raises(integration.IntegrationError, match=message):
        integration.integrate(provenance, integration.sha256_file(provenance), output)


def test_rejects_output_inside_input_artifact_tree(tmp_path: Path) -> None:
    provenance, _output, artifacts = fixture(tmp_path)
    unsafe = artifacts["result"].parent / "route"
    with pytest.raises(integration.IntegrationError, match="outside all input"):
        integration.integrate(provenance, integration.sha256_file(provenance), unsafe)
    assert not unsafe.exists()
