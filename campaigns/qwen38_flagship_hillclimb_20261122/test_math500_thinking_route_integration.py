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


def fixture(tmp_path: Path, correct: int = 483) -> tuple[Path, Path, dict[str, Path]]:
    inputs = tmp_path / "inputs"
    output = tmp_path / "route-output"
    result = inputs / "gpu-root" / "results" / "thinking.jsonl"
    score = inputs / "gpu-root" / "results" / "thinking.scores" / "math500@v1.jsonl"
    result.parent.mkdir(parents=True)
    score.parent.mkdir(parents=True)
    result_key = "thinking-fixed"
    ids = [f"math-{index:03d}" for index in range(500)]
    result.write_text(
        json.dumps({"header": {"result_key": result_key, "eval_id": "promotion_math500_format@on"}}) + "\n"
        + "".join(json.dumps({"id": item_id, "text": "answer", "gold": "1"}) + "\n" for item_id in ids)
    )
    score_rows = []
    for index, item_id in enumerate(ids):
        text_sha = f"{index:064x}"
        ok = index < correct
        score_rows.append({
            "id": item_id, "pass": "first", "text_sha": text_sha,
            "scorer": integration.SCORER, "harness_lock": "9899c2d7a885",
            "correct": ok, "score": float(ok), "detail": {"kind": "ok"},
            "rid": f"{item_id}|first|{text_sha}",
        })
    score.write_text(
        json.dumps({"header": {"format": "kvt-scores-v1", "result_key": result_key,
                                "scorer": integration.SCORER, "harness_lock": "9899c2d7a885"}}) + "\n"
        + "".join(json.dumps(row) + "\n" for row in score_rows)
    )
    result_provenance = inputs / "provenance" / "result.json"
    write_json(result_provenance, {
        "format": integration.RESULT_PROVENANCE_FORMAT,
        "candidate": "thinking", "complete": True, "population_n": 500,
        "result_key": result_key, "result_path": str(result),
        "result_sha256": integration.sha256_file(result),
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
    assert route["strictly_exceeds_target"] is True
    assert report["route_input"]["sha256"] == result["route_input_sha256"]
    assert all(report["checks"].values())
    assert before == {name: (path.read_bytes(), path.stat().st_mtime_ns) for name, path in artifacts.items()}

    repeated = integration.integrate(provenance, integration.sha256_file(provenance), output)
    assert repeated == result


def test_fails_closed_when_score_does_not_exceed_frozen_target(tmp_path: Path) -> None:
    provenance, output, _ = fixture(tmp_path, correct=482)
    with pytest.raises(integration.IntegrationError, match="does not exceed"):
        integration.integrate(provenance, integration.sha256_file(provenance), output)
    assert not output.exists()


@pytest.mark.parametrize("artifact", ("result", "score", "result_provenance"))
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
        (lambda rows: rows.__setitem__(slice(0, 2), [rows[1], rows[0]]), "population/order"),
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


def test_rejects_output_inside_input_artifact_tree(tmp_path: Path) -> None:
    provenance, _output, artifacts = fixture(tmp_path)
    unsafe = artifacts["result"].parent / "route"
    with pytest.raises(integration.IntegrationError, match="outside all input"):
        integration.integrate(provenance, integration.sha256_file(provenance), unsafe)
    assert not unsafe.exists()
