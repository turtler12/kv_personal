from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import integrate_lambda_mrcr_route as tool


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _row(item_id: str, pass_name: str, text: str) -> dict[str, object]:
    return {
        "rid": f"{item_id}|{pass_name}", "id": item_id, "doc": "", "arm": "map:test",
        "pass": pass_name, "pred": None, "gold": None, "correct": None, "score": None,
        "finish": "stop", "looped": False, "think_closed": True, "think_tokens": 0,
        "gen_tokens": 1, "prompt_tokens": 1, "context_tokens": 1, "max_new": 8,
        "text": text, "gen_ids": None, "option_nll": None, "option_mass": None,
        "sampler": None, "served": {},
    }


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, target: str = "0.353561") -> dict[str, object]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ids = [f"item-{index:03d}" for index in range(200)]
    retry_ids = ids[:16]
    item_lock = tmp_path / "item-lock.json"
    items = [{"id": item_id, "prompt_sha256": hashlib.sha256(f"prompt:{item_id}".encode()).hexdigest()}
             for item_id in ids]
    _write(item_lock, {"schema_version": 2, "evals": {tool.EVAL_ID: {"n": 200, "items": items}}})
    lock_sha = hashlib.sha256(item_lock.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    _write(manifest, {
        "format": "qwen38-lambda-mrcr-mapped-retries-v1", "eval_id": tool.EVAL_ID, "total_rids": 16,
        "item_lock_sha256": lock_sha,
        "targets": [
            {"cell_index": 4, "result_key": "0123456789abcdef",
             "rids": [f"{item_id}|retry" for item_id in retry_ids[:13]]},
            {"cell_index": 5, "result_key": "1111111111111111", "rids": [f"{retry_ids[13]}|retry"]},
            {"cell_index": 6, "result_key": "2222222222222222",
             "rids": [f"{item_id}|retry" for item_id in retry_ids[14:]]},
        ],
    })
    targets = tmp_path / "targets.json"
    comparability = tool._population_contract({"items": items}, tuple(ids))
    _write(targets, {"format": "qwen38-competitor-targets-v1", "strictly_beat": True,
                     "targets": {tool.EVAL_ID: {"n": 200, "score": target,
                                                       "comparability": comparability}}})
    header = {"format": "kvt-results-v1", "result_key": "0123456789abcdef",
              "eval_id": tool.EVAL_ID, "arm_label": "map:test"}
    base = tmp_path / "base.jsonl"
    base.write_bytes(_line({"header": header}) + b"".join(_line(_row(item_id, "first", "Pwrong")) for item_id in ids))
    retries = tmp_path / "retries.jsonl"
    retries.write_bytes(_line({"header": header}) + b"".join(_line(_row(item_id, "retry", "Panswer")) for item_id in retry_ids[:13]))
    items = {item_id: SimpleNamespace(gold="Panswer", meta={"prefix": "P"}) for item_id in ids}
    monkeypatch.setattr(tool, "_score_items", lambda pipeline, score_key, locked: items)
    return {"ids": ids, "item_lock": item_lock, "manifest": manifest, "targets": targets,
            "base": base, "retries": retries, "destination": tmp_path / "route"}


def _integrate(fixture: dict[str, object]) -> dict[str, object]:
    return tool.integrate(
        item_lock=fixture["item_lock"], manifest_path=fixture["manifest"], targets_path=fixture["targets"],
        pipeline=Path("unused.toml"), score_key="unused", family_paths=[fixture["base"], fixture["retries"]],
        destination=fixture["destination"],
    )


def test_integrates_exact_family_scores_and_pins_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    report = _integrate(fixture)
    destination = fixture["destination"]

    assert report["format"] == tool.FORMAT
    assert report["population"] == 200 and report["retry_rows"] == 13 and report["result_rows"] == 213
    assert float(report["score"]) > float(report["frozen_target"])
    route = json.loads((destination / "route-input.json").read_text())
    assert route["strict_improvement"] is True
    assert route["item_population_sha256"] == hashlib.sha256(
        ("\n".join(fixture["ids"]) + "\n").encode()
    ).hexdigest()
    for output in report["outputs"]:
        assert hashlib.sha256((destination / output["path"]).read_bytes()).hexdigest() == output["sha256"]
    assert report["pins"]["target_comparability"]["item_population_sha256"] == route["item_population_sha256"]
    assert report["pins"]["route_input_sha256"] == hashlib.sha256((destination / "route-input.json").read_bytes()).hexdigest()


@pytest.mark.parametrize("failure", ["duplicate", "conflict", "missing", "identity", "extra_retry", "torn", "symlink"])
def test_rejects_ambiguous_or_noncanonical_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    retries = fixture["retries"]
    if failure in {"duplicate", "conflict"}:
        rows = retries.read_bytes().splitlines(keepends=True)
        duplicate = json.loads(rows[1])
        if failure == "conflict":
            duplicate["text"] = "Pdifferent"
        retries.write_bytes(retries.read_bytes() + _line(duplicate))
    elif failure == "missing":
        lines = fixture["base"].read_bytes().splitlines(keepends=True)
        fixture["base"].write_bytes(b"".join(lines[:-1]))
    elif failure == "identity":
        lines = retries.read_bytes().splitlines(keepends=True)
        header = json.loads(lines[0])
        header["header"]["result_key"] = "different"
        retries.write_bytes(_line(header) + b"".join(lines[1:]))
    elif failure == "extra_retry":
        retries.write_bytes(retries.read_bytes() + _line(_row(fixture["ids"][30], "retry", "Panswer")))
    elif failure == "torn":
        retries.write_bytes(retries.read_bytes().rstrip(b"\n"))
    else:
        real = retries.with_suffix(".real")
        retries.rename(real)
        retries.symlink_to(real)

    with pytest.raises(tool.IntegrationError):
        _integrate(fixture)
    assert not fixture["destination"].exists()


def test_requires_exact_population_and_strict_target_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _fixture(tmp_path, monkeypatch, target="0.08")
    lock = json.loads(fixture["item_lock"].read_text())
    lock["evals"][tool.EVAL_ID]["items"].pop()
    lock["evals"][tool.EVAL_ID]["n"] = 199
    fixture["item_lock"].write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    with pytest.raises(tool.IntegrationError, match="exact pinned 200-item"):
        _integrate(fixture)
    assert not fixture["destination"].exists()

    fixture = _fixture(tmp_path / "strict", monkeypatch, target="1.0")
    with pytest.raises(tool.IntegrationError, match="does not strictly beat"):
        _integrate(fixture)
    assert not fixture["destination"].exists()


@pytest.mark.parametrize(
    "field",
    ["item_population_sha256", "prompt_population_sha256", "dataset", "prompt_contract", "scorer", "aggregation"],
)
def test_rejects_missing_or_mismatched_target_comparability_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    targets = json.loads(fixture["targets"].read_text())
    comparability = targets["targets"][tool.EVAL_ID]["comparability"]
    if field == "item_population_sha256":
        comparability.pop(field)
    elif field == "dataset":
        comparability[field]["revision"] = "different"
    else:
        comparability[field] = "different"
    _write(fixture["targets"], targets)

    with pytest.raises(tool.IntegrationError, match="target is not comparable"):
        _integrate(fixture)
    assert not fixture["destination"].exists()


def test_rejects_frozen_unpinned_mrcr_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    targets = json.loads(fixture["targets"].read_text())
    targets["targets"][tool.EVAL_ID].pop("comparability")
    _write(fixture["targets"], targets)

    with pytest.raises(tool.IntegrationError, match="target is not comparable"):
        _integrate(fixture)
    assert not fixture["destination"].exists()


def test_never_clobbers_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    fixture["destination"].mkdir()
    marker = fixture["destination"] / "keep"
    marker.write_text("keep\n")
    with pytest.raises(tool.IntegrationError, match="already exists"):
        _integrate(fixture)
    assert marker.read_text() == "keep\n"
