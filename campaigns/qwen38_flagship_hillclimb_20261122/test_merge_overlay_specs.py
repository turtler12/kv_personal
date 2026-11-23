from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import merge_overlay_specs as tool


def _write(path: Path, cells: list[dict[str, object]], *, format_: str = tool.FORMAT) -> Path:
    path.write_text(json.dumps({"format": format_, "cells": cells}))
    return path


def _preliminary_cells() -> list[dict[str, object]]:
    return [
        {
            "provider": tool.PROVIDER,
            "mode": "exact",
            "eval_id": eval_id,
            "arm": arm,
            "root": f"/immutable/exact/{index:02d}",
            "result_key": f"{index + 1:016x}",
        }
        for index, (eval_id, arm) in enumerate(tool.PRELIMINARY_IDENTITIES)
    ]


def _high_context_cells() -> list[dict[str, object]]:
    return [
        {
            "provider": tool.PROVIDER,
            "mode": "shard",
            "eval_id": eval_id,
            "arm": arm,
            "root": f"/immutable/high-context/{index:02d}",
            "result_key": tool.HIGH_CONTEXT_RESULT_KEYS[(eval_id, arm)],
        }
        for index, (eval_id, arm) in enumerate(tool.HIGH_CONTEXT_IDENTITIES)
    ]


def _merge(tmp_path: Path, preliminary: list[dict[str, object]], high_context: list[dict[str, object]]):
    return tool.merge_specs(
        preliminary_exact_spec=_write(tmp_path / "preliminary.json", preliminary),
        high_context_shard_spec=_write(tmp_path / "high-context.json", high_context),
    )


def test_merges_exact_expected_production_composition_in_canonical_order(tmp_path: Path) -> None:
    preliminary = list(reversed(_preliminary_cells()))
    high_context = list(reversed(_high_context_cells()))

    merged = _merge(tmp_path, preliminary, high_context)

    assert merged["format"] == tool.FORMAT
    cells = merged["cells"]
    assert len(cells) == 16
    assert [(cell["eval_id"], cell["arm"]) for cell in cells] == list(tool.EXPECTED_IDENTITIES)
    assert [cell["mode"] for cell in cells] == ["exact"] * 10 + ["shard"] * 6
    assert {cell["provider"] for cell in cells} == {"runpod"}


def test_writes_deterministic_bytes_independent_of_input_order(tmp_path: Path) -> None:
    outputs = []
    for suffix, preliminary, high_context in (
        ("a", _preliminary_cells(), _high_context_cells()),
        ("b", list(reversed(_preliminary_cells())), list(reversed(_high_context_cells()))),
    ):
        directory = tmp_path / suffix
        directory.mkdir()
        spec = _merge(directory, preliminary, high_context)
        output = directory / "merged.json"
        tool.write_spec(spec, output)
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1]
    assert outputs[0].endswith(b"\n")


@pytest.mark.parametrize(
    "source,mutation,match",
    [
        ("preliminary", "format", "must have format"),
        ("preliminary", "provider", "provider must be"),
        ("preliminary", "mode", "mode must be"),
        ("preliminary", "result_key", "invalid result key"),
        ("preliminary", "root_relative", "absolute normalized"),
        ("preliminary", "root_unnormalized", "absolute normalized"),
        ("preliminary", "foreign_identity", "not owned|unexpected cell"),
        ("high_context", "result_key", "wrong result key"),
        ("high_context", "mode", "mode must be"),
        ("high_context", "provider", "provider must be"),
        ("high_context", "extra_field", "invalid fields"),
    ],
)
def test_fails_closed_on_format_provider_mode_key_root_or_identity(
    tmp_path: Path, source: str, mutation: str, match: str
) -> None:
    preliminary = _preliminary_cells()
    high_context = _high_context_cells()
    target = preliminary if source == "preliminary" else high_context
    format_ = tool.FORMAT
    if mutation == "format":
        format_ = "wrong-format"
    elif mutation == "provider":
        target[0]["provider"] = "runpod_aux"
    elif mutation == "mode":
        target[0]["mode"] = "shard" if source == "preliminary" else "exact"
    elif mutation == "result_key":
        target[0]["result_key"] = "ffffffffffffffff" if source == "high_context" else "not-a-key"
    elif mutation == "root_relative":
        target[0]["root"] = "relative/root"
    elif mutation == "root_unnormalized":
        target[0]["root"] = "/immutable/../other"
    elif mutation == "foreign_identity":
        target[0]["eval_id"] = "parity_mrcr200@off"
        target[0]["arm"] = "native:receiver"
    elif mutation == "extra_field":
        target[0]["unexpected"] = True

    preliminary_path = _write(tmp_path / "preliminary.json", preliminary,
                              format_=format_ if source == "preliminary" else tool.FORMAT)
    high_context_path = _write(tmp_path / "high-context.json", high_context,
                               format_=format_ if source == "high_context" else tool.FORMAT)
    with pytest.raises(tool.MergeError, match=match):
        tool.merge_specs(
            preliminary_exact_spec=preliminary_path,
            high_context_shard_spec=high_context_path,
        )


@pytest.mark.parametrize("mutation,match", [
    ("duplicate", "duplicate cell"),
    ("missing", "exactly 10 intended cells"),
    ("conflicting_identity", "duplicate cell"),
    ("unexpected", "unexpected cell"),
])
def test_rejects_duplicate_conflicting_or_nonexact_composition(
    tmp_path: Path, mutation: str, match: str
) -> None:
    preliminary = _preliminary_cells()
    if mutation == "duplicate":
        preliminary.append(copy.deepcopy(preliminary[0]))
    elif mutation == "missing":
        preliminary.pop()
    elif mutation == "conflicting_identity":
        preliminary[1]["eval_id"] = preliminary[0]["eval_id"]
        preliminary[1]["arm"] = preliminary[0]["arm"]
    else:
        preliminary[-1]["eval_id"] = "parity_ruler200@off"

    with pytest.raises(tool.MergeError, match=match):
        _merge(tmp_path, preliminary, _high_context_cells())


def test_cli_refuses_existing_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    preliminary = _write(tmp_path / "preliminary.json", _preliminary_cells())
    high_context = _write(tmp_path / "high-context.json", _high_context_cells())
    output = tmp_path / "merged.json"
    output.write_text("keep")

    status = tool.main([
        "--preliminary-exact-spec", str(preliminary),
        "--high-context-shard-spec", str(high_context),
        "--output", str(output),
    ])

    assert status == 2
    assert "output must not exist" in capsys.readouterr().out
    assert output.read_text() == "keep"
