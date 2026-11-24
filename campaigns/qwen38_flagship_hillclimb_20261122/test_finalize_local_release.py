from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import finalize_local_release as tool


def _preserve(root: Path, record: Path) -> Path:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    record.write_text(json.dumps({
        "format": tool.PRESERVATION_FORMAT,
        "root": str(root.resolve()),
        "files": entries,
        "inventory_sha256": tool._canonical_inventory_sha256(entries),
    }))
    return record


def _inputs(tmp_path: Path) -> dict[str, Path]:
    roots = {}
    for name in ("lambda_root", "h200_root", "runpod_aux_root", "recovery_a",
                 "recovery_b", "recovery_c", "tp1_root"):
        root = tmp_path / name
        root.mkdir()
        (root / "preserved.jsonl").write_text(f"{name}\n")
        roots[name] = root
    roots.update({
        "lambda_preservation": _preserve(roots["lambda_root"], tmp_path / "lambda-preserved.json"),
        "h200_preservation": _preserve(roots["h200_root"], tmp_path / "h200-preserved.json"),
    })
    for name in ("plan", "item_lock", "preliminary_exact_spec"):
        path = tmp_path / f"{name}.json"
        path.write_text("{}\n")
        roots[name] = path
    roots.update({
        "tp2_base_root": tmp_path / "tp2-base",
        "tp2_shard_root": tmp_path / "tp2-shards",
        "workspace": tmp_path / "workspace",
        "destination": tmp_path / "final-runpod",
    })
    return roots


def test_runs_exact_local_chain_in_order_and_reverifies_preserved_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _inputs(tmp_path)
    calls: list[str] = []

    def materialize(**kwargs: object) -> dict[str, object]:
        calls.append("split")
        assert kwargs["mapped_root"] == inputs["lambda_root"]
        assert kwargs["native_root"] == inputs["h200_root"]
        Path(kwargs["base_destination"]).mkdir()
        Path(kwargs["shard_destination"]).mkdir()
        return {"completed_logical": 391, "artifacts": {"bases": [{}] * 6, "shards": [{}] * 6}}

    def prepare(**kwargs: object) -> dict[str, object]:
        calls.append("prepare")
        workspace = Path(kwargs["workspace"])
        workspace.mkdir()
        script = workspace / "run-reviewed-post-tp2.sh"
        script.write_text("#!/usr/bin/env bash\nset -euo pipefail\n")
        return {"execution_script": script.name, "audit_output": "exact-audit.json",
                "high_context_cells": 6}

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append("score-audit")
        assert argv[0] == "/bin/bash"
        environment = kwargs["env"]
        assert environment["UV_OFFLINE"] == "1"
        assert environment["PIP_NO_INDEX"] == "1"
        (inputs["workspace"] / "exact-audit.json").write_text(json.dumps({"status": "ok"}))
        inputs["destination"].mkdir()
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(tool.materialize_tp2_preserved_roots, "materialize", materialize)
    monkeypatch.setattr(tool.post_tp2_conductor, "prepare", prepare)

    report = tool.orchestrate(**inputs, run=run)

    assert calls == ["split", "prepare", "score-audit"]
    assert report["status"] == "audited"
    assert report["network_contact"] is False
    assert report["published"] is False
    assert report["completed_logical"] == 391
    assert report["base_files"] == 6
    assert report["shard_files"] == 6
    assert report["order"] == ["verify-preserved", "split-tp2", "prepare-high-context",
                               "score-high-context", "exact-release-audit", "reverify-preserved"]
    assert json.loads((inputs["workspace"] / "local-release-orchestration.json").read_text()) == report


def test_accepts_existing_h200_single_result_preservation_receipt(tmp_path: Path) -> None:
    root = tmp_path / "h200"
    result = root / "results" / "longbench2" / "640dc53e1d51a76b.shard0.jsonl"
    result.parent.mkdir(parents=True)
    result.write_text("preserved\n")
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "format": "kvt-h200-longbench2-preservation-v1",
        "destination": str(result.resolve()),
        "sha256": digest,
        "bytes": result.stat().st_size,
    }))

    verified = tool.verify_preservation(root, receipt, "H200 LongBench2")

    assert verified["files"] == [{
        "path": result.relative_to(root).as_posix(),
        "bytes": result.stat().st_size,
        "sha256": digest,
    }]


def test_preservation_record_is_exact_and_fails_before_any_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _inputs(tmp_path)
    (inputs["lambda_root"] / "preserved.jsonl").write_text("changed\n")
    called = False

    def materialize(**_kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(tool.materialize_tp2_preserved_roots, "materialize", materialize)
    with pytest.raises(tool.OrchestrationError, match="no longer matches"):
        tool.orchestrate(**inputs)
    assert called is False
    assert not inputs["tp2_base_root"].exists()
    assert not inputs["workspace"].exists()


@pytest.mark.parametrize("mutation,match", [
    ("existing_output", "must not exist"),
    ("nested_output", "must not be nested"),
    ("remote_script", "remote-capable"),
    ("bad_audit", "status=ok"),
    ("source_changed", "no longer matches"),
])
def test_fails_closed_on_no_clobber_remote_audit_and_immutable_source_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, match: str
) -> None:
    inputs = _inputs(tmp_path)
    if mutation == "existing_output":
        inputs["tp2_base_root"].mkdir()
    elif mutation == "nested_output":
        inputs["tp2_base_root"] = inputs["lambda_root"] / "base"

    def materialize(**kwargs: object) -> dict[str, object]:
        Path(kwargs["base_destination"]).mkdir()
        Path(kwargs["shard_destination"]).mkdir()
        return {"completed_logical": 391, "artifacts": {"bases": [{}] * 6, "shards": [{}] * 6}}

    def prepare(**kwargs: object) -> dict[str, object]:
        workspace = Path(kwargs["workspace"])
        workspace.mkdir()
        script = workspace / "run.sh"
        command = "curl https://example.invalid\n" if mutation == "remote_script" else "true\n"
        script.write_text("#!/usr/bin/env bash\n" + command)
        return {"execution_script": script.name, "audit_output": "audit.json", "high_context_cells": 6}

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        status = "bad" if mutation == "bad_audit" else "ok"
        (inputs["workspace"] / "audit.json").write_text(json.dumps({"status": status}))
        if mutation == "source_changed":
            (inputs["h200_root"] / "preserved.jsonl").write_text("changed\n")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(tool.materialize_tp2_preserved_roots, "materialize", materialize)
    monkeypatch.setattr(tool.post_tp2_conductor, "prepare", prepare)

    with pytest.raises(tool.OrchestrationError, match=match):
        tool.orchestrate(**inputs, run=run)
    assert not (inputs["workspace"] / "local-release-orchestration.json").exists()


def test_cli_returns_two_without_touching_existing_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inputs = _inputs(tmp_path)
    inputs["destination"].mkdir()
    marker = inputs["destination"] / "keep"
    marker.write_text("keep")
    argv = []
    for name, value in inputs.items():
        argv.extend((f"--{name.replace('_', '-')}", str(value)))
    assert tool.main(argv) == 2
    assert marker.read_text() == "keep"
    assert "must not exist" in capsys.readouterr().err


def test_cli_has_no_mapped_union_or_third_native_root(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    argv = []
    for name, value in inputs.items():
        argv.extend((f"--{name.replace('_', '-')}", str(value)))

    args = tool.parse_args(argv)

    assert not hasattr(args, "mapped_union")
    assert not hasattr(args, "native_root")
