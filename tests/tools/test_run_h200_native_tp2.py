from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE = Path(__file__).resolve().parents[2] / "tools/run_h200_native_tp2.py"
SPEC = importlib.util.spec_from_file_location("h200_native", MODULE)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def unit(index: int) -> dict[str, object]:
    key = f"{index:016x}"
    return {
        "id": f"native-{index:03d}",
        "result_key": key,
        "rowlog": f"results/eval/native/model/{key}.jsonl",
        "argv": ["python", "-m", "kvt", "step", "--tensor-parallel", "2", str(index)],
        "expected_rids": [f"item-{index}|first"],
    }


def manifest() -> dict[str, object]:
    return {"format": "kvt-h200-native-tp2-v1", "units": [unit(i) for i in range(98)]}


def save_manifest(path: Path, doc: dict[str, object]) -> str:
    path.write_text(json.dumps(doc, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_is_checksum_pinned_and_exactly_98(tmp_path: Path) -> None:
    path = tmp_path / "units.json"
    digest = save_manifest(path, manifest())
    assert len(runner.load_manifest(path, digest)["units"]) == 98
    with pytest.raises(runner.GuardError, match="checksum mismatch"):
        runner.load_manifest(path, "0" * 64)
    doc = manifest()
    doc["units"] = doc["units"][:-1]
    digest = save_manifest(path, doc)
    with pytest.raises(runner.GuardError, match="exactly 98"):
        runner.load_manifest(path, digest)


def test_manifest_rejects_remote_and_noncanonical_units(tmp_path: Path) -> None:
    path = tmp_path / "units.json"
    doc = manifest()
    doc["units"][0]["argv"] = ["ssh", "gpu", "--tensor-parallel", "2"]
    digest = save_manifest(path, doc)
    with pytest.raises(runner.GuardError, match="remote execution"):
        runner.load_manifest(path, digest)

    doc = manifest()
    doc["units"][0]["result_key"] = "invented"
    digest = save_manifest(path, doc)
    with pytest.raises(runner.GuardError, match="non-canonical"):
        runner.load_manifest(path, digest)


def test_gpu_and_jupyter_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setattr(runner, "gpu_names", lambda: ["NVIDIA H200", "NVIDIA H200 NVL"])
    assert len(runner.guard_host()) == 2
    monkeypatch.setenv("JPY_PARENT_PID", "1")
    with pytest.raises(runner.GuardError, match="Jupyter"):
        runner.guard_host()


def test_resume_uses_rowlog_union_and_only_runs_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = manifest()
    done = {str(doc["units"][0]["rowlog"])}
    calls: list[list[str]] = []

    def complete(raw, root):
        return str(raw["rowlog"]) in done

    def execute(argv, **kwargs):
        calls.append(argv)
        index = int(argv[-1])
        done.add(str(doc["units"][index]["rowlog"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "completed", complete)
    monkeypatch.setattr(runner.subprocess, "run", execute)
    assert runner.run(doc, root=tmp_path) == 0
    assert len(calls) == 97
    assert calls[0][-1] == "1"


def test_environment_strips_remote_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://remote")
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    env = runner.clean_environment()
    assert "OPENAI_BASE_URL" not in env
    assert "OPENROUTER_API_KEY" not in env
    assert env["KVT_NO_REMOTE"] == "1"
    assert env["KVT_TENSOR_PARALLEL"] == "2"
