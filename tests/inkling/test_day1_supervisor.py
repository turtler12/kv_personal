"""CPU file-protocol tests; never launches Docker, services, or GPUs."""
import json
from types import SimpleNamespace as NS

import pytest

from scripts import inkling_day1_supervisor as supervisor


def test_consolidate_288_maps_and_reject_modified_shards(tmp_path):
    ids = [f"{visit}.{state}" for visit in range(48) for state in supervisor.STATES]
    dirs = []
    for lane in range(8):
        directory = tmp_path / str(lane)
        directory.mkdir()
        index = {"run": {"manifest_sha256": "frozen"}, "maps": {}, "complete": False}
        for map_id in ids[lane::8]:
            path = directory / f"{map_id}.pt"
            path.write_bytes(map_id.encode())
            index["maps"][map_id] = {"path": path.name, "sha256": supervisor.file_hash(path), "training_rows": 49152}
        supervisor.write(directory / "index.json", index)
        dirs.append(directory)
    output = tmp_path / "adapter"
    result = supervisor.consolidate(dirs, output, ids)
    assert result["complete"] and len(result["maps"]) == 288
    assert supervisor.consolidate(dirs, output, ids) == result
    first = dirs[0] / f"{ids[0]}.pt"
    first.write_bytes(b"tampered")
    assert (output / first.name).read_bytes() == ids[0].encode()
    with pytest.raises(ValueError, match="shard hash"):
        supervisor.consolidate(dirs, output, ids)


def test_completed_capture_requires_all_hashes_and_frozen_document(tmp_path):
    row = {"id": "doc", "input_ids_sha256": "tokens", "prompt_sha256": "text"}
    assert not supervisor.verify_capture(tmp_path, "mini", row)
    root = tmp_path / "mini" / supervisor.digest("doc")
    root.mkdir(parents=True)
    payload = root / "data.pt"
    payload.write_bytes(b"fixture")
    ref = {"path": payload.name, "sha256": supervisor.file_hash(payload)}
    meta = {"settings": {"role": "mini", "document_id": "doc", "input_ids_sha256": "tokens", "text_sha256": "text",
                         "model": {"revision": supervisor.REVISIONS["mini"]}, "stride": 16, "chunk_size": 1024},
            "visits": list(range(48)), "shared": ref,
            "states": {f"{v}.{s}": ref for v in range(48) for s in supervisor.STATES}}
    supervisor.write(root / "metadata.json", meta)
    assert supervisor.verify_capture(tmp_path, "mini", row)
    with pytest.raises(ValueError, match="provenance"):
        supervisor.verify_capture(tmp_path, "mini", dict(row, input_ids_sha256="different"))
    payload.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        supervisor.verify_capture(tmp_path, "mini", row)


def test_docker_argv_has_isolated_gpu_and_readonly_pinned_sources(tmp_path):
    runner = object.__new__(supervisor.Supervisor)
    runner.root = tmp_path / "run"
    runner.args = NS(code=tmp_path / "code", models=tmp_path / "models", documents=tmp_path / "inputs" / "docs.jsonl",
                     image="sha256:pinned")
    argv = runner.docker_command("inkling-day1-fixture", ["-m", "scripts.inkling_ridge_fit"], "3")
    assert argv[argv.index("--gpus") + 1] == "device=3"
    assert f"{tmp_path / 'code'}:/workspace:ro" in argv
    assert f"{tmp_path / 'models'}:/models:ro" in argv
    assert argv[argv.index("--entrypoint") + 1] == "python3"
    assert argv[-4:] == ["python3", "sha256:pinned", "-m", "scripts.inkling_ridge_fit"]
    cpu_argv = runner.docker_command("cpu-only", ["-m", "x"], None)
    assert "--gpus" not in cpu_argv
    assert "NVIDIA_VISIBLE_DEVICES=void" in cpu_argv


def test_run_identity_refuses_changed_pin(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    supervisor.write(code / "CODE_MANIFEST.json", {"revision": "actual", "files": {}})
    docs = tmp_path / "docs.jsonl"
    docs.write_text("\n".join(json.dumps({"id": str(i), "split": "train" if i < 24 else "select",
                                         "input_ids": [1] * 32768}) for i in range(30)))
    args = NS(run=tmp_path / "run", documents=docs, code=code, revision="wrong", image="image")
    with pytest.raises(ValueError, match="revision mismatch"):
        supervisor.Supervisor(args)


def test_absent_or_invalid_handoff_never_checks_or_launches_gpu_jobs(tmp_path, monkeypatch):
    runner = object.__new__(supervisor.Supervisor)
    runner.root = tmp_path
    runner.status = lambda *a, **k: None
    runner.idle = lambda **kwargs: pytest.fail("must not touch GPU scheduling before explicit release")
    monkeypatch.setattr(supervisor.time, "sleep", lambda seconds: (_ for _ in ()).throw(TimeoutError("waiting")))
    with pytest.raises(TimeoutError, match="waiting"):
        runner.wait_handoff()
    supervisor.write(tmp_path / "gpu-release.json", {"released_by": "someone-else", "all_primary_gpus": True})
    with pytest.raises(ValueError, match="explicitly release"):
        runner.wait_handoff()


def test_evaluation_release_requires_readback_and_idle(tmp_path, monkeypatch):
    runner = object.__new__(supervisor.Supervisor)
    runner.root = tmp_path
    runner.args = NS(revision="pinned")
    (tmp_path / "features").mkdir()
    (tmp_path / "ridge").mkdir()
    supervisor.write(tmp_path / "ridge" / "index.json", {"verified": True})
    ids = [f"{visit}.{state}" for visit in range(48) for state in supervisor.STATES]
    manifest = {"maps": [{"id": map_id} for map_id in ids]}
    manifest["manifest_sha256"] = supervisor.digest(manifest)
    supervisor.write(tmp_path / "features" / "features.json", manifest)
    events = []
    runner.status = lambda stage, **kwargs: events.append(stage)
    runner.run_job = lambda label, *args, **kwargs: events.append(label) or {"exit_code": 0, "log": "fixture"}
    monkeypatch.setattr(supervisor, "consolidate", lambda *args: {"maps": dict.fromkeys(ids)})
    runner.idle = lambda: (_ for _ in ()).throw(RuntimeError("GPU still owned"))
    with pytest.raises(RuntimeError, match="still owned"):
        runner.fit()
    assert "readback" in events and "complete" not in events
    assert not (tmp_path / "eval-release.json").exists()
    runner.idle = lambda: events.append("idle")
    runner.fit()
    release = json.loads((tmp_path / "eval-release.json").read_text())
    assert events[-3:] == ["readback", "idle", "complete"]
    assert release["all_primary_gpus"] and release["revision"] == "pinned"
    assert release["index_sha256"] == supervisor.file_hash(tmp_path / "ridge" / "index.json")


@pytest.mark.parametrize("role", ["mini", "small"])
def test_capture_only_stage_never_fits_or_releases_evaluation(tmp_path, role):
    runner = object.__new__(supervisor.Supervisor)
    runner.root = tmp_path
    runner.args = NS(stage=f"capture-{role}")
    runner.train = [{"input_ids": [1, 2]}]
    events = []
    runner.wait_handoff = lambda: events.append("handoff")
    runner.gate = lambda value: events.append(("gate", value))
    runner.capture = lambda value: events.append(("capture", value))
    runner.idle = lambda: events.append("idle")
    runner.status = lambda stage, **kwargs: events.append(stage)
    runner.fit = lambda: pytest.fail("capture-only must not fit")
    runner.run()
    assert events == ["handoff", ("gate", role), ("capture", role), "idle", "capture_stage_complete"]
    assert not (tmp_path / "eval-release.json").exists()
