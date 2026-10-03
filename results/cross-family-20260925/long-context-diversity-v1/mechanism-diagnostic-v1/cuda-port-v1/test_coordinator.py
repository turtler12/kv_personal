"""CPU-only coordinator, capture adapter, and supervisor tests."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


COORDINATOR = _load("mechanism_cuda_coordinator_test", "coordinator.py")
LAUNCH = _load("mechanism_cuda_launch_test", "launch.py")


def _write(path: Path, value: Any = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": COORDINATOR.file_sha256(path),
            "bytes": path.stat().st_size}


def test_validate_only_protocol_boundary_does_not_import_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "task"
    root.mkdir()
    monkeypatch.setattr(COORDINATOR, "ROOT", root)
    monkeypatch.setattr(COORDINATOR, "REMOTE_BASE", Path("/"))
    output = root / "cuda-v1"
    lock = _write(tmp_path / "gpu.lock", b"")
    ids = [f"case-{index}" for index in range(24)]
    train = _write(tmp_path / "train.json", [{"id": value} for value in ids]
                   + [{"id": f"other-{index}"} for index in range(232)])
    data_manifest = _write(tmp_path / "data-manifest.json")
    capture_manifest = _write(tmp_path / "capture-manifest.json")
    metadata = _write(tmp_path / "metadata.json", {
        "cases": [{"id": value} for value in ids],
        "input_bindings": {"train_cases": _binding(train),
                           "data_manifest": _binding(data_manifest),
                           "capture_manifest": _binding(capture_manifest)},
    })
    mapping = _write(tmp_path / "mapping.json", {"case_identity": {"ordered_case_ids": ids}})
    files = {name: _write(tmp_path / f"{name}.txt") for name in COORDINATOR.REQUIRED_BINDINGS}
    files.update(coordinator=Path(COORDINATOR.__file__), prepared_metadata=metadata,
                 train_cases=train, data_manifest=data_manifest, capture_manifest=capture_manifest,
                 input_mapping=mapping)
    bindings = {name: _binding(path) for name, path in files.items()}
    protocol = {
        "schema": COORDINATOR.SCHEMA, "cases": 24, "repeats": 2, "expected_rows": 240,
        "arms": ["native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone"],
        "max_new_tokens": 16, "seed": 20261008, "min_host_memory_fraction": .70,
        "stage_free_bytes": COORDINATOR.STAGE_FREE_BYTES,
        "child_timeout_seconds": COORDINATOR.CHILD_TIMEOUT_SECONDS,
        "supervisor_timeout_seconds": COORDINATOR.SUPERVISOR_TIMEOUT_SECONDS,
        "training_allowed": False, "quality_certified": False,
        "output_root": str(output), "bindings": bindings,
        "implementation_files": [], "preparation_files": [],
        "runtime": {"python": COORDINATOR.platform.python_version(), "cuda": "12.8",
                    "driver": "580.105.08", "packages": {name: "test" for name in
                    ("torch", "transformers", "tokenizers", "numpy", "safetensors")}},
        "lock_path": str(lock), "lock_device": lock.stat().st_dev,
        "lock_inode": lock.stat().st_ino,
        "expected_gpu": {"logical_device": "cuda:0", "physical_index": 1,
                         "uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
                         "protected_pid": 68068, "driver": "580.105.08",
                         "protected_process_name": "/home/ubuntu/ultravox-live-venv/bin/python"},
        "conflict_process_patterns": [
            f"{COORDINATOR.__file__} --run", f"{COORDINATOR.__file__} --child",
        ],
    }
    path = _write(tmp_path / "protocol.json", protocol)
    port = SimpleNamespace(validate_frozen_runner=lambda *_args: None)
    monkeypatch.setattr(COORDINATOR, "load_module", lambda *_args: port)
    monkeypatch.setattr(COORDINATOR, "_mapping_closure", lambda *_args: None)
    monkeypatch.setattr(COORDINATOR, "_staging_closure", lambda *_args: None)
    monkeypatch.setattr(COORDINATOR.importlib.metadata, "version", lambda _name: "test")
    torch_before = "torch" in sys.modules
    validated = COORDINATOR.validate_protocol(path, output, child=False)
    assert validated["protocol_sha256"] == COORDINATOR.file_sha256(path)
    assert ("torch" in sys.modules) == torch_before


def test_nvidia_snapshot_uses_uuid_process_rows() -> None:
    outputs = iter([
        "0, H100, GPU-zero, 580.1, 81559, 10000\n"
        "1, H100, GPU-one, 580.1, 81559, 62599\n",
        "GPU-one, 68068, /service/python, 18472\n",
    ])

    def run(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(stdout=next(outputs))

    device = SimpleNamespace(
        parse_gpu_rows=lambda text: [
            {"index": int(row.split(",")[0]), "uuid": row.split(",")[2].strip()}
            for row in text.splitlines()
        ],
        parse_process_rows=lambda _text: [{"gpu_uuid": "GPU-one", "pid": 68068}],
    )
    result = COORDINATOR.nvidia_snapshot(device, runner=run)
    assert result["gpu"] == {"index": 1, "uuid": "GPU-one"}
    assert result["processes"][0]["pid"] == 68068


def test_actual_stager_receipt_shape_is_accepted(tmp_path: Path) -> None:
    stager = _load("mechanism_actual_input_stager_test", "input-staging-v1.py")
    manifest_path = HERE / "staging-upload-manifest-v1.json"
    manifest = stager.load_manifest(manifest_path)
    receipt_path = tmp_path / "receipt.json"
    receipt = stager.write_receipt(
        receipt_path, manifest_path=manifest_path, manifest=manifest,
        host="192.222.52.111", destination_root=Path(COORDINATOR.STAGING_DESTINATION),
        result={"files": 35, "bytes": COORDINATOR.STAGED_INPUT_BYTES},
    )
    COORDINATOR.validate_staging_receipt(receipt, manifest_path, HERE / "input-staging-v1.py")
    changed = dict(receipt)
    changed["all_file_hashes_and_sizes_verified"] = False
    with pytest.raises(ValueError, match="receipt"):
        COORDINATOR.validate_staging_receipt(
            changed, manifest_path, HERE / "input-staging-v1.py",
        )


def test_actual_bound_helper_imports_and_runtime_call_signatures() -> None:
    diversity = HERE.parents[1]
    cross_family = HERE.parents[2]
    modules = {
        "prepare": _load("mechanism_actual_prepare_api", "../prepare.py"),
        "score": _load("mechanism_actual_score_api", "../score.py"),
        "numerical": _load("mechanism_actual_numerical_api", "../runner.py"),
        "storage": _load("mechanism_actual_storage_api", str(diversity / "capture_storage.py")),
        "codec": _load("mechanism_actual_codec_api", str(
            cross_family / "long-context-curriculum-v1/lossless-captures-v1/capture_codec.py"
        )),
        "capture_data": _load("mechanism_actual_capture_data_api", str(
            cross_family / "long-context-curriculum-v1/training-v1/curriculum_data.py"
        )),
        "helper": _load("mechanism_actual_archive_helper_api", str(
            cross_family / "length-sweep-v1/run.py"
        )),
    }
    expected = {
        ("prepare", "load_verified_inputs"): ["train_cases_path", "data_manifest_path",
                                                "capture_manifest_path"],
        ("prepare", "select_balanced_cases"): ["cases"],
        ("prepare", "transplant_kv"): ["predicted", "donor", "rows"],
        ("score", "score_rows"): ["cases", "rows", "output", "expected_vocab"],
        ("codec", "decode_to_verified_spool"): ["source", "metadata", "spool_dir"],
        ("capture_data", "capture_manifest_entry"): [
            "shard_path", "root", "index", "case_id", "capture", "geometry",
        ],
        ("helper", "load_archived_implementation"): ["protocol"],
    }
    for (module_name, function_name), names in expected.items():
        signature = inspect.signature(getattr(modules[module_name], function_name))
        assert list(signature.parameters) == names
    assert list(inspect.signature(modules["numerical"].DiagnosticRuntime).parameters) == [
        "target", "target_tokenizer", "mapper", "captures", "implementation",
        "transplant_kv", "checkpoint_binding", "checkpoint_metadata", "device", "sync",
    ]
    assert list(inspect.signature(modules["capture_data"].CaptureGeometry).parameters) == [
        "source_layers", "source_width", "target_layers", "target_width",
        "source_dtype", "target_dtype",
    ]
    assert hasattr(modules["storage"], "CompressedCaptureStore")


def test_disk_admission_credits_only_committed_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "evaluation"
    logits = output / "last-suffix-logits"
    logits.mkdir(parents=True)
    _write(logits / "one.pt", b"1234")
    monkeypatch.setattr(COORDINATOR.shutil, "disk_usage", lambda _path: SimpleNamespace(
        free=COORDINATOR.STAGE_FREE_BYTES - 4,
    ))
    record = COORDINATOR.disk_admission(output, "repeat")
    assert record["committed_logit_bytes"] == 4
    monkeypatch.setattr(COORDINATOR.shutil, "disk_usage", lambda _path: SimpleNamespace(
        free=COORDINATOR.STAGE_FREE_BYTES - 5,
    ))
    with pytest.raises(RuntimeError, match="disk admission"):
        COORDINATOR.disk_admission(output, "repeat")


class FakeCodec:
    @staticmethod
    @contextmanager
    def decode_to_verified_spool(_path: Path, _metadata: Any, *, spool_dir: Path) -> Iterator[Path]:
        raw = _write(spool_dir / "decoded.pt", b"raw")
        try:
            yield raw
        finally:
            raw.unlink()


def test_selected_capture_store_opens_only_bound_selected_indices(tmp_path: Path) -> None:
    root, scratch = tmp_path / "captures", tmp_path / "scratch"
    scratch.mkdir()
    entries = []
    selected = []
    for index in range(256):
        path = root / "shards" / f"{index:05d}.pt.zlib"
        codec = {"compressed": {"bytes": 1, "sha256": "a" * 64},
                 "raw": {"bytes": 3, "sha256": "b" * 64}}
        entries.append({"index": index, "case_id": f"case-{index}",
                        "path": f"shards/{index:05d}.pt.zlib", "codec": codec,
                        "source": {"shape": [22, 1, 512]},
                        "target": {"shape": [36, 1, 2048]},
                        "source_tokens": 1, "target_tokens": 1})
        if index < 24:
            _write(path)
            selected.append({"capture_index": index, "case_id": f"case-{index}",
                             "path": str(path), "bytes": 1, "sha256": "a" * 64})
    released: list[int] = []

    class FakeTensor:
        dtype = "torch.bfloat16"
        shape = (22, 1, 512)
        device = SimpleNamespace(type="cpu")

        def __init__(self, value: int, *, independent: bool = False) -> None:
            self.value, self.independent = value, independent

        def detach(self) -> FakeTensor:
            return self

        def clone(self) -> FakeTensor:
            return FakeTensor(self.value, independent=True)

    class LoadedCapture(dict[str, Any]):
        def __del__(self) -> None:
            released.append(1)

    def load(*_args: Any, **_kwargs: Any) -> LoadedCapture:
        return LoadedCapture(source=FakeTensor(7), target=object())

    torch = SimpleNamespace(
        load=load,
        equal=lambda left, right: left.value == right.value,
    )
    capture_data = SimpleNamespace(capture_manifest_entry=lambda *_args, **_kwargs: {
        "bytes": 3, "sha256": "b" * 64, "source": {"shape": [22, 1, 512]},
        "target": {"shape": [36, 1, 2048]}, "source_tokens": 1, "target_tokens": 1,
    })
    store = COORDINATOR.SelectedCaptureStore(
        {"captures": entries}, selected, capture_root=root, scratch=scratch,
        codec=FakeCodec, capture_data=capture_data, geometry=object(), torch_module=torch,
    )
    with store.open_verified(0) as capture:
        assert not (scratch / "decoded.pt").exists()
        assert released == [1]
        assert set(capture) == {"source"}
        assert capture["source"].independent
        assert capture["source"].value == 7
    assert not list(scratch.iterdir())
    with store.open_verified(1) as capture:
        assert released == [1, 1]
        assert not list(scratch.iterdir())
        assert capture["source"].independent
    with pytest.raises(IndexError, match="not selected"):
        with store.open_verified(24):
            pass


def test_execute_stage_persists_success_and_failure(tmp_path: Path) -> None:
    success = tmp_path / "success"
    assert COORDINATOR.execute_stage(success, lambda: {"rows": 240}) == 0
    assert json.loads((success / "DONE.json").read_text()) == {"rows": 240}
    failure = tmp_path / "failure"

    def fail() -> dict[str, Any]:
        raise RuntimeError("synthetic")

    assert COORDINATOR.execute_stage(failure, fail) == 1
    assert "synthetic" in json.loads((failure / "FAILED.json").read_text())["error"]
    assert json.loads((failure / "exit.json").read_text())["exit_code"] == 1


def test_evaluation_failure_still_runs_boundary_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "evaluation"
    output.mkdir()
    mapping = _write(tmp_path / "mapping.json", {})
    cleanup_calls: list[bool] = []

    class Boundary:
        def __init__(self, **_kwargs: Any) -> None:
            self.state = "new"

        def cleanup(self) -> dict[str, int]:
            cleanup_calls.append(True)
            self.state = "cleaned"
            return {"allocated_bytes": 0, "reserved_bytes": 0}

    device = SimpleNamespace(CUDADeviceBoundary=Boundary)
    monkeypatch.setattr(COORDINATOR, "load_module", lambda *_args: device)

    def construct(_validated: Any, _output: Path, boundary: Any) -> Any:
        boundary.state = "running"
        return object(), object(), []

    monkeypatch.setattr(COORDINATOR, "construct_runtime", construct)
    validated = {
        "protocol": {"bindings": {"numerical_runner": {}, "input_mapping": {}}},
        "paths": {"device_adapter": tmp_path / "device.py", "input_mapping": mapping},
        "metadata": {},
        "port": SimpleNamespace(execute_cuda_diagnostic=lambda *_args: (_ for _ in ()).throw(
            RuntimeError("mid-repeat failure")
        )),
    }
    with pytest.raises(RuntimeError, match="mid-repeat failure"):
        COORDINATOR.evaluate(validated, output)
    assert cleanup_calls == [True]
    assert json.loads((output / "cleanup.json").read_text())["allocated_bytes"] == 0


class FakeProcess:
    def __init__(self, *, code: int = 0, error: BaseException | None = None) -> None:
        self.pid, self.code, self.error, self.waited = 4321, code, error, 0

    def wait(self, timeout: float | None = None) -> int:
        self.waited += 1
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        return self.code


def test_supervisor_keeps_waiting_when_launch_record_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess()
    streams = {name: (tmp_path / name).open("x+") for name in ("launch", "exit")}
    calls = {"count": 0}
    real = LAUNCH._write

    def flaky(stream: Any, value: Any) -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("launch record failed")
        real(stream, value)

    monkeypatch.setattr(LAUNCH, "_write", flaky)
    monkeypatch.setattr(LAUNCH, "_group_alive", lambda _group: False)
    monkeypatch.setattr(LAUNCH, "_process_conflicts", lambda _patterns: [])
    try:
        assert LAUNCH.supervise(process, streams, {"driver_process_group": process.pid},
                                {"conflict_process_patterns": []}) == 1
        assert process.waited == 1
    finally:
        for stream in streams.values():
            stream.close()


def test_spawn_failure_writes_durable_terminal_records_without_process(
    tmp_path: Path,
) -> None:
    streams = {name: (tmp_path / name).open("x+")
               for name in ("log", "launch", "exit")}

    def fail_spawn(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("synthetic spawn failure")

    try:
        assert LAUNCH.spawn_and_supervise(
            ["python", "driver.py"], {}, 7, streams, {"schema": "launch"},
            {"conflict_process_patterns": []}, popen=fail_spawn,
        ) == 1
        streams["launch"].seek(0)
        streams["exit"].seek(0)
        launch = json.load(streams["launch"])
        exit_record = json.load(streams["exit"])
        assert launch["driver_pid"] is None and "synthetic spawn failure" in launch["spawn_error"]
        assert exit_record["exit_code"] == 1
        assert exit_record["process_release"]["released"] is True
    finally:
        for stream in streams.values():
            stream.close()


def test_supervisor_timeout_reaps_only_owned_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess(error=subprocess.TimeoutExpired("driver", 1))
    streams = {name: (tmp_path / name).open("x+") for name in ("launch", "exit")}
    reaped: list[tuple[Any, int]] = []
    real_reap = LAUNCH.reap_owned_group
    monkeypatch.setattr(LAUNCH, "reap_owned_group", lambda proc, group: reaped.append((proc, group)))
    monkeypatch.setattr(LAUNCH, "_group_alive", lambda _group: False)
    monkeypatch.setattr(LAUNCH, "_process_conflicts", lambda _patterns: [])
    try:
        assert LAUNCH.supervise(process, streams, {"driver_process_group": process.pid},
                                {"conflict_process_patterns": []}) == 1
        assert reaped == [(process, process.pid)]
        with pytest.raises(RuntimeError, match="not owned"):
            real_reap(process, process.pid + 1)
    finally:
        for stream in streams.values():
            stream.close()
