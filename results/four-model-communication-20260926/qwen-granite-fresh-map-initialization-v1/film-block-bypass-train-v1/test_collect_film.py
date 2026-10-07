from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load("film_collector_under_test", HERE / "collect_film.py")
comparison = load("film_comparison_for_collector", HERE / "compare_film.py")


def binding(raw: bytes, path: str) -> dict[str, Any]:
    return {
        "path": path,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


FAKE_PRODUCER = b"""import json
def validate_outputs(config, metadata, *, accepted_context, comparator):
    del config, accepted_context
    rows = {
        condition: [json.loads(line) for line in metadata[f"diagnostic/{condition}-measurements.jsonl"].splitlines()]
        for condition in ("LEARNED_FILM_BLOCK", "FILM_BLOCK_BYPASS")
    }
    cases = json.loads(metadata["fixture-cases.json"])["cases"] if "fixture-cases.json" in metadata else [
        {"id": row["case_id"], "article_sha256": row["article_sha256"], "prefix_bucket": row["bucket"], "study_split": "training"}
        for row in rows["LEARNED_FILM_BLOCK"]
    ]
    summary = comparator.summarize(rows, cases)
    if json.loads(metadata["diagnostic/summary.json"]) != summary:
        raise ValueError("summary changed")
    result = json.loads(metadata["result.json"])
    source = json.loads(metadata["measurement-source-identities.json"])
    if result.get("condition_rows") != 64 or result.get("resource_rows") != 102:
        raise ValueError("count changed")
    if source != {"source_only": True, "files_statted": 32, "files_hashed": 0}:
        raise ValueError("source proof changed")
    return summary
"""


def cases() -> list[dict[str, Any]]:
    return [
        {
            "id": f"case-{index:02d}",
            "article_sha256": f"{index + 1:064x}",
            "prefix_bucket": comparison.BUCKETS[index // 16],
            "study_split": "training",
        }
        for index in range(32)
    ]


def rows() -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for condition in comparison.CONDITIONS:
        mapped_kl = 0.10 if condition == comparison.CONTROL else 0.07
        output[condition] = []
        for case in cases():
            arms = {
                name: {
                    "film_condition": condition,
                    "kl": mapped_kl
                    if name == "mapped_correct_source"
                    else mapped_kl + 0.5,
                    "nll_delta": 0.01 if name == "mapped_correct_source" else 0.5,
                    "evidence": {"purpose": name, "source_only": True},
                }
                for name in comparison.ARMS
            }
            output[condition].append(
                {
                    "case_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "bucket": case["prefix_bucket"],
                    "condition": condition,
                    "parity": {"passed": True},
                    "arms": arms,
                    **comparison.FLAGS,
                }
            )
    return output


def raw_metadata() -> dict[str, bytes]:
    observed = rows()
    result = {"condition_rows": 64, "resource_rows": 102}
    metadata = {name: b"{}\n" for name in collector.PRODUCER_FILES}
    metadata["result.json"] = json.dumps(result).encode()
    metadata["measurement-source-identities.json"] = json.dumps(
        {"source_only": True, "files_statted": 32, "files_hashed": 0}
    ).encode()
    metadata["resources.jsonl"] = b"{}\n" * 102
    for condition in comparison.CONDITIONS:
        metadata[f"diagnostic/{condition}-measurements.jsonl"] = b"".join(
            json.dumps(row, sort_keys=True).encode() + b"\n"
            for row in observed[condition]
        )
    metadata["diagnostic/summary.json"] = json.dumps(
        comparison.summarize(observed, cases()), sort_keys=True
    ).encode()
    metadata["RUN.json"] = json.dumps(
        {"pid": 99_999_992, "started_unix": 1.25}
    ).encode()
    metadata["WORK-COMPLETE.json"] = json.dumps(
        {"pid": 99_999_992, "completed_unix": 1.75}
    ).encode()
    return metadata


def transport_metadata(
    config_sha: str, config: Mapping[str, Any], producer: Mapping[str, bytes]
) -> dict[str, bytes]:
    flags = comparison.FLAGS
    run = json.loads(producer["RUN.json"])
    work = json.loads(producer["WORK-COMPLETE.json"])
    child_pid = int(run["pid"])
    monitor_pid = child_pid - 1
    launch = {
        "pid": child_pid,
        "monitor_pid": monitor_pid,
        "started_unix": float(run["started_unix"]) - 0.25,
        "timeout_seconds": 600.0,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    dispatch = {
        "schema": "qwen-granite-film-block-bypass-train-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": float(run["started_unix"]) - 0.5,
        "config_sha256": config_sha,
        "output": str(config["output_root"]) + "/run-v1",
        **flags,
    }
    monitor = {
        **dispatch,
        "schema": "qwen-granite-film-block-bypass-train-monitor-launch/v1",
        "arguments": [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            config["code"]["launcher"]["path"],
            "--config",
            config["config_path"],
            "--config-sha256",
            config_sha,
            "--monitor",
        ],
    }
    exit_ = {
        **launch,
        "finished_unix": float(work["completed_unix"]) + 0.25,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    return {
        "dispatch.json": json.dumps(dispatch).encode(),
        "monitor-launch.json": json.dumps(monitor).encode(),
        "monitor.log": b"",
        "launch.json": json.dumps(launch).encode(),
        "run.log": b"",
        "exit.json": json.dumps(exit_).encode(),
    }


def context() -> dict[str, Any]:
    comparator_raw = (HERE / "compare_film.py").read_bytes()
    collector_raw = (HERE / "collect_film.py").read_bytes()
    accepted = {
        "stage1_selection": b'{"selection":true}\n',
        "stage1_physical_closure": b'{"physical":true}\n',
        "checkpoint_stat_identity": b'{"file":{}}\n',
        "accepted_target_model_manifest": b'{"model":true}\n',
        "normalized_metadata": b'{"endpoint":true}\n',
    }
    producer_binding = binding(FAKE_PRODUCER, "/remote/code-v1/diagnose_film.py")
    comparator_binding = binding(comparator_raw, "/remote/code-v1/compare_film.py")
    collector_binding = binding(collector_raw, "/remote/code-v1/collect_film.py")
    config: dict[str, Any] = {
        "output_root": "/remote/attempt-v1",
        "lock": {"path": "/tmp/film-test.lock", "device": 1, "inode": 2},
        "code": {
            "driver": producer_binding,
            "launcher": {
                "path": "/remote/code-v1/bounded_launcher.py",
                "bytes": 1,
                "sha256": "0" * 64,
            },
            "collector": collector_binding,
        },
        "film_comparator": comparator_binding,
    }
    config.update(
        {
            name: binding(raw, f"/remote/code-v1/{name}.json")
            for name, raw in accepted.items()
        }
    )
    config_raw = json.dumps(config, sort_keys=True).encode()
    return {
        "config_raw": config_raw,
        "producer_raw": FAKE_PRODUCER,
        "comparator_raw": comparator_raw,
        "collector_raw": collector_raw,
        "config_binding": binding(config_raw, "/remote/code-v1/protocol.json"),
        "producer_binding": producer_binding,
        "comparator_binding": comparator_binding,
        "collector_binding": collector_binding,
        **{name + "_raw": raw for name, raw in accepted.items()},
    }


def bind_active_config(metadata: dict[str, bytes], config_sha: str) -> None:
    for name in ("RUN.json", "result.json", "WORK-COMPLETE.json"):
        value = json.loads(metadata[name])
        value["config_sha256"] = config_sha
        metadata[name] = (
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        )
    work = json.loads(metadata["WORK-COMPLETE.json"])
    work["result"] = binding(
        metadata["result.json"], "/remote/attempt-v1/run-v1/result.json"
    )
    metadata["WORK-COMPLETE.json"] = (
        json.dumps(work, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    result = json.loads(metadata["result.json"])
    metadata["result.json"] = (
        json.dumps(result, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )
    work = json.loads(metadata["WORK-COMPLETE.json"])
    work["result"] = binding(
        metadata["result.json"], "/remote/attempt-v1/run-v1/result.json"
    )
    metadata["WORK-COMPLETE.json"] = (
        json.dumps(work, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    )


def response(
    ctx: Mapping[str, Any], *, metadata: dict[str, bytes] | None = None
) -> bytes:
    producer = raw_metadata() if metadata is None else metadata
    config_sha = hashlib.sha256(ctx["config_raw"]).hexdigest()
    bind_active_config(producer, config_sha)
    config = json.loads(ctx["config_raw"])
    config["config_path"] = ctx["config_binding"]["path"]
    transport = transport_metadata(config_sha, config, producer)
    run = json.loads(producer["RUN.json"])
    task_pids = [int(run["pid"]) - 1, int(run["pid"])]

    def records(
        values: Mapping[str, bytes], order: tuple[str, ...]
    ) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "raw_base64": base64.b64encode(values[name]).decode(),
            }
            for name in order
        ]

    return json.dumps(
        {
            "schema": "qwen-granite-film-block-bypass-train-remote-collection/v1",
            "metadata": records(producer, collector.PRODUCER_FILES),
            "transport": records(transport, collector.TRANSPORT_FILES),
            "task_pids_absent": task_pids,
            "lock_free": True,
            "gpu_owners": [],
        },
        sort_keys=True,
    ).encode()


def test_collect_persists_raw_then_recovery_uses_no_transport(tmp_path: Path) -> None:
    ctx = context()
    calls = []

    def remote(script: str) -> subprocess.CompletedProcess[bytes]:
        calls.append(script)
        assert "PRODUCER" in script and "rglob" not in script and "glob(" not in script
        return subprocess.CompletedProcess([], 0, response(ctx), b"")

    metadata, physical = collector.collect(tmp_path, remote, ctx)
    assert len(metadata) == 24
    assert physical["metadata_files"] == 24
    assert (tmp_path / "collection-v1.stdout").read_bytes() == response(ctx)
    recovered = collector.recover_from_raw(tmp_path, ctx)
    assert recovered == (metadata, physical)
    assert len(calls) == 1


def test_actual_builder_payload_compiles_reviewed_replay_chain() -> None:
    builder = load("film_builder_for_collector", HERE / "build_film_bundle.py")
    payload = builder.build_payload(builder.snapshot_sources())
    files = payload["files"]
    config = payload["config"]
    ctx = {
        "config_raw": files["protocol-gh200-v1.json"],
        "producer_raw": files["diagnose_film.py"],
        "comparator_raw": files["compare_film.py"],
        "collector_raw": files["collect_film.py"],
        "config_binding": payload["config_binding"],
        "producer_binding": config["code"]["driver"],
        "comparator_binding": config["film_comparator"],
        "collector_binding": config["code"]["collector"],
        "stage1_selection_raw": files["stage1-selection.json"],
        "stage1_physical_closure_raw": files["stage1-physical.json"],
        "checkpoint_stat_identity_raw": files["checkpoint-stat-identity.json"],
        "accepted_target_model_manifest_raw": files["accepted-target-model.json"],
        "normalized_metadata_raw": files["normalized-metadata.json"],
    }
    validated, producer, comparator_module, accepted = collector._validate_context(ctx)
    assert validated == config
    assert callable(producer.validate_outputs)
    assert callable(comparator_module.summarize)
    assert set(accepted) == {
        "stage1_selection",
        "stage1_physical_closure",
        "checkpoint_stat_identity",
        "accepted_target_model_manifest",
        "normalized_metadata",
    }


def test_coherently_rebound_collector_bytes_cannot_execute() -> None:
    ctx = context()
    changed = bytearray(ctx["collector_raw"])
    changed[-1] = 32 if changed[-1] != 32 else 10
    changed_raw = bytes(changed)
    changed_binding = binding(changed_raw, ctx["collector_binding"]["path"])
    config = json.loads(ctx["config_raw"])
    config["code"]["collector"] = changed_binding
    config_raw = json.dumps(config, sort_keys=True).encode()
    ctx.update(
        collector_raw=changed_raw,
        collector_binding=changed_binding,
        config_raw=config_raw,
        config_binding=binding(config_raw, ctx["config_binding"]["path"]),
    )
    with pytest.raises(collector.FilmCollectionError, match="executing collector"):
        collector._validate_context(ctx)


def test_actual_producer_shaped_metadata_passes_full_collector_replay(
    tmp_path: Path,
) -> None:
    builder = load("film_builder_actual_replay", HERE / "build_film_bundle.py")
    producer_tests = load("film_producer_fixture", HERE / "test_diagnose_film.py")
    payload = builder.build_payload(builder.snapshot_sources())
    files, config = payload["files"], payload["config"]
    ctx = {
        "config_raw": files["protocol-gh200-v1.json"],
        "producer_raw": files["diagnose_film.py"],
        "comparator_raw": files["compare_film.py"],
        "collector_raw": files["collect_film.py"],
        "config_binding": payload["config_binding"],
        "producer_binding": config["code"]["driver"],
        "comparator_binding": config["film_comparator"],
        "collector_binding": config["code"]["collector"],
        "stage1_selection_raw": files["stage1-selection.json"],
        "stage1_physical_closure_raw": files["stage1-physical.json"],
        "checkpoint_stat_identity_raw": files["checkpoint-stat-identity.json"],
        "accepted_target_model_manifest_raw": files["accepted-target-model.json"],
        "normalized_metadata_raw": files["normalized-metadata.json"],
    }
    accepted = {
        "stage1_selection": ctx["stage1_selection_raw"],
        "stage1_physical_closure": ctx["stage1_physical_closure_raw"],
        "checkpoint_stat_identity": ctx["checkpoint_stat_identity_raw"],
        "accepted_target_model_manifest": ctx["accepted_target_model_manifest_raw"],
        "normalized_metadata": ctx["normalized_metadata_raw"],
    }
    producer_metadata = producer_tests.producer_metadata_fixture(config, accepted)
    observed, physical = collector.collect(
        tmp_path,
        lambda _: subprocess.CompletedProcess(
            [], 0, response(ctx, metadata=producer_metadata), b""
        ),
        ctx,
    )
    assert len(observed) == 24
    assert physical["cases"] == 32
    assert physical["historical_tensor_files_hashed"] == 0


def test_actual_remote_script_reads_only_exact_allowlist(tmp_path: Path) -> None:
    remote = tmp_path / "attempt-v1"
    run = remote / "run-v1"
    run.mkdir(parents=True)
    producer = raw_metadata()
    fixture_config = json.loads(context()["config_raw"])
    fixture_config["config_path"] = "/remote/code-v1/protocol.json"
    transport = transport_metadata("a" * 64, fixture_config, producer)
    for name, raw in {
        **{f"run-v1/{k}": v for k, v in producer.items()},
        **transport,
    }.items():
        path = remote / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    lock_path = tmp_path / "gpu.lock"
    lock_path.write_bytes(b"")
    identity = lock_path.stat()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text("#!/bin/sh\nexit 0\n")
    fake_smi.chmod(0o755)
    script = collector._remote_source(
        str(remote),
        {
            "path": str(lock_path),
            "device": identity.st_dev,
            "inode": identity.st_ino,
        },
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PATH": str(fake_bin)},
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode()
    observed = json.loads(completed.stdout)
    assert [row["name"] for row in observed["metadata"]] == list(
        collector.PRODUCER_FILES
    )
    assert [row["name"] for row in observed["transport"]] == list(
        collector.TRANSPORT_FILES
    )
    assert observed["lock_free"] is True and observed["gpu_owners"] == []


def test_nonzero_remote_preserves_exact_raw_before_failure(tmp_path: Path) -> None:
    ctx = context()
    with pytest.raises(collector.FilmCollectionError, match="failed with 7"):
        collector.collect(
            tmp_path,
            lambda _: subprocess.CompletedProcess([], 7, b"partial\xff", b"error\xfe"),
            ctx,
        )
    assert (tmp_path / "collection-v1.stdout").read_bytes() == b"partial\xff"
    assert (tmp_path / "collection-v1.stderr").read_bytes() == b"error\xfe"


@pytest.mark.parametrize(
    ("failure", "message"),
    (
        ("nan", "finite scalar"),
        ("counts", "count changed"),
        ("source", "source proof changed"),
        ("control", "source controls failed"),
        ("parity", "condition row or parity"),
    ),
)
def test_semantic_hostiles_fail_local_replay(
    tmp_path: Path, failure: str, message: str
) -> None:
    ctx = context()
    metadata = raw_metadata()
    if failure in {"nan", "control", "parity"}:
        name = "diagnostic/FILM_BLOCK_BYPASS-measurements.jsonl"
        changed = [json.loads(line) for line in metadata[name].splitlines()]
        if failure == "nan":
            changed[0]["arms"]["mapped_correct_source"]["kl"] = float("nan")
        elif failure == "control":
            changed[0]["arms"]["physical_source_zero"]["kl"] = 0.0
        else:
            changed[0]["parity"]["passed"] = False
        metadata[name] = b"".join(json.dumps(row).encode() + b"\n" for row in changed)
    elif failure == "counts":
        result = json.loads(metadata["result.json"])
        result["condition_rows"] = 63
        metadata["result.json"] = json.dumps(result).encode()
    else:
        metadata["measurement-source-identities.json"] = b'{"source_only":false}'
    with pytest.raises((collector.FilmCollectionError, ValueError), match=message):
        collector.collect(
            tmp_path,
            lambda _: subprocess.CompletedProcess(
                [], 0, response(ctx, metadata=metadata), b""
            ),
            ctx,
        )


def test_changed_lifecycle_is_rejected(tmp_path: Path) -> None:
    ctx = context()
    raw = json.loads(response(ctx))
    exit_record = next(row for row in raw["transport"] if row["name"] == "exit.json")
    exit_value = json.loads(base64.b64decode(exit_record["raw_base64"]))
    exit_value["child_reaped"] = False
    exit_record["raw_base64"] = base64.b64encode(
        json.dumps(exit_value).encode()
    ).decode()
    with pytest.raises(collector.FilmCollectionError, match="lifecycle"):
        collector.collect(
            tmp_path,
            lambda _: subprocess.CompletedProcess([], 0, json.dumps(raw).encode(), b""),
            ctx,
        )


@pytest.mark.parametrize("failure", ("pid", "time"))
def test_transport_cannot_rebind_producer_lifecycle(
    tmp_path: Path, failure: str
) -> None:
    ctx = context()
    raw = json.loads(response(ctx))
    records = {row["name"]: row for row in raw["transport"]}

    def value(name: str) -> dict[str, Any]:
        return json.loads(base64.b64decode(records[name]["raw_base64"]))

    def replace(name: str, current: Mapping[str, Any]) -> None:
        records[name]["raw_base64"] = base64.b64encode(
            json.dumps(current).encode()
        ).decode()

    dispatch, monitor = value("dispatch.json"), value("monitor-launch.json")
    launch, exit_ = value("launch.json"), value("exit.json")
    if failure == "pid":
        dispatch["monitor_pid"] = monitor["monitor_pid"] = 88_888_881
        launch["monitor_pid"] = exit_["monitor_pid"] = 88_888_881
        launch["pid"] = exit_["pid"] = 88_888_882
        raw["task_pids_absent"] = [88_888_881, 88_888_882]
    else:
        launch["started_unix"] = exit_["started_unix"] = 1.5
    for name, current in (
        ("dispatch.json", dispatch),
        ("monitor-launch.json", monitor),
        ("launch.json", launch),
        ("exit.json", exit_),
    ):
        replace(name, current)
    with pytest.raises(collector.FilmCollectionError, match="producer and launcher"):
        collector.collect(
            tmp_path,
            lambda _: subprocess.CompletedProcess([], 0, json.dumps(raw).encode(), b""),
            ctx,
        )
