"""One-shot paired training deployment using the accepted immutable transport."""

from __future__ import annotations
import argparse
import ctypes
import math
from typing import Any, Mapping
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import tarfile
import tempfile
import time
import types

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
STUDY = ROOT.parent
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/matched-training-v1"
E_REMOTE = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/evaluation-v1"
)
D = BASE / "qwen-granite-cache-error-decomposition-v1"
E = BASE / "qwen-granite-direct-map-quality-v1/evaluation-v1"
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)


def accepted_operator():
    path = D / "operate_decomposition.py"
    raw = read_regular(path)
    expected = json.loads(read_regular(D / "operator-independent-review-v1.json"))
    keys = {
        "approved",
        "files",
        "pyright_errors",
        "reviewed_by",
        "ruff_clean",
        "schema",
        "scope",
        "tests_passed",
        "verdict",
        *FLAGS,
    }
    if (
        set(expected) != keys
        or expected["schema"]
        != "qwen-granite-cache-error-decomposition-operator-code-review/v1"
        or expected["verdict"] != "APPROVE"
        or expected["approved"] is not True
        or expected["reviewed_by"] != "/root/local_probe_review"
    ):
        raise ValueError("accepted transport review changed")
    false_flags(expected)
    if set(expected["files"]) != {
        "operate_decomposition.py",
        "test_operate_decomposition.py",
    }:
        raise ValueError("accepted transport inventory changed")
    record = expected["files"][path.name]
    if (
        hashlib.sha256(raw).hexdigest()
        != "f108f1c9101bdb9aa4427b4143f333aeccd4065dbeade12f6c6f16310c12bdd3"
        or record != binding(raw, path)
    ):
        raise ValueError("accepted operator changed")
    module = types.ModuleType("accepted_decomposition_operations")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def identity(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_mode


def read_regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code required")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        if (
            identity(before) != identity(os.fstat(fd))
            or identity(before) != identity(path.lstat())
            or len(raw) != before.st_size
        ):
            raise ValueError("metadata/code changed during snapshot")
        return raw
    finally:
        os.close(fd)


def binding(raw, path):
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


CODE_NAMES = {
    "training_phase.py",
    "pure_kl_training.py",
    "train_initialized_arm.py",
    "bounded_launcher.py",
    "collect_training.py",
    "build_training_bundle.py",
}


def review_gate(review, kind, payload_keys):
    if (
        set(review)
        != {"schema", "verdict", "approved", "reviewed_by", *payload_keys, *FLAGS}
        or review.get("schema")
        != f"qwen-granite-fresh-map-matched-training-{kind}-review/v1"
        or review.get("verdict") != "APPROVE"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
    ):
        raise ValueError("exact independent review required: " + kind)
    false_flags(review)


def cohort_gate(snap):
    """Require the independently accepted, outcome-blind cohort before dispatch."""
    path = STUDY / "cohort-v1/cohort-independent-acceptance-v1.json"
    raw, acceptance_binding = snap.get(path)
    value = json.loads(raw)
    if (
        value.get("schema")
        != "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
        or value.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or value.get("approved") is not True
        or value.get("reviewed_by") != "/root/local_probe_review"
        or type(value.get("cases")) is not int
        or value["cases"] != 64
        or value.get("fresh_dev") is not True
        or value.get("frozen_before_screen_results") is not True
    ):
        raise ValueError("fresh DEV64 independent acceptance required")
    false_flags(value)
    cohort = value.get("cohort", {})
    cohort_path = Path(cohort.get("path", ""))
    if (
        cohort_path != STUDY / "cohort-v1/data-v1/cases-v1.json"
        or cohort_path.suffix != ".json"
    ):
        raise ValueError("cohort path outside fixed namespace")
    _, observed = snap.get(cohort_path)
    if observed != cohort:
        raise ValueError("accepted DEV64 cohort changed")
    return dict(acceptance=acceptance_binding, cohort=observed)


def build_payload(d, snap):
    builder_path = ROOT / "build_training_bundle.py"
    builder_raw, builder_binding = snap.get(builder_path)
    review = json.loads(snap.get(ROOT / "code-independent-review-v1.json")[0])
    review_gate(review, "code", {"files"})
    if set(review.get("files", {})) != CODE_NAMES:
        raise ValueError("code review inventory changed")
    for name in CODE_NAMES:
        _, current = snap.get(ROOT / name)
        if review["files"][name] != current:
            raise ValueError("unreviewed code " + name)
    if review["files"]["build_training_bundle.py"] != builder_binding:
        raise ValueError("builder review changed")
    builder = types.ModuleType("reviewed_paired_training_builder")
    builder.__file__ = str(builder_path)
    exec(compile(builder_raw, str(builder_path), "exec"), builder.__dict__)
    payload, config = builder.prepare_payload()
    resource = json.loads(payload["resource-review.json"])
    if (
        set(resource)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "projection",
            "report",
            "reviewed_at_utc",
            *FLAGS,
        }
        or resource.get("schema")
        != "qwen-granite-fresh-map-matched-training-resource-review/v1"
        or resource.get("verdict")
        != "APPROVE_FIXED_PAIRED_TRAINING_RESOURCE_PROJECTION"
        or resource.get("approved") is not True
        or resource.get("reviewed_by") != "/root/local_probe_review"
    ):
        raise ValueError("independent resource review required")
    false_flags(resource)
    _, projection_binding = snap.get(ROOT / "resource-projection-v1.json")
    if resource.get("projection") != projection_binding:
        raise ValueError("resource projection changed")
    if resource.get("report") != snap.get(ROOT / "RESOURCE-PROJECTION.md")[1]:
        raise ValueError("resource report changed")
    config_raw = payload["protocol-gh200-v1.json"]
    payload["code-review.json"] = d.canonical(review)
    again, repeated_config = builder.prepare_payload()
    if repeated_config != config or any(
        payload[name] != raw for name, raw in again.items()
    ):
        raise ValueError("payload inputs changed during review")
    snap.revalidate()
    return payload, config_raw


def _rename_noreplace(source, destination):
    # Same atomic no-replace primitive as the accepted cohort freezer.
    libc = ctypes.CDLL(None, use_errno=True)
    if os.uname().sysname == "Darwin":
        function, arguments = (
            getattr(libc, "renamex_np", None),
            (os.fsencode(source), os.fsencode(destination), 4),
        )
    else:
        function, arguments = (
            getattr(libc, "renameat2", None),
            (-100, os.fsencode(source), -100, os.fsencode(destination), 1),
        )
    if function is None or function(*arguments) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def rollback_owned(path, observed, *, directory=False):
    """Quarantine atomically; restore any competitor without replacing its path."""
    quarantine = path.with_name(f".{path.name}.rollback-{os.getpid()}-{time.time_ns()}")
    try:
        _rename_noreplace(path, quarantine)
    except FileNotFoundError:
        return
    moved = quarantine.lstat()
    actual = (moved.st_dev, moved.st_ino) if directory else identity(moved)
    if actual != observed:
        _rename_noreplace(quarantine, path)
        return
    if directory:
        try:
            quarantine.rmdir()  # Preserve concurrent contents, even in our inode.
        except OSError:
            _rename_noreplace(quarantine, path)
            return
    else:
        quarantine.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_freeze(d, payload, artifacts, snap):
    """Stage all bytes, publish exclusive links, and commit the bundle marker last.

    Canonical files are consumable only with bundle-v1.json. Failure removes only
    this transaction's unchanged files; pre-existing or replaced files survive.
    """
    owned = []
    target = ROOT / "upload-v1"
    directory_identity = None
    with tempfile.TemporaryDirectory(prefix=".paired-freeze-", dir=ROOT) as temporary:
        staging = Path(temporary)
        staged_upload = staging / "upload-v1"
        staged_upload.mkdir()
        for name, raw in payload.items():
            d.durable(staged_upload / name, raw)
        for name, raw in artifacts.items():
            d.durable(staging / name, raw)
        for name, raw in payload.items():
            if read_regular(staged_upload / name) != raw:
                raise ValueError("staged payload differs")
        for name, raw in artifacts.items():
            if read_regular(staging / name) != raw:
                raise ValueError("staged artifact differs")
        snap.revalidate()
        try:
            target.mkdir(exist_ok=False)
            directory_identity = (target.stat().st_dev, target.stat().st_ino)
            entries = [
                (staged_upload / name, target / name, raw)
                for name, raw in sorted(payload.items())
            ]
            entries += [
                (staging / name, ROOT / name, raw)
                for name, raw in artifacts.items()
                if name != "bundle-v1.json"
            ]
            entries += [
                (
                    staging / "bundle-v1.json",
                    ROOT / "bundle-v1.json",
                    artifacts["bundle-v1.json"],
                )
            ]
            for source, destination, raw in entries:
                os.link(source, destination)
                observed = identity(destination.lstat())
                owned.append((destination, observed, raw))
                if (
                    read_regular(destination) != raw
                    or identity(destination.lstat()) != observed
                ):
                    raise ValueError("published artifact changed")
            for directory in (target, ROOT):
                fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            snap.revalidate()
            for path, observed, raw in owned:
                if identity(path.lstat()) != observed or read_regular(path) != raw:
                    raise ValueError("publication changed before commit verification")
        except BaseException as primary:
            rollback_errors = []
            for path, observed, _ in reversed(owned):
                try:
                    rollback_owned(path, observed)
                except BaseException as error:
                    rollback_errors.append(repr(error))
            if directory_identity is not None:
                try:
                    rollback_owned(target, directory_identity, directory=True)
                except BaseException as error:
                    rollback_errors.append(repr(error))
            if rollback_errors:
                # Preserve the primary failure and any raced file in quarantine.
                setattr(primary, "rollback_errors", rollback_errors)
            raise


def freeze():
    d = accepted_operator()
    snap = d.transport().Snapshots()
    payload, config_raw = build_payload(d, snap)
    _, operator_binding = snap.get(Path(__file__))
    review = json.loads(snap.get(ROOT / "operator-independent-review-v1.json")[0])
    review_gate(review, "operator", {"operator", "test"})
    if (
        review["operator"] != operator_binding
        or review["test"] != snap.get(ROOT / "test_operate_training.py")[1]
    ):
        raise ValueError("operator independent review required")
    archive_buffer = io.BytesIO()
    with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive_file:
        for name, raw in sorted(payload.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(raw), 0o600
            archive_file.addfile(item, io.BytesIO(raw))
    archive = archive_buffer.getvalue()
    manifest = d.canonical(
        dict(
            schema="selected-layer-upload/v1",
            remote_directory=REMOTE + "/code-v1",
            contains_tensors=False,
            files={
                name: d.binding(raw, REMOTE + "/code-v1/" + name)
                for name, raw in sorted(payload.items())
            },
            **FLAGS,
        )
    )
    bundle = dict(
        schema="qwen-granite-fresh-map-initialization-paired-training-bundle/v1",
        files=len(payload),
        tensor_files=0,
        **FLAGS,
    )
    artifacts = {}
    for key, name, raw in [
        ("config", "protocol-gh200-v1.json", config_raw),
        ("manifest", "upload-manifest-v1.json", manifest),
        ("archive", "code-config-data-v1.tar.gz", archive),
    ]:
        bundle[key] = d.binding(raw, ROOT / name)
        artifacts[name] = raw
    artifacts["bundle-v1.json"] = d.canonical(bundle)
    publish_freeze(d, payload, artifacts, snap)
    return bundle


CPU_HELPERS = sorted(
    [
        "resource_guard",
        "roster_runtime",
        "mesh_architectures",
        "mesh_rendering",
        "continuation_scoring",
        "mesh_adapter",
        "train_core",
        "transfer_runtime",
        "selected_layer_training",
        "fit_probe",
    ]
)
RECEIPT_KEYS = {
    "schema",
    "stage",
    "config_sha256",
    "config",
    "bundle",
    "code_review",
    "started_unix",
    "finished_unix",
    "success",
    "evidence",
    "result",
    "error_type",
    "error",
    *FLAGS,
}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def false_flags(value):
    if any(value.get(k) is not v for k, v in FLAGS.items()):
        raise ValueError("qualification flags changed")


def validate_result(
    stage: str,
    value: Mapping[str, Any],
    config: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> None:
    sha = bundle["config"]["sha256"]
    if stage == "upload":
        if value != {
            "installed_files": bundle["files"],
            "archive_sha256": bundle["archive"]["sha256"],
            "manifest_sha256": bundle["manifest"]["sha256"],
            "tensor_files": 0,
        }:
            raise ValueError("exact installation receipt changed")
    elif stage == "validate":
        expected = {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-cpu-validation/v1",
            "config_sha256": sha,
            "cpu_validation_passed": True,
            "training_cases_verified": 960,
            "arms_verified": 2,
            "total_updates_planned": 1920,
            "historical_tensor_files_statted": 992,
            "historical_tensor_files_hashed": 0,
            "tensor_values_loaded": 0,
            "gpu_started": False,
            "torch_imported": True,
            "imported_helpers": CPU_HELPERS,
            "cuda_initialized": False,
            **FLAGS,
        }
        if value != expected or any(
            type(value.get(k)) is not type(v) for k, v in expected.items()
        ):
            raise ValueError("actual CPU prerequisite contract failed")
    elif stage == "capacity":
        expected_keys = {
            "observed_unix",
            "gpu_uuid",
            "free_bytes",
            "host_available_bytes",
            "disk_free_bytes",
            "gpu_owners",
            "lock_free",
            "lock",
            "attempt_absent",
        }
        if (
            set(value) != expected_keys
            or not finite(value["observed_unix"])
            or value["gpu_uuid"] != config["cuda"]["gpu_uuid"]
            or value["gpu_owners"] != ""
            or value["lock_free"] is not True
            or value["attempt_absent"] is not True
            or value["lock"] != config["lock"]
        ):
            raise ValueError("exact capacity contract failed")
        for key, minimum in {
            "free_bytes": config["cuda"]["minimum_free_bytes"],
            "host_available_bytes": config["cuda"]["minimum_host_available_bytes"],
            "disk_free_bytes": config["cuda"]["disk_reserve_bytes"]
            + config["tensor_budget"]["pair_endpoint_serialized_bytes_maximum"],
        }.items():
            if type(value[key]) is not int or value[key] < minimum:
                raise ValueError("capacity below accepted limit: " + key)
    elif stage == "run":
        keys = {"schema", "config_sha256", "monitor_pid", "output", "unix", *FLAGS}
        dispatch = value.get("dispatch", {})
        proof = value.get("proof", {})
        if (
            set(value) != {"dispatch", "proof"}
            or set(dispatch) != keys
            or dispatch.get("schema")
            != "qwen-granite-fresh-map-initialization-paired-training-dispatch/v1"
            or dispatch.get("config_sha256") != sha
            or dispatch.get("output") != config["output_root"] + "/run-v1"
            or type(dispatch.get("monitor_pid")) is not int
            or dispatch["monitor_pid"] <= 1
            or not finite(dispatch.get("unix"))
        ):
            raise ValueError("exact diagnostic dispatch contract failed")
        false_flags(dispatch)
        expected_arguments = [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            config["code"]["launcher"]["path"],
            "--config",
            REMOTE + "/code-v1/protocol-gh200-v1.json",
            "--config-sha256",
            sha,
            "--monitor",
        ]
        expected_monitor = {
            **dispatch,
            "schema": "qwen-granite-fresh-map-initialization-paired-training-monitor-launch/v1",
            "arguments": expected_arguments,
        }
        process = proof.get("process_arguments", [])
        if (
            set(proof)
            != {"dispatch", "monitor_launch", "process_arguments", "monitor_alive"}
            or proof["dispatch"] != dispatch
            or proof["monitor_launch"] != expected_monitor
            or proof["monitor_alive"] is not True
            or len(process) != len(expected_arguments)
            or process[0] != expected_arguments[0]
            or not process[1].startswith("/proc/self/fd/")
            or process[2:] != expected_arguments[2:]
        ):
            raise ValueError("exact live monitor proof failed")
    else:
        raise ValueError("unknown stage result")


def validate_receipt(
    record: Mapping[str, Any],
    stage: str,
    snapshots: Any,
    config: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> None:
    if (
        set(record) != RECEIPT_KEYS
        or record.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-operator-receipt/v1"
        or record.get("stage") != stage
        or record.get("success") is not True
        or record.get("config_sha256") != bundle["config"]["sha256"]
        or record.get("config") != bundle["config"]
        or record.get("bundle") != snapshots.get(ROOT / "bundle-v1.json")[1]
        or record.get("code_review")
        != snapshots.get(ROOT / "operator-independent-review-v1.json")[1]
        or record.get("error_type") is not None
        or record.get("error") is not None
        or not finite(record.get("started_unix"))
        or not finite(record.get("finished_unix"))
        or record["finished_unix"] < record["started_unix"]
    ):
        raise ValueError("successful exact prerequisite absent: " + stage)
    false_flags(record)
    expected_actions = {
        "upload": ["mkdir", "archive", "manifest", "install"],
        "validate": ["validate"],
        "capacity": ["capacity"],
        "run": ["run", "monitor-proof"],
    }[stage]
    evidence = record.get("evidence")
    if (
        not isinstance(evidence, list)
        or [x.get("action") for x in evidence] != expected_actions
    ):
        raise ValueError("exact stage evidence inventory changed")
    parsed = []
    for item in evidence:
        if (
            set(item) != {"action", "returncode", "stdout", "stderr"}
            or item["returncode"] != 0
        ):
            raise ValueError("stage raw evidence contract changed")
        raw = b""
        for stream in ("stdout", "stderr"):
            expected_path = ROOT / f"{stage}-v1.{item['action']}.{stream}"
            current_raw, current = snapshots.get(expected_path)
            if current != item[stream]:
                raise ValueError("detached stage raw evidence")
            if stream == "stdout":
                raw = current_raw
        if item["action"] in {
            "install",
            "validate",
            "capacity",
            "run",
            "monitor-proof",
        }:
            parsed.append(json.loads([x for x in raw.splitlines() if x.strip()][-1]))
    expected_result = (
        {"dispatch": parsed[0], "proof": parsed[1]} if stage == "run" else parsed[-1]
    )
    if record["result"] != expected_result:
        raise ValueError("receipt detached from raw external evidence")
    validate_result(stage, record["result"], config, bundle)


def load_bundle(d, snap):
    """Validate the exact reviewed package before claiming any external action."""
    bundle = json.loads(snap.get(ROOT / "bundle-v1.json")[0])
    if (
        set(bundle)
        != {"schema", "files", "tensor_files", "config", "manifest", "archive", *FLAGS}
        or bundle["schema"]
        != "qwen-granite-fresh-map-initialization-paired-training-bundle/v1"
        or type(bundle["files"]) is not int
        or bundle["files"] != 17
        or type(bundle["tensor_files"]) is not int
        or bundle["tensor_files"] != 0
    ):
        raise ValueError("exact bundle schema/inventory required")
    false_flags(bundle)
    raw_artifacts = {}
    for label, name in (
        ("config", "protocol-gh200-v1.json"),
        ("manifest", "upload-manifest-v1.json"),
        ("archive", "code-config-data-v1.tar.gz"),
    ):
        raw, observed = snap.get(ROOT / name)
        if bundle[label] != observed:
            raise ValueError("frozen " + label + " binding changed")
        raw_artifacts[label] = raw
    review = json.loads(snap.get(ROOT / "operator-independent-review-v1.json")[0])
    review_gate(review, "operator", {"operator", "test"})
    if (
        review["operator"] != snap.get(ROOT / "operate_training.py")[1]
        or review["test"] != snap.get(ROOT / "test_operate_training.py")[1]
    ):
        raise ValueError("operator review binding changed")
    payload, config_raw = build_payload(d, snap)
    manifest = json.loads(raw_artifacts["manifest"])
    expected_manifest = dict(
        schema="selected-layer-upload/v1",
        remote_directory=REMOTE + "/code-v1",
        contains_tensors=False,
        files={
            name: d.binding(raw, REMOTE + "/code-v1/" + name)
            for name, raw in sorted(payload.items())
        },
        **FLAGS,
    )
    if len(payload) != bundle["files"] or manifest != expected_manifest:
        raise ValueError("exact manifest inventory/bindings required")
    if config_raw != raw_artifacts["config"]:
        raise ValueError("config detached from reviewed payload")
    for name, raw in payload.items():
        if Path(name).name != name or Path(name).suffix not in {".py", ".md", ".json"}:
            raise ValueError("unsafe payload inventory")
        if snap.get(ROOT / "upload-v1" / name)[0] != raw:
            raise ValueError("staged payload changed")
    if {p.name for p in (ROOT / "upload-v1").iterdir()} != set(payload):
        raise ValueError("unlisted staged payload")
    with tarfile.open(
        fileobj=io.BytesIO(raw_artifacts["archive"]), mode="r:gz"
    ) as archive:
        members = archive.getmembers()
        if len(members) != len(payload) or {m.name for m in members} != set(payload):
            raise ValueError("archive inventory changed")
        for member in members:
            if not member.isfile() or member.size != len(payload[member.name]):
                raise ValueError("archive member contract changed")
            stream = archive.extractfile(member)
            if stream is None or stream.read() != payload[member.name]:
                raise ValueError("archive bytes detached from manifest")
    snap.revalidate()
    return bundle, json.loads(config_raw)


def operate(stage):
    d = accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    bundle, config = load_bundle(d, snap)
    sha = bundle["config"]["sha256"]
    cp = REMOTE + "/code-v1/protocol-gh200-v1.json"
    for prev in {
        "upload": [],
        "validate": ["upload"],
        "capacity": ["validate"],
        "run": ["validate", "capacity"],
    }[stage]:
        old = json.loads(snap.get(ROOT / ("root-" + prev + "-v1.json"))[0])
        validate_receipt(old, prev, snap, config, bundle)
    if stage == "run":
        cap = json.loads(snap.get(ROOT / "root-capacity-v1.json")[0])["result"]
        if not 0 <= time.time() - cap["observed_unix"] <= 300:
            raise ValueError("stale capacity")
        ready = json.loads(snap.get(ROOT / "root-readiness-v1.json")[0])
        expected_ready = dict(
            schema="qwen-granite-fresh-map-initialization-paired-training-root-readiness/v1",
            verdict="APPROVE_ONE_FIXED_PAIRED_TRAINING",
            approved=True,
            reviewed_by="/root",
            config_sha256=sha,
            cpu_validation=snap.get(ROOT / "root-validate-v1.json")[1],
            capacity=snap.get(ROOT / "root-capacity-v1.json")[1],
            fresh_dev=cohort_gate(snap),
            **FLAGS,
        )
        if ready != expected_ready:
            raise ValueError("exact root readiness absent")
    snap.revalidate()
    d.durable(
        ROOT / (stage + "-v1.claim"),
        d.canonical(dict(stage=stage, config_sha256=sha, unix=time.time())),
    )
    receipt: dict[str, Any] = dict(
        schema="qwen-granite-fresh-map-initialization-paired-training-operator-receipt/v1",
        config=bundle["config"],
        bundle=snap.get(ROOT / "bundle-v1.json")[1],
        code_review=snap.get(ROOT / "operator-independent-review-v1.json")[1],
        result=None,
        error_type=None,
        error=None,
        finished_unix=None,
        stage=stage,
        config_sha256=sha,
        success=False,
        evidence=[],
        started_unix=time.time(),
        **FLAGS,
    )

    def action(name, call):
        snap.revalidate()
        try:
            r = call()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            stdout, stderr, code = (
                exc.stdout or b"",
                exc.stderr or b"",
                getattr(exc, "returncode", 124),
            )
            error = exc
        else:
            stdout, stderr, code, error = r.stdout, r.stderr, r.returncode, None
        receipt["evidence"].append(
            dict(
                action=name,
                returncode=code,
                stdout=d.durable(ROOT / f"{stage}-v1.{name}.stdout", stdout),
                stderr=d.durable(ROOT / f"{stage}-v1.{name}.stderr", stderr),
            )
        )
        if error:
            raise error
        if code:
            raise RuntimeError("operation returned " + str(code))
        return stdout

    try:
        if stage == "upload":
            action(
                "mkdir",
                lambda: t.remote(
                    "import pathlib,sys;pathlib.Path(sys.argv[1]).mkdir(parents=True,exist_ok=False)",
                    REMOTE,
                ),
            )
            for label, name in [
                ("archive", "code-config-data-v1.tar.gz"),
                ("manifest", "upload-manifest-v1.json"),
            ]:
                action(
                    label,
                    lambda name=name: subprocess.run(
                        [
                            "scp",
                            "-q",
                            "-o",
                            "BatchMode=yes",
                            "-o",
                            "ConnectTimeout=10",
                            str(ROOT / name),
                            t.HOST + ":" + REMOTE + "/" + name,
                        ],
                        capture_output=True,
                        check=True,
                        timeout=120,
                    ),
                )
            raw = action(
                "install",
                lambda: t.remote(
                    t.INSTALL,
                    REMOTE,
                    bundle["archive"]["sha256"],
                    bundle["manifest"]["sha256"],
                ),
            )
            result = json.loads(raw)
            if result != dict(
                installed_files=bundle["files"],
                archive_sha256=bundle["archive"]["sha256"],
                manifest_sha256=bundle["manifest"]["sha256"],
                tensor_files=0,
            ):
                raise ValueError("install receipt")
        elif stage == "capacity":
            raw = action(
                "capacity",
                lambda: t.remote(
                    d.capacity_script(t),
                    cp,
                    sha,
                    str(
                        config["tensor_budget"][
                            "pair_endpoint_serialized_bytes_maximum"
                        ]
                    ),
                ),
            )
            result = json.loads(raw)
            validate_result(stage, result, config, bundle)
        else:
            role = "driver" if stage == "validate" else "launcher"
            code = config["code"][role]
            args = ["--config", cp, "--config-sha256", sha]
            if stage == "validate":
                args += [
                    "--output",
                    config["output_root"] + "/run-v1",
                    "--validate-only",
                ]
            raw = action(
                stage,
                lambda: t.remote(
                    t.CHILD,
                    "120",
                    t.PYTHON,
                    "-c",
                    d.RUN_BOUND,
                    code["path"],
                    code["sha256"],
                    *args,
                    timeout=150,
                ),
            )
            result = json.loads([x for x in raw.splitlines() if x.strip()][-1])
            if stage == "validate":
                if (
                    result.get("cpu_validation_passed") is not True
                    or result.get("cuda_initialized") is not False
                    or result.get("tensor_values_loaded") != 0
                    or result.get("config_sha256") != sha
                ):
                    raise ValueError("CPU validation failed")
                d.false_flags(result)
            else:
                proof = json.loads(
                    action(
                        "monitor-proof",
                        lambda: t.remote(d.MONITOR_PROOF, config["output_root"]),
                    )
                )
                if (
                    proof["dispatch"] != result
                    or proof["monitor_alive"] is not True
                    or result["config_sha256"] != sha
                    or result["output"] != config["output_root"] + "/run-v1"
                ):
                    raise ValueError("monitor identity failed")
                result = dict(dispatch=result, proof=proof)
        validate_result(stage, result, config, bundle)
        receipt.update(success=True, result=result)
        snap.revalidate()
        return receipt
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt["finished_unix"] = time.time()
        d.durable(ROOT / ("root-" + stage + "-v1.json"), d.canonical(receipt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["freeze", "upload", "validate", "capacity", "run"]
    )
    a = parser.parse_args()
    print(
        json.dumps(
            freeze() if a.stage == "freeze" else operate(a.stage), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
