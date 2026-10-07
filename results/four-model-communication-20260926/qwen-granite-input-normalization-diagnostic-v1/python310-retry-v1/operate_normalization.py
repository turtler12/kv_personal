"""Root-operated metadata-only deployment using accepted immutable transport."""

from __future__ import annotations
import argparse
import math
from typing import Any, Mapping
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
import types

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-input-normalization-diagnostic-v1-python310-retry-v1"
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
    raw = path.read_bytes()
    expected = json.loads((D / "operator-independent-review-v1.json").read_text())
    record = expected.get("operator", expected.get("files", {}).get(path.name))
    if not record:
        record = json.loads((D / "code-independent-review-v1.json").read_text())[
            "files"
        ][path.name]
    if (
        hashlib.sha256(raw).hexdigest() != record["sha256"]
        or len(raw) != record["bytes"]
    ):
        raise ValueError("accepted operator changed")
    module = types.ModuleType("accepted_decomposition_operations")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def freeze():
    d = accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    payload = {}
    eraw, _ = snap.get(E / "protocol-gh200-v1.json")
    if hashlib.sha256(eraw).hexdigest() != d.E_CONFIG_SHA:
        raise ValueError("E config changed")
    e = json.loads(eraw)
    driver_raw, _ = snap.get(ROOT / "diagnose_normalization.py")
    driver = types.ModuleType("normalization_driver_constants")
    driver.__file__ = str(ROOT / "diagnose_normalization.py")
    exec(compile(driver_raw, driver.__file__, "exec"), driver.__dict__)
    c = dict(
        schema=driver.CONFIG_SCHEMA,
        worker_id="gh200",
        seed=driver.SEED,
        reference_evaluation_driver=e["code"]["driver"],
        reference_evaluation_config=d.binding(
            eraw, E_REMOTE + "/code-v1/protocol-gh200-v1.json"
        ),
        cuda=e["cuda"],
        lock=e["lock"],
        limits=driver.LIMITS,
        common_checkpoint=driver.COMMON_CHECKPOINT,
        common_checkpoint_stat=driver.COMMON_CHECKPOINT_STAT,
        code={},
        output_root=REMOTE + "/attempt-v1",
        timeout_seconds=600,
        inner_timeout_seconds=480,
        flags=FLAGS,
    )
    sources = {
        "selection": ("selection-v1.json", "selection.json"),
        "selection_review": (
            "proposal-selection-independent-review-v1.json",
            "selection-review.json",
        ),
        "proposal": ("PROPOSAL.md", "proposal.md"),
        "proposal_review": (
            "proposal-selection-independent-review-v1.json",
            "proposal-review.json",
        ),
        "normalization_intervention": (
            "normalization_intervention.py",
            "normalization_intervention.py",
        ),
        "normalization_intervention_review": (
            "helper-independent-review-v1.json",
            "helper-review.json",
        ),
        "normalization_summary": (
            "summarize_normalization.py",
            "summarize_normalization.py",
        ),
        "normalization_summary_review": (
            "summary-independent-review-v1.json",
            "summary-review.json",
        ),
        "resource_projection": (
            "resource-projection-v2.json",
            "resource-projection.json",
        ),
        "resource_projection_review": (
            "resource-projection-independent-review-v1.json",
            "resource-review.json",
        ),
    }
    for role, (local, name) in sources.items():
        raw, _ = snap.get(ROOT / local)
        payload[name] = raw
        c[role] = d.binding(raw, REMOTE + "/code-v1/" + name)
    for role, name in [
        ("cache_error_metrics", "cache_error_metrics.py"),
        ("cache_error_metrics_review", "code-independent-review-v1.json"),
    ]:
        raw, _ = snap.get(D / name)
        staged = "metrics-review.json" if role.endswith("review") else name
        payload[staged] = raw
        c[role] = d.binding(raw, REMOTE + "/code-v1/" + staged)
    for role, local, staged in [
        ("driver", "diagnose_normalization.py", "evaluate_phase.py"),
        ("launcher", "launch_normalization.py", "launch_evaluation.py"),
        ("collector", "collect_normalization.py", "collect_normalization.py"),
    ]:
        raw, record = snap.get(ROOT / local)
        review = json.loads(snap.get(ROOT / (role + "-independent-review-v1.json"))[0])
        if (
            review.get("approved") is not True
            or review.get("reviewed_by") != "/root/local_probe_review"
            or review.get(role) != record
        ):
            raise ValueError("unreviewed code " + role)
        d.false_flags(review)
        payload[staged] = raw
        c["code"][role] = d.binding(raw, REMOTE + "/code-v1/" + staged)
        payload[role + "-review.json"] = d.canonical(review)
    config_raw = d.canonical(c)
    driver.validate_config(c, config_raw, hashlib.sha256(config_raw).hexdigest())
    payload["protocol-gh200-v1.json"] = config_raw
    if any("/" in n or Path(n).suffix not in {".py", ".json", ".md"} for n in payload):
        raise ValueError("non-metadata payload")
    snap.revalidate()
    target = ROOT / "upload-v1"
    target.mkdir(exist_ok=False)
    for n, raw in payload.items():
        d.durable(target / n, raw)
    archive_buffer = io.BytesIO()
    with tarfile.open(fileobj=archive_buffer, mode="w:gz") as a:
        for n, raw in sorted(payload.items()):
            item = tarfile.TarInfo(n)
            item.size = len(raw)
            item.mode = 0o600
            a.addfile(item, io.BytesIO(raw))
    archive = archive_buffer.getvalue()
    mf = d.canonical(
        dict(
            schema="selected-layer-upload/v1",
            remote_directory=REMOTE + "/code-v1",
            contains_tensors=False,
            files={
                n: d.binding(raw, REMOTE + "/code-v1/" + n)
                for n, raw in sorted(payload.items())
            },
            **FLAGS,
        )
    )
    bundle = dict(
        schema="qwen-granite-input-normalization-bundle/v1",
        files=len(payload),
        tensor_files=0,
        **FLAGS,
    )
    for key, name, raw in [
        ("config", "protocol-gh200-v1.json", config_raw),
        ("manifest", "upload-manifest-v1.json", mf),
        ("archive", "code-config-data-v1.tar.gz", archive),
    ]:
        bundle[key] = d.durable(ROOT / name, raw)
    snap.revalidate()
    d.durable(ROOT / "bundle-v1.json", d.canonical(bundle))
    return bundle


CPU_HELPERS = sorted(
    [
        "resource_guard",
        "roster_runtime",
        "mesh_architectures",
        "mesh_rendering",
        "continuation_scoring",
        "mesh_adapter",
        "transfer_controls",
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
            "schema": "qwen-granite-input-normalization-diagnostic-cpu-validation/v1",
            "config_sha256": sha,
            "cpu_validation_passed": True,
            "calibration_cases_verified": 32,
            "measurement_cases_verified": 32,
            "source_files_statted": 64,
            "checkpoint_files_statted": 1,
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
            "disk_free_bytes": config["cuda"]["disk_reserve_bytes"] + (10 << 20),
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
            != "qwen-granite-input-normalization-diagnostic-dispatch/v1"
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
            "schema": "qwen-granite-input-normalization-diagnostic-monitor-launch/v1",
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
        != "qwen-granite-input-normalization-diagnostic-operator-receipt/v1"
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


def operate(stage):
    d = accepted_operator()
    t = d.transport()
    snap = t.Snapshots()
    bundle = json.loads(snap.get(ROOT / "bundle-v1.json")[0])
    for label in ("config", "manifest", "archive"):
        _, record = snap.get(Path(bundle[label]["path"]))
        if record != bundle[label]:
            raise ValueError("frozen " + label + " changed")
    config = json.loads(snap.get(ROOT / "protocol-gh200-v1.json")[0])
    sha = bundle["config"]["sha256"]
    cp = REMOTE + "/code-v1/protocol-gh200-v1.json"
    manifest = json.loads(snap.get(ROOT / "upload-manifest-v1.json")[0])
    for name, record in manifest["files"].items():
        raw, _ = snap.get(ROOT / "upload-v1" / name)
        if d.binding(raw, REMOTE + "/code-v1/" + name) != record:
            raise ValueError("payload changed")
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
            schema="qwen-granite-input-normalization-diagnostic-root-readiness/v1",
            verdict="APPROVE_ONE_FIXED_DIAGNOSTIC_RUN",
            approved=True,
            reviewed_by="/root",
            config_sha256=sha,
            cpu_validation=snap.get(ROOT / "root-validate-v1.json")[1],
            capacity=snap.get(ROOT / "root-capacity-v1.json")[1],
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
        schema="qwen-granite-input-normalization-diagnostic-operator-receipt/v1",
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
                    "import pathlib,sys;pathlib.Path(sys.argv[1]).mkdir(exist_ok=False)",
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
                lambda: t.remote(d.capacity_script(t), cp, sha, str(10 << 20)),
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
