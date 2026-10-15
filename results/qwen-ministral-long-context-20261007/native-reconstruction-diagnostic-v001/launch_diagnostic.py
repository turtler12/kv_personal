"""Explicit later launch only: immutable target diagnostic, never queue/preempt."""

import argparse
import datetime
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

import bindings as bound

BASE_LAUNCHER_SHA = "ea0f09394794c74d5c6c3638237fa0919815409898aeb7e208e578ca68cea4cc"
CONFIG = {}
ATTEMPT = ""
write_json = bound.write_json


def completed(root, name):
    if not isinstance(name, str) or Path(name).name != name:
        raise RuntimeError("invalid prerequisite attempt")
    directory = root / "runs" / name
    supervisor = json.loads((directory / "supervisor-status.json").read_text())
    result = json.loads((directory / "result/status.json").read_text())
    if (
        supervisor.get("stage") != "completed"
        or type(supervisor.get("returncode")) is not int
        or supervisor["returncode"] != 0
        or result.get("stage") != "complete"
    ):
        raise RuntimeError("prior campaign stage is not complete: " + name)
    return directory


def verify_priority_gate(root, audit_path, expected_sha):
    root, audit_path = Path(root), Path(audit_path)
    if (
        audit_path != root / "paired-v007-completion-audit.json"
        or bound.sha_file(audit_path) != expected_sha
    ):
        raise RuntimeError("reviewed paired completion audit is missing or changed")
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("passed") is not True
        or audit.get("development_only") is not True
        or audit.get("final_outcomes_seen") is not False
        or audit.get("source_files") != bound.SOURCE_FILES
        or set(audit.get("arms", {})) != {"uniform", "fact-mixed"}
    ):
        raise RuntimeError(
            "both preregistered training/evaluation arms must be verified"
        )
    for arm, row in audit["arms"].items():
        train, evaluate = row["training_attempt"], row["evaluation_attempt"]
        if not train.startswith(
            "train-v007-lily-" + arm + "-"
        ) or not evaluate.startswith("evaluate-v007-lily-" + arm + "-"):
            raise RuntimeError("paired attempt arm/version mismatch")
        directories = dict(
            training=completed(root, train), evaluation=completed(root, evaluate)
        )
        for phase, directory in directories.items():
            for filename, key in [
                ("manifest.json", phase + "_manifest_sha256"),
                (
                    "training.jsonl" if phase == "training" else "dev-rows.jsonl",
                    phase + "_rows_sha256",
                ),
            ]:
                if bound.sha_file(directory / "result" / filename) != row[key]:
                    raise RuntimeError("paired prerequisite artifact changed")
            launch = json.loads((directory / "launch-receipt.json").read_text())
            if (
                launch.get("stage") != "supervisor-started"
                or launch.get("files") != bound.SOURCE_FILES
            ):
                raise RuntimeError("paired prerequisite source binding mismatch")
        training = json.loads(
            (directories["training"] / "result/manifest.json").read_text()
        )
        evaluation = json.loads(
            (directories["evaluation"] / "result/manifest.json").read_text()
        )
        ta, ea = training["args"], evaluation["args"]
        if (
            ta.get("phase") != "train"
            or ta.get("cache_supervision_policy") != arm
            or ta.get("steps") != 128
            or ta.get("seed") != 20261016
            or ta.get("calibration_cases") != 188
            or ta.get("training_budgets") != [16384, 32768]
            or ta.get("training_index_policy") != "per-budget"
            or ea.get("phase") != "evaluate"
            or ea.get("split") != "dev"
            or ea.get("cases") != 24
            or ea.get("evaluation_start_index") != 12
            or ea.get("budgets") != [16384, 32768]
        ):
            raise RuntimeError("paired update schedule/fresh endpoint panel mismatch")
        endpoint = directories["training"] / "result/step-00128.pt"
        if (
            ea.get("checkpoint") != str(endpoint)
            or bound.sha_file(endpoint) != row["fixed_endpoint_sha256"]
            or evaluation.get("loaded_checkpoint", {}).get("sha256")
            != row["fixed_endpoint_sha256"]
        ):
            raise RuntimeError(
                "fresh evaluation did not use the fixed step128 endpoint"
            )
        training_rows = [
            json.loads(line)
            for line in (directories["training"] / "result/training.jsonl")
            .read_text()
            .splitlines()
        ]
        evaluation_rows = [
            json.loads(line)
            for line in (directories["evaluation"] / "result/dev-rows.jsonl")
            .read_text()
            .splitlines()
        ]
        if (
            len(training_rows) != 128
            or [r.get("step") for r in training_rows] != list(range(1, 129))
            or len(evaluation_rows) != 48
            or len({r["id"] for r in evaluation_rows}) != 48
            or any(
                sum(r["budget"] == b for r in evaluation_rows) != 24
                for b in (16384, 32768)
            )
        ):
            raise RuntimeError("paired completion rows are missing or duplicated")
        expected_dev = {
            bound.expected_case_id("dev", b, i)
            for b in (16384, 32768)
            for i in range(12, 36)
        }
        if {r["id"] for r in evaluation_rows} != expected_dev:
            raise RuntimeError(
                "fresh evaluation case identities differ from indices12 through35"
            )
        for index, training_row in enumerate(training_rows):
            budget = (16384, 32768)[index % 2]
            if (
                training_row.get("case_id")
                != bound.expected_case_id("train", budget, 188 + index // 2)
                or training_row.get("budget") != budget
            ):
                raise RuntimeError(
                    "training case identities differ from indices188 through251"
                )
        if any(
            set(r.get("arms", {}))
            != {
                "native",
                "split-native",
                "mapped",
                "zero",
                "wrong-source",
                "no-context",
                "source",
            }
            for r in evaluation_rows
        ):
            raise RuntimeError("fresh evaluation controls are incomplete")
        expected_timed = {
            bound.expected_case_id("dev", b, i)
            for b in (16384, 32768)
            for i in range(12, 20)
        }
        if {
            r["id"] for r in evaluation_rows if "latency" in r
        } != expected_timed or any(
            not r.get("latency") for r in evaluation_rows if r["id"] in expected_timed
        ):
            raise RuntimeError(
                "fresh paired timings must cover exactly indices12 through19 per budget"
            )
    return audit


def verify_deployment(root):
    bundle = root / bound.VERSION
    bindings_path = bundle / "cpu-bindings.json"
    verify_priority_gate(
        root,
        root / "paired-v007-completion-audit.json",
        CONFIG["completion_audit_sha256"],
    )
    native = json.loads((root / "native-v007-lily-prerequisite-audit.json").read_text())
    design = json.loads((bundle / "design.json").read_text())
    if (
        native.get("passed") is not True
        or native.get("native_attempt") != design["native_control_attempt"]
        or native.get("files") != bound.SOURCE_FILES
        or native.get("source_version") != "src-v007"
    ):
        raise RuntimeError("frozen native prerequisite audit mismatch")
    completed(root, design["native_control_attempt"])
    script = (
        "import sys,json; sys.path.insert(0,sys.argv[1]); import bindings; "
        "bindings.verify_bindings(sys.argv[2],sys.argv[1],sys.argv[3],sys.argv[4]); "
        'print(json.dumps({"verified":True}))'
    )
    process = subprocess.run(
        [
            str(root / "runtime/bin/python"),
            "-c",
            script,
            str(bundle),
            str(root),
            str(bindings_path),
            CONFIG["bindings_sha256"],
        ],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        ),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if process.returncode or json.loads(process.stdout).get("verified") is not True:
        raise RuntimeError(
            "immutable CPU binding verification failed: "
            + repr(
                dict(
                    returncode=process.returncode,
                    stdout=process.stdout,
                    stderr=process.stderr,
                )
            )
        )
    intent = root / "native-reconstruction-diagnostic-v001-intent.json"
    write_json(
        intent,
        dict(attempt=ATTEMPT, config=CONFIG, diagnostic_only=True),
        exclusive=True,
    )


def worker_command(root, directory):
    return [
        str(root / "runtime/bin/python"),
        "-u",
        str(root / bound.VERSION / "worker.py"),
        "run",
        "--root",
        str(root),
        "--output",
        str(directory / "result"),
        "--bindings",
        str(root / bound.VERSION / "cpu-bindings.json"),
        "--bindings-sha256",
        CONFIG["bindings_sha256"],
        "--admission",
        str(directory / "launch-receipt.json"),
    ]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("reviewed parent launcher shape changed: " + old[:60])
    return text.replace(old, new, 1)


def sources(base, config, attempt):
    if bound.sha_file(base.__file__) != BASE_LAUNCHER_SHA:
        raise RuntimeError("reviewed shared admission helper changed")
    admission, supervisor = base.remote_sources()
    admission = replace_once(
        admission, "FILES=" + repr(base.FILES), "FILES=" + repr(bound.SOURCE_FILES)
    )
    admission = replace_once(
        admission, "ARCHIVE_SHA=" + repr(base.ARCHIVE_SHA), "ARCHIVE_SHA=None"
    )
    admission = replace_once(
        admission,
        inspect.getsource(base.verify_deployment),
        inspect.getsource(verify_deployment),
    )
    admission = replace_once(
        admission,
        inspect.getsource(base.worker_command),
        inspect.getsource(worker_command),
    )
    admission = replace_once(
        admission, "'native-v004-lily-'", "'native-reconstruction-v001-lily-'"
    )
    admission = replace_once(
        admission,
        "locks=[str(path) for path in locks]",
        "locks=[str(path) for path in locks], lock_fds=descriptors, bindings_sha256=CONFIG['bindings_sha256']",
    )
    # Same nonblocking lock/UUID occupancy implementation, same pass_fds to
    # detached supervisor and worker, and same close-only ownership transfer.
    supervisor = replace_once(
        supervisor,
        "cwd=root / 'src-v004'",
        "cwd=root / 'native-reconstruction-diagnostic-v001'",
    )
    supervisor = replace_once(
        supervisor, "FILES=" + repr(base.FILES), "FILES=" + repr(bound.SOURCE_FILES)
    )
    supervisor = replace_once(
        supervisor, "ARCHIVE_SHA=" + repr(base.ARCHIVE_SHA), "ARCHIVE_SHA=None"
    )
    binding_source = Path(bound.__file__).read_text()
    imports = (
        'import types\nbound=types.ModuleType("diagnostic_bound")\n'
        "exec(" + repr(binding_source) + ",bound.__dict__)\n"
        "CONFIG=" + repr(config) + "\nATTEMPT=" + repr(attempt) + "\n"
    )
    extra = (
        inspect.getsource(completed)
        + "\n"
        + inspect.getsource(verify_priority_gate)
        + "\n"
    )
    admission = imports + extra + admission
    compile(admission, "<diagnostic admission>", "exec")
    compile(supervisor, "<diagnostic supervisor>", "exec")
    return admission, supervisor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindings-sha256", required=True)
    parser.add_argument("--completion-audit-sha256", required=True)
    config = vars(parser.parse_args(argv))
    if any(
        len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
        for v in config.values()
    ):
        parser.error("both reviewed prerequisite SHA256 values are required")
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    import launch_transfer_lily as base

    bindings_path = here / "cpu-bindings.json"
    if bound.sha_file(bindings_path) != config["bindings_sha256"]:
        raise RuntimeError("local reviewed CPU receipt differs")
    receipt = json.loads(bindings_path.read_text())
    if receipt.get("code_files") != bound.exact_files(here, bound.CODE_FILES):
        raise RuntimeError("local diagnostic payload differs from CPU receipt")
    attempt = "native-reconstruction-v001-lily-" + datetime.datetime.now(
        datetime.timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")
    admission, supervisor = sources(base, config, attempt)
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=12",
        base.HOST,
        shlex.join(
            ["/usr/bin/python3", "-c", admission, base.ROOT, attempt, supervisor]
        ),
    ]
    intent_path = here / "launch-intent.json"
    intent = dict(
        attempt=attempt,
        config=config,
        host=base.HOST,
        command=command,
        status="intent-recorded",
        diagnostic_only=True,
    )
    bound.write_json(intent_path, intent, exclusive=True)
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=700)
        bound.write_json(
            here / (attempt + "-transport.json"),
            dict(
                returncode=process.returncode,
                stdout=process.stdout,
                stderr=process.stderr,
            ),
            exclusive=True,
        )
        process.check_returncode()
        result = json.loads(process.stdout)
        if result.get("stage") != "supervisor-started" or not result.get(
            "supervisor_pid"
        ):
            raise RuntimeError("admission did not confirm supervisor start")
        bound.write_json(here / (attempt + "-receipt.json"), result, exclusive=True)
        intent.update(
            status="supervisor-started", supervisor_pid=result["supervisor_pid"]
        )
    except BaseException:
        intent.update(status="inspect-before-retry", error=traceback.format_exc())
        raise
    finally:
        bound.write_json(intent_path, intent)


if __name__ == "__main__":
    main()
