"""Export reviewed DEV48 only; CPU-only bounded worker, immutable fresh output."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import export_native as export

HERE = Path(__file__).resolve().parent
LIMITS = dict(
    cpus=2,
    rss_bytes=8 * 1024**3,
    address_space_bytes=8 * 1024**3,
    output_disk_bytes=8 * 1024**3,
    wall_seconds=3600,
    finalization_reserve_seconds=120,
)


def verify_bundle(expected):
    path = HERE / "protocol.json"
    export.require(export.file_sha(path) == expected, "export protocol hash mismatch")
    protocol = json.loads(path.read_text())
    export.require(protocol["limits"] == LIMITS, "export resource limits changed")
    for name, checksum in protocol["implementation_sha256"].items():
        export.require(
            Path(name).name == name and export.file_sha(HERE / name) == checksum,
            "immutable exporter changed: " + name,
        )
    for relative, checksum in protocol["parent_bindings"].items():
        export.require(
            export.file_sha(HERE / relative) == checksum,
            "reviewed dependency changed: " + relative,
        )
    return protocol


def grouping_runtime():
    # Already byte-checked by verify_bundle; this imports no model/tokenizer code.
    directory = HERE.parent / "nq-document-grouping-v001"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(
        "nq_export_grouping_runtime", directory / "run_audit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    export.require(module.LIMITS == LIMITS, "shared reviewed bounds changed")
    return module


def worker(config):
    root = Path(config["output_dir"])
    try:
        protocol = verify_bundle(config["protocol_sha256"])
        runtime = grouping_runtime()
        runtime.restrict_worker()
        budget = runtime.Budget(root, config["started_monotonic"])
        inputs = export.exact_file(
            dict(path=config["inputs"], sha256=config["inputs_sha256"]), budget.check
        )
        refs = json.loads(inputs.read_text())
        export.require(
            refs["database"]["sha256"] == protocol["input_database_sha256"]
            and refs["input_inventory"]["sha256"] == protocol["input_inventory_sha256"],
            "export inputs differ from frozen source inventory",
        )
        contracts = export.load_contracts(
            HERE.parent / "nq-native-candidate-v001/contracts.py"
        )
        allocation = runtime.grouping.pinned_helpers(
            HERE.parent / "nq-prefix-eligibility-v003"
        )[0]
        output = root / "bundle"
        output.mkdir(exist_ok=False)
        receipt = export.build_bundle(
            refs,
            output,
            allocation,
            contracts,
            (HERE.parent / "nq-scoring-adapter-v001/prompt.txt").read_bytes(),
            budget.check,
            final_check=lambda: export.require(
                export.file_sha(inputs, budget.check) == config["inputs_sha256"],
                "external input reference file changed",
            ),
        )
        receipt = dict(
            receipt,
            protocol_sha256=config["protocol_sha256"],
            inputs_sha256=config["inputs_sha256"],
        )
        export.write_json(root / "worker-status.json", receipt)
        return 0
    except BaseException as exc:
        export.write_json(
            root / "worker-status.json",
            dict(
                status="failed",
                error=type(exc).__name__ + ": " + str(exc),
                final_model_cases_emitted=False,
                model_work_performed=False,
                approval_synthesized=False,
            ),
        )
        return 1


def supervise(args):
    started = time.monotonic()
    output = args.output_dir.resolve()
    output.mkdir(parents=False, exist_ok=False)
    config = dict(
        output_dir=str(output),
        inputs=str(args.inputs.resolve()),
        inputs_sha256=args.inputs_sha256,
        protocol_sha256=args.protocol_sha256,
        started_monotonic=started,
    )
    export.write_json(output / "execution.json", config)
    receipt = dict(
        status="failed",
        limits=LIMITS,
        final_model_cases_emitted=False,
        model_work_performed=False,
        network_work_performed=False,
        gpu_work_performed=False,
    )
    child = None
    try:
        verify_bundle(args.protocol_sha256)
        export.exact_file(
            dict(path=str(args.inputs.resolve()), sha256=args.inputs_sha256)
        )
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            SQLITE_TMPDIR=str(output),
            TMPDIR=str(output),
            PYTHONDONTWRITEBYTECODE="1",
        )
        with (output / "worker.log").open("xb") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(HERE / "run_export.py"),
                    "--worker",
                    str(output / "execution.json"),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                code = child.wait(
                    timeout=max(
                        0, LIMITS["wall_seconds"] - (time.monotonic() - started)
                    )
                )
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                code = child.wait()
                receipt["error"] = (
                    "wall bound reached; partial artifacts retained, export not admitted"
                )
            receipt.update(
                status="complete" if code == 0 else "failed", returncode=code
            )
    except BaseException as exc:
        receipt.update(error=type(exc).__name__ + ": " + str(exc))
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    receipt.update(
        elapsed_seconds=time.monotonic() - started,
        protocol_sha256=args.protocol_sha256,
        inputs_sha256=args.inputs_sha256,
    )
    export.write_json(output / "supervisor-status.json", receipt)
    print(json.dumps(receipt))
    return 0 if receipt["status"] == "complete" else 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return worker(json.loads(Path(sys.argv[2]).read_text()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return supervise(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
