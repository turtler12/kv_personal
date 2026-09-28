"""Launch one local functional-span job after prior work has exited."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--execution-probe", action="store_true")
args = parser.parse_args()
base = Path(__file__).resolve().parent
root = base.parents[1]
mode = "probe" if args.execution_probe else "full"
name = f"functional-span-{mode}-v1"
previous = [base / "projection-controls-v1-launch.json"]
if not (base / "output-span-oracle-diagnostic/projection-controls/mps-scaled-v1/DONE.json").exists():
    raise RuntimeError("prior projection controls must be complete")
if not args.execution_probe:
    if not (base / "functional-span-oracle/mps-probe-v1/DONE.json").exists():
        raise RuntimeError("execution probe must finish first")
    exit_record = json.loads((base / "functional-span-probe-v1-exit.json").read_text())
    if exit_record["exit_code"] != 0:
        raise RuntimeError("execution probe failed")
    previous.append(base / "functional-span-probe-v1-launch.json")
for record in previous:
    old_pid = json.loads(record.read_text())["pid"]
    try:
        os.kill(old_pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError(f"prior PID {old_pid} still exists; inspect before launching")

output = base / f"functional-span-oracle/mps-{mode}-v1"
if output.exists():
    raise FileExistsError(output)
command = [
    str(root / "research/kv-transfer/.venv/bin/python"), "-u",
    str(base / "functional-span-oracle/run.py"), "--output", str(output),
    "--device", "mps", "--dtype", "float16", "--attention", "eager",
]
if args.execution_probe:
    command.append("--execution-probe")
with (base / f"{name}-launch.json").open("x") as record:
    with output.with_suffix(".log").open("x") as log:
        process = subprocess.Popen(
            command, cwd=root, env={**os.environ, "PYTHONPATH": str(root / "research")},
            stdout=log, stderr=subprocess.STDOUT,
        )
        assertion = subprocess.Popen(["caffeinate", "-is", "-w", str(process.pid)])
        launch = {
            "quality_certified": False, "oracle_target_prefill_used": True,
            "checkpoint_promotion_allowed": False, "execution_probe": args.execution_probe,
            "pid": process.pid, "power_assertion_pid": assertion.pid,
            "command": command, "started_unix": time.time(), "output": str(output),
        }
        json.dump(launch, record, indent=2)
        record.write("\n")
        record.flush()
        print(json.dumps(launch), flush=True)
        result = process.wait()
        assertion.wait()
(base / f"{name}-exit.json").write_text(json.dumps({
    "exit_code": result, "finished_unix": time.time(),
    "quality_certified": False, "oracle_target_prefill_used": True,
    "checkpoint_promotion_allowed": False, "execution_probe": args.execution_probe,
}, indent=2) + "\n")
raise SystemExit(result)
