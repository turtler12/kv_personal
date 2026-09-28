"""Run the predeclared metric/numerical oracle controls after prior GPU work exits."""
import json
import os
from pathlib import Path
import subprocess
import time

base = Path(__file__).resolve().parent
root = base.parents[1]
for done in [
    base / "mps-qwen-phi-train-scale-v1-memory1/DONE.json",
    base / "output-span-oracle-diagnostic/mps-scaled-v1/DONE.json",
]:
    if not done.exists():
        raise RuntimeError(f"prior experiment incomplete: {done}")
for record in [
    base / "mps-qwen-phi-train-scale-v1-memory1/config.json",
    base / "output-span-scaled-v1-launch.json",
]:
    old_pid = json.loads(record.read_text())["pid"]
    try:
        os.kill(old_pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError(f"prior PID {old_pid} still exists; inspect before launching")

output = base / "output-span-oracle-diagnostic/projection-controls/mps-scaled-v1"
if output.exists():
    raise FileExistsError(output)
command = [
    str(root / "research/kv-transfer/.venv/bin/python"), "-u",
    str(base / "output-span-oracle-diagnostic/projection-controls/run.py"),
    "--output", str(output), "--device", "mps", "--dtype", "float16",
    "--attention", "eager",
]
with (base / "projection-controls-v1-launch.json").open("x") as record:
    with output.with_suffix(".log").open("x") as log:
        process = subprocess.Popen(
            command, cwd=root, env={**os.environ, "PYTHONPATH": str(root / "research")},
            stdout=log, stderr=subprocess.STDOUT,
        )
        assertion = subprocess.Popen(["caffeinate", "-is", "-w", str(process.pid)])
        launch = {
            "quality_certified": False, "oracle_target_prefill_used": True,
            "checkpoint_promotion_allowed": False, "pid": process.pid,
            "power_assertion_pid": assertion.pid, "command": command,
            "started_unix": time.time(), "output": str(output),
        }
        json.dump(launch, record, indent=2)
        record.write("\n")
        record.flush()
        print(json.dumps(launch), flush=True)
        result = process.wait()
        assertion.wait()
(base / "projection-controls-v1-exit.json").write_text(json.dumps({
    "exit_code": result, "finished_unix": time.time(),
    "quality_certified": False, "oracle_target_prefill_used": True,
    "checkpoint_promotion_allowed": False,
}, indent=2) + "\n")
raise SystemExit(result)
