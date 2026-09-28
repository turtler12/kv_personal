"""Run the excluded output-span oracle after scaled training has exited."""
import json
import os
from pathlib import Path
import subprocess
import time

base = Path(__file__).resolve().parent
root = base.parents[1]
training = base / "mps-qwen-phi-train-scale-v1-memory1"
if not (training / "DONE.json").exists():
    raise RuntimeError("scaled training must finish first")
old_pid = json.loads((training / "config.json").read_text())["pid"]
try:
    os.kill(old_pid, 0)
except ProcessLookupError:
    pass
else:
    raise RuntimeError("previous training PID still exists; inspect before launching")

output = base / "output-span-oracle-diagnostic/mps-scaled-v1"
if output.exists():
    raise FileExistsError(output)
command = [
    str(root / "research/kv-transfer/.venv/bin/python"), "-u",
    str(base / "output-span-oracle-diagnostic/run.py"),
    "--checkpoint", str(training / "best.pt"),
    "--output", str(output), "--device", "mps", "--dtype", "float16",
    "--attention", "eager",
]
launch_path = base / "output-span-scaled-v1-launch.json"
with launch_path.open("x") as record, output.with_suffix(".log").open("x") as log:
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
(base / "output-span-scaled-v1-exit.json").write_text(json.dumps({
    "exit_code": result, "finished_unix": time.time(),
    "quality_certified": False, "oracle_target_prefill_used": True,
}, indent=2) + "\n")
raise SystemExit(result)
