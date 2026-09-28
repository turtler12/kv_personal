"""Run the predeclared bounded memory stress diagnostic."""
import json
import os
from pathlib import Path
import subprocess
import time

out = Path(__file__).resolve().parent
root = out.parents[1]
for split in ("train", "dev"):
    if not (out / f"mps-capture-qwen3-{split}-memory-probe-v1/DONE.json").exists():
        raise RuntimeError(f"source {split} capture must be complete")
equivalence = json.loads((out / "online-supervision-mps-equivalence.json").read_text())
if not equivalence["passed"]:
    raise RuntimeError("real-model online supervision equivalence failed")
destination = out / "mps-qwen-phi-memory-probe-v1"
command = [str(root / "research/kv-transfer/.venv/bin/python"), "-u", "-m",
           "router.research.real_kv_transfer.mesh_campaign",
           "--manifest", str(out / "candidate-v3-frozen-local.json"),
           "--mode", "train", "--source", "qwen3", "--target", "phi3",
           "--device", "mps", "--dtype", "float16",
           "--cases", str(out / "mps-capture-qwen3-train-memory-probe-v1/cases.json"),
           "--source-capture", str(out / "mps-capture-qwen3-train-memory-probe-v1"),
           "--dev-source-capture", str(out / "mps-capture-qwen3-dev-memory-probe-v1"),
           "--target-supervision", "online", "--switch-target-supervision",
           "--checkpoint", str(out / "mps-qwen-phi-train-v2/best.pt"),
           "--adapter-kind", "position", "--rank", "256", "--residual-rank", "64",
           "--steps", "20", "--eval-every", "20", "--max-new-tokens", "8",
           "--lr", "0.00003", "--kl-weight", "1.0", "--mse-weight", "0.02",
           "--mps-memory-fraction", "0.75", "--mps-empty-cache-every", "1",
           "--seed", "20260926", "--output", str(destination)]
print(json.dumps({"stage": destination.name, "status": "starting", "time": time.time()}), flush=True)
with (out / (destination.name + ".log")).open("x") as log:
    subprocess.run(command, cwd=root, env={**os.environ, "PYTHONPATH": str(root / "research")},
                   stdout=log, stderr=subprocess.STDOUT, check=True)
print(json.dumps({"stage": destination.name, "status": "complete", "time": time.time()}), flush=True)
