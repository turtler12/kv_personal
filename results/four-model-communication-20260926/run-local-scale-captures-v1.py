"""Capture the frozen larger dataset once with Qwen; no target caches on disk."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

out = Path(__file__).resolve().parent
root = out.parents[1]
data = out / "data-scale-v1"
report = json.loads((out / "scale-token-preflight/report.json").read_text())
if not report["offender_summary"]["all_renderings_within_limits"]:
    raise ValueError("frozen dataset does not fit all four native renderers")
for split in ("train", "dev"):
    expected = report["inputs"]["datasets"][split]["sha256"]
    if hashlib.sha256((data / f"{split}.json").read_bytes()).hexdigest() != expected:
        raise ValueError("dataset changed after preflight")
prediction = report["qwen3_source_fp16_capture_prediction"]
required = sum(prediction[s]["predicted_payload_bytes"] for s in ("train", "dev"))
reserve = 35 * 1024**3
if shutil.disk_usage(root).free < required * 1.02 + reserve:
    raise RuntimeError("not enough disk for captures plus 35 GiB reserve")
env = {**os.environ, "PYTHONPATH": str(root / "research")}
base = [str(root / "research/kv-transfer/.venv/bin/python"), "-u", "-m",
        "router.research.real_kv_transfer.mesh_campaign", "--manifest",
        str(out / "candidate-v3-frozen-local.json"), "--device", "mps", "--dtype", "float16",
        "--mode", "capture", "--model", "qwen3"]
for split in ("train", "dev"):
    name = f"mps-capture-qwen3-{split}-scale-v1"
    destination = out / name
    if (destination / "DONE.json").exists():
        print(json.dumps({"stage": name, "status": "already_complete"}), flush=True)
        continue
    print(json.dumps({"stage": name, "status": "starting", "time": time.time()}), flush=True)
    with (out / (name + ".log")).open("x") as log:
        subprocess.run(base + ["--cases", str(data / f"{split}.json"), "--output", str(destination)],
                       cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({"stage": name, "status": "complete", "time": time.time()}), flush=True)
