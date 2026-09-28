"""Sequential local GPU development run; no result here certifies the mesh."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
env = {**os.environ, "PYTHONPATH": str(root / "research")}
python = root / "research/kv-transfer/.venv/bin/python"
manifest = out / "candidate-v3-frozen-local.json"
data = out / "data-v1"
base = [str(python), "-u", "-m", "router.research.real_kv_transfer.mesh_campaign",
        "--manifest", str(manifest), "--device", "mps", "--dtype", "float16"]


def execute(name, arguments):
    destination = out / name
    if (destination / "DONE.json").exists():
        print(json.dumps({"stage": name, "status": "already_complete"}), flush=True)
        return
    print(json.dumps({"stage": name, "status": "starting", "time": time.time()}), flush=True)
    with (out / (name + ".log")).open("x") as log:
        subprocess.run(base + arguments + ["--output", str(destination)], cwd=root,
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({"stage": name, "status": "complete", "time": time.time()}), flush=True)


try:
    if not (out / "mps-qwen-phi-train-v2" / "DONE.json").exists():
        raise RuntimeError("v2 baseline must finish before v3 begins")
    execute("mps-qwen-phi-train-v3", [
        "--mode", "train", "--source", "qwen3", "--target", "phi3", "--cases", str(data / "train.json"),
        "--source-capture", str(out / "mps-capture-qwen3-train-v1"),
        "--target-capture", str(out / "mps-capture-phi3-train-v1"),
        "--dev-source-capture", str(out / "mps-capture-qwen3-dev-v1"),
        "--dev-target-capture", str(out / "mps-capture-phi3-dev-v1"),
        "--checkpoint", str(out / "mps-qwen-phi-train-v2" / "best.pt"),
        "--adapter-kind", "causal", "--upgrade-v2", "--mixer-only-steps", "256",
        "--initialize-documents", "8", "--initialize-tokens", "2048", "--steps", "512",
        "--eval-every", "64", "--max-new-tokens", "8", "--rank", "256", "--residual-rank", "64",
    ])
except Exception as error:
    print(json.dumps({"status": "failed", "error": repr(error), "quality_certified": False}), flush=True)
    sys.exit(1)
