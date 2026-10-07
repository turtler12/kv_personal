"""Package endpoint code and its imported research helpers, excluding weights."""

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demos/onetriangle-transfer"
sys.path.insert(0, str(DEMO))
import learned_mapper  # noqa: E402,F401

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
args = parser.parse_args()
out = Path(__file__).parent / args.name
if out.exists():
    raise SystemExit("bundle already exists")
files = set()
for module in list(sys.modules.values()):
    value = getattr(module, "__file__", None)
    if value:
        path = Path(value).resolve()
        if path.is_relative_to(ROOT / "research/router") and path.suffix == ".py":
            files.add(path)
for name in (
    "engine.py",
    "server.py",
    "chat.py",
    "decode.py",
    "kv_transfer.py",
    "learned_mapper.py",
    "benchmark_chat.py",
    "benchmark_endpoint.py",
    "benchmark.py",
    "dataset.py",
    "onetriangle.py",
    "verify_results.py",
    "gpu_job.py",
    "requirements.txt",
    "index.html",
    "README.md",
):
    files.add(DEMO / name)
files.add(ROOT / "results/onetriangle-qwen-studio-20261003/datasets-v4.json")
files.add(ROOT / "results/onetriangle-qwen-studio-20261003/frozen-evaluation-v4.json")
files.add(Path(__file__).with_name("run_gpu.sh"))
manifest = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(files)
}
with tarfile.open(out, "w:gz") as archive:
    for path in sorted(files):
        archive.add(path, arcname=str(path.relative_to(ROOT)))
out.with_suffix(out.suffix + ".manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
print(
    json.dumps({"bundle": str(out), "files": len(files), "bytes": out.stat().st_size})
)
