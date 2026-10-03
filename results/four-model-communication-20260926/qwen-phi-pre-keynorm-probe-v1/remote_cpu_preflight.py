"""Import the exact authorized installed modules without initializing CUDA."""

from __future__ import annotations

import json
from pathlib import Path

import operate
from verify_completion import _publish


SCRIPT = r"""
import hashlib, importlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1]); protocol_sha = sys.argv[2]
sys.path.insert(0, str(root))
protocol_path = root / "protocol-gh200-v1.json"
if hashlib.sha256(protocol_path.read_bytes()).hexdigest() != protocol_sha:
    raise RuntimeError("protocol changed")
protocol = json.loads(protocol_path.read_text())
modules = {}
for name, binding in protocol["code"].items():
    if not name.endswith(".py"): continue
    module = importlib.import_module(name[:-3])
    path = pathlib.Path(module.__file__).resolve()
    if path != (root / name).resolve(): raise RuntimeError("module shadowed: " + name)
    observed = {"path": str(path), "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if observed != binding: raise RuntimeError("imported module changed: " + name)
    modules[name] = observed
import torch, transformers
if torch.cuda.is_initialized(): raise RuntimeError("CPU preflight initialized CUDA")
print(json.dumps({"schema": "pre-keynorm-cpu-preflight/v1", "passed": True,
    "protocol_sha256": protocol_sha, "modules": modules,
    "torch": torch.__version__, "transformers": transformers.__version__,
    "cuda_initialized": False, "gpu_started": False}, sort_keys=True))
"""


def main() -> None:
    output = Path(__file__).with_name("remote-cpu-preflight-v1.json")
    if output.exists():
        raise FileExistsError(output)
    _, manifest_sha, _, protocol_sha = operate._local_bundle("gh200")
    installed = operate._verify_remote("gh200", manifest_sha)
    response = operate._remote_python(
        "gh200", SCRIPT, [str(operate.REMOTE_CODE), protocol_sha], timeout=120
    )
    result = json.loads(response.stdout)
    result["installed"] = installed
    _publish(output, result)
    print(json.dumps({"output": str(output), "passed": result["passed"],
                      "modules": len(result["modules"])}))


if __name__ == "__main__":
    main()
