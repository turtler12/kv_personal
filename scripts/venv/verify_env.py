"""Check that the running Python environment matches REPO's uv.lock and that torch can use the GPU.

Run it with the environment's own interpreter in isolated mode (so nothing from the cwd or PYTHONPATH leaks in):

    <venv>/bin/python -I scripts/venv/verify_env.py REPO

Checks: every installed distribution is a (name, version) in uv.lock; every direct requirement of pyproject.toml
(dependencies, extras, dependency groups) is installed; torch and transformers import; and, when an NVIDIA GPU is
visible (``nvidia-smi -L`` succeeds), a small CUDA matmul agrees with the CPU result. Exits 1 listing every problem.
"""

import importlib.metadata as md
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _direct_requirements(pyproject: dict) -> list[str]:
    reqs = list(pyproject["project"].get("dependencies", []))
    for extra in pyproject["project"].get("optional-dependencies", {}).values():
        reqs += extra
    for group in pyproject.get("dependency-groups", {}).values():
        reqs += [r for r in group if isinstance(r, str)]
    return [_norm(re.split(r"[\s<>=!~;\[]", r, maxsplit=1)[0]) for r in reqs]


def _gpu_visible() -> bool:
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def main(repo: Path) -> int:
    lock = tomllib.loads((repo / "uv.lock").read_text())
    locked: dict[str, set[str]] = {}
    for pkg in lock["package"]:
        locked.setdefault(_norm(pkg["name"]), set()).add(pkg["version"])
    installed = {_norm(d.metadata["Name"]): d.version for d in md.distributions()}

    problems = [f"{n}=={v} is not in uv.lock" for n, v in sorted(installed.items()) if v not in locked.get(n, ())]
    problems += [f"{n} (direct requirement) is not installed" for n in _direct_requirements(
        tomllib.loads((repo / "pyproject.toml").read_text())) if n not in installed]

    t0 = time.perf_counter()
    import torch
    import transformers

    print(f"python {sys.version.split()[0]}  torch {torch.__version__} (cuda {torch.version.cuda})  "
          f"transformers {transformers.__version__}  {len(installed)} dists  import {time.perf_counter() - t0:.1f}s")
    if _gpu_visible():
        if not torch.cuda.is_available():
            problems.append("an NVIDIA GPU is visible but torch.cuda.is_available() is False (driver too old?)")
        else:
            a = torch.randn(512, 512, generator=torch.Generator().manual_seed(0))
            err = ((a.cuda() @ a.cuda()).cpu() - a @ a).abs().max().item()
            print(f"cuda {torch.cuda.get_device_name(0)}  matmul max |gpu - cpu| = {err:.2e}")
            if not err < 1e-1:
                problems.append(f"CUDA matmul disagrees with CPU (max abs err {err})")
    else:
        print("no NVIDIA GPU visible: CUDA check skipped")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
