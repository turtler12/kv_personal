"""Build a pinned FlashAttention 2 overlay without changing a base runtime.

The overlay links to the base runtime through a ``.pth`` file.  It installs only
build tooling and FlashAttention itself, and verifies that importing the module
does not create a CUDA context.  It does not run CUDA kernels or allocate a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


FA2_VERSION = "2.8.3"
FA2_SDIST_URL = (
    "https://files.pythonhosted.org/packages/3b/b2/"
    "8d76c41ad7974ee264754709c22963447f7f8134613fd9ce80984ed0dab7/"
    "flash_attn-2.8.3.tar.gz"
)
FA2_SDIST_SHA256 = "1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d"


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, **kwargs)


def python_value(python: Path, expression: str) -> str:
    result = run([str(python), "-c", f"print({expression})"], capture_output=True)
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-runtime", type=Path, required=True)
    parser.add_argument("--max-jobs", type=int, default=4)
    parser.add_argument("--nvcc-threads", type=int, default=4)
    args = parser.parse_args()
    if args.max_jobs < 1 or args.max_jobs > 4:
        parser.error("--max-jobs must be between 1 and 4")
    if args.nvcc_threads < 1 or args.nvcc_threads > 4:
        parser.error("--nvcc-threads must be between 1 and 4")

    root = args.root.resolve()
    base = args.base_runtime.resolve()
    base_python = base / "bin/python"
    overlay = root / "runtime-fa2"
    status_path = root / "setup-fa2-status.json"
    manifest_path = root / "setup-fa2-manifest.json"
    root.mkdir(parents=True, exist_ok=True)

    def status(phase: str, **fields: object) -> None:
        row = {"phase": phase, "pid": os.getpid(), "time": time.time(), **fields}
        write_json(status_path, row)
        print(json.dumps(row, sort_keys=True), flush=True)

    try:
        if not base_python.is_file():
            raise FileNotFoundError(f"base runtime Python not found: {base_python}")
        status("inspect-base")
        base_info = json.loads(
            python_value(
                base_python,
                "__import__('json').dumps({"
                "'python': __import__('sys').version, "
                "'purelib': __import__('sysconfig').get_paths()['purelib'], "
                "'torch': __import__('torch').__version__, "
                "'torch_cuda': __import__('torch').version.cuda, "
                "'cxx11_abi': __import__('torch')._C._GLIBCXX_USE_CXX11_ABI})",
            )
        )
        if base_info["torch"] != "2.9.1+cu128" or base_info["cxx11_abi"] is not True:
            raise RuntimeError(f"unexpected base ABI: {base_info}")

        if not (overlay / "bin/python").exists():
            status("create-overlay", overlay=str(overlay))
            run([str(base_python), "-m", "venv", str(overlay)])
        overlay_python = overlay / "bin/python"
        overlay_purelib = Path(
            python_value(
                overlay_python, "__import__('sysconfig').get_paths()['purelib']"
            )
        )
        base_purelib = Path(base_info["purelib"])
        (overlay_purelib / "base-runtime.pth").write_text(str(base_purelib) + "\n")

        status("install-build-tools")
        run(
            [
                str(overlay_python),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "pip==25.3",
                "setuptools==80.9.0",
                "wheel==0.45.1",
                "packaging==25.0",
                "ninja==1.13.0",
                "psutil==7.1.3",
                "einops==0.8.1",
            ]
        )

        sdist = root / f"flash_attn-{FA2_VERSION}.tar.gz"
        if not sdist.exists() or sha256(sdist) != FA2_SDIST_SHA256:
            status("download-source", url=FA2_SDIST_URL)
            partial = sdist.with_suffix(".tar.gz.partial")
            urllib.request.urlretrieve(FA2_SDIST_URL, partial)
            downloaded_sha = sha256(partial)
            if downloaded_sha != FA2_SDIST_SHA256:
                raise RuntimeError(
                    f"source sha256 mismatch: {downloaded_sha} != {FA2_SDIST_SHA256}"
                )
            partial.replace(sdist)

        status("build-fa2", version=FA2_VERSION, max_jobs=args.max_jobs)
        environment = os.environ.copy()
        environment.update(
            {
                "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
                "FLASH_ATTN_CUDA_ARCHS": "90",
                "MAX_JOBS": str(args.max_jobs),
                "NVCC_THREADS": str(args.nvcc_threads),
                "PATH": f"{overlay / 'bin'}:{environment.get('PATH', '')}",
            }
        )
        run(
            [
                str(overlay_python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                str(sdist),
            ],
            env=environment,
        )

        status("verify-import")
        verification = json.loads(
            python_value(
                overlay_python,
                "(lambda torch: (lambda before: "
                "(lambda fa: __import__('json').dumps({"
                "'before_cuda_initialized': before, "
                "'after_cuda_initialized': torch.cuda.is_initialized(), "
                "'flash_attn_version': fa.__version__, "
                "'flash_attn_path': fa.__file__}))"
                "(__import__('flash_attn')))(torch.cuda.is_initialized()))"
                "(__import__('torch'))",
            )
        )
        if (
            verification["before_cuda_initialized"]
            or verification["after_cuda_initialized"]
        ):
            raise RuntimeError(f"import created a CUDA context: {verification}")
        if verification["flash_attn_version"] != FA2_VERSION:
            raise RuntimeError(f"unexpected installed version: {verification}")

        manifest = {
            "base_runtime": str(base),
            "base": base_info,
            "overlay": str(overlay),
            "overlay_base_pth": str(overlay_purelib / "base-runtime.pth"),
            "source": {
                "kind": "official-pypi-sdist",
                "url": FA2_SDIST_URL,
                "path": str(sdist),
                "sha256": sha256(sdist),
                "version": FA2_VERSION,
                "release": "https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3",
            },
            "build": {
                "max_jobs": args.max_jobs,
                "nvcc_threads": args.nvcc_threads,
                "force_source_build": True,
                "cuda_architectures": ["90"],
                "wheel_unavailable_reason": (
                    "v2.8.3 has no cp310 torch2.9 cxx11abiTRUE x86_64 wheel"
                ),
            },
            "verification": verification,
            "packages": {},
        }
        # Query metadata in the overlay rather than this controller process.
        manifest["packages"] = json.loads(
            python_value(
                overlay_python,
                "__import__('json').dumps({name: __import__('importlib.metadata', "
                "fromlist=['version']).version(name) for name in "
                "['torch', 'flash-attn', 'ninja', 'packaging', 'einops']})",
            )
        )
        write_json(manifest_path, manifest)
        status("complete", manifest=str(manifest_path), verification=verification)
    except Exception as error:
        status("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
