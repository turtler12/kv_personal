"""Collect completed task metadata, excluding all model/cache tensors."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parent
OPTS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
]


def collect(worker, host):
    remote = (
        "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/"
        + worker
    )
    code = """import pathlib,json,sys,tarfile
root=pathlib.Path(ROOT)
exit_path=root/'run-v1.exit.json'
if not exit_path.is_file():
 print('worker still running',file=sys.stderr);sys.exit(3)
exit=json.loads(exit_path.read_text())
files=[p for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log')]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
 for p in files: tar.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
""".replace("ROOT", repr(remote))
    result = subprocess.run(
        ["ssh", *OPTS, "ubuntu@" + host, "python3 -c " + shlex.quote(code)],
        capture_output=True,
    )
    if result.returncode:
        return {"worker": worker, "retrieved": False, "error": result.stderr.decode()}
    destination = ROOT / "retrieved-v1" / worker
    destination.mkdir(parents=True, exist_ok=False)
    archive = destination / "metadata.tar"
    archive.write_bytes(result.stdout)
    with tarfile.open(archive) as tar:
        files = []
        for member in tar.getmembers():
            relative = Path(member.name)
            assert (
                member.isfile()
                and not relative.is_absolute()
                and ".." not in relative.parts
            )
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            stream_data = tar.extractfile(member)
            assert stream_data is not None
            data = stream_data.read()
            with path.open("xb") as stream:
                stream.write(data)
            files.append(
                {
                    "path": member.name,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    receipt = {
        "worker": worker,
        "host": host,
        "retrieved": True,
        "unix": time.time(),
        "archive_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "files": files,
        "tensor_files_included": False,
    }
    with (ROOT / f"retrieval-{worker}-v1.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    return {
        "worker": worker,
        "retrieved": True,
        "files": len(files),
        "archive_bytes": len(result.stdout),
        "exit": json.loads((destination / "run-v1.exit.json").read_text()),
    }


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(collect, w, h)
            for w, h in [("h100", "192.222.52.111")]
            if not (ROOT / "retrieved-v1" / w).exists()
        ]
        for future in concurrent.futures.as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
