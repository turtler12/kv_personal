"""Upload the approved small payload, verify every byte, and launch once."""

from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
DEST = "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2"
REMOTE = "ubuntu@192.222.52.111"
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
PROTOCOL_SHA = "840359f813e8f111d8c2bd90ace0ff95020a281ff26cd26dbbff16babda27f72"
MANIFEST_SHA = "f9cf089e3c4eb8a732d0a63620d85d5504cec79957e4b78a7b25d6669fd2e1f7"
ARCHIVE_SHA = "c570e47283b68d0b6a6054e5c74b04b3e565f39d4cc9a9f8bd8d95ea49fdaf24"
FILE_COUNT = 25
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


def ssh(code):
    result = subprocess.run(
        ["ssh", *OPTS, REMOTE, "python3 -c " + shlex.quote(code)],
        check=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    return result.stdout


def record(name, value):
    with (ROOT / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["upload", "launch"])
    args = parser.parse_args()
    manifest_bytes = (ROOT / "upload-manifest-v2.json").read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == MANIFEST_SHA
    inventory = json.loads(manifest_bytes)["files"]
    assert len(inventory) == FILE_COUNT and FILE_COUNT > 0
    for row in inventory:
        local = ROOT / "upload-v1" / Path(row["path"]).name
        assert local.stat().st_size == row["bytes"]
        assert hashlib.sha256(local.read_bytes()).hexdigest() == row["sha256"]
    protocol = ROOT / "protocol-h100-v2.json"
    digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert digest == PROTOCOL_SHA
    if args.action == "upload":
        archive = ROOT / "code-config-data-v2.tar.gz"
        archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        assert archive_sha == ARCHIVE_SHA
        ssh(f"import pathlib; p=pathlib.Path({DEST!r}); p.mkdir(exist_ok=False)")
        subprocess.run(
            ["scp", *OPTS, str(archive), REMOTE + ":" + DEST + "/" + archive.name],
            check=True,
            timeout=180,
        )
        install = f"""import hashlib,json,pathlib,tarfile
root=pathlib.Path({DEST!r})
archive=root/'code-config-data-v2.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={archive_sha!r}
code=root/'code-v1'
code.mkdir(exist_ok=False)
with tarfile.open(archive,'r:gz') as tar:
 members=tar.getmembers()
 assert len(members)=={FILE_COUNT} and all(m.isfile() and '/' not in m.name and m.name not in ('.','..') for m in members)
 assert len(set(m.name for m in members))=={FILE_COUNT}
 for member in members:
  with (code/member.name).open('xb') as stream: stream.write(tar.extractfile(member).read())
(root.parent/'attempt-v2'/'h100').mkdir(parents=True,exist_ok=False)
print(json.dumps({{'bundle_sha256':{archive_sha!r},'files':len(members)}}))
"""
        installed = json.loads(ssh(install))
    else:
        installed = None
    command = [
        PYTHON,
        DEST
        + "/code-v1/"
        + ("pilot_driver.py" if args.action == "upload" else "transfer_launch.py"),
        "--protocol",
        DEST + "/code-v1/protocol-h100-v2.json",
        "--protocol-sha256",
        digest,
    ]
    if args.action == "upload":
        command.append("--validate-only")
    entrypoint = f"""import hashlib,json,os,pathlib
records=json.loads({json.dumps(inventory)!r})
assert len(records)=={FILE_COUNT}
for row in records:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path({(DEST + "/code-v1")!r}) and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],str(p)
command={command!r}
os.execv(command[0],command)
"""
    with (ROOT / f"remote-entrypoint-{args.action}-v1.py").open("x") as stream:
        stream.write(entrypoint)
    response = json.loads(ssh(entrypoint))
    receipt = {
        "unix": time.time(),
        "action": args.action,
        "host": REMOTE,
        "protocol_sha256": digest,
        "full_payload_preimport_verified": True,
        "no_tensors_uploaded": True,
        "entrypoint_sha256": hashlib.sha256(entrypoint.encode()).hexdigest(),
        "installation": installed,
        "response": response,
    }
    record(f"{args.action}-receipt-h100-v2.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
