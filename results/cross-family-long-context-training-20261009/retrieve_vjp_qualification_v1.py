"""Retrieve the completed public-tiny numerical metadata allowlist only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

LOCAL = Path(__file__).resolve().parent
DONE_SHA = "51a0d94b03057ca116294aed3acd99c8714fb988483d7adf45742e30c709e064"
ALLOWLIST = ["vjp-qualification-v1/" + name for name in ("RESERVED.json", "RESULT.json", "DONE.json")]
ALLOWLIST += [f"vjp-qualification-v1/reports/configuration-{i:02d}.json" for i in range(16)]
ALLOWLIST += ["vjp-qualification-supervisor-v1/" + name for name in (
    "RESERVED.json", "ADMITTED.json", "DONE.json",
    "tiny-vjp-qualification-started.json", "tiny-vjp-qualification-exit.json")]

REMOTE = r'''
from pathlib import Path
import hashlib,json,sys
r=Path('/home/ubuntu/cross-family-long-context-training-20261009')
p=json.load(sys.stdin)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(Path('/etc/machine-id'))=='897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
assert all(not Path('/proc',str(pid)).exists() for pid in (71971,71976))
assert sha(r/'vjp-qualification-v1/DONE.json')==p['done_sha256']
assert sha(r/'vjp-qualification-supervisor-v1/DONE.json')=='5852ed2486ea0aa8888d8ccf9d09a3da5837faf77b7c667b2b3ef643a68a36b5'
assert sha(r/'vjp-qualification-supervisor-v1/tiny-vjp-qualification-exit.json')=='c66be93bba82c385f36e6f5a615e30aef401c0f093f7cac686e8f1247cfe66b5'
assert not (r/'vjp-qualification-v1/FAILED.json').exists()
done=json.loads((r/'vjp-qualification-v1/DONE.json').read_bytes())
assert done['all_predeclared_configurations_passed'] is True
assert sha(r/'vjp-qualification-v1/RESULT.json')==done['result_sha256']
assert sha(r/'vjp-qualification-v1/RESERVED.json')==done['reservation_sha256']
for name,expected in done['reports_sha256'].items():
 assert name in [f'configuration-{i:02d}.json' for i in range(16)]
 assert sha(r/'vjp-qualification-v1/reports'/name)==expected
out={}
for rel in p['allowlist']:
 path=r/rel
 assert path.is_file() and not path.is_symlink() and path.stat().st_size<6000000
 body=path.read_bytes();json.loads(body)
 out[rel]={'sha256':hashlib.sha256(body).hexdigest(),'text':body.decode()}
print(json.dumps(out))
'''


def main() -> None:
    output = LOCAL / "vjp-qualification-evidence-v1"
    if output.exists():
        raise ValueError("Immutable retrieval already exists")
    response = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
         "ubuntu@82.70.210.241", "python3 -c " + shlex.quote(REMOTE)],
        input=json.dumps({"done_sha256": DONE_SHA, "allowlist": ALLOWLIST}),
        text=True, capture_output=True, check=True)
    values = json.loads(response.stdout)
    assert set(values) == set(ALLOWLIST)
    output.mkdir(mode=0o700)
    for name, value in values.items():
        body = value["text"].encode()
        assert hashlib.sha256(body).hexdigest() == value["sha256"]
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(body)
        target.chmod(0o400)
    receipt = {
        "schema": "completed-public-vjp-qualification-retrieval/v1",
        "retrieved_at": time.time(), "host": "ubuntu@82.70.210.241",
        "pids_exited": [71971, 71976], "private_payloads_transferred": False,
        "done_sha256": DONE_SHA,
        "files": {name: value["sha256"] for name, value in values.items()},
    }
    with (output / "RETRIEVAL.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"files": len(values), "done_sha256": DONE_SHA, "output": str(output)}))


if __name__ == "__main__":
    main()
