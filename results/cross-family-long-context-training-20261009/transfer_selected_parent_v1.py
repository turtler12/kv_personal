"""Copy only the selected mapper after the user's recorded explicit approval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
APPROVAL_SHA = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"
SOURCE_HOST = "ubuntu@209.20.157.40"
DESTINATION_HOST = "ubuntu@82.70.210.241"
SOURCE = "/home/ubuntu/cross-family-scale72-20261003/expanded-facts-v1/train/checkpoints/step-00512.pt"
DESTINATION = "/home/ubuntu/cross-family-long-context-training-20261009/selected-parent-v1/step-00512.pt"
PARENT_SHA = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
PARENT_BYTES = 2814780726
MACHINE_SHA = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


def remote(host: str, script: str, payload: dict | None = None) -> dict:
    result = subprocess.run(
        [*SSH, host, "python3 -c " + shlex.quote(script)],
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True, text=True, check=True,
    )
    if result.stderr:
        print(result.stderr, flush=True)
    return json.loads(result.stdout)


def main() -> None:
    approval_bytes = (ROOT / "user-start-all-approval-v1.json").read_bytes()
    assert hashlib.sha256(approval_bytes).hexdigest() == APPROVAL_SHA
    approval = json.loads(approval_bytes)
    assert approval["user_message"] == "start it all"
    assert approval["choice"] == "selected_mapper_continuations"
    assert approval["authorized_parent_source"] == SOURCE
    assert approval["authorized_parent_destination"] == DESTINATION
    source_evidence = remote(SOURCE_HOST, f"""
from pathlib import Path
import hashlib,json,time
p=Path({SOURCE!r})
assert p.is_file() and not p.is_symlink()
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
assert p.stat().st_size=={PARENT_BYTES} and h.hexdigest()=={PARENT_SHA!r}
print(json.dumps({{'bytes':p.stat().st_size,'sha256':h.hexdigest(),'verified_epoch':time.time()}}))
""")
    payload = {
        "approval_text": approval_bytes.decode(),
        "approval_sha256": APPROVAL_SHA,
        "source_evidence": source_evidence,
        "source_host": SOURCE_HOST, "destination_host": DESTINATION_HOST,
        "source_path": SOURCE, "destination_path": DESTINATION,
        "sha256": PARENT_SHA, "bytes": PARENT_BYTES,
    }
    reserved = remote(DESTINATION_HOST, f"""
from pathlib import Path
import hashlib,json,os,sys,time
x=json.load(sys.stdin)
assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=={MACHINE_SHA!r}
assert hashlib.sha256(x['approval_text'].encode()).hexdigest()=={APPROVAL_SHA!r}
d=Path({DESTINATION!r}).parent
d.mkdir(mode=0o700,exist_ok=False)
with (d/'USER-APPROVAL.json').open('x') as f:f.write(x['approval_text'])
os.chmod(d/'USER-APPROVAL.json',0o444)
x.pop('approval_text');x['reserved_epoch']=time.time()
with (d/'RESERVED.json').open('x') as f:json.dump(x,f,indent=2);f.write('\\n')
os.chmod(d/'RESERVED.json',0o444)
print(json.dumps({{'directory':str(d),'reserved_epoch':x['reserved_epoch']}}))
""", payload)
    print(json.dumps({"reserved": reserved}), flush=True)
    partial = DESTINATION + ".copy-in-progress"
    subprocess.run([
        "scp", "-3", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        SOURCE_HOST + ":" + SOURCE, DESTINATION_HOST + ":" + partial,
    ], check=True)
    result = remote(DESTINATION_HOST, f"""
from pathlib import Path
import hashlib,json,os,time
p=Path({partial!r});dst=Path({DESTINATION!r});d=dst.parent
r=json.loads((d/'RESERVED.json').read_text())
assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=={MACHINE_SHA!r}
assert hashlib.sha256((d/'USER-APPROVAL.json').read_bytes()).hexdigest()=={APPROVAL_SHA!r}
assert p.is_file() and not p.is_symlink() and not dst.exists()
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
assert p.stat().st_size=={PARENT_BYTES} and h.hexdigest()=={PARENT_SHA!r}
os.chmod(p,0o400)
os.link(p,dst)
p.unlink()
receipt={{'schema':'selected-parent-transfer-v1','status':'complete',
 'source_host':r['source_host'],'destination_host':r['destination_host'],
 'source_path':r['source_path'],'destination_path':str(dst),
 'bytes':dst.stat().st_size,'sha256':h.hexdigest(),'approval_sha256':r['approval_sha256'],
 'source_verified_epoch':r['source_evidence']['verified_epoch'],
 'destination_verified_epoch':time.time(),'source_preserved':True,
 'transfer_method':'scp-3-selected-file-only','destination_machine_sha256':{MACHINE_SHA!r},'mode':'0400'}}
raw=(json.dumps(receipt,indent=2,sort_keys=True)+'\\n').encode()
with (d/'TRANSFER-VERIFIED.json').open('xb') as f:f.write(raw)
os.chmod(d/'TRANSFER-VERIFIED.json',0o444)
print(json.dumps({{'receipt':receipt,'receipt_text':raw.decode(),'receipt_sha256':hashlib.sha256(raw).hexdigest()}}))
""")
    with (ROOT / "selected-parent-transfer-v1.json").open("x") as f:
        f.write(result["receipt_text"])
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
