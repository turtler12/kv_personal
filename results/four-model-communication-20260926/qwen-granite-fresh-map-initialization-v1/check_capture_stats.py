"""One read-only, stat-only inventory of historical initialization captures."""

import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
CANDIDATE = ROOT / "initialization-capture-prerequisite-candidate-v1.json"
EXPECTED = "323401ec0a5d2776401915371210a86b019949317ff3f075cba76957234121bb"

REMOTE = r'''
import json, os, stat, sys, time
x=json.load(sys.stdin)
root='/home/ubuntu/model-mesh-20260926/qwen-granite-adapter-fit-map-retry-v1/attempt-v1/run-v1/'
items=[]
for pair in x['pairs']:
    for kind in ('source','target'):
        r=pair[kind]
        assert r['path'].startswith(root) and r['path'].endswith('.pt')
        assert os.path.realpath(r['path'])==r['path']
        items.append((pair['case_id'],kind,r['path'],r['bytes']))
assert len(items)==32 and len({r[2] for r in items})==32
def inventory():
    rows=[]
    for case_id,kind,path,size in items:
        s=os.lstat(path)
        assert stat.S_ISREG(s.st_mode) and s.st_size==size
        rows.append(dict(case_id=case_id,kind=kind,path=path,device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,mode=s.st_mode))
    assert len({(r['device'],r['inode']) for r in rows})==32
    return rows
before=inventory()
after=inventory()
assert before==after
print(json.dumps(dict(schema='fresh-map-initialization-capture-stat-inventory/v1', checked_unix=time.time(), files=after, count=32, stable_two_brackets=True, tensor_values_read=False, tensor_files_hashed=0, tensor_files_copied=0, current_stat_baseline_only=True, content_reverified_since_historical_acceptance=False),sort_keys=True))
'''


def main():
    raw = CANDIDATE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    with (ROOT / "capture-stat-check-v1.claim").open("x") as handle:
        handle.write(EXPECTED + "\n")
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "ubuntu@192.222.58.253", "python3 -c " + shlex.quote(REMOTE)],
        input=raw, capture_output=True, timeout=60, check=False,
    )
    for suffix, data in (("stdout", result.stdout), ("stderr", result.stderr)):
        with (ROOT / ("capture-stat-check-v1." + suffix)).open("xb") as handle:
            handle.write(data)
    result.check_returncode()
    parsed = json.loads(result.stdout)
    assert parsed["count"] == 32 and parsed["stable_two_brackets"]
    parsed["candidate_sha256"] = EXPECTED
    with (ROOT / "initialization-capture-stat-inventory-v1.json").open("x") as handle:
        json.dump(parsed, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("Verified 32 existing regular files with stable current stat identities; no tensor contents read.")


if __name__ == "__main__":
    main()
