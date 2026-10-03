"""Read-only payload, import, capacity, service, and lock admission check."""

from pathlib import Path
import json
import shlex
import subprocess

import dispatch_fit as dispatch

HERE = Path(__file__).resolve().parent


def main() -> None:
    path = HERE / "protocol-gh200-v1.json"
    assert dispatch.sha(path) == dispatch.PROTOCOL_SHA
    assert dispatch.sha(HERE / "upload-manifest-v1.json") == dispatch.MANIFEST_SHA
    rows = json.loads((HERE / "upload-manifest-v1.json").read_text())["files"]
    code = f'''import fcntl,hashlib,importlib,json,os,pathlib,sys,time
root=pathlib.Path({dispatch.DEST!r})/'code-v1'
rows={rows!r}
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==root and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
sys.path.insert(0,str(root))
modules={{}}
for name in ('pilot_driver','train_core','mesh_adapter','mesh_rendering','resource_guard'):
 m=importlib.import_module(name);assert pathlib.Path(m.__file__).parent==root;modules[name]=m
import torch
assert torch.cuda.is_initialized() is False
p,payload=modules['pilot_driver'].validate(root/'protocol-gh200-v1.json',{dispatch.PROTOCOL_SHA!r})
assert len(modules['pilot_driver'].training_schedule(payload))==8192
observed=modules['resource_guard'].resources(p,admission=True)
assert any(row['pid']==p['cuda']['protected_pid'] for row in observed['processes'])
assert pathlib.Path('/proc/'+str(p['cuda']['protected_pid'])).exists()
assert not (pathlib.Path(p['output_root'])/'run-v1').exists()
with pathlib.Path(p['lock']['path']).open('r+') as lock:
 st=os.fstat(lock.fileno());assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
assert torch.cuda.is_initialized() is False
print(json.dumps({{'unix':time.time(),'protocol_sha256':{dispatch.PROTOCOL_SHA!r},'verified_payload_files':len(rows),'imports':{{name:str(m.__file__) for name,m in modules.items()}},'cuda_initialized':False,'resources':observed,'persistent_lock':{{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False}},'output_absent':True,'quality_certified':False}}))
'''
    observed = subprocess.run(
        ["ssh", *dispatch.OPTS, dispatch.REMOTE,
         dispatch.PYTHON + " -c " + shlex.quote(code)],
        check=True, text=True, capture_output=True, timeout=60,
    )
    value = json.loads(observed.stdout)
    with (HERE / "observed-cpu-preflight-v1.json").open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(value))


if __name__ == "__main__":
    main()
