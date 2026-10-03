"""Verify the uploaded candidate, imports, and idle GPU admission without loading models."""
import json
from pathlib import Path
import shlex
import subprocess

import dispatch_fit as dispatch


def main():
    root = Path(__file__).resolve().parent
    rows = json.loads((root / 'upload-manifest-v1.json').read_text())['files']
    assert dispatch.sha(root / 'upload-manifest-v1.json') == dispatch.MANIFEST_SHA
    assert dispatch.sha(root / 'protocol-gh200-v1.json') == dispatch.PROTOCOL_SHA
    code = f'''import fcntl,hashlib,importlib,importlib.util,json,os,pathlib,sys,time
rows={rows!r}
for row in rows:
 path=pathlib.Path(row['path'])
 assert path.is_file() and not path.is_symlink()
 assert path.stat().st_size==row['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
code=pathlib.Path({(dispatch.DEST + '/code-v1')!r})
sys.path.insert(0,str(code))
os.environ.update({{'USE_TF':'0','USE_FLAX':'0','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}})
import pilot_driver
protocol,payload=pilot_driver.validate(code/'protocol-gh200-v1.json',{dispatch.PROTOCOL_SHA!r})
loaded=[]
for key,row in protocol['code'].items():
 if key in ('launch','driver'):continue
 path=pathlib.Path(row['path'])
 module=importlib.import_module(path.stem)
 assert pathlib.Path(module.__file__).resolve()==path.resolve()
 loaded.append(module.__name__)
import torch,transformers,resource_guard
assert not torch.cuda.is_initialized()
resource_guard.ROOT=code
resources=resource_guard.resources(protocol,admission=True)
new_cases=[case for case in payload['cases'] if case['id'] not in payload['capture_reuse_ids']]
source_storage=pilot_driver.source_capture_admission(protocol,new_cases,code)
lock=pathlib.Path(protocol['lock']['path']).open('r+')
stat=os.fstat(lock.fileno())
assert (stat.st_dev,stat.st_ino)==(protocol['lock']['device'],protocol['lock']['inode'])
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
lock.close()
assert pathlib.Path('/proc/'+str(protocol['cuda']['protected_pid'])).exists()
assert not (pathlib.Path(protocol['output_root'])/'run-v1').exists()
assert not torch.cuda.is_initialized()
print(json.dumps({{'unix':time.time(),'protocol_sha256':{dispatch.PROTOCOL_SHA!r},'payload_hashes_verified':True,'imported_modules':loaded,'cuda_initialized':False,'cases':len(payload['cases']),'admission':resources,'source_capture_admission':source_storage,'original_lock_free':True,'output_absent':True}}))
'''
    with (root / 'observed-cpu-preflight-entrypoint-v1.py').open('x') as stream:
        stream.write(code)
    result = subprocess.run(
        ['ssh', *dispatch.OPTS, dispatch.REMOTE, dispatch.PYTHON + ' -c ' + shlex.quote(code)],
        capture_output=True, text=True, check=True, timeout=180,
    )
    observed = json.loads(result.stdout)
    with (root / 'observed-cpu-preflight-v1.json').open('x') as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
