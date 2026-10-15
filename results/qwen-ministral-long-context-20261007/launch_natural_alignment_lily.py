"""Deploy and start one CPU-only, outcome-blind alignment audit on Lily."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from launch_transfer_lily import HOST, ROOT, SOURCE, TARGET, write_json

HELPER_SHA = '4ef143aaf527abea5f08643021190c99fb86b7dd3ccd008fa039707f8546a8a5'
MANIFEST_SHA = '43005b47196085ee831c23c55e53457e0a20dd6800d4f387783fe6def2223181'
PRIOR_SHA = '7ab4a4a5648f07dadd8b114363a2329eca9072a87953cb99d4ad05108bc3f6ef'
REMOTE = r'''
import hashlib,json,os,pathlib,subprocess,sys,time
value=json.load(sys.stdin)
root=pathlib.Path(value['root'])
directory=root/'natural-alignment-v002'
assert root.is_dir() and not root.is_symlink()
assert not directory.exists() and not directory.is_symlink()
blob=value['helper'].encode()
assert hashlib.sha256(blob).hexdigest()==value['helper_sha256']
for path,digest in value['bindings'].items():
    assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()==digest
directory.mkdir()
helper=directory/'verify_natural_alignment.py'
with helper.open('xb') as stream:stream.write(blob)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
with (directory/'worker.log').open('x') as log:
    worker=subprocess.Popen(value['command'],cwd=directory,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
receipt=dict(pid=worker.pid,command=value['command'],helper_sha256=value['helper_sha256'],bindings=value['bindings'],time=time.time(),gpu_work=False,stage='cpu-audit-started')
with (directory/'launch.json').open('x') as stream:json.dump(receipt,stream,indent=2)
print(json.dumps(receipt))
'''


def main():
    here = Path(__file__).resolve().parent
    helper = (here / 'verify_natural_alignment.py').read_text()
    if hashlib.sha256(helper.encode()).hexdigest() != HELPER_SHA:
        raise RuntimeError('alignment helper changed')
    root = Path(ROOT)
    directory = root / 'natural-alignment-v002'
    command = [str(root / 'runtime/bin/python'), '-u', str(directory / 'verify_natural_alignment.py'),
               '--bundle', str(root / 'natural-data-v001'), '--source-dir', str(root / 'src-v005'),
               '--deployment-manifest', str(root / 'src-v005/deployment.json'),
               '--deployment-manifest-sha256', MANIFEST_SHA,
               '--prior-audit', str(root / 'natural-audit-v001/verification.json'),
               '--prior-audit-sha256', PRIOR_SHA, '--source', SOURCE, '--target', TARGET,
               '--baseline-tokenization', str(root / 'src-v004/tokenization.py'),
               '--output', str(directory / 'verification.json')]
    payload = dict(root=ROOT, helper=helper, helper_sha256=HELPER_SHA, command=command,
                   bindings={str(root / 'src-v005/deployment.json'): MANIFEST_SHA,
                             str(root / 'natural-audit-v001/verification.json'): PRIOR_SHA})
    write_json(here / 'natural-alignment-v002-lily-intent.json', payload, exclusive=True)
    response = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', HOST,
         shlex.join(['/usr/bin/python3', '-c', REMOTE])],
        input=json.dumps(payload), capture_output=True, text=True, timeout=45)
    write_json(here / 'natural-alignment-v002-lily-transport.json',
               dict(returncode=response.returncode, stdout=response.stdout, stderr=response.stderr), exclusive=True)
    response.check_returncode()
    receipt = json.loads(response.stdout)
    write_json(here / 'natural-alignment-v002-lily-launch.json', receipt, exclusive=True)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
