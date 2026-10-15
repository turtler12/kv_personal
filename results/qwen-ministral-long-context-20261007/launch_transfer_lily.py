"""Admit one immutable native prerequisite run on lily; never queue or preempt."""
import datetime
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import time
import traceback

HOST = 'ubuntu@68.209.73.165'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
ARCHIVE_SHA = '80aeda8d86608575ee0b9645b6d0fa6678dc47bea2eb16471c26b4c74fe4811a'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
TARGET = '/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/62fe147ff09274aafff903249ac86f3e6c827a85'
UUIDS = ['GPU-960126d8-8a7b-27c2-c572-a0d4c94bec60', 'GPU-13f1427c-47cf-ce2b-5d56-bf7cb73bd62d']
FILES = {
    'experiment.py': '4c0198735b97aa9535a6d06ca0bfd64107dd04fa946c47a8328fc410aa167993',
    'modeling.py': '2ed695dd932ba244f2c7253c54b40c6598cc3f38fd4c722edec64f1024862905',
    'tokenization.py': 'b30cf9307a1b8139a11bd46a13200cffd1aa6a2b64d9740b1e91d9ffe8945677',
    'chat_protocol.py': '5f71ecbf59d7b09620e7f8fa558331d4952ab37a4ab049395e675994647c03f7',
    'data.py': '1380f4daed27b16178a97427b9cca4f2b59cee9b0db8d4b28c42e14dd0a2aaee',
    'natural_data.py': '3e829632fd1f9def0edeb0dba6b8bdb56c3a787467a9e51e1e698e10f8e7159b',
    'run_stage.py': 'a8a16dafb083479597526314bc3b0c702820f32024fbc41556f7772277b11670',
}


def write_json(path, value, exclusive=False):
    if exclusive:
        with Path(path).open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temp = Path(str(path) + '.tmp')
        temp.write_text(json.dumps(value, indent=2))
        temp.replace(path)


def verify_deployment(root):
    bundle = root / 'src-v004'
    manifest = json.loads((bundle / 'deployment.json').read_text())
    receipt = json.loads((root / 'src-v004-lily-deployment-receipt.json').read_text())
    expected = dict(version='src-v004', destination_host=HOST,
                    destination_directory=str(bundle), files=FILES)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError('unexpected deployment manifest')
    if (receipt.get('archive_sha256') != ARCHIVE_SHA or receipt.get('files') != FILES
            or receipt.get('directory') != str(bundle) or receipt.get('host') != HOST
            or receipt.get('uploaded') is not True):
        raise RuntimeError('unexpected deployment receipt')
    for name, digest in FILES.items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('deployed content changed: ' + name)
    preflight = json.loads((root / 'transfer-v004-lily-cpu-preflight.json').read_text())
    if preflight.get('passed') is not True:
        raise RuntimeError('CPU preflight has not passed')
    target = json.loads((root / 'target-path.json').read_text())
    if target.get('path') != TARGET or target.get('revision') != TARGET.rsplit('/', 1)[1]:
        raise RuntimeError('unexpected target path/revision')
    for model in (SOURCE, TARGET):
        if not (Path(model) / 'config.json').is_file():
            raise RuntimeError('missing durable public model config')


def acquire_locks(paths):
    descriptors = []
    try:
        for path in paths:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            descriptors.append(fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise RuntimeError('lock is not a regular file')
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return descriptors
    except BaseException:
        for fd in descriptors:
            os.close(fd)
        raise


def verify_empty_gpus(check_output=subprocess.check_output):
    listing = check_output(['nvidia-smi', '--query-gpu=index,uuid',
                            '--format=csv,noheader,nounits'], text=True)
    pairs = [line.split(',') for line in listing.strip().splitlines()]
    observed = {int(index.strip()): uuid.strip() for index, uuid in pairs}
    if observed != dict(enumerate(UUIDS)):
        raise RuntimeError('GPU identity mismatch')
    processes = check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                              '--format=csv,noheader,nounits'], text=True)
    if processes.strip():
        raise RuntimeError('GPU compute processes present; refusing admission')
    return dict(gpus=observed, compute_processes=[])


def worker_command(root, attempt_dir):
    bootstrap = '''import json,sys,time
from pathlib import Path
import experiment
experiment.SOURCE_PATH=SOURCE_VALUE
original_init=experiment.FrozenLM.__init__
def audited_init(self, model):
    original_init(self, model)
    row=dict(time=time.time(), device=str(self.device), training=self.wrapper.training,
             trainable_parameters=sum(p.numel() for p in self.wrapper.parameters() if p.requires_grad),
             total_parameters=sum(p.numel() for p in self.wrapper.parameters()))
    with Path(AUDIT_VALUE).open('a') as stream: stream.write(json.dumps(row)+'\\n')
experiment.FrozenLM.__init__=audited_init
experiment.main(sys.argv[1:])
'''.replace('SOURCE_VALUE', repr(SOURCE)).replace(
        'AUDIT_VALUE', repr(str(attempt_dir / 'frozen-model-audit.jsonl')))
    return [str(root / 'runtime/bin/python'), '-u', '-c', bootstrap,
            'native-smoke', '--root', str(root), '--output', str(attempt_dir / 'result'),
            '--seed', '20261016', '--chunk-size', '512']


def supervise(root, attempt_dir, descriptors, command):
    root, attempt_dir = Path(root), Path(attempt_dir)
    status_path = attempt_dir / 'supervisor-status.json'
    status = dict(stage='starting', supervisor_pid=os.getpid(), time=time.time(),
                  command=command, lock_fds=descriptors)
    write_json(status_path, status)
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        with (attempt_dir / 'worker.log').open('x') as log:
            worker = subprocess.Popen(command, cwd=root / 'src-v004', env=env,
                                      stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, close_fds=True,
                                      pass_fds=tuple(descriptors))
            status.update(stage='running', child_pid=worker.pid, time=time.time())
            write_json(status_path, status)
            code = worker.wait()
        status.update(stage='completed' if code == 0 else 'failed',
                      returncode=code, time=time.time(), scientific_success=False)
    except BaseException:
        status.update(stage='failed', returncode=None, error=traceback.format_exc(), time=time.time())
        raise
    finally:
        write_json(status_path, status)
        for fd in descriptors:
            os.close(fd)


def admit(root, attempt, supervisor_source):
    root = Path(root)
    if not attempt.startswith('native-v004-lily-') or Path(attempt).name != attempt:
        raise ValueError('invalid attempt name')
    directory = root / 'runs' / attempt
    directory.mkdir(parents=True, exist_ok=False)
    receipt = dict(attempt=attempt, host=HOST, stage='checking', time=time.time(),
                   archive_sha256=ARCHIVE_SHA, files=FILES, supervisor_pid=None)
    receipt_path = directory / 'launch-receipt.json'
    write_json(receipt_path, receipt, exclusive=True)
    descriptors = []
    try:
        verify_deployment(root)
        locks = [root / 'campaign-supervisor.lock', root / 'source64-resource.lock',
                 Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
        descriptors = acquire_locks(locks)
        gpu_state = verify_empty_gpus()
        command = worker_command(root, directory)
        supervisor_command = ['/usr/bin/python3', '-u', '-c', supervisor_source,
                              str(root), str(directory), json.dumps(descriptors), json.dumps(command)]
        receipt.update(worker_command=command, supervisor_command=supervisor_command,
                       locks=[str(path) for path in locks], gpu_admission=gpu_state,
                       source_path=SOURCE, target_path=TARGET,
                       environment=dict(CUDA_VISIBLE_DEVICES='0,1'), stage='admitted')
        write_json(receipt_path, receipt)
        with (directory / 'supervisor.log').open('x') as log:
            supervisor = subprocess.Popen(supervisor_command, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True, close_fds=True,
                                          pass_fds=tuple(descriptors))
        receipt.update(stage='supervisor-started', supervisor_pid=supervisor.pid, time=time.time())
        write_json(receipt_path, receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc(), time=time.time())
        write_json(receipt_path, receipt)
        raise
    finally:
        # Close copies only: LOCK_UN would also release the inherited shared lock.
        for fd in descriptors:
            os.close(fd)


def remote_sources():
    imports = ('import fcntl,hashlib,json,os,stat,subprocess,sys,time,traceback\n'
               'from pathlib import Path\n')
    constants = '\n'.join(name + '=' + repr(globals()[name])
                          for name in ('HOST', 'ARCHIVE_SHA', 'SOURCE', 'TARGET', 'UUIDS', 'FILES')) + '\n'
    shared = imports + constants + inspect.getsource(write_json) + '\n'
    supervisor = shared + inspect.getsource(supervise) + (
        '\nsupervise(sys.argv[1],sys.argv[2],json.loads(sys.argv[3]),json.loads(sys.argv[4]))\n')
    admission = shared + '\n'.join(inspect.getsource(function) for function in (
        verify_deployment, acquire_locks, verify_empty_gpus, worker_command, admit))
    admission += '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    return admission, supervisor


def main():
    here = Path(__file__).resolve().parent
    attempt = 'native-v004-lily-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    admission, supervisor = remote_sources()
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, ROOT, attempt, supervisor])]
    intent = dict(attempt=attempt, host=HOST, root=ROOT, time=time.time(),
                  ssh_command=command, worker_command=worker_command(Path(ROOT), Path(ROOT) / 'runs' / attempt),
                  status='intent-recorded', archive_sha256=ARCHIVE_SHA)
    intent_path = here / 'launch-transfer-lily-intent.json'
    # Existing intent deliberately blocks blind retry, even after SSH timeout.
    write_json(intent_path, intent, exclusive=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        write_json(here / ('launch-' + attempt + '-transport.json'),
                   dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), exclusive=True)
        result.check_returncode()
        receipt = json.loads(result.stdout)
        if receipt.get('stage') != 'supervisor-started' or not receipt.get('supervisor_pid'):
            raise RuntimeError('remote admission did not report supervisor start')
        write_json(here / ('launch-' + attempt + '.json'), receipt, exclusive=True)
        intent.update(status='supervisor-started', supervisor_pid=receipt['supervisor_pid'])
        print(json.dumps(receipt, indent=2))
    except BaseException:
        intent.update(status='inspect-before-retry', error=traceback.format_exc())
        raise
    finally:
        write_json(intent_path, intent)


if __name__ == '__main__':
    main()
