"""Verify a completed owned training stage; package metadata without tensors."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

ROOT = Path('/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1')
LOCK = ROOT.parent / '.counterfactual-cuda-fp32.lock'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def collect(arm):
    prefix = ROOT / f'train-{arm}-v1'
    def read(path):
        return json.loads(path.read_text())
    exited = read(prefix.with_suffix('.exit.json'))
    done = read(prefix / 'DONE.json')
    result = read(prefix / 'result.json')
    protocol = ROOT / 'training-plan-v1' / f'{arm}.json'
    if ((prefix / 'FAILED.json').exists() or exited['returncode'] != 0
            or exited['driver_running'] or exited['error'] is not None
            or done['pid'] != exited['pid'] or read(protocol)['arm'] != arm
            or done['result_sha256'] != sha(prefix / 'result.json')
            or done['protocol_sha256'] != exited['protocol_sha256']
            or done['protocol_sha256'] != sha(protocol)
            or result['training_protocol_sha256'] != sha(protocol)
            or result['schema'] != 'paired-source-coverage-training-stage-result/v1'
            or result['arm'] != arm or result['updates'] != 116
            or result['training_rows'] != 116
            or result['teacher_training_forwards'] != 232
            or result['mapped_training_forwards'] != 464
            or result['mapped_margin_forwards'] != 116
            or result['target_parameters_unchanged'] is not True
            or result['adapter_unchanged_by_margin_evaluation'] is not True
            or result['quality_certified'] is not False
            or result['promotion_allowed'] is not False
            or result['final_cleanup']['allocated_after_cublas_clear'] != 0
            or result['final_cleanup']['reserved_after_cleanup'] != 0):
        raise ValueError('training completion or cleanup changed')
    for pid in (exited['pid'], exited['monitor_pid']):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('owned process remains alive')
    checkpoint = result['checkpoint']
    path = Path(checkpoint['path'])
    if (path != prefix / 'endpoint.pt' or path.resolve() != path
            or path.stat().st_size != checkpoint['bytes']
            or sha(path) != checkpoint['sha256'] or checkpoint['step'] != 116):
        raise ValueError('endpoint bytes changed')
    with LOCK.open('r+') as stream:
        stat = os.fstat(stream.fileno())
        if (stat.st_dev, stat.st_ino) != (64769, 19190451):
            raise ValueError('persistent lock changed')
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                       '--format=csv,noheader'], text=True)
        if {int(row.split(',')[0]) for row in gpu.splitlines() if row.strip()} != {25085}:
            raise RuntimeError('GPU lane is not released to the protected service')
        release = {'arm': arm, 'pid': exited['pid'], 'training_pid': exited['pid'],
                   'monitor_pid': exited['monitor_pid'], 'gpu_lane_released': True,
                   'owned_processes_absent': True, 'strict_zero_cleanup': True,
                   'protocol_sha256': sha(protocol), 'result_sha256': done['result_sha256'],
                   'checkpoint_sha256': checkpoint['sha256'], 'lock_device': 64769,
                   'lock_inode': 19190451, 'gpu_processes': gpu, 'unix': time.time(),
                   'quality_certified': False, 'promotion_allowed': False}
        write(ROOT / f'train-{arm}-v1-release.json', release)
    files = sorted(p for p in prefix.rglob('*') if p.is_file() and p.suffix != '.pt')
    files += sorted(ROOT.glob(f'train-{arm}-v1.*'))
    files += [ROOT / f'train-{arm}-v1-release.json']
    if len(files) != len(set(files)) or any(p.resolve() != p for p in files):
        raise ValueError('metadata archive closure changed')
    archive = ROOT / f'training-{arm}-evidence-v1.tar.gz'
    with archive.open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w:gz') as tar:
            for p in files:
                tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    receipt = {'arm': arm, 'path': str(archive), 'bytes': archive.stat().st_size,
               'sha256': sha(archive), 'metadata_files': len(files),
               'checkpoint': {k: v for k, v in checkpoint.items() if k != 'state_manifest'},
               'seconds': exited['finished_unix'] - exited['started_unix'],
               'train_margins': result['train_margins'],
               'train_fit_validity': result['train_fit_validity'], 'quality_certified': False}
    write(ROOT / f'training-{arm}-evidence-receipt-v1.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('broad', 'repetition'), required=True)
    collect(parser.parse_args().arm)
