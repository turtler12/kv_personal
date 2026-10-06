"""Adopt one immutable training trajectory, then run unchanged evaluation only."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SOURCE = ROOT / 'src-v12'
PARENT = ROOT / 'campaign-v11'
OUTPUT = ROOT / 'campaign-v13'
AUDIT = 'e3377c4259b806f983115b15fb82360fae56ed380761ad1f7f30cc72364e9ab2'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any, *, exclusive: bool = False) -> None:
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x') as stream:
            stream.write(content)
    else:
        temporary = path.with_suffix(path.suffix + '.partial')
        temporary.write_text(content)
        temporary.replace(path)


def verify_sources(policy: dict[str, Any]) -> str:
    manifest = SOURCE / 'deployment-manifest.json'
    for name, expected in read(manifest)['files'].items():
        if sha(SOURCE / name) != expected:
            raise ValueError(f'adoption source changed: {name}')
    for version, expected in policy['source_manifest_sha256'].items():
        path = ROOT / version / 'deployment-manifest.json'
        if sha(path) != expected:
            raise ValueError(f'production manifest changed: {version}')
        for name, digest in read(path)['files'].items():
            if sha(ROOT / version / name) != digest:
                raise ValueError(f'production source changed: {version}/{name}')
    return sha(manifest)


def verify_bindings(policy: dict[str, Any], *, links: bool, checkpoints: bool) -> None:
    if read(ROOT / 'campaign-v11-supervisor.json')['status'] != 'failed':
        raise ValueError('V11 must remain failed')
    if any((PARENT / stage).exists() for stage in ('development', 'final')):
        raise ValueError('V11 must remain unevaluated')
    superseded = ROOT / policy['superseded_preparation']
    if any((superseded / stage).exists() for stage in ('development', 'final')):
        raise ValueError('superseded preparation must remain unevaluated')
    for name, expected in policy['required_evidence'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'diagnostic or failed-parent evidence changed: {name}')
    for name, expected in policy['independent_audit_sha256'].items():
        if sha(SOURCE / name) != expected:
            raise ValueError(f'independent audit changed: {name}')
    for name, expected in policy['inherited_artifacts'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('invalid inherited artifact path')
        original = PARENT / name
        if links:
            link = OUTPUT / name
            if not link.is_symlink() or link.resolve() != original.resolve():
                raise ValueError(f'inheritance link changed: {name}')
        if checkpoints or not name.startswith('train/checkpoints/'):
            if sha(original) != expected:
                raise ValueError(f'inherited artifact changed: {name}')


def admission() -> dict[str, Any]:
    raw = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'
    ], text=True)
    gpus = [[part.strip() for part in line.split(',')] for line in raw.splitlines()]
    selected = {uuid for index, uuid, _ in gpus if int(index) in range(4)}
    if len(selected) != 4 or any(
        int(free) < 70 * 1024 for index, _, free in gpus if int(index) in range(4)
    ):
        raise RuntimeError('selected GPUs 0–3 are not free')
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader,nounits'
    ], text=True)
    if any(line.split(',')[0].strip() in selected for line in processes.splitlines()):
        raise RuntimeError('a selected GPU has an existing process')
    return {'gpus': gpus, 'gpu_processes': processes}


def child(command: list[str], log_path: Path, env: dict[str, str], lock: Any,
          state: dict[str, Any], receipt: Path, stage: str) -> int:
    if (ROOT / f'campaign-v13-{stage}-exit.json').exists() or log_path.exists():
        raise FileExistsError(f'stale stage artifact: {stage}')
    with log_path.open('x') as log:
        process = subprocess.Popen(
            command, cwd=ROOT / 'src-v10', env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),),
        )
        state.update(status='running', stage=stage, worker_pid=process.pid,
                     command=command, time=time.time())
        write(receipt, state)
        code = process.wait()
    completed = {'stage': stage, 'worker_pid': process.pid, 'execution': 'new',
                 'exit_code': code, 'finished': time.time()}
    state['completed'].append(completed)
    write(ROOT / f'campaign-v13-{stage}-exit.json', completed, exclusive=True)
    write(receipt, state)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'gpu'), required=True)
    args = parser.parse_args()
    template_path = SOURCE / 'adoption-v13-template.json'
    template = read(template_path)
    manifest_sha = verify_sources(template)
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = ROOT / ('prepare-v13-supervisor.json' if args.phase == 'prepare'
                      else 'campaign-v13-supervisor.json')
    if receipt.exists():
        raise FileExistsError('supervisor exists; never duplicate')
    planned_stages = ('adoption-proof', 'development', 'final')
    for stage in planned_stages:
        for suffix in ('.log', '-exit.json'):
            # The completed CPU proof is expected before the separate GPU phase.
            if args.phase == 'gpu' and stage == 'adoption-proof':
                continue
            if (ROOT / f'campaign-v13-{stage}{suffix}').exists():
                raise FileExistsError(f'stale stage artifact: {stage}{suffix}')
    state: dict[str, Any] = {
        'pid': os.getpid(), 'campaign': 'campaign-v13', 'source_version': 'src-v12',
        'production_source_version': 'src-v10', 'source_manifest_sha256': manifest_sha,
        'phase': args.phase, 'started': time.time(), 'completed': [],
        'protocol_amended': True, 'no_training_rerun': True,
        'lock_inode': os.fstat(lock.fileno()).st_ino,
    }
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src-v10/research'),
           'USE_TF': '0', 'USE_FLAX': '0', 'TOKENIZERS_PARALLELISM': 'false',
           'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8',
           'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    for name in ('CUBLAS_WORKSPACE_CONFIG', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE'):
        if env.get(name) is not None:
            raise ValueError(f'unexpected numerical override: {name}')
    python = str(ROOT / 'runtime-v2/bin/python')
    try:
        if args.phase == 'prepare':
            if OUTPUT.exists():
                raise FileExistsError('adoption output already exists')
            verify_bindings(template, links=False, checkpoints=False)
            OUTPUT.mkdir()
            policy = {**template, 'frozen_at': time.time(),
                      'template_sha256': sha(template_path),
                      'adoption_source_manifest_sha256': manifest_sha}
            write(OUTPUT / 'adoption.json', policy, exclusive=True)
            for name in policy['inherited_artifacts']:
                link = OUTPUT / name
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(PARENT / name)
            verify_bindings(policy, links=True, checkpoints=False)
            state['adoption_sha256'] = sha(OUTPUT / 'adoption.json')
            command = [python, '-u', str(SOURCE / 'verify_adopted_training_v13.py'),
                       '--root', str(ROOT), '--output', str(OUTPUT / 'adoption-proof.json'),
                       '--adoption-sha256', state['adoption_sha256'],
                       '--first-update-audit-sha256', AUDIT, '--lock-fd', str(lock.fileno())]
            code = child(command, ROOT / 'campaign-v13-adoption-proof.log',
                         {**env, 'CUDA_VISIBLE_DEVICES': ''}, lock, state, receipt, 'adoption-proof')
            if code != 0 or not read(OUTPUT / 'adoption-proof.json').get('validation_passed'):
                raise RuntimeError('adoption proof failed; no evaluation allowed')
            state['adoption_proof_sha256'] = sha(OUTPUT / 'adoption-proof.json')
            state.update(status='complete', finished=time.time())
            write(receipt, state)
            write(OUTPUT / 'adoption-preparation-DONE.json', state, exclusive=True)
            return 0

        policy = read(OUTPUT / 'adoption.json')
        expected_template = {k: v for k, v in policy.items() if k not in
                             {'frozen_at', 'template_sha256', 'adoption_source_manifest_sha256'}}
        if expected_template != template or policy['template_sha256'] != sha(template_path):
            raise ValueError('frozen adoption differs from reviewed template')
        prepared = read(OUTPUT / 'adoption-preparation-DONE.json')
        proof = read(OUTPUT / 'adoption-proof.json')
        if (prepared.get('status') != 'complete' or proof.get('validation_passed') is not True
                or prepared['adoption_sha256'] != sha(OUTPUT / 'adoption.json')
                or prepared['adoption_proof_sha256'] != sha(OUTPUT / 'adoption-proof.json')
                or prepared['source_manifest_sha256'] != manifest_sha):
            raise ValueError('adoption preparation/proof binding differs')
        if any((OUTPUT / stage).exists() for stage in ('development', 'final')):
            raise FileExistsError('evaluation already started; never duplicate')
        verify_bindings(policy, links=True, checkpoints=True)
        state.update(adoption_sha256=sha(OUTPUT / 'adoption.json'),
                     adoption_proof_sha256=sha(OUTPUT / 'adoption-proof.json'),
                     admission=admission())
        parent_receipt = read(ROOT / 'campaign-v11-supervisor.json')
        state['completed'] = [
            {**item, 'execution': 'inherited', 'from_campaign': 'campaign-v11',
             'done_sha256': sha(PARENT / item['stage'] / 'DONE.json')}
            for item in parent_receipt['completed']
        ]
        config = read(OUTPUT / 'config.json')
        base = [python, '-u', '-m', 'router.research.real_kv_transfer.cross_family_scale72',
                '--source', config['source'], '--target', config['target'],
                '--output', str(OUTPUT), '--excluded-identities', config['excluded_identities']['path'],
                '--train-count', '128', '--paired-counterfactual-training',
                '--ridge-accumulation', 'fp64', '--rank', '64', '--steps', '1024',
                '--lr', '7.5e-6', '--mapper-training', 'residual-only']
        for stage in ('development', 'final'):
            verify_sources(policy)
            if stage == 'final':
                accepted_path = OUTPUT / 'development/ACCEPTED.json'
                if (not accepted_path.is_file()
                        or (OUTPUT / 'development/REJECTED.json').exists()):
                    raise RuntimeError('unambiguous development acceptance required before final')
                accepted = read(accepted_path)
                gates = accepted.get('acceptance_gates')
                if (accepted.get('accepted') is not True or not isinstance(gates, dict)
                        or not gates or any(passed is not True for passed in gates.values())
                        or accepted.get('failed_gates') != []):
                    raise RuntimeError('every development gate must pass before final')
                selection = read(OUTPUT / 'development/selection.json')
                selected = Path(selection['checkpoint'])
                expected = policy['inherited_artifacts'].get('train/checkpoints/' + selected.name)
                if (accepted.get('selection') != selection or not expected
                        or selected.resolve() != (PARENT / 'train/checkpoints' / selected.name).resolve()
                        or selection['checkpoint_sha256'] != expected or sha(selected) != expected):
                    raise RuntimeError('accepted checkpoint differs from inherited selection')
                if state['completed'][-1]['stage'] != 'development' or state['completed'][-1]['exit_code'] != 0:
                    raise RuntimeError('fresh successful development required before final')
                state['accepted_verdict_sha256'] = sha(accepted_path)
            code = child([*base, '--stage', stage], ROOT / f'campaign-v13-{stage}.log',
                         {**env, 'CUDA_VISIBLE_DEVICES': '0,1,2,3'}, lock, state, receipt, stage)
            verify_bindings(policy, links=True, checkpoints=True)
            if stage == 'development' and code == 2:
                state.update(status='development_rejected', finished=time.time())
                write(receipt, state)
                return 0
            if code != 0:
                raise RuntimeError(f'{stage} failed with exit {code}; preserve all evidence')
        state.update(status='complete', finished=time.time())
        write(receipt, state)
        return 0
    except BaseException:
        state.update(status='failed', finished=time.time(), traceback=traceback.format_exc())
        write(receipt, state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
