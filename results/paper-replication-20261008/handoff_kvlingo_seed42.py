"""One-shot, fail-closed stop of the owned pipeline after seed42 training."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import torch


ROOT = Path('/home/ubuntu/kv-paper-replication-20261008')
SUPERVISOR = 1916154
PIPELINE = 1916159
JOB = ROOT / 'jobs/kvlingo-paper-gpu0-v002'
STATE = ROOT / 'runs/kvlingo-paper-gpu0-v002/pipeline.json'
RUN = ROOT / 'runs/kvlingo-paper-seed42-v002'
SPEC = ROOT / 'specs/kvlingo-paper-gpu0-v002.json'
SPEC_SHA = '1d21d1cfdbfcb0e8212ded7ae13ce6f53afb5649dcefe80702df961ddffd7f5b'
DATA_SHA = 'e0d2aa8223ec6e43ca137e81336678ab7d652ade92e23ba2cc3b2823e3889779'
INTENT = ROOT / 'kvlingo-reschedule-v001.intent.json'
RECEIPT = ROOT / 'kvlingo-reschedule-v001.json'
TAIL_BACKUP = RUN / 'arc-predictions.before-handoff.jsonl'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def process(pid):
    base = Path('/proc') / str(pid)
    fields = base.joinpath('stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'ppid': int(fields[1]), 'pgid': int(fields[2]),
            'start_ticks': int(fields[19]),
            'argv': [value.decode() for value in base.joinpath('cmdline').read_bytes().split(b'\0') if value]}


def guard():
    require(not (JOB / 'exit.json').exists(), 'original job has exited')
    require(not INTENT.exists(), 'handoff intent already exists')
    require(not RECEIPT.exists(), 'handoff receipt already exists')
    require(not TAIL_BACKUP.exists(), 'ARC tail backup already exists')
    require(not (ROOT / 'runs/kvlingo-paper-seed44-v002').exists(), 'seed44 output already exists')
    state = read_json(STATE)
    require(state['spec_sha256'] == SPEC_SHA == sha256(SPEC), 'original spec identity changed')
    phases = state['phases']
    require(len(phases) == 2, 'not at training-to-ARC boundary')
    require(phases[0]['name'] == 'seed42-training' and phases[0].get('exit_code') == 0
            and phases[0].get('missing_outputs') == [], 'training phase incomplete')
    require(phases[1]['name'] == 'seed42-arc' and 'exit_code' not in phases[1], 'ARC not active')
    require(not (RUN / 'arc-report.json').exists(), 'ARC already finished')
    predictions = RUN / 'arc-predictions.jsonl'
    if predictions.exists():
        require(sum(1 for line in predictions.open('rb') if line.strip()) < 100, 'ARC too advanced for handoff guard')
    launch = read_json(JOB / 'launched.json')
    require(launch['supervisor_pid'] == SUPERVISOR and launch['pid'] == PIPELINE and launch['gpus'] == [0], 'launch ownership mismatch')
    child = process(PIPELINE)
    parent = process(SUPERVISOR)
    require(child['argv'] == launch['command'] and child['ppid'] == SUPERVISOR
            and child['pgid'] == PIPELINE and child['start_ticks'] == 380606180, 'pipeline process identity mismatch')
    expected = [str(ROOT / 'runtime/bin/python'), str(ROOT / 'src-v005/gpu_job.py'),
                '--gpus', '0', '--run-dir', str(JOB), '--max-hours', '36', '--', *launch['command']]
    require(parent['argv'] == expected and parent['start_ticks'] == 380606173, 'supervisor process identity mismatch')
    return {'pipeline': state, 'supervisor_process': parent, 'pipeline_process': child, 'launch': launch}


def main():
    guard()
    checkpoint = RUN / 'stage2-last.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    require(not torch.cuda.is_initialized(), 'GPU context must remain uninitialized')
    require(payload['stage'] == 'stage2' and payload['training']['update'] == 5000, 'final updates missing')
    metadata = payload['metadata']
    require(metadata['seed'] == 42 and metadata['protocol']['updates'] == 5000, 'training seed/protocol mismatch')
    require(metadata['hashes']['dataset'] == DATA_SHA, 'training data mismatch')
    require(metadata['validation']['split'] == 'dev' and metadata['validation']['examples'] == 64, 'dev evaluation missing')
    evaluation = read_json(RUN / 'evaluation.json')
    require(evaluation['examples'] == 64 and evaluation['metadata']['seed'] == 42, 'held-out report mismatch')
    require(evaluation['sanity']['all_native_cache_controls_passed'] is True
            and evaluation['sanity']['all_suffix_calls_consumed_cache'] is True, 'held-out cache controls failed')
    proof = {'checkpoint_sha256': sha256(checkpoint), 'checkpoint_bytes': checkpoint.stat().st_size,
             'training_metadata': metadata, 'heldout_sha256': sha256(RUN / 'evaluation.json')}
    # Recheck live phase and exact process ownership immediately before signaling.
    proof.update(guard())
    proof.update({'schema': 'kvlingo-phase-handoff.v1', 'intent_time': time.time(),
                  'reason': 'Move the existing seed44 experiment to the freed host165 H100; resume seed42 ARC unchanged.'})
    with INTENT.open('x') as handle:
        json.dump(proof, handle, indent=2)
    os.kill(SUPERVISOR, signal.SIGTERM)
    deadline = time.monotonic() + 45
    while not (JOB / 'exit.json').exists() and time.monotonic() < deadline:
        time.sleep(0.25)
    exit_receipt = read_json(JOB / 'exit.json')
    require(exit_receipt['exit_code'] != 0, 'expected genuine interrupted original pipeline exit')
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            remaining = process(int(path.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        require(remaining['pgid'] != PIPELINE or not remaining['argv'], 'owned child process group still active')
    state = read_json(STATE)
    require(not any(p['name'].startswith('seed44') for p in state['phases']), 'seed44 phase raced with stop')
    require(not (ROOT / 'runs/kvlingo-paper-seed44-v002').exists(), 'seed44 output raced with stop')
    with open('/tmp/onetriangle-gpu-0.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()
        processes = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
        require(not processes and int(memory) <= 256, 'GPU0 did not become idle')
    tail = {'file_exists': False, 'complete_rows': 0, 'repaired': False}
    predictions = RUN / 'arc-predictions.jsonl'
    if predictions.exists():
        raw = predictions.read_bytes()
        rows = raw.splitlines(keepends=True)
        valid = []
        for index, line in enumerate(rows):
            try:
                record = json.loads(line)
                require(isinstance(record, dict), 'ARC row is not an object')
            except (json.JSONDecodeError, UnicodeDecodeError):
                require(index == len(rows) - 1 and not line.endswith(b'\n'), 'invalid non-tail ARC row')
                break
            valid.append(line)
        replacement = b''.join(valid)
        if replacement and not replacement.endswith(b'\n'):
            replacement += b'\n'
        tail = {'file_exists': True, 'complete_rows': len(valid), 'repaired': replacement != raw,
                'original_sha256': hashlib.sha256(raw).hexdigest()}
        if replacement != raw:
            with TAIL_BACKUP.open('xb') as handle:
                handle.write(raw)
            temporary = predictions.with_suffix('.handoff.tmp')
            temporary.write_bytes(replacement)
            temporary.replace(predictions)
            tail['backup'] = str(TAIL_BACKUP)
        tail['resume_sha256'] = sha256(predictions)
    proof.update({'finished': time.time(), 'seed42_training_completed': True,
                  'seed42_training_updates': 5000, 'original_future_seed44_disabled': True,
                  'original_exit': exit_receipt, 'gpu0_memory_mib_after_stop': int(memory),
                  'original_gpu_lease_released': True, 'arc_tail': tail,
                  'replacement_jobs_launched': False})
    receipt = RECEIPT
    with receipt.open('x') as handle:
        json.dump(proof, handle, indent=2)
    print(json.dumps({'receipt': str(receipt), 'original_exit': exit_receipt, 'arc_tail': tail,
                      'training_updates': 5000, 'checkpoint_sha256': proof['checkpoint_sha256']}, indent=2))


if __name__ == '__main__':
    main()
