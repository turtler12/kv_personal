"""Launch the memory-amended multiquery source-only experiment after verified prerequisites."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def require_exited(path):
    old_pid = json.loads(path.read_text())['pid']
    try:
        os.kill(old_pid, 0)
    except ProcessLookupError:
        return
    raise RuntimeError(f'Prior PID {old_pid} exists; inspect before launching')


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--execution-probe', action='store_true')
args = parser.parse_args()
base = Path(__file__).resolve().parent
root = base.parents[1]
mode = 'probe' if args.execution_probe else 'train'
name = f'multiquery-memory3-{mode}-v1'
output = base / ('mps-qwen-phi-multiquery-memory3-probe-v1' if args.execution_probe
                 else 'mps-qwen-phi-train-multiquery-v1-memory3')
if output.exists():
    raise FileExistsError(output)
require_exited(base / 'multiquery-memory2-train-v1-launch.json')
if json.loads((base / 'multiquery-memory2-train-v1-exit.json').read_text())['exit_code'] != 1:
    raise RuntimeError('Expected preserved prior OOM exit record')
amendment = json.loads((base / 'multiquery-memory3-amendment.json').read_text())
if sha(root / 'research/router/research/real_kv_transfer/mesh_adapter.py') != amendment['frozen_adapter_sha256']:
    raise RuntimeError('Adapter differs from reviewed memory repair')
if sha(root / 'research/router/research/real_kv_transfer/mesh_campaign.py') != amendment['frozen_campaign_sha256']:
    raise RuntimeError('Campaign differs from reviewed backward repair')
if sha(base / 'iteration-multiquery-v1-hypothesis.json') != amendment['scientific_hypothesis_sha256']:
    raise RuntimeError('Scientific hypothesis changed')
ready = json.loads((base / 'multiquery-memory3-prelaunch-verification.json').read_text())
if not ready['passed']:
    raise RuntimeError('Prelaunch checks failed')
for relative, expected in ready['frozen_files'].items():
    if sha(root / relative) != expected:
        raise RuntimeError(f'Frozen prelaunch file changed: {relative}')
operational_review_sha256 = None
if not args.execution_probe:
    require_exited(base / 'multiquery-memory3-probe-v1-launch.json')
    if json.loads((base / 'multiquery-memory3-probe-v1-exit.json').read_text())['exit_code'] != 0:
        raise RuntimeError('Execution probe failed')
    # Recompute the stronger probe contract from immutable rows.
    subprocess.run([str(root / 'research/kv-transfer/.venv/bin/python'),
                    str(base / 'verify-multiquery-memory3-probe-v1.py')], check=True,
                   stdout=subprocess.DEVNULL)
    probe = json.loads((base / 'multiquery-memory3-probe-v1-result.json').read_text())
    expected = json.loads((base / 'multiquery-memory3-probe-selection.json').read_text())
    if not probe['execution_passed'] or probe['completed_steps'] != expected['steps'] or probe['query_loss_items'] != expected['query_loss_items']:
        raise RuntimeError('Execution probe verification failed')
    for relative, expected in probe['file_sha256'].items():
        if sha(base / relative) != expected:
            raise RuntimeError(f'Probe evidence changed: {relative}')
    review_path = base / 'multiquery-memory3-probe-v1-operational-review.json'
    review = json.loads(review_path.read_text())
    if (review.get('schema') != 'mesh-multiquery-operational-review/v1'
            or review.get('quality_certified') is not False
            or review.get('operational_pressure_acceptable') is not True):
        raise RuntimeError('Probe operational memory review has not passed')
    required_evidence = {
        'multiquery-memory3-probe-v1-result.json',
        'mps-qwen-phi-multiquery-memory3-probe-v1.log',
        'multiquery-memory3-probe-v1-memory-samples.jsonl',
        'multiquery-memory3-probe-v1-memory-summary.json',
    }
    if not required_evidence.issubset(review.get('file_sha256', {})):
        raise RuntimeError('Operational review lacks required bound evidence')
    if not review.get('rationale'):
        raise RuntimeError('Operational review lacks a reasoned pressure assessment')
    for relative, expected in review['file_sha256'].items():
        if sha(base / relative) != expected:
            raise RuntimeError(f'Operational review evidence changed: {relative}')
    operational_review_sha256 = sha(review_path)
# Broad read-only process check protects against an unrecorded second model run.
processes = subprocess.check_output(['ps', '-Ao', 'pid=,command='], text=True)
for line in processes.splitlines():
    if ('python' in line.lower() and any(marker in line for marker in (
        'router.research.real_kv_transfer.mesh_campaign',
        'functional-span-oracle/run.py', 'output-span-oracle-diagnostic/run.py',
    ))):
        raise RuntimeError(f'Another model experiment may be active: {line}')
train_subset = 'multiquery-memory3-probe-v1' if args.execution_probe else 'scale-v1'
dev_subset = 'memory-probe-v1' if args.execution_probe else 'scale-v1'
for split, subset in [('train', train_subset), ('dev', dev_subset)]:
    if not (base / f'mps-capture-qwen3-{split}-{subset}/DONE.json').exists():
        raise RuntimeError(f'Missing completed {split} capture')
probe_plan = json.loads((base / 'multiquery-memory3-probe-selection.json').read_text())
steps, interval = (probe_plan['steps'], probe_plan['steps']) if args.execution_probe else (6144, 1536)
command = [str(root / 'research/kv-transfer/.venv/bin/python'), '-u', '-m',
           'router.research.real_kv_transfer.mesh_campaign',
           '--manifest', str(base / 'candidate-v3-frozen-local.json'),
           '--mode', 'train', '--source', 'qwen3', '--target', 'phi3',
           '--device', 'mps', '--dtype', 'float16', '--attention', 'eager',
           '--cases', str(base / f'mps-capture-qwen3-train-{train_subset}/cases.json'),
           '--source-capture', str(base / f'mps-capture-qwen3-train-{train_subset}'),
           '--dev-source-capture', str(base / f'mps-capture-qwen3-dev-{dev_subset}'),
           '--target-supervision', 'online', '--switch-target-supervision',
           '--checkpoint', str(base / 'mps-qwen-phi-train-v2/best.pt'),
           '--adapter-kind', 'position', '--rank', '256', '--residual-rank', '64',
           '--queries-per-prefix', '8', '--steps', str(steps), '--eval-every', str(interval),
           '--max-new-tokens', '8', '--lr', '0.00003', '--kl-weight', '1.0', '--mse-weight', '0.02',
           '--mps-memory-fraction', '0.75', '--mps-empty-cache-every', '1',
           '--seed', '20260926', '--output', str(output)]
with (base / f'{name}-launch.json').open('x') as record:
    with output.with_suffix('.log').open('x') as log:
        process = subprocess.Popen(command, cwd=root,
                                   env={**os.environ, 'PYTHONPATH': str(root / 'research')},
                                   stdout=log, stderr=subprocess.STDOUT)
        assertion = subprocess.Popen(['caffeinate', '-is', '-w', str(process.pid)])
        launch = {'pid': process.pid, 'power_assertion_pid': assertion.pid,
                  'command': command, 'started_unix': time.time(), 'output': str(output),
                  'quality_certified': False, 'execution_probe': args.execution_probe,
                  'hypothesis_sha256': sha(base / 'iteration-multiquery-v1-hypothesis.json'),
                  'prelaunch_sha256': sha(base / 'multiquery-memory3-prelaunch-verification.json'),
                  'memory_amendment_sha256': sha(base / 'multiquery-memory3-amendment.json'),
                  'operational_review_sha256': operational_review_sha256,
                  'launcher_sha256': sha(Path(__file__))}
        json.dump(launch, record, indent=2)
        record.write('\n')
        record.flush()
        print(json.dumps(launch), flush=True)
        result = process.wait()
        assertion.wait()
(base / f'{name}-exit.json').write_text(json.dumps({
    'exit_code': result, 'finished_unix': time.time(), 'quality_certified': False,
    'execution_probe': args.execution_probe,
}, indent=2) + '\n')
raise SystemExit(result)
