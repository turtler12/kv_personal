"""Exercise the actual transported closure checks against accepted resource records."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import collect_evaluation as subject

BASE = Path(__file__).parent.parent / 'olmo-granite-route-v1/evaluation-manifest-device-retry-v1'


def resource_context() -> dict[str, object]:
    run = BASE / 'retrieved-evaluation-v1/run-v1'
    config = json.loads((BASE / 'protocol-h100-v1.json').read_text())
    launch = json.loads((run.parent / 'launch.json').read_text())
    admission = json.loads((run / 'admission.json').read_text())
    controls = json.loads((run / 'runtime-controls.json').read_text())
    admission['schema'] = 'olmo-granite-coverage-extension-evaluation-admission/v1'
    controls['schema'] = 'olmo-granite-coverage-extension-evaluation-runtime-controls/v1'
    rows = [json.loads(x) for x in (run / 'resources.jsonl').read_text().splitlines()]
    for row in rows:
        row['stage'] = row['stage'].replace('initialized_start', 'current_endpoint').replace('-endpoint', '-extended_endpoint')
    def read(path: Path) -> dict[str, object]:
        return controls if path.name == 'runtime-controls.json' else admission
    return {'config': config, 'launch': launch, 'run': run, 'read': read,
            'lines': lambda _path: rows, 'flags': lambda record, _label: all(record[k] is False for k in subject.FLAGS),
            'FLAGS': subject.FLAGS, 'rows': rows, 'admission': admission}


def resource_checks() -> str:
    start = subject.REMOTE_CHECK.index("CUDA=config['cuda']")
    end = subject.REMOTE_CHECK.index("pids={launch['pid'],launch['monitor_pid']}", start)
    return subject.REMOTE_CHECK[start:end]


def test_actual_accepted_resource_records_pass_transport_checks() -> None:
    exec(resource_checks(), resource_context())


@pytest.mark.parametrize('mutation', ('rss', 'owner', 'reserved'))
def test_transported_resource_checks_reject_limit_and_owner_drift(mutation: str) -> None:
    context = resource_context()
    rows = context['rows']
    assert isinstance(rows, list)
    row = rows[3]
    if mutation == 'rss':
        row['host_memory']['process_rss_bytes'] = 65 << 30
    elif mutation == 'owner':
        row['processes'] = copy.deepcopy(row['processes']) + [{'pid': 9999999, 'used_bytes': 1}]
    else:
        row['reserved_bytes'] = 45 << 30
    with pytest.raises(RuntimeError, match='resource'):
        exec(resource_checks(), context)


def test_collector_checks_current_gpu_owners_instead_of_only_saved_evidence() -> None:
    start = subject.REMOTE_CHECK.index("raw=subprocess.check_output(['nvidia-smi'")
    end = subject.REMOTE_CHECK.index('\n', subject.REMOTE_CHECK.index("if owners!=", start))
    checker = subject.REMOTE_CHECK[start:end]
    cuda = {'gpu_uuid': 'gpu', 'protected_pid': 68068}
    context = {'CUDA': cuda, 'subprocess': SimpleNamespace(check_output=lambda *_a, **_k: 'gpu, 68068, 100\n')}
    exec(checker, context)
    context['subprocess'] = SimpleNamespace(check_output=lambda *_a, **_k: 'gpu, 999999, 100\n')
    with pytest.raises(RuntimeError, match='GPU owner'):
        exec(checker, context)
