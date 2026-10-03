from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location('olmo_operator_tested', Path(__file__).with_name('operate.py'))
assert spec and spec.loader
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)


def test_readiness_rejects_underspecified_or_changed_payload() -> None:
    files = {'source_feasibility.py': {'sha256': 'd'}, 'launch_probe.py': {'sha256': 'l'}}
    approval = {'schema': 'olmo-granite-source-capacity-independent-readiness/v1',
                'verdict': 'APPROVE_BOUNDED_SOURCE_FEASIBILITY_RUN', 'approved': True,
                'config_sha256': 'c', 'manifest_sha256': 'm', 'archive_sha256': 'a',
                'driver_sha256': 'd', 'launcher_sha256': 'l'}
    operator.validate_review(approval, 'c', 'm', 'a', files)
    for key in approval:
        malformed = dict(approval)
        del malformed[key]
        with pytest.raises(ValueError, match='readiness'):
            operator.validate_review(malformed, 'c', 'm', 'a', files)
    with pytest.raises(ValueError, match='readiness'):
        operator.validate_review(approval, 'c', 'm', 'different archive', files)


def test_preflight_requires_actual_imports_and_uninitialized_cuda() -> None:
    good = {'config_sha256': 'c', 'cpu_validation_passed': True,
            'imported_helpers': ['continuation_scoring', 'mesh_architectures', 'mesh_rendering',
                                 'resource_guard', 'roster_runtime', 'transfer_runtime'],
            'torch_imported': True, 'cuda_initialized': False}
    seen = []

    def remote(*args, **kwargs):
        seen.append((args, kwargs))
        return SimpleNamespace(stdout=json.dumps(good))

    base = SimpleNamespace(REMOTE_PYTHON='/runtime/python', _remote_command=remote)
    assert operator.cpu_preflight(base, operator.REMOTE / 'code-v1/config.json', 'c') == good
    assert '--validate-only' in seen[0][0][1]
    good['cuda_initialized'] = True
    with pytest.raises(ValueError, match='preflight'):
        operator.cpu_preflight(base, operator.REMOTE / 'code-v1/config.json', 'c')
