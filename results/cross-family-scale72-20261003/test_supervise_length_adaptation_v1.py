"""Admission and duplicate-run guards for the bounded candidate supervisor."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).with_name('supervise_length_adaptation_v1.py')
SPEC = importlib.util.spec_from_file_location('length_supervisor', PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_stale_exit_blocks_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, 'ROOT', tmp_path)
    monkeypatch.setattr(MODULE, 'OUTPUT', tmp_path / 'length-adaptation-v1')
    MODULE.stage_paths('smoke')[1].write_text('{}')
    with pytest.raises(FileExistsError, match='already started'):
        MODULE.require_fresh_stage('smoke')


@pytest.mark.parametrize('pid_gpu,blocked', [(0, True), (3, True), (4, False), (7, False)])
def test_gpu_admission_protects_only_selected_devices(monkeypatch, pid_gpu, blocked):
    inventory = '\n'.join(f'{i}, GPU-{i}, 81080' for i in range(8))
    answers = iter([inventory, f'234, GPU-{pid_gpu}, existing-service'])
    monkeypatch.setattr(MODULE.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=next(answers)))
    if blocked:
        with pytest.raises(RuntimeError, match='already has a compute process'):
            MODULE.gpu_admission()
    else:
        assert MODULE.gpu_admission()['compute_processes'].endswith('existing-service')


def test_receipt_update_requires_own_pid(tmp_path):
    path = tmp_path / 'receipt.json'
    MODULE.write_new(path, {'pid': -1})
    with pytest.raises(RuntimeError, match='another supervisor'):
        MODULE.update_receipt(path, {'pid': MODULE.os.getpid()})
    assert MODULE.read(path) == {'pid': -1}


@pytest.mark.parametrize('name', ['CUBLAS_WORKSPACE_CONFIG', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE'])
def test_numerical_override_is_rejected(monkeypatch, name):
    monkeypatch.setenv(name, '')
    with pytest.raises(RuntimeError, match='environment overrides'):
        MODULE.require_unset_numerical_overrides()
