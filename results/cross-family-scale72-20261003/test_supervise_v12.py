from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


def module() -> Any:
    path = Path(__file__).with_name('supervise_v12.py')
    spec = importlib.util.spec_from_file_location('supervise_v12_tests', path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any]]:
    value = module()
    for name, path in [('ROOT', tmp_path), ('SOURCE', tmp_path / 'src-v11'),
                       ('PARENT', tmp_path / 'campaign-v11'), ('OUTPUT', tmp_path / 'campaign-v12')]:
        monkeypatch.setattr(value, name, path)
        path.mkdir(exist_ok=True)
    (tmp_path / 'campaign-v11-supervisor.json').write_text(json.dumps({'status': 'failed'}))
    original = value.PARENT / 'config.json'
    original.write_text('{}\n')
    (value.OUTPUT / 'config.json').symlink_to(original)
    policy = {'required_evidence': {}, 'independent_audit_sha256': {},
              'inherited_artifacts': {'config.json': hashlib.sha256(original.read_bytes()).hexdigest()}}
    return value, policy


def test_exact_individual_link_admitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    value, policy = fixture(tmp_path, monkeypatch)
    value.verify_bindings(policy, links=True, checkpoints=True)


@pytest.mark.parametrize('tamper', ['parent_evaluation', 'link_target', 'contents'])
def test_inherited_evidence_tamper_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    value, policy = fixture(tmp_path, monkeypatch)
    if tamper == 'parent_evaluation':
        (value.PARENT / 'development').mkdir()
    elif tamper == 'link_target':
        (value.OUTPUT / 'config.json').unlink()
        (value.OUTPUT / 'config.json').write_text('{}\n')
    else:
        (value.PARENT / 'config.json').write_text('{"changed":true}\n')
    with pytest.raises(ValueError):
        value.verify_bindings(policy, links=True, checkpoints=True)


def test_selected_gpu_occupied_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    answers = iter(['0, gpu0, 81080\n1, gpu1, 81080\n2, gpu2, 81080\n3, gpu3, 81080\n',
                    'gpu2, 123, unrelated-service\n'])
    monkeypatch.setattr(value.subprocess, 'check_output', lambda *args, **kwargs: next(answers))
    with pytest.raises(RuntimeError, match='existing process'):
        value.admission()
