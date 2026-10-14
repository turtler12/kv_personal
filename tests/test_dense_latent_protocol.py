import hashlib
import json
from pathlib import Path

import pytest
import torch

from dense_latent_replication.train import (
    Protocol, REQUIRED_EVAL_TASKS, trace_cross_entropy, validate_data,
)


def fixture_data(root: Path, tasks: set[str]) -> None:
    paths = ['phase1/train.jsonl', 'phase1/dev.jsonl',
             'phase2/train.jsonl', 'phase2/dev.jsonl']
    paths.extend(f'eval/{task}.jsonl' for task in sorted(tasks))
    artifacts = []
    for name in paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(dict(id=name, task=path.stem)) + '\n'
        path.write_text(payload)
        artifacts.append(dict(path=str(path), sha256=hashlib.sha256(payload.encode()).hexdigest()))
    (root / 'manifest.json').write_text(json.dumps(dict(artifacts=artifacts)))


def test_paper_data_requires_all_six_tasks_and_binds_eval_bytes(tmp_path: Path) -> None:
    fixture_data(tmp_path, REQUIRED_EVAL_TASKS)
    hashes = validate_data(tmp_path, engineering=False)
    assert 'eval/medqa.jsonl' in hashes
    (tmp_path / 'eval/medqa.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='modified'):
        validate_data(tmp_path, engineering=False)


def test_partial_data_is_only_accepted_for_engineering(tmp_path: Path) -> None:
    fixture_data(tmp_path, {'gsm8k'})
    validate_data(tmp_path, engineering=True)
    with pytest.raises(ValueError, match='missing paper evaluation'):
        validate_data(tmp_path, engineering=False)


def test_generation_sum_and_mean_have_explicit_scale_and_gradients() -> None:
    class Target:
        lm_head = torch.nn.Linear(3, 5, bias=False)
    target = Target()
    hidden = torch.randn(1, 4, 3, requires_grad=True)
    labels = [1, 3, 2]
    mean = trace_cross_entropy(target, hidden, 2, labels, reduction='mean')
    total = trace_cross_entropy(target, hidden, 2, labels, reduction='sum')
    torch.testing.assert_close(total, mean * len(labels))
    total.backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert Protocol().phase1_loss_reduction == 'sum'
    assert Protocol().phase2_loss_reduction == 'sum'
