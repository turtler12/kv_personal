"""GPU admission must preserve running workloads and release partial leases."""
import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

PATH = Path(__file__).resolve().parents[1] / 'research/paper_replication/gpu_job.py'
SPEC = importlib.util.spec_from_file_location('replication_gpu_job', PATH)
JOB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(JOB)


@pytest.mark.parametrize('processes,memory,name', [
    ('12345', 1, 'NVIDIA H100 80GB'),
    ('', 1024, 'NVIDIA H100 80GB'),
    ('', 1, 'NVIDIA A100 80GB'),
])
def test_occupied_or_non_h100_is_rejected_and_lease_closed(monkeypatch, processes, memory, name):
    handle = Mock()
    monkeypatch.setattr(JOB, 'open', Mock(return_value=handle), raising=False)
    monkeypatch.setattr(JOB.fcntl, 'flock', Mock())
    monkeypatch.setattr(JOB.subprocess, 'check_output', Mock(side_effect=[
        f'{memory}, {name}', processes]))
    with pytest.raises(RuntimeError, match='unavailable'):
        JOB.acquire([0])
    handle.close.assert_called_once()


def test_partial_reservation_is_released_if_second_gpu_locked(monkeypatch):
    first, second = Mock(), Mock()
    monkeypatch.setattr(JOB, 'open', Mock(side_effect=[first, second]), raising=False)
    monkeypatch.setattr(JOB.fcntl, 'flock', Mock(side_effect=[None, BlockingIOError()]))
    monkeypatch.setattr(JOB.subprocess, 'check_output', Mock(side_effect=[
        '1, NVIDIA H100 80GB', '']))
    with pytest.raises(BlockingIOError):
        JOB.acquire([0, 1])
    first.close.assert_called_once()
    second.close.assert_called_once()


def test_available_gpus_are_locked_in_order_and_retained(monkeypatch):
    first, second = Mock(), Mock()
    opening = Mock(side_effect=[first, second])
    monkeypatch.setattr(JOB, 'open', opening, raising=False)
    monkeypatch.setattr(JOB.fcntl, 'flock', Mock())
    monkeypatch.setattr(JOB.subprocess, 'check_output', Mock(side_effect=[
        '1, NVIDIA H100 80GB', '', '0, NVIDIA H100 80GB', '']))
    assert JOB.acquire([1, 0]) == [first, second]
    assert [call.args[0] for call in opening.call_args_list] == [
        '/tmp/onetriangle-gpu-0.lock', '/tmp/onetriangle-gpu-1.lock']
    first.close.assert_not_called()
    second.close.assert_not_called()
