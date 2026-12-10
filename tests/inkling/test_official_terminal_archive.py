import json

import pytest

from scripts.inkling_official_terminal_archive import evidence_paths, sha, snapshot


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_snapshot_preserves_partial_answers_without_completing_chunk(tmp_path):
    root = tmp_path / 'official'
    config = write(root / 'config.json', {'fixed_recipe': 'unchanged'})
    chunk = root / 'tasks/task/chunks/000'
    response = write(chunk / 'responses/mapped/finished.json', {'status': 'ok', 'output': 'answer'})
    write(chunk / 'responses/mapped/unfinished.json', {'status': 'attempting'})
    (chunk / 'cache.pt').write_bytes(b'tensor scratch')
    write(root / 'unrelated/private.json', {'not_evaluation_evidence': True})
    terminal = write(tmp_path / 'terminal.json', {'stage': 'cutoff_complete', 'owned_gpu_remaining': []})
    manifest = dict(root_configs={str(root): sha(config)}, deadline_epoch=123)
    output = tmp_path / 'snapshot'
    result = snapshot(manifest, output, terminal)
    assert result['all_selected_files_copied']
    assert result['source_progress'][str(root)]['raw_answer_status'] == {'ok': 1, 'attempting': 1}
    assert not list(output.rglob('*.pt'))
    assert not list(output.rglob('backed-up.json'))
    assert not list(output.rglob('complete.json'))
    assert (output / 'official/tasks/task/chunks/000/responses/mapped/finished.json').read_bytes() == response.read_bytes()
    assert not any(p.name == 'private.json' for p in evidence_paths(root))


def test_snapshot_rejects_live_gpu_or_changed_frozen_config(tmp_path):
    root = tmp_path / 'official'
    config = write(root / 'config.json', {})
    terminal = write(tmp_path / 'terminal.json', {'stage': 'cutoff_complete', 'owned_gpu_remaining': ['gpu']})
    manifest = dict(root_configs={str(root): sha(config)}, deadline_epoch=123)
    with pytest.raises(ValueError, match='not completed'):
        snapshot(manifest, tmp_path / 'output', terminal)
    write(terminal, {'stage': 'cutoff_complete', 'owned_gpu_remaining': []})
    config.write_text('{"modified":true}')
    with pytest.raises(ValueError, match='configuration changed'):
        snapshot(manifest, tmp_path / 'output', terminal)


def test_invalid_partial_json_is_recorded_as_gap_not_silently_counted(tmp_path):
    root = tmp_path / 'official'
    config = write(root / 'config.json', {})
    broken = root / 'tasks/task/chunks/000/responses/mapped/broken.json'
    broken.parent.mkdir(parents=True)
    broken.write_text('{')
    terminal = write(tmp_path / 'terminal.json', {'stage': 'cutoff_complete', 'owned_gpu_remaining': []})
    result = snapshot(dict(root_configs={str(root): sha(config)}, deadline_epoch=123), tmp_path / 'out', terminal)
    assert not result['all_selected_files_copied']
    assert result['errors'][0]['path'] == str(broken)
    assert result['source_progress'][str(root)]['raw_answer_status'] == {}


def test_completed_cutoff_runs_only_cpu_archive_commands(tmp_path, monkeypatch):
    from scripts import inkling_official_terminal_archive as archive

    root = tmp_path / 'official'
    config = write(root / 'config.json', {})
    manifest = write(tmp_path / 'manifest.json', dict(
        root_configs={str(root): sha(config)}, deadline_epoch=100,
        hostname='test-host', machine_id_sha256='test-machine',
        rclone='rclone', remote='test:cutoff'))
    write(tmp_path / 'terminal-status.json', dict(
        stage='cutoff_complete', owned_gpu_remaining=[], manifest_sha256=sha(manifest)))
    monkeypatch.setattr(archive.socket, 'gethostname', lambda: 'test-host')
    monkeypatch.setattr(archive.time, 'time', lambda: 101)
    monkeypatch.setattr(archive, 'sha', lambda path: 'test-machine' if str(path) == '/etc/machine-id' else sha(path))
    calls = []
    monkeypatch.setattr(archive.subprocess, 'run', lambda command, **_: calls.append(command))
    output = tmp_path / 'snapshot'
    archive.run(manifest, output)
    assert [command[:2] for command in calls] == [['rclone', 'copy'], ['rclone', 'check'], ['rclone', 'copyto']]
    assert '--download' in calls[1]
    assert json.loads((output / 'readback-verified.json').read_text())['readback_verified']
