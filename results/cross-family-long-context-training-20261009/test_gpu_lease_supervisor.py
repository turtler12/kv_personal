from pathlib import Path

import pytest

from gpu_lease_supervisor import GPU_UUIDS, check_command, sha, verify_gpu_rows, verify_sources


def good_rows() -> str:
    return '\n'.join(f'{i}, {uuid}, NVIDIA A100-SXM4-40GB, 0, 40442' for i, uuid in enumerate(GPU_UUIDS))


def test_admission_requires_empty_matching_eight_gpu_inventory() -> None:
    verify_gpu_rows(good_rows(), '')
    for rows, apps in [(good_rows(), f'{GPU_UUIDS[0]}, 42'),
                       (good_rows().replace(', 0, 40442', ', 1000, 39442', 1), ''),
                       (good_rows().replace(GPU_UUIDS[3], GPU_UUIDS[4]), ''),
                       ('\n'.join(good_rows().splitlines()[:7]), '')]:
        with pytest.raises(RuntimeError):
            verify_gpu_rows(rows, apps)


def test_verified_source_rejects_mutation_and_symlink(tmp_path: Path) -> None:
    source = tmp_path / 'src-v1'
    source.mkdir()
    script = source / 'run.py'
    script.write_text('print(1)\n')
    manifest = {'files': {'run.py': sha(script)}}
    verify_sources(source, manifest)
    script.write_text('print(2)\n')
    with pytest.raises(ValueError, match='integrity'):
        verify_sources(source, manifest)
    script.unlink()
    original = tmp_path / 'external.py'
    original.write_text('print(1)\n')
    script.symlink_to(original)
    with pytest.raises(ValueError, match='integrity'):
        verify_sources(source, manifest)


def test_phase_cannot_execute_unreviewed_code(tmp_path: Path) -> None:
    source = tmp_path / 'src-v1'
    manifest = {'files': {'run.py': 'a' * 64}}
    python = str(tmp_path / 'runtime-v3/bin/python')
    check_command([python, str(source / 'run.py'), '--budget', '65536'], tmp_path, source, manifest)
    for command in [[python, '-c', 'print(1)'], ['/bin/sh', '-c', 'true'],
                    [python, str(source / 'unreviewed.py')], [python, str(tmp_path / 'run.py')]]:
        with pytest.raises(ValueError):
            check_command(command, tmp_path, source, manifest)
