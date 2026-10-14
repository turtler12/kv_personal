#!/usr/bin/env python3
"""Snapshot selected uncommitted findings; reference unchanged Git evidence in place."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
tracked = set(subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0'))
modified = set(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only', '-z'], cwd=ROOT).decode().split('\0'))
notes = [ROOT/'docs/EXPERIMENT_PROGRESS.md', *sorted((ROOT/'docs/experiment-memory').glob('*.md'))]
link_re = re.compile(r'\]\(([^)]+)\)')
selected = set()
for path in sorted(OUT.glob('*-evidence-candidates.json')):
    selected.update(json.loads(path.read_text()))
for note in notes:
    for match in link_re.finditer(note.read_text()):
        href = match.group(1).split('#', 1)[0]
        if not href or '://' in href:
            continue
        source = (note.parent/href).resolve()
        if source.is_file():
            selected.add(source.relative_to(ROOT).as_posix())
        else:
            raise RuntimeError(f'Missing source: {note}: {href}')
manifest = []
replacements = {}
for rel in sorted(selected):
    source = ROOT/rel
    assert source.is_file() and not source.is_symlink(), rel
    assert source.resolve().is_relative_to(ROOT), rel
    size = source.stat().st_size
    own_output = source.is_relative_to(OUT) or source.is_relative_to(ROOT/'docs/experiment-memory')
    archive = source
    if own_output:
        status = 'new_research_memory_file'
    elif rel in tracked and rel not in modified:
        status = 'reference_existing_git_file'
    else:
        assert size <= 10*1024*1024, f'Explicit review needed for large evidence: {rel}'
        archive = OUT/'evidence'/rel
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, archive)
        status = 'snapshot_of_modified_file' if rel in tracked else 'snapshot_of_untracked_file'
        replacements[source.resolve()] = archive
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    manifest.append({'source_path': rel, 'preserved_path': archive.relative_to(ROOT).as_posix(), 'bytes': size, 'sha256': digest, 'preservation': status})
for note in notes:
    def replace_link(match):
        href = match.group(1)
        base, sep, anchor = href.partition('#')
        if not base or '://' in base:
            return match.group(0)
        replacement = replacements.get((note.parent/base).resolve())
        if replacement is None:
            return match.group(0)
        return ']('+os.path.relpath(replacement, note.parent).replace(os.sep, '/')+(sep+anchor if sep else '')+')'
    note.write_text(link_re.sub(replace_link, note.read_text()))
for record in manifest:
    if record['preservation'] == 'new_research_memory_file':
        current = ROOT / record['preserved_path']
        record['bytes'] = current.stat().st_size
        record['sha256'] = hashlib.sha256(current.read_bytes()).hexdigest()
(OUT/'evidence-manifest.json').write_text(json.dumps({'scope': 'Selected local evidence only; raw weights/captures are not copied or uploaded. Existing tracked files are referenced in place. New/modified source findings are byte-identical snapshots.', 'files': manifest}, indent=2)+'\n')
print(json.dumps({'selected_files': len(manifest), 'snapshots': len(replacements), 'snapshot_bytes': sum(x['bytes'] for x in manifest if x['preservation'].startswith('snapshot')), 'referenced_git_files': sum(x['preservation']=='reference_existing_git_file' for x in manifest)}, indent=2))
