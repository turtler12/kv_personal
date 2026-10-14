#!/usr/bin/env python3
"""Inventory surviving local results without reading large tensors or following links.
This is an inventory, not a backup. Run from repository root.
"""
import collections
import csv
import datetime
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
tracked = set(subprocess.check_output(['git', 'ls-files', '-z', 'results'], cwd=ROOT).decode().split('\0'))
ignored = set(subprocess.check_output(['git', 'ls-files', '--others', '--ignored', '--exclude-standard', '-z', 'results'], cwd=ROOT).decode().split('\0'))
untracked = set(subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z', 'results'], cwd=ROOT).decode().split('\0'))
rows = []
counts = collections.Counter()
by_campaign = collections.defaultdict(lambda: {'files': 0, 'bytes': 0, 'tensor_or_checkpoint_files': 0, 'tensor_or_checkpoint_bytes': 0})
skips = {'__pycache__', '.venv', '.git', 'node_modules', '.pytest_cache'}
import os
for base, dirs, files in os.walk(ROOT / 'results', followlinks=False):
    dirs[:] = sorted(d for d in dirs if d not in skips and not (Path(base) / d).is_symlink() and Path(base) / d != OUT)
    for name in sorted(files):
        path = Path(base) / name
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        st = path.stat()
        status = 'tracked' if rel in tracked else 'ignored_local_only' if rel in ignored else 'untracked_local_only' if rel in untracked else 'unclassified_local'
        suffix = path.suffix.lower()
        kind = ('tensor_or_checkpoint' if suffix in {'.pt', '.pth', '.safetensors', '.npy', '.npz', '.bin'}
                else 'archive' if suffix in {'.gz', '.tgz', '.zip', '.tar', '.zlib'}
                else 'structured_result_or_data' if suffix in {'.json', '.jsonl', '.csv', '.tsv'}
                else 'notes_or_logs' if suffix in {'.md', '.txt', '.log', '.stdout', '.stderr', '.out'}
                else 'other')
        campaign = rel.split('/')[1]
        row = {'path': rel, 'bytes': st.st_size, 'mtime_utc': datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).isoformat(), 'git_status_at_inventory': status, 'kind': kind}
        rows.append(row)
        counts[status + '_files'] += 1
        counts[status + '_bytes'] += st.st_size
        item = by_campaign[campaign]
        item['files'] += 1
        item['bytes'] += st.st_size
        if kind == 'tensor_or_checkpoint':
            item['tensor_or_checkpoint_files'] += 1
            item['tensor_or_checkpoint_bytes'] += st.st_size
with (OUT / 'local-files.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['path', 'bytes', 'mtime_utc', 'git_status_at_inventory', 'kind'])
    writer.writeheader()
    writer.writerows(rows)
summary = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'scope': 'Regular files beneath results/; archive itself, environment/cache dirs and symlinks excluded. File contents and checkpoint loadability not verified.', 'not_a_backup': True, 'files': len(rows), 'bytes': sum(r['bytes'] for r in rows), 'git_counts': dict(counts), 'campaigns': dict(sorted(by_campaign.items()))}
(OUT / 'inventory-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({k:v for k,v in summary.items() if k != 'campaigns'}, indent=2))
