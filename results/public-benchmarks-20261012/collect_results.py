"""Package only completed benchmark evidence, never weights or credentials."""
import hashlib
import json
from pathlib import Path
import tarfile

root = Path('/home/ubuntu/kv-public-benchmarks-20261012')
assert json.loads((root/'gpu-run-v2/exit.json').read_text())['exit_code'] == 0
report = json.loads((root/'evaluation-v2/report.json').read_text())
assert report['complete'] and report['observed_arms'] == report['expected_arms'] == 270
paths = [
    'evaluation-v2/report.json', 'evaluation-v2/run.json',
    'evaluation-v2/predictions.jsonl', 'evaluation-v2/controls.jsonl',
    'evaluation-v2/control-arms.jsonl', 'gpu-run-v2/exit.json',
    'gpu-run-v2/launched.json', 'launch-v2.json', 'launcher-exit-v2.json',
    'runtime-versions-v2.txt', 'assets.json',
    'prepared-final/manifest.json', 'prepared-final/cases.jsonl',
    'prepared-final/admissions.jsonl', 'prepared-v2/manifest.json',
    'prepare-v1-stopped.json', 'mapper.direct-v2.sha256',
    'gpu-run-v1/exit.json', 'gpu-run-v1/job.log',
]
checksums = {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}
with (root/'evidence-sha256.json').open('x') as output:
    json.dump(checksums, output, indent=2)
with tarfile.open(root/'evidence.tar.gz', 'x:gz') as archive:
    for p in [*paths, 'evidence-sha256.json']:
        archive.add(root/p, arcname=p, recursive=False)
print(json.dumps({'files':len(paths), 'bytes':(root/'evidence.tar.gz').stat().st_size,
    'sha256':hashlib.sha256((root/'evidence.tar.gz').read_bytes()).hexdigest()}))
