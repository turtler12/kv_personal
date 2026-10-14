"""Export only public-case tokenizer offsets; no models or GPU work required."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

root = Path('/home/ubuntu/kv-public-benchmarks-20261012')
run = json.loads((root / 'evaluation-v2/run.json').read_text())
cases_path = root / 'prepared-final/cases.jsonl'
cases = [json.loads(line) for line in cases_path.read_text().splitlines()]
tokenizers = {role: AutoTokenizer.from_pretrained(run[role + '_path'], local_files_only=True)
              for role in ('source', 'target')}
rows = []
for case in cases:
    row = {'case': case['id'], 'case_sha256': case['case_sha256'],
           'text_length': len(case['prefix'])}
    for role, tokenizer in tokenizers.items():
        row[role] = tokenizer(case['prefix'], add_special_tokens=False,
                              return_offsets_mapping=True)['offset_mapping']
    rows.append(row)
payload = {'models': run['models'],
           'cases_sha256': hashlib.sha256(cases_path.read_bytes()).hexdigest(),
           'rows': rows}
sys.stdout.buffer.write(gzip.compress(json.dumps(payload, separators=(',', ':')).encode(), mtime=0))
