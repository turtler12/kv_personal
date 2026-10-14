"""Record real tokenizer span violations after the frozen benchmark completes."""
import json
from pathlib import Path

from transformers import AutoTokenizer

root = Path('/home/ubuntu/kv-public-benchmarks-20261012')
assert json.loads((root / 'gpu-run-v2/exit.json').read_text())['exit_code'] == 0
run = json.loads((root / 'evaluation-v2/run.json').read_text())
cases = {c['id']: c for c in map(json.loads, (root / 'prepared-final/cases.jsonl').read_text().splitlines())}
rows = list(map(json.loads, (root / 'evaluation-v2/predictions.jsonl').read_text().splitlines()))
tokenizers = {role: AutoTokenizer.from_pretrained(run[role + '_path'], local_files_only=True)
              for role in ('source', 'target')}
findings = []
for row in rows:
    if row['status'] != 'error':
        continue
    role = next((r for r in tokenizers if r + '_offsets' in row['error']), None)
    item = {'case': row['case'], 'error': row['error'], 'role': role}
    if role:
        text = cases[row['case']]['prefix']
        encoded = tokenizers[role](text, add_special_tokens=False, return_offsets_mapping=True)
        previous = None
        for i, span in enumerate(encoded['offset_mapping']):
            if span[0] == span[1]:
                continue
            if previous is not None:
                j, last = previous
                if span != last and span[0] < last[1]:
                    excerpt = text[max(0, last[0] - 15):span[1] + 15]
                    item.update(previous_offset=last, offset=span,
                                previous_token=tokenizers[role].convert_ids_to_tokens(encoded['input_ids'][j]),
                                token=tokenizers[role].convert_ids_to_tokens(encoded['input_ids'][i]),
                                text=excerpt,
                                overlap_text=text[span[0]:last[1]],
                                overlap_codepoints=[f'U+{ord(c):04X}' for c in text[span[0]:last[1]]])
                    break
            previous = (i, span)
    findings.append(item)
with (root / 'offset-diagnostics.json').open('x') as output:
    json.dump(findings, output, indent=2, ensure_ascii=False)
print(json.dumps({'errors': len(findings), 'span_violations_reproduced': sum('offset' in x for x in findings)}))
