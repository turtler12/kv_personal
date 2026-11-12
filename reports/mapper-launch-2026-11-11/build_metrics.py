#!/usr/bin/env python3
import csv, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QWEN_CSV = Path(os.environ.get('QWEN_EXISTING_CSV', ROOT / 'inputs' / 'qwen-existing.csv'))
GLM_FRESH = ROOT / 'glm' / 'fresh_metrics.json'
TAU2_PROGRESS = ROOT / 'qwen_tau2_progress.json'

for required in (QWEN_CSV, GLM_FRESH, TAU2_PROGRESS):
    if not required.exists():
        raise SystemExit(f'Required campaign input does not exist: {required}')

qwen = {}
with QWEN_CSV.open(newline='') as f:
    for row in csv.DictReader(line for line in f if not line.startswith('#')):
        if row['role'] not in {'source', 'map', 'receiver'} or not row.get('mean'):
            continue
        name = row['name']
        rec = qwen.setdefault(name, {'eval': row['eval']})
        rec[row['role']] = {
            'n': int(row['n']) if row.get('n') else None,
            'score': float(row['mean']),
            'interval': [float(row['lo']), float(row['hi'])] if row.get('lo') and row.get('hi') else None,
        }
for rec in qwen.values():
    if all(k in rec for k in ('source', 'map', 'receiver')):
        rec['mapped_minus_source'] = rec['map']['score'] - rec['source']['score']
        denom = rec['receiver']['score'] - rec['source']['score']
        rec['receiver_gain_retained'] = ((rec['map']['score'] - rec['source']['score']) / denom) if denom else None

fresh = json.loads(GLM_FRESH.read_text())
tau2 = json.loads(TAU2_PROGRESS.read_text()) if TAU2_PROGRESS.exists() else None
out = {
    'campaign_date': '2026-11-11',
    'status': 'campaign_complete',
    'provenance': {
        'qwen_pair': 'qwen3.5-4b__qwen3.8-27b',
        'qwen_map': 'sup1k_s2_tok',
        'qwen_run_key': 'bde6c40991a72115',
        'qwen_map_digest': 'fedaf565543273da',
        'glm_pair': 'glm4.7-flash__glm5.3',
        'glm_map': 'sup1k_tok',
        'glm_run_key': '646d01f28a2fd5a7',
        'glm_map_digest': '8a9a55f0a721cab2',
    },
    'qwen_existing': qwen,
    'qwen_tau2_fresh': tau2,
    'glm_fresh': fresh,
    'glm_existing': {
        'paired_longreason_n30': {
            'mapped': {'correct': 25, 'n': 30, 'accuracy': 25/30},
            'source': {'correct': 20, 'n': 30, 'accuracy': 20/30},
            'mapped_wins': 6, 'mapped_losses': 1, 'mcnemar_p': 0.125,
        },
        'prefill_latency_n30': {
            'full_context_mean_seconds': 46.54174206495906,
            'mapped_mean_seconds': 3.166769776431223,
            'paired_mean_speedup': 11.62176293646505,
            'paired_median_speedup': 13.10007747949411,
            'speedup_by_context': {'0-16k': 4.016318235125831, '16k-64k': 13.298740320318094, '64k+': 17.550230253951224},
        },
        'published_n100': {
            'ARC-Challenge': {'source': .95, 'map': .98, 'receiver': .99},
            'MATH-500': {'source': .94, 'map': .95, 'receiver': .96},
            'ZebraLogic': {'source': .66, 'map': .89, 'receiver': .93},
            'DevEval': {'source': .43, 'map': .41, 'receiver': .39},
            'RULER': {'source': .775, 'map': .76, 'receiver': .80},
            'QuALITY': {'source': .82, 'map': .90, 'receiver': .94},
            'LongBench v2': {'source': .44, 'map': .46, 'receiver': .60},
        },
    },
}
(ROOT / 'metrics.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
print(ROOT / 'metrics.json')
