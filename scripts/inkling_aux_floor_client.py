"""Actual five-local-block plus first-global-KV floor, with sampler output discarded."""

import argparse
import json
import uuid
from pathlib import Path
from statistics import median

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


def run(args):
    client = Client(args.port)
    rows = json.loads(args.inputs.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write(args.output/'deployment.json', client.metadata)
    warmup = client.call('/aux-floor', dict(nonce=uuid.uuid4().hex, input_ids=rows[0]['input_ids'][:2048],
                                          anchor_visit=args.anchor_visit))
    atomic_write(args.output/'warmup.json', warmup)
    records = []
    for row in rows:
        ids = row['input_ids']
        reply = client.call('/aux-floor', dict(nonce=uuid.uuid4().hex, input_ids=ids, anchor_visit=args.anchor_visit))
        _require(reply['input_ids_sha256'] == digest(ids) and reply['actual_prompt_tokens'] == len(ids)
                 and len(reply['traces']) == 8 and all(t['capture'] is False and t['truncate'] is True
                 and sum(x['stop']-x['start'] for x in t['trace']) == len(ids)
                 and all(x['complete_local_blocks'] == args.anchor_visit-args.anchor_visit//6
                         and x['constructed_global_kv_visit'] == args.anchor_visit
                         and x['completed_global_attention_visits'] == list(range(5,args.anchor_visit,6))
                         and x['final_global_attention_executed'] is False for x in t['trace']) for t in reply['traces']),
                 'auxiliary native computation extent differs')
        result = dict(uid=row['id'], prompt_tokens=len(ids), status='ok', **reply)
        records.append(result)
        atomic_write(args.output/(digest(row['id'])+'.json'), result)
        print(row['id'], reply['seconds'], flush=True)
    cells = [dict(prompt_tokens=n, n=sum(r['prompt_tokens']==n for r in records),
                  median_seconds=median(r['seconds'] for r in records if r['prompt_tokens']==n))
             for n in sorted({r['prompt_tokens'] for r in records})]
    atomic_write(args.output/'summary.json', dict(complete=True, records=records, cells=cells,
        scope='native prefix blocks ending at global KV prologue; no final global attention, capture, mapping or target decode',
        anchor_visit=args.anchor_visit,
        quality_claim=False, end_to_end_transfer=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=19841)
    parser.add_argument('--anchor-visit', type=int, choices=[5,11], default=5)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
