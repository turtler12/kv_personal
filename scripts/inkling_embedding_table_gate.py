"""Run the native normalized-table byte gate outside all latency measurements."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def validate(reply, metadata, prompts):
    _require(reply['implementation_sha256'] == metadata['implementation_sha256']
             and reply['input_ids_sha256'] == [digest(ids) for ids in prompts],
             'normalized table service or prompt differs')
    ranks = sorted(reply['ranks'], key=lambda row: row['rank'])
    _require([row['rank'] for row in ranks] == list(range(8)), 'normalized table audit omitted native ranks')
    for row in ranks:
        rank, capture = row['rank'], row['capture']
        _require(capture['rank'] == rank and capture['world'] == 8
                 and capture['identity'] == metadata['identity']
                 and capture['hidden_size'] == metadata['signature'][0]['hidden_size']
                 and row['implementation_sha256'] == metadata['implementation_sha256']
                 and len(row['prompts']) == len(prompts), 'native normalized vocabulary identity differs')
        _require(capture['chunks'] and capture['chunks'][0]['start'] == 0
                 and capture['chunks'][-1]['stop'] == capture['vocabulary_size']
                 and all(a['start'] < a['stop'] for a in capture['chunks'])
                 and all(a['stop'] == b['start'] for a, b in zip(capture['chunks'], capture['chunks'][1:], strict=False)),
                 'native normalized vocabulary omitted rows')
        for ids, audit in zip(prompts, row['prompts'], strict=True):
            _require(audit['rank'] == rank and audit['prefix_sha256'] == digest(ids)
                     and audit['tokens'] == len(ids), 'native paired feature audit extent differs')
            if rank == 0:
                _require(audit['all_paired_rows_equal'] is True
                         and audit['compared_bytes'] == len(ids)*2*capture['hidden_size']*2,
                         'native paired feature audit is incomplete')
    return sum(row['compared_bytes'] for row in ranks[0]['prompts'])


def run(a):
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    _require(2 <= len(plan['items']) <= 4, 'freeze two to four actual prompts for the embedding gate')
    prompts = [job['boundary']['input_ids'][:job['prefix_length']] for job in plan['items']]
    client = Client(a.port)
    a.output.mkdir(parents=True, exist_ok=False)
    reply = client.call('/embedding-table-audit', dict(prompts=prompts))
    compared = validate(reply, client.metadata, prompts)
    atomic_write(a.output/'proof.json', dict(complete=True, scope='native-normalized-table-paired-row-byte-audit',
        plan_sha256=plan['plan_sha256'], deployment=client.metadata, audit=reply,
        compared_bytes=compared, code_sha256=file_digest(Path(__file__)),
        timing_claim=False, full_mapper_integration=False))
    print('all original-position normalized embedding pairs equal:', compared, 'bytes', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=19970)
    run(p.parse_args())
