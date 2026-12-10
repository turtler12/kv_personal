"""Time native Small on the same service after donor and mapper have exited."""

import argparse
import json
import time
import uuid
from pathlib import Path

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


def run(a):
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    client = Client(a.port)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    atomic_write(a.output/'deployment.json', client.metadata)
    for job in plan['items']:
        ids, nonce = job['boundary']['input_ids'], uuid.uuid4().hex
        start = time.perf_counter()
        client.call('/begin', dict(nonce=nonce))
        row = dict(uid=job['uid'], nonce=nonce, input_ids_sha256=digest(ids), prompt_tokens=len(ids))

        def first(tokens, row=row, start=start):
            row.update(client_ttft_ms=1000*(time.perf_counter()-start), token_ids=tokens)

        reply = client.generate(dict(nonce=nonce, input_ids=ids), first)
        _require(reply['injected_tokens'] == 0 and reply['native_prompt_tokens'] == len(ids)
                 and reply['original_prompt_tokens'] == len(ids) and reply['token_ids'] == row['token_ids'],
                 'native Small prompt extent differs')
        row.update(status='ok', terminal=reply)
        rows.append(row)
        atomic_write(a.output/(nonce+'.json'), row)
        print(job['uid'], row['client_ttft_ms'], flush=True)
    atomic_write(a.output/'summary.json', dict(complete=True, native_small_only=True, records=rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=19941)
    run(p.parse_args())
