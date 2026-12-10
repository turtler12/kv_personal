"""Compare every available fixed-tail feature with full native Mini prefill."""

import argparse
import json
import os
import shutil
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena
from kvt_vllm.inkling_local_tail import AVAILABLE, UNAVAILABLE, TailArena, tail_plan
from kvt_vllm.inkling_local_tail_service import implementation_digest
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_state_difference import difference
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


@torch.inference_mode()
def gate(a):
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    mini = Client(a.mini_port)
    _require(mini.metadata['implementation_sha256'] == implementation_digest(), 'local-tail service differs')
    _require(mini.metadata['settings']['max_num_batched_tokens'] == 8192, 'native chunk alignment differs')
    a.output.mkdir(parents=True, exist_ok=False)
    result = dict(complete=False, scope='full48-versus-bounded-local-feature-parity',
                  deployment=mini.metadata, implementation_sha256=implementation_digest(),
                  client_sha256=file_digest(Path(__file__)), items=[])
    try:
        for job in plan['items']:
            ids = job['boundary']['input_ids'][:job['prefix_length']]
            expected, embeddings, reference, traces = {}, None, None, None
            for mode in ('full48', 'fixed-tail'):
                os.environ['INKLING_DONOR_VISITS'] = '48' if mode == 'full48' else '6'
                nonce = uuid.uuid4().hex
                artifact = digest([nonce, mode])
                factory = DeviceArena if mode == 'full48' else TailArena
                arena = factory.from_deployments(a.directory/'mini'/artifact, mini.metadata, mini.metadata, ids)
                try:
                    reply = mini.call('/capture' if mode == 'full48' else '/local-tail-capture',
                                      dict(nonce=nonce, input_ids=ids, artifact=artifact))
                    arena.ready('embeddings')
                    errors = []
                    for rank in range(8):
                        arena.ready('source', rank)
                        for visit, state in AVAILABLE:
                            key = f'source/{rank}/{visit}/{state}'
                            value = arena.tensor(key).cpu()
                            if mode == 'full48':
                                expected[key] = value
                            else:
                                stats = difference(value, expected[key])
                                errors.append(dict(rank=rank, visit=visit, state=state, **stats))
                    if mode == 'full48':
                        embeddings = arena.tensor('embeddings').cpu()
                        reference = reply
                    else:
                        for rank in range(8):
                            for visit, state in UNAVAILABLE:
                                _require(not bool(arena.tensor(f'source/{rank}/{visit}/{state}').count_nonzero()),
                                         'unavailable global state was presented as initialized features')
                        embedding_error = difference(arena.tensor('embeddings').cpu(), embeddings)
                        traces = reply
                        row = dict(uid=job['uid'], input_ids_sha256=digest(ids), prefix_tokens=len(ids),
                                   policy=tail_plan(len(ids)), full48_reference=reference, local_tail=traces,
                                   feature_differences=errors, embedding_difference=embedding_error,
                                   compared_feature_tensors=len(errors),
                                   equal_feature_tensors=sum(v['exact'] for v in errors))
                        result['items'].append(row)
                        atomic_write(a.output/'proof.json', result)
                        _require(len(errors) == 256 and all(v['exact'] for v in errors)
                                 and embedding_error['exact'], 'bounded features differ from native full48')
                        print(job['uid'], len(ids), 'all256 feature tensors and embeddings equal', flush=True)
                finally:
                    arena.close()
                    shutil.rmtree(arena.directory)
                    POOL.clear()
            del expected, embeddings
        result['complete'] = True
        atomic_write(a.output/'proof.json', result)
    finally:
        POOL.clear()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'directory', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--mini-port', type=int, default=19940)
    gate(p.parse_args())
