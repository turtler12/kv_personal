"""Prove the optimized overlay for a new bounded-donor convolution recipe.

Both implementations consume the same actual original-position captures.
This is implementation parity, not answer-quality validation.
"""

import argparse
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from kvt_vllm.inkling_aux_convolution import NativeConvolutionWeights
from kvt_vllm.inkling_aux_device import AuxArena, apply_auxiliary
from kvt_vllm.inkling_aux_timing import map_then_overlay
from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_local_tail import TailArena
from kvt_vllm.inkling_local_tail_aux import LocalTailMapper, overlay_with_native_convolution, recipe, resident
from kvt_vllm.inkling_local_tail_service import implementation_digest
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


@torch.inference_mode()
def compare_overlays(arena, keys, reference_overlay, optimized_overlay):
    """Compare from identical base bytes before the single target publication."""
    base = {key: arena.tensor(key).cpu().clone() for key in keys}
    reference_overlay()
    expected = {key: arena.tensor(key).cpu().clone() for key in keys}
    for key, value in base.items():
        arena.tensor(key).copy_(value)
    result = optimized_overlay()
    for key, value in expected.items():
        _require(torch.equal(arena.tensor(key).cpu(), value), 'optimized bounded target differs: '+key)
    return result


@torch.inference_mode()
def gate(a):
    from kvt_vllm.inkling_aux_fast import apply_auxiliary_fast

    os.environ['INKLING_DONOR_VISITS'] = '6'
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    source_proof = json.loads(a.source_proof.read_text())
    _require(source_proof['complete'] and source_proof['implementation_sha256'] == implementation_digest()
             and len(source_proof['items']) >= 2
             and all(r['equal_feature_tensors'] == 256 and r['embedding_difference']['exact']
                     for r in source_proof['items']), 'bounded source byte proof incomplete')
    mini, small = Client(a.mini_port), Client(a.small_port)
    _require(all(c.metadata['implementation_sha256'] == implementation_digest() for c in (mini, small)),
             'bounded composite service differs')
    weights, conv = AuxWeights(a.aux_checkpoint, a.device), NativeConvolutionWeights(a.convolution, a.device)
    contract = recipe(a.checkpoint, a.aux_checkpoint, a.convolution, capture_early=True,
                      document_tail=a.document_tail, base_map_batch_rows=8192)
    _require(contract['recipe_digest'] == a.expected_recipe, 'bounded composite recipe differs')
    provenance = json.loads((a.checkpoint/'index.json').read_text())['run']['provenance']
    a.output.mkdir(parents=True, exist_ok=False)
    result = dict(complete=False, scope='same-capture-reference-versus-optimized-overlay',
                  recipe=contract, source_proof_sha256=file_digest(a.source_proof), items=[], quality_claim=False)
    try:
        with resident(a.checkpoint, provenance, device=a.device, anchor=weights.anchor, early=True) as ridge, \
                ThreadPoolExecutor(2) as pool:
            for job in plan['items']:
                ids, h = job['boundary']['input_ids'][:job['prefix_length']], job['boundary']['native_head_tokens']
                nonce = uuid.uuid4().hex
                with ExitStack() as lifetime:
                    def hold(arena):
                        lifetime.callback(shutil.rmtree, arena.directory)
                        lifetime.callback(arena.close)
                        return arena

                    artifact, opening = digest([nonce, 'tail']), digest([nonce, 'head'])
                    arena = hold(TailArena.from_deployments(a.directory/'small'/artifact,
                                                           mini.metadata, small.metadata, ids))
                    head = hold(TailArena.from_deployments(a.directory/'small'/opening,
                                                          small.metadata, small.metadata, ids[:h]))
                    aux = hold(AuxArena.create(a.directory/'small'/digest([nonce, 'aux']),
                                              small.metadata, ids, weights.anchor, True))
                    link = a.directory/'mini'/artifact
                    link.symlink_to(arena.directory)
                    lifetime.callback(link.unlink)
                    donor = pool.submit(mini.call, '/local-tail-capture',
                                        dict(nonce=nonce, input_ids=ids, artifact=artifact))
                    native = pool.submit(small.call, '/aux-device-capture',
                                         dict(nonce=nonce, input_ids=ids, artifact=aux.directory.name))
                    wait([donor, native])
                    donor_reply, capture = donor.result(), native.result()
                    small.call('/head-capture', dict(nonce=nonce, input_ids=ids[:h], artifact=opening))
                    mapper = LocalTailMapper(ridge, arena, provenance=provenance, batch_rows=8192,
                                             anchor=weights.anchor, early=True)
                    keys = [f'target/{r}/{v}/{s}' for r in range(8) for v in range(48) for s in STATES]
                    def overlay(function, arena=arena, aux=aux, h=h, capture=capture):
                        return partial(overlay_with_native_convolution, function, arena, aux, conv, h, capture, weights)

                    translation = map_then_overlay(mapper, artifact, head.envelopes('source'), h,
                        partial(compare_overlays, arena, keys, overlay(apply_auxiliary),
                                overlay(apply_auxiliary_fast)))
                    result['items'].append(dict(uid=job['uid'], prefix_sha256=digest(ids),
                        all_target_tensors_equal=len(keys), donor=donor_reply, native_auxiliary=capture,
                        overlay=translation['auxiliary'], recipe_digest=contract['recipe_digest']))
                    atomic_write(a.output/'proof.json', result)
                    print(job['uid'], 'all2304 bounded target tensors equal reference overlay', flush=True)
        result['complete'] = True
        atomic_write(a.output/'proof.json', result)
    finally:
        POOL.clear()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'source-proof', 'checkpoint', 'aux-checkpoint', 'convolution', 'directory', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--mini-port', type=int, default=19960)
    p.add_argument('--small-port', type=int, default=19961)
    p.add_argument('--device', default='cuda:4')
    p.add_argument('--document-tail', type=int, choices=[64, 1024], default=64)
    p.add_argument('--expected-recipe', required=True)
    gate(p.parse_args())
