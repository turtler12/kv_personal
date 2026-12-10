"""Compare the complete fresh CUDA pipeline to the frozen official target states."""

import argparse
import importlib
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_singlepass_peer as transport
from kvt_vllm.inkling_aux_base_map import AuxiliaryPeerMapper, resident
from kvt_vllm.inkling_aux_device import AuxArena, apply_auxiliary
from kvt_vllm.inkling_aux_timing import map_then_overlay
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_official_auxiliary import recipe
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_state_difference import difference
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_aux_device_gate import read_ref


@torch.inference_mode()
def gate(a):
    os.environ['INKLING_DONOR_VISITS'] = '6'
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    frozen = json.loads((a.proof/'summary.json').read_text())
    _require(frozen['complete'], 'incomplete frozen quality-route proof')
    refs = {r['uid']: r for r in frozen['records']}
    mini, small = base.Client(a.mini_port), base.Client(a.small_port)
    deployed = importlib.import_module(a.service_module).implementation_digest()
    _require(all(c.metadata['implementation_sha256'] == deployed for c in [mini, small]),
             'live auxiliary deployment differs')
    weights = AuxWeights(a.aux_checkpoint, a.device)
    composition = recipe(a.checkpoint, a.aux_checkpoint, capture_early=True, document_tail=a.document_tail,
                         base_map_batch_rows=8192)
    _require(composition['recipe_digest'] == a.expected_recipe, 'live composite recipe differs')
    provenance = json.loads((a.checkpoint/'index.json').read_text())['run']['provenance']
    overlay = apply_auxiliary
    if a.fast:
        from kvt_vllm.inkling_aux_fast import apply_auxiliary_fast

        overlay = apply_auxiliary_fast
    a.output.mkdir(parents=True, exist_ok=False)
    audit = dict(complete=False, recipe=composition, deployments=dict(mini=mini.metadata, small=small.metadata),
                 items=[], code_sha256=file_digest(Path(__file__)))
    audit['scope'] = 'numerical-drift-audit' if a.report_drift else 'exact-target-parity'
    audit['execution_candidate_digest'] = digest([composition['recipe_digest'], mini.metadata, small.metadata])
    try:
        with resident(a.checkpoint, provenance, device=a.device, anchor=weights.anchor, early=True) as ridge, \
                ThreadPoolExecutor(2) as pool:
            for job in plan['items']:
                ids, h = job['boundary']['input_ids'][:job['prefix_length']], job['boundary']['native_head_tokens']
                reference = refs[job['uid']]
                _require(reference['auxiliary_capture']['prompt_sha256'] == digest(ids)
                         and reference['translation']['auxiliary']['checkpoint_index_sha256'] == weights.sha256,
                         'frozen original prompt or auxiliary checkpoint differs')
                nonce = uuid.uuid4().hex
                with ExitStack() as lifetime:
                    def hold(obj):
                        lifetime.callback(shutil.rmtree, obj.directory)
                        lifetime.callback(obj.close)
                        return obj

                    artifact, opening = digest([nonce, 'source']), digest([nonce, 'opening'])
                    arena = hold(transport.create_arena(a.directory/'small'/artifact, mini.metadata, small.metadata, ids))
                    head = hold(transport.create_arena(a.directory/'small'/opening, small.metadata, small.metadata, ids[:h]))
                    aux = hold(AuxArena.create(a.directory/'small'/digest([nonce, 'aux']),
                                              small.metadata, ids, weights.anchor, True))
                    link = a.directory/'mini'/artifact
                    link.symlink_to(arena.directory)
                    lifetime.callback(link.unlink)
                    donor = pool.submit(mini.call, '/capture', dict(nonce=nonce, input_ids=ids, artifact=artifact))
                    native = pool.submit(small.call, '/aux-device-capture',
                                         dict(nonce=nonce, input_ids=ids, artifact=aux.directory.name))
                    wait([donor, native])
                    donor_reply, capture = donor.result(), native.result()
                    small.call('/head-capture', dict(nonce=nonce, input_ids=ids[:h], artifact=opening))
                    mapper = AuxiliaryPeerMapper(ridge, arena, provenance=provenance, batch_rows=8192,
                                                 anchor=weights.anchor, early=True)
                    translation = map_then_overlay(mapper, artifact, head.envelopes('source'), h,
                                                   partial(overlay, arena, aux, weights, h, capture))
                    count, total, exact_count, errors = 0, 0, 0, []
                    for rank, ref in enumerate(reference['state_snapshots']['target']):
                        snapshot = read_ref(ref, a.proof/('transfer-'+digest(job['uid'])))['snapshot']
                        _require(snapshot['rank'] == rank, 'frozen target rank differs')
                        for visit, saved in enumerate(snapshot['states']):
                            for state, expected in saved['groups'].items():
                                actual = arena.tensor(f'target/{rank}/{visit}/{state}').cpu()
                                exact = torch.equal(actual, expected)
                                if a.report_drift:
                                    errors.append(dict(rank=rank, visit=visit, state=state,
                                                       **difference(actual, expected)))
                                else:
                                    _require(exact, f'complete live target differs at {rank}/{visit}/{state}')
                                exact_count += int(exact)
                                count += 1
                                total += expected.numel()*expected.element_size()
                    _require(count == 2304, 'incomplete live target comparison')
                    audit['items'].append(dict(uid=job['uid'], prefix_sha256=digest(ids),
                        all_target_tensors_equal=exact_count, compared_target_tensors=count,
                        compared_target_bytes=total, equal_target_bytes=total if exact_count == count else None,
                        numerical_differences=errors, donor=donor_reply,
                        native_auxiliary=capture, overlay=translation['auxiliary'],
                        translation=translation, recipe_digest=composition['recipe_digest']))
                    atomic_write(a.output/'proof.json', audit)
                    print(job['uid'], exact_count, 'of2304 target tensors match frozen official path', flush=True)
        audit['complete'] = True
        atomic_write(a.output/'proof.json', audit)
    finally:
        POOL.clear()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ['plan', 'proof', 'checkpoint', 'aux-checkpoint', 'directory', 'output']:
        p.add_argument('--'+field, type=Path, required=True)
    p.add_argument('--expected-recipe', required=True)
    p.add_argument('--mini-port', type=int, default=19940)
    p.add_argument('--small-port', type=int, default=19941)
    p.add_argument('--device', default='cuda:4')
    p.add_argument('--fast', action='store_true')
    p.add_argument('--document-tail', type=int, choices=[0, 64, 1024], default=64)
    p.add_argument('--service-module', default='kvt_vllm.inkling_aux_transfer')
    p.add_argument('--report-drift', action='store_true',
                   help='audit every numeric difference; mismatches do not satisfy the timing parity gate')
    gate(p.parse_args())
