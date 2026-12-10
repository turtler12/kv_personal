"""Untimed same-TP audit: full Mini capture versus trained early-exit capture.

Checks every retained source byte and every mapped target byte, with identical
BF16 weights. Optional CPU envelopes allow an independent disk-mapper comparison.
"""

import argparse
import importlib
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_depth_transfer import DepthMapper, validate_steps
from kvt_vllm.inkling_live import LiveMapper
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_schedule_parity import capture_pair, packed_sha256, target_hashes
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


class FullCaptureReference(DepthMapper):
    """Audit only: same fitted early features, allocated within a full capture."""

    def __init__(self, resident, arena, **kwargs):
        self.depth = resident.index.get('source_visit_limit', resident.index['run'].get('source_visit_limit', 48))
        _require(arena.config['source_visit_limit'] == 48, 'reference requires actual full capture')
        self.proxy = False
        LiveMapper.__init__(self, resident, arena, **kwargs)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(v) for key, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def source_hashes(arena, depth):
    rows = []
    for rank in range(arena.config['source']['identity']['world']):
        arena.ready('source', rank)
        for visit in range(depth):
            for state in STATES:
                value = arena.tensor(f'source/{rank}/{visit}/{state}')
                rows.append(dict(rank=rank, visit=visit, state=state, shape=list(value.shape),
                                 sha256=packed_sha256(value.contiguous())))
    return rows


def audit_capture(args, transport, job, mini, small, ridge, provenance, pool, depth, full):
    ids = job['boundary']['input_ids']
    prefix, h = job['prefix_length'], job['boundary']['native_head_tokens']
    nonce = uuid.uuid4().hex
    artifact, opening = digest([nonce, 'parity']), digest([nonce, 'opening'])
    arenas, heads, mapper = [], None, None
    link = args.directory/'mini'/artifact
    os.environ['INKLING_DONOR_VISITS'] = str(48 if full else depth)
    try:
        arena = transport.create_arena(args.directory/'small'/artifact, mini.metadata, small.metadata, ids[:prefix])
        arenas.append(arena)
        link.symlink_to(arena.directory)
        head = transport.create_arena(args.directory/'small'/opening, small.metadata, small.metadata, ids[:h])
        arenas.append(head)
        donor = capture_pair(pool, mini, small, dict(nonce=nonce, input_ids=ids[:prefix], artifact=artifact),
                             dict(nonce=nonce, input_ids=ids[:h], artifact=opening), concurrent=False)
        trace = validate_steps(donor['donor_step_trace'], mini.metadata['identity']['world'], prefix, 48 if full else depth)
        embedding_reference = None
        if args.embedding_reference:
            embedding_reference = mini.call('/embedding-reference',
                                            dict(nonce=nonce, input_ids=ids[:prefix], artifact=artifact))
        sources = source_hashes(arena, depth)
        heads = head.envelopes('source')
        mapper = (FullCaptureReference if full else transport.FastMapper)(ridge, arena, provenance=provenance,
                                                                         batch_rows=args.batch_rows)
        translation = mapper.run_head(artifact, heads, h)
        hashes = target_hashes(arena, ids[:prefix])
        if full and args.export:
            destination = args.export/digest(job['uid'])
            destination.mkdir(parents=True, exist_ok=False)
            for role, envelopes in [('source', arena.envelopes('source')), ('head', heads),
                                    ('target', arena.envelopes('target'))]:
                for rank, envelope in enumerate(envelopes):
                    torch.save(cpu_tree(envelope), destination/f'{role}-{rank}.pt')
            torch.save(arena.tensor('embeddings').cpu().clone(), destination/'embeddings.pt')
            atomic_write(destination/'job.json', job)
            atomic_write(destination/'deployments.json', dict(mini=mini.metadata, small=small.metadata))
            shutil.copyfile(args.checkpoint/'index.json', destination/'checkpoint_index.json')
            if args.quality_max_tokens:
                continuation = small.call('/quality', dict(job=job, artifact=artifact, prefix_length=prefix,
                                                          max_tokens=args.quality_max_tokens))
                atomic_write(destination/'live-quality.json', dict(diagnostic_only=True, result=continuation))
            atomic_write(destination/'manifest.json', dict(uid=job['uid'], input_ids=ids, prefix_length=prefix,
                         native_head_tokens=h, checkpoint_index_sha256=file_digest(args.checkpoint/'index.json'),
                         checkpoint_path=str(args.checkpoint),
                         diagnostic_continuation_budget=args.quality_max_tokens,
                         weight_dtype='torch.bfloat16', batch_rows=args.batch_rows,
                         target_hashes=hashes, trained_depth=depth, actual_capture_depth=48))
        return dict(capture_depth=48 if full else depth, nonce=nonce, source_states=sources,
                    target_ranks=hashes, donor_steps=trace, translation=translation,
                    embedding_reference=embedding_reference)
    finally:
        heads = mapper = None
        for arena in reversed(arenas):
            arena.close()
            shutil.rmtree(arena.directory)
        link.unlink(missing_ok=True)


@torch.inference_mode()
def run(args):
    transport = importlib.import_module(args.transport_module)
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(all(c.metadata['implementation_sha256'] == transport.implementation_digest()
                 and c.metadata['settings']['enable_prefix_caching'] is False
                 and c.metadata['identity']['world'] == 8 for c in [mini, small]), 'deployment differs')
    plan = json.loads(args.plan.read_text())
    check_plan(plan)
    index = json.loads((args.checkpoint/'index.json').read_text())
    provenance = index['run']['provenance']
    depth = index.get('source_visit_limit', index['run'].get('source_visit_limit', 48))
    _require(depth in {6, 12, 24}, 'expected fitted early depth')
    args.output.mkdir(parents=True, exist_ok=False)
    audit = dict(complete=False, scope='full-versus-early-capture-byte-parity', timing_claim=False,
                 quality_claim=False, plan_sha256=plan['plan_sha256'],
                 checkpoint_index_sha256=file_digest(args.checkpoint/'index.json'),
                 transport_sha256=transport.implementation_digest(), client_sha256=file_digest(Path(__file__)),
                 deployments=dict(mini=mini.metadata, small=small.metadata), records=[])
    atomic_write(args.output/'summary.json', audit)
    os.environ['INKLING_RIDGE_DTYPE'] = 'bfloat16'
    with transport.resident_class(args.checkpoint, provenance, device=args.device) as ridge, ThreadPoolExecutor(2) as pool:
        for job in plan['items']:
            a, b = [audit_capture(args, transport, job, mini, small, ridge, provenance, pool, depth, full)
                    for full in [True, False]]
            row = dict(uid=job['uid'], original_input_ids_sha256=digest(job['boundary']['input_ids']),
                       source_equal=a['source_states'] == b['source_states'],
                       target_equal=all((x['rank'], x['bytes'], x['packed_bf16_sha256']) ==
                                        (y['rank'], y['bytes'], y['packed_bf16_sha256'])
                                        for x,y in zip(a['target_ranks'], b['target_ranks'], strict=True)),
                       full=a, truncated=b)
            audit['records'].append(row)
            atomic_write(args.output/'summary.json', audit)
            _require(row['source_equal'] and row['target_equal'], 'retained source or mapped target differs')
            print(job['uid'], 'all source and target bytes equal', flush=True)
    POOL.clear()
    audit.update(complete=True, all_equal=True)
    atomic_write(args.output/'summary.json', audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['plan', 'directory', 'checkpoint', 'output']:
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--embedding-reference', action='store_true')
    parser.add_argument('--quality-max-tokens', type=int, default=0,
                        help='Optional capped diagnostic continuation saved with full-capture exports')
    parser.add_argument('--transport-module', default='kvt_vllm.inkling_fused_transfer')
    parser.add_argument('--mini-port', type=int, default=19840)
    parser.add_argument('--small-port', type=int, default=19841)
    parser.add_argument('--device', default='cuda:4')
    parser.add_argument('--batch-rows', type=int, default=8192)
    run(parser.parse_args())
