"""Explicit new auxiliary recipe using only bounded Mini local features.

This changes the learned late global convolution heads. It must receive its
own answer-quality evaluation; source parity alone is not quality retention.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_aux_base_map import AuxiliaryPeerMapper, overwritten
from kvt_vllm.inkling_aux_convolution import replace_convolutions
from kvt_vllm.inkling_local_tail import AVAILABLE, POLICY, tail_plan
from kvt_vllm.inkling_official_auxiliary import recipe as original_recipe
from kvt_vllm.inkling_peer_scatter import FastMapper
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import ResidentRidge


def replaced(visit, state, anchor, early):
    return overwritten(visit, state, anchor, early) or (visit % 6 == 5 and state in ('conv_attn', 'conv_mlp'))


def validate_convolution_contract(anchor, early, convolution):
    _require(early and convolution.source_visit < anchor, 'requires completed exact native convolution source')
    expected = {f'{v}.{s}' for v in range(anchor, 48, 6) for s in ('conv_attn', 'conv_mlp')}
    _require(expected <= set(convolution.maps), 'native convolution fit omits a late global state')


def resident(checkpoint, provenance, *, device, anchor, early):
    _require(early, 'bounded Mini recipe requires exact early native states')

    def placement(spec):
        visit, state = spec['target_visit'], spec['state']
        if replaced(visit, state, anchor, early):
            return torch.device('cpu')
        return torch.device(device) if state in STATES[:2] else torch.device('cuda', visit % 8)

    return ResidentRidge(checkpoint, provenance, device=device, dtype=torch.bfloat16, map_device=placement)


class LocalTailMapper(FastMapper):
    run_head = AuxiliaryPeerMapper.run_head

    def __init__(self, *args, anchor, early, **kwargs):
        super().__init__(*args, **kwargs)
        _require(early and self.arena.config.get('local_tail') == tail_plan(self.arena.config['length']),
                 'bounded Mini feature contract missing')
        self.omitted = [p for p in self.plans if replaced(p[0], p[1], anchor, early)]
        keep = [i for i, p in enumerate(self.plans) if not replaced(p[0], p[1], anchor, early)]
        self.plans = [self.plans[i] for i in keep]
        self.peer_pointers = self.peer_pointers[keep].contiguous()
        self.anchor, self.early = anchor, early
        _require(self.plans and all(p[3].device.type == 'cuda' for p in self.plans),
                 'retained local feature maps must reside on GPUs')
        _require(all((v, p[1]) in AVAILABLE for p in self.plans for v in p[2]),
                 'mapper attempted to consume unavailable Mini global states')


def overlay_with_native_convolution(overlay, arena, auxiliary, convolution, head_length, capture, weights):
    validate_convolution_contract(weights.anchor, auxiliary.config['early'], convolution)
    result = overlay(arena, auxiliary, weights, head_length, capture)
    count = replace_convolutions(arena, convolution, head_length, weights.anchor)
    expected = 2 * len(range(weights.anchor, 48, 6)) * 8
    _require(count == expected, 'incomplete replacement of omitted Mini global output states')
    for rank in range(8):
        for visit in range(weights.anchor, 48, 6):
            for state in ('conv_attn', 'conv_mlp'):
                _require(bool(torch.isfinite(arena.tensor(f'target/{rank}/{visit}/{state}')).all()),
                         'nonfinite native convolution prediction')
    for device in {arena.buffers[f'target/{r}'].device for r in range(8)}:
        torch.cuda.synchronize(device)
    return dict(**result, native_convolution_index_sha256=convolution.sha256,
                native_convolution_tensors=count, bounded_mini_features=True,
                global_convolution_policy=f'learned-native-{convolution.source_visit}')


def recipe(checkpoint, aux_checkpoint, convolution_checkpoint, *, capture_early, document_tail,
           base_map_batch_rows):
    original = original_recipe(checkpoint, aux_checkpoint, capture_early=capture_early,
                               document_tail=document_tail, base_map_batch_rows=base_map_batch_rows)
    conv = json.loads((Path(convolution_checkpoint)/'index.json').read_text())
    validate_convolution_contract(original['auxiliary_anchor_visit'], capture_early,
                                  SimpleNamespace(source_visit=conv['source_visit'], maps=conv['maps']))
    result = dict(original)
    result.pop('recipe_digest')
    result.update(parent_full_mini_recipe_digest=original['recipe_digest'],
                  mini_feature_policy=POLICY, mini_tail_budget=8192, mini_chunk_alignment=8192,
                  maximum_mini_transformer_tokens=16383,
                  native_convolution_index_sha256=file_digest(Path(convolution_checkpoint)/'index.json'),
                  global_convolution_policy=f"learned-native-{conv['source_visit']}",
                  requires_independent_answer_quality=True,
                  local_recipe_implementation_sha256=file_digest(Path(__file__)))
    result['recipe_digest'] = digest(result)
    return result
