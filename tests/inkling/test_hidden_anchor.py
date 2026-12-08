"""CPU checks of true pre-projection sampling and held-out ridge algebra."""
import contextlib
import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm import inkling_hidden_anchor as anchor
from scripts.inkling_hidden_anchor_fit import dual_fit, selected_indices


def test_causal_neighborhood_zero_padding_and_missing_neighbor_rejected():
    targets, positions = anchor.anchor_positions(17, 8)
    assert targets.tolist() == [0, 8, 16]
    assert positions.tolist() == [0, 5, 6, 7, 8, 13, 14, 15, 16]
    values = positions[:, None].float() + 1
    record = {'positions': positions, 'visits': {5: {'k': values, 'v': -values}}}
    features = anchor.features(record, 5, 'k', targets)
    assert features.tolist() == [[1, 0, 0, 0], [9, 8, 7, 6], [17, 16, 15, 14]]
    assert torch.equal(anchor.features(record, 5, 'v', targets), -features)
    record['positions'] = positions[1:]
    with pytest.raises(ValueError, match='missing exact'):
        anchor.features(record, 5, 'k', targets)


def test_dual_ridge_matches_primal_and_generalizes_to_unseen_rows():
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(32, 7, generator=generator)
    truth = torch.randn(7, 3, generator=generator)
    y = x @ truth
    w, report = dual_fit(x, y, 1e-5)
    scale = x.double().square().mean(0).sqrt()
    z = x.double() / scale
    primal = torch.linalg.solve(z.T @ z + report['regularization'] * torch.eye(7), z.T @ y.double()) / scale[:, None]
    torch.testing.assert_close(w, primal.float(), atol=1e-6, rtol=1e-5)
    held = torch.randn(11, 7, generator=generator)
    assert ((held @ w - held @ truth).square().mean()) < 1e-7


def test_target_alignment_rejects_other_document_and_missing_position():
    anchors, positions = anchor.anchor_positions(17, 8)
    ids = torch.arange(17)
    shared = {'mini_input_ids': ids, 'positions': torch.arange(17)}
    record = dict(length=17, stride=8, lags=4, positions=positions, input_ids_sha256=anchor.digest(ids.tolist()))
    found, indices = selected_indices(shared, record)
    assert torch.equal(found, anchors) and indices.tolist() == [0, 8, 16]
    with pytest.raises(ValueError, match='different token prefix'):
        selected_indices({**shared, 'mini_input_ids': ids + 1}, record)
    with pytest.raises(ValueError, match='lack exact'):
        selected_indices({**shared, 'positions': torch.arange(0, 17, 3)}, record)


@pytest.mark.parametrize('length,selected', [(17, None), (17, [2, 7, 16]), (16, None), (16, [2, 7, 15])])
@pytest.mark.parametrize('local', [False, True])
def test_real_module_prehook_samples_k_v_not_q_and_tracks_loop_passes(tmp_path, monkeypatch, length, selected, local):
    class Attention(torch.nn.Module):
        is_local = False

        def forward(self, positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0):
            return x_q

    attention = Attention()
    attention.is_local = local
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(attn=attention)]))
    visits = [SimpleNamespace(physical_layer=0, pass_index=i, logical_visit=5 + i * 6) for i in range(2)]
    monkeypatch.setattr(anchor, 'from_model', lambda model: SimpleNamespace(visits=visits, world=1))
    monkeypatch.setattr(anchor, 'verify_capture_source', lambda *args: None)
    monkeypatch.setattr(anchor.importlib.metadata, 'distribution', lambda name: SimpleNamespace(locate_file=lambda p: p))
    distributed = types.ModuleType('vllm.distributed')
    distributed.get_tensor_model_parallel_world_size = lambda: 1
    sync = types.ModuleType('vllm.utils.gpu_sync_debug')
    sync.gpu_sync_allowed = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, 'vllm.distributed', distributed)
    monkeypatch.setitem(sys.modules, 'vllm.utils.gpu_sync_debug', sync)
    worker = anchor.HiddenAnchorWorker()
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(model='/models/Mini', dtype=torch.bfloat16,
        hf_config=SimpleNamespace(to_dict=lambda: {'native': True})))
    worker.inkling_begin_anchors('document', 'tokens-sha', length, 8, 'pinned', selected, [5, 11] if local else None)
    for start, stop in ((0, 9), (9, length)):
        pos = torch.arange(start, stop)
        for pass_idx in range(2):
            k = (pos[:, None] + pass_idx * 100).expand(-1, 3).bfloat16()
            if local and pass_idx == 0:
                attention(pos, k)
            else:
                attention(pos, torch.zeros_like(k), k, -k, pass_idx=pass_idx)
    ref = worker.inkling_end_anchors(str(tmp_path))
    record = torch.load(tmp_path / ref['path'], weights_only=True)
    assert record['global_visits'] == ([] if local else [5, 11])
    assert record['captured_visits'] == [5, 11]
    assert record['anchors'].tolist() == (selected or anchor.anchor_positions(length, 8)[0].tolist())
    expected = sorted({p-lag for p in record['anchors'].tolist() for lag in range(4) if p-lag >= 0})
    assert record['positions'].tolist() == expected
    assert torch.equal(record['visits'][5]['k'][:, 0], record['positions'].bfloat16())
    assert torch.equal(record['visits'][11]['v'][:, 0], -(record['positions'] + 100).bfloat16())
    assert not attention._forward_pre_hooks


@pytest.mark.parametrize('local', [False, True])
def test_real_file_fit_selection_predict_and_resume(tmp_path, monkeypatch, local):
    from scripts import inkling_hidden_anchor_fit as fit
    from scripts import inkling_ridge_fit as ridge

    roots = {key: tmp_path/key for key in ('train', 'select', 'anchors', 'baseline', 'adapter', 'joint')}
    for root in roots.values():
        root.mkdir()

    def save(root, name, value):
        torch.save(value, root/name)
        return {'path': name, 'sha256': ridge.file_digest(root/name)}

    kind, other = ('sliding_attention', 'full_attention') if local else ('full_attention', 'sliding_attention')
    layout = {'mini': [{'type': kind}]*2, 'small': [{'type': other}, {'type': kind}]}
    provenance = dict(mini={'model': 'Mini', 'revision': 'mini-pin'}, small={'model': 'Small', 'revision': 'small-pin'},
                      tokenizer={'id': 'fixture', 'revision': 'pin'},
                      capture={'revision': 'fixture', 'precision': 'bf16', 'settings': {'visits': layout}})
    generator = torch.Generator().manual_seed(732)
    truth = torch.randn(8, 2, generator=generator)
    capture = dict(format=anchor.FORMAT, complete=True, revision='mini-pin', length=17, stride=8, records=[])
    manifests = {}
    for split, count in (('train', 24), ('select', 6)):
        spec = dict(id='1.cached_k', state='cached_k', source_visits=[1, 0], target_visit=1, shards=[])
        manifest = dict(format=ridge.FORMAT, provenance=provenance, documents=[], maps=[spec])
        for i in range(count):
            uid = f'{split}-{i}'
            ids = torch.arange(17) + i*100
            anchors, positions = anchor.anchor_positions(17, 8)
            hidden = dict(format=anchor.FORMAT, uid=uid, length=17, stride=8, lags=4, positions=positions,
                          identity={'model_revision': 'mini-pin'}, global_visits=[] if local else [0, 1],
                          captured_visits=[0, 1], input_ids_sha256=anchor.digest(ids.tolist()),
                          visits={v: {'k': torch.randn(len(positions), 2, generator=generator).bfloat16()} for v in (0, 1)})
            href = save(roots['anchors'], uid+'.pt', hidden)
            capture['records'].append(dict(uid=uid, split=split, **href))
            target = torch.zeros(17, 2)
            target[anchors] = anchor.features(hidden, 1, 'k', anchors) @ truth
            shared = dict(document_id=uid, text_sha256=anchor.digest(uid), mini_input_ids=ids,
                          small_input_ids=ids, positions=torch.arange(17), embeddings=torch.zeros(17, 2, 1))
            shared_ref = save(roots[split], uid+'.shared.pt', shared)
            manifest['documents'].append(dict(id=uid, split='selection' if split=='select' else 'train',
                                              text_sha256=shared['text_sha256'], shared=shared_ref))
            pair = dict(document_id=uid, map_id=spec['id'], shared_sha256=shared_ref['sha256'], state=spec['state'],
                        source_visits=spec['source_visits'], target_visit=1, mini_positions=shared['positions'],
                        small_positions=shared['positions'], mini=torch.zeros(17, 2, 1), small=target)
            spec['shards'].append(dict(document_id=uid, **save(roots[split], uid+'.paired.pt', pair)))
        manifest['manifest_sha256'] = ridge.digest(manifest)
        path = roots[split]/'features.json'
        path.write_text(json.dumps(manifest))
        manifests[split] = path
    (roots['anchors']/'index.json').write_text(json.dumps(capture))
    baseline = {'run': {'provenance': provenance}, 'maps': {'1.cached_k': save(roots['baseline'], 'map.pt', {'W': torch.zeros(4, 2)})}}
    (roots['baseline']/'index.json').write_text(json.dumps(baseline))
    table = save(roots['joint'], 'token-table.pt', torch.ones(3000, 2, dtype=torch.bfloat16))
    weights = save(roots['joint'], '1.cached_k.weights.pt', torch.zeros(8, 2))
    joint = {'complete': True, 'maps': {'1.cached_k': weights},
             'design': {'format': 'inkling-joint-lexical-kv-v1', 'source_checkpoint': ridge.file_digest(roots['baseline']/'index.json'),
                        'target': provenance['small'], 'table_sha256': table['sha256'], 'width': 1}}
    (roots['joint']/'index.json').write_text(json.dumps(joint))
    args = SimpleNamespace(training=manifests['train'], selection=manifests['select'], anchors=roots['anchors'],
                           baseline=roots['baseline'], output=roots['adapter'], threads=1, penalty=0.01,
                           target_visits=[1] if local else None, joint=roots['joint'] if local else None)
    fit.run(args)
    report = json.loads((roots['adapter']/'index.json').read_text())
    assert report['complete'] and report['selection_ratio_to_ridge'] < 0.001
    assert report['totals']['rows'] == 6*3
    if local:
        assert report['selection_ratio_to_joint'] == pytest.approx(report['selection_ratio_to_ridge'])
    prediction = anchor.predict_anchors(roots['adapter'], hidden)
    assert prediction['positions'].tolist() == [0, 8, 16]
    torch.testing.assert_close(prediction['states']['1.cached_k'].float(), target[anchors], atol=0.07, rtol=0.03)
    resident = anchor.HiddenAnchorProjector(roots['adapter'])
    with monkeypatch.context() as patch:
        patch.setattr(anchor.torch, 'load', lambda *a, **k: pytest.fail('resident prediction reloaded adapter'))
        patch.setattr(anchor, 'file_digest', lambda *a: pytest.fail('resident prediction rehashed adapter'))
        assert torch.equal(resident.predict(hidden)['states']['1.cached_k'], prediction['states']['1.cached_k'])
    fit.run(args)
    assert json.loads((roots['adapter']/'index.json').read_text()) == report
