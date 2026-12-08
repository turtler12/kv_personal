"""CPU checks of true pre-projection sampling and held-out ridge algebra."""
import contextlib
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


@pytest.mark.parametrize('selected', [None, [2, 7, 16]])
def test_real_module_prehook_samples_k_v_not_q_and_tracks_loop_passes(tmp_path, monkeypatch, selected):
    class Attention(torch.nn.Module):
        is_local = False

        def forward(self, positions, x_q, x_k, x_v, tau=None, out=None, pass_idx=0):
            return x_q

    attention = Attention()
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
    worker.inkling_begin_anchors('document', 'tokens-sha', 17, 8, 'pinned', selected)
    for start, stop in ((0, 9), (9, 17)):
        pos = torch.arange(start, stop)
        for pass_idx in range(2):
            k = (pos[:, None] + pass_idx * 100).expand(-1, 3).bfloat16()
            attention(pos, torch.zeros_like(k), k, -k, pass_idx=pass_idx)
    ref = worker.inkling_end_anchors(str(tmp_path))
    record = torch.load(tmp_path / ref['path'], weights_only=True)
    assert record['global_visits'] == [5, 11]
    assert record['anchors'].tolist() == (selected or [0, 8, 16])
    expected = sorted({p-lag for p in record['anchors'].tolist() for lag in range(4) if p-lag >= 0})
    assert record['positions'].tolist() == expected
    assert torch.equal(record['visits'][5]['k'][:, 0], record['positions'].bfloat16())
    assert torch.equal(record['visits'][11]['v'][:, 0], -(record['positions'] + 100).bfloat16())
    assert not attention._forward_pre_hooks
