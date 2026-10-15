import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load('collision_diagnostic_core', HERE / 'diagnostic.py')
N = load('collision_native_helper', HERE.parent / 'native-reconstruction-diagnostic-v001/diagnostic.py')
M = load('collision_modeling', HERE.parent / 'fact-supervision-candidate-v007/modeling.py')
sys.path.insert(0, str(HERE.parent / 'nq-native-candidate-v001'))
import harness as H  # noqa: E402


def model():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    config = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        max_position_embeddings=128, attn_implementation='sdpa')
    return M.FrozenLM(Qwen3ForCausalLM(config).to(dtype=torch.bfloat16))


def inputs(lm=None):
    case = json.loads((HERE / 'design.json').read_text())['cases'][0]
    eos = 96
    if lm is not None:
        with torch.no_grad():
            logits, _ = lm.forward([3, 7, 12, 19, 25, 5, 11])
        eos = int(logits[0, -1].argmax())
    answers = [i for i in (20, 21, 22) if i != eos][:2]
    return dict(case_id=case['id'], case_sha256=case['case_sha256'], budget=case['budget'], task=case['task'],
        prefix_ids=[3, 7, 12, 19, 25], suffix_ids=[5, 11], alignment=[0, 0, 1, 2],
        source_content=3, front_length=1, answer_ids=answers, eos_ids=[eos], fact_token_positions=[1, 4], repeat=0)


def test_projection_fp32_means_preserves_prologue_singletons_and_raw():
    original = torch.tensor([[100., 99.], [1., 2.], [3., 6.], [7., 8.], [9., 10.]], dtype=torch.bfloat16)
    raw = {kind: [original.clone()] for kind in ('k', 'v')}
    artifacts = {}
    def sink(name, value, tensor):
        artifacts[name] = value
        return dict(path=name, sha256='fixture', bytes=1)
    groups = D.collision_groups([0, 0, 1, 2], 1, 5, 3)
    projected, metrics = D.projection(raw, groups, 1, sink=sink, native_helper=N, fact_token_positions=[1, 4])
    for kind in ('k', 'v'):
        assert torch.equal(raw[kind][0], original)
        assert torch.equal(projected[kind][0][[0, 3, 4]], original[[0, 3, 4]])
        assert torch.equal(projected[kind][0][1], torch.tensor([2., 4.], dtype=torch.bfloat16))
        assert torch.equal(projected[kind][0][1], projected[kind][0][2])
        evidence = artifacts[kind + '-layer-000-collision.pt']
        assert 'means_fp32' not in evidence
        assert evidence['native_rows'].dtype == torch.bfloat16
        assert evidence['means_bf16'].dtype == torch.bfloat16
        independently_recomputed_fp32 = evidence['native_rows'].float().mean(0)
        assert torch.equal(independently_recomputed_fp32.to(torch.bfloat16), evidence['means_bf16'][0])
        assert torch.equal(evidence['means_bf16'][0], projected[kind][0][1])
    assert metrics['map']['groups'][0]['fact_positions'] == [1]
    assert metrics['map']['groups'][2]['fact_positions'] == [4]


def test_no_collisions_is_bitwise_identity():
    raw = {kind: [torch.randn(4, 8).to(torch.bfloat16)] for kind in ('k', 'v')}
    projected, result = D.projection(raw, D.collision_groups([0, 1, 2], 1, 4, 3), 1,
        sink=lambda *a: {}, native_helper=N, fact_token_positions=[])
    assert result['map']['collision_target_positions'] == []
    assert all(torch.equal(raw[k][0], projected[k][0]) for k in ('k', 'v'))


@pytest.mark.parametrize('alignment,front,prefix,source', [([0], 1, 3, 2), ([1, 0], 1, 3, 2),
    ([-1, 0], 1, 3, 2), ([0, 2], 1, 3, 2), ([False, 1], 1, 3, 2), ([0, 0], -1, 1, 2)])
def test_malformed_alignment_rejected(alignment, front, prefix, source):
    with pytest.raises(ValueError):
        D.collision_groups(alignment, front, prefix, source)


def test_tiny_bf16_case_preserves_outputs_actual_positions_and_forced_histories(tmp_path):
    lm = model()
    args = inputs(lm)
    result = D.run_case(lm, args, tmp_path / 'case', native_helper=N, harness_helper=H,
        decode_and_score=lambda ids: dict(text=' '.join(map(str, ids)), exact=True), artifact_root=tmp_path)
    assert result['status'] == 'complete'
    assert result['position_integrity']['passed']
    assert result['genuine_vs_reconstructed_cache']['all_equal']
    assert result['frozen_before'] == result['frozen_after']
    assert result['forced_expected_token_ids'] == args['answer_ids'] + args['eos_ids'][:1]
    assert result['arms']['full-native']['ended']
    for arm, row in result['arms'].items():
        assert row['greedy_position_integrity']['passed']
        assert row['forced_position_integrity']['passed']
        assert row['forced_forward_lengths'] == [1] * len(args['answer_ids'])
        trace_path = tmp_path / row['actual_trace']['path']
        assert D.sha_file(trace_path) == row['actual_trace']['sha256']
        actual_trace = torch.load(trace_path, weights_only=True)
        assert all('position_ids_actual' in e for e in actual_trace['greedy'] if e['kind'] == 'decoder')
        assert D.position_consistency(actual_trace['greedy']) == row['greedy_position_integrity']
        assert D.position_consistency(actual_trace['forced']) == row['forced_position_integrity']
        assert all('position_ids_actual' not in e for e in row['greedy_trace'])
        assert all('actual' not in p for e in row['greedy_trace'] for p in e.get('rotary_positions', []))
        assert row['greedy_trace'] == D.compact_trace(actual_trace['greedy'])
        assert row['forced_trace'] == D.compact_trace(actual_trace['forced'])
        actual = torch.load(tmp_path / row['forced_logits']['path'], weights_only=True)
        assert actual.dtype == torch.float32 and actual.shape == (3, 97)
        first = torch.load(tmp_path / row['first_logits']['path'], weights_only=True)
        assert torch.equal(first, actual[0])
        assert D.sha_file(tmp_path / row['forced_logits']['path']) == row['forced_logits']['sha256']
    assert not any(p.grad is not None or p.requires_grad for p in lm.wrapper.parameters())
    assert all(not getattr(layer.self_attn, k + '_proj')._forward_hooks for layer in lm.layers for k in ('k', 'v'))
    assert not lm.decoder._forward_pre_hooks


def test_repeat_agreement_and_no_collision_split_intervention_identity(tmp_path):
    lm = model()
    args = inputs(lm)
    args['alignment'] = [0, 1, 2, 3]
    args['source_content'] = 4
    outputs = []
    for repeat in (0, 1):
        args['repeat'] = repeat
        outputs.append(D.run_case(lm, args, tmp_path / str(repeat), native_helper=N, harness_helper=H,
            decode_and_score=lambda ids: dict(text=str(ids), exact=False), artifact_root=tmp_path))
    for result in outputs:
        a, b = [result['arms'][k] for k in D.ARMS[1:]]
        assert a['token_ids'] == b['token_ids'] and a['ended'] == b['ended']
        assert torch.equal(torch.load(tmp_path / a['forced_logits']['path'], weights_only=True),
                           torch.load(tmp_path / b['forced_logits']['path'], weights_only=True))
    for arm in D.ARMS:
        assert outputs[0]['arms'][arm]['token_ids'] == outputs[1]['arms'][arm]['token_ids']


def test_original_eos_gate_still_fails_identical_truncations():
    row = dict(token_ids=[1, 2], ended=False, generation_error=None)
    vector = torch.tensor([1., 2.])
    assert not H.reconstruction(row, row, vector, vector)['passed']


def test_gold_answer_does_not_enter_greedy_generation(tmp_path):
    lm = model()
    args = inputs(lm)
    first = D.run_case(lm, args, tmp_path / 'a', native_helper=N, harness_helper=H,
        decode_and_score=lambda ids: dict(text=str(ids), exact=False), artifact_root=tmp_path)
    args['answer_ids'] = [31, 32, 33]
    assert not set(args['answer_ids']) & set(args['eos_ids'])
    second = D.run_case(lm, args, tmp_path / 'b', native_helper=N, harness_helper=H,
        decode_and_score=lambda ids: dict(text=str(ids), exact=False), artifact_root=tmp_path)
    assert all(first['arms'][a]['token_ids'] == second['arms'][a]['token_ids'] for a in D.ARMS)
    assert len(second['forced_expected_token_ids']) == 4


def test_artifact_cap_preserves_partial_and_counts_prior_cases(tmp_path):
    (tmp_path / 'existing').write_bytes(b'x' * 9)
    writer = D.ArtifactBudget(tmp_path, limit=10)
    with pytest.raises(RuntimeError, match='artifact byte limit'):
        writer.save(tmp_path / 'too-large.json', {'text': 'does not fit'})
    assert (tmp_path / 'existing').stat().st_size == 9
    assert (tmp_path / 'too-large.json').is_file()


def test_actual_position_corruption_is_not_synthesized_away():
    event = dict(kind='decoder', cache_before=2, input_length=1, cache_after=3, returned=True, use_cache=True,
                 cache_position_actual=[2], position_ids_actual=[[2]], rotary_positions=[dict(actual=[[2]])])
    assert D.position_consistency([event])['passed']
    event['position_ids_actual'] = [[1]]
    assert not D.position_consistency([event])['passed']


def test_resource_limit_checks_observed_gpu_peak(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: D.MAX_GPU_ALLOCATED + 1)
    lm = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    with pytest.raises(ValueError, match='65GiB'):
        D.check_peak(lm)


def test_out_of_panel_input_fails_and_preserves_evidence(tmp_path):
    lm = model()
    args = inputs()
    args['case_id'] = 'unselected-case'
    with pytest.raises(ValueError, match='frozen panel'):
        D.run_case(lm, args, tmp_path / 'case', native_helper=N, harness_helper=H,
            decode_and_score=lambda ids: dict(text='', exact=False), artifact_root=tmp_path)
    assert json.loads((tmp_path / 'case/failure.json').read_text())['status'] == 'failed'


def test_nonfinite_raw_rows_rejected():
    raw = {k: [torch.tensor([[1.], [float('nan')], [3.]], dtype=torch.bfloat16)] for k in ('k', 'v')}
    with pytest.raises(ValueError, match='nonfinite'):
        D.projection(raw, D.collision_groups([0, 0], 1, 3, 1), 1, sink=lambda *a: {}, native_helper=N, fact_token_positions=[])


def test_trace_compaction_preserves_hash_summaries_without_mutating_actuals():
    original = [dict(kind='decoder', cache_position_actual=[2, 3], position_ids_actual=[[2, 3]],
        cache_position=dict(count=2, first=2, last=3, contiguous=True, sha256='hash'),
        rotary_positions=[dict(actual=[[2, 3]], count=2, first=2, last=3, sha256='rope')]),
        dict(kind='cache_rope', positions=dict(actual=[[0, 1]], count=2, sha256='cache-rope'))]
    compact = D.compact_trace(original)
    assert compact[0]['cache_position'] == original[0]['cache_position']
    assert compact[0]['rotary_positions'][0] == dict(count=2, first=2, last=3, sha256='rope')
    assert compact[1]['positions'] == dict(count=2, sha256='cache-rope')
    assert original[0]['position_ids_actual'] == [[2, 3]]
    assert original[1]['positions']['actual'] == [[0, 1]]
