"""CPU-only candidate tests; no checkpoint, model weights, or GPU is loaded."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tarfile

import pytest
import torch
import transformers


HERE = Path(__file__).parent


@pytest.fixture
def candidate(monkeypatch):
    # Local Transformers 4 lacks the deployment's Transformers 5 adapter. Tests
    # never instantiate it; real torch/tokenization and all candidate code run.
    if not hasattr(transformers, 'MistralCommonBackend'):
        monkeypatch.setattr(transformers, 'MistralCommonBackend', object, raising=False)
    for name in ('tokenization', 'chat_protocol', 'data', 'modeling', 'natural_data'):
        spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    spec = importlib.util.spec_from_file_location('fact_candidate_experiment', HERE / 'experiment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OffsetTokenizer:
    def __init__(self, text, offsets):
        self.text = text
        self.offsets = offsets
        self.ids = list(range(10, 10 + len(offsets)))
        self.calls = []

    def __call__(self, text, **kwargs):
        assert text == self.text
        self.calls.append(kwargs)
        return {'input_ids': self.ids, 'offset_mapping': self.offsets}

    def decode(self, ids, **kwargs):
        assert ids == self.ids
        return self.text


def setup_case(text='aFACTz---bOTHERq', offsets=None, spans=None):
    if offsets is None:
        offsets = [(0, 2), (2, 6), (6, 10), (10, 14), (14, 15)]
    tokenizer = OffsetTokenizer(text, offsets)
    case = dict(split='train', task='composition', prefix=text,
                fact_positions=spans if spans is not None else [
                    dict(char_start=1, char_end=5), dict(char_start=9, char_end=14)])
    return case, tokenizer, [1000, 1001, *tokenizer.ids]


def sample(module, case, tokenizer, prefix):
    return module.cache_supervision_positions('fact-mixed', 2, prefix,
                                               case=case, tokenizer=tokenizer, device='cpu')


@pytest.mark.parametrize('front,content', [(0, 1), (3, 1), (3, 8), (1, 128), (7, 16384), (9, 32768)])
def test_uniform_exactly_matches_original_sampler(candidate, front, content):
    prefix = [42] * (front + content)
    expected = torch.linspace(front, len(prefix) - 1, steps=128, device='cpu').long()
    actual, record = candidate.cache_supervision_positions('uniform', front, prefix, device='cpu')
    assert torch.equal(actual, expected)
    assert record['positions'] == expected.tolist()
    assert record['sample_count'] == record['uniform_sample_count'] == 128
    assert record['fact_sample_count'] == record['supervised_fact_count'] == 0
    assert record['duplicate_count'] == 128 - len(set(expected.tolist()))


def test_merged_fact_edges_use_actual_offsets_and_balanced_quotas(candidate):
    case, tokenizer, prefix = setup_case()
    indexes, record = sample(candidate, case, tokenizer, prefix)
    assert indexes.numel() == 128
    assert record['policy'] == 'fact-mixed'
    assert record['uniform_sample_count'] == record['fact_sample_count'] == 64
    # Tokens crossing either fact edge remain eligible; cached standalone
    # token_start/token_end metadata must not be used.
    case['fact_positions'][0].update(token_start=9999, token_end=10000)
    again, again_record = sample(candidate, case, tokenizer, prefix)
    assert torch.equal(indexes, again)
    assert again_record == record
    assert [fact['eligible_positions'] for fact in record['facts']] == [[2, 3], [4, 5]]
    assert [fact['sample_count'] for fact in record['facts']] == [32, 32]
    assert indexes.min().item() >= 2
    assert indexes.max().item() < len(prefix)
    assert tokenizer.calls == [dict(add_special_tokens=False, return_offsets_mapping=True)] * 2


def test_real_fast_tokenizer_merged_span_boundaries(candidate):
    from tokenizers import Tokenizer, models, pre_tokenizers
    backend = Tokenizer(models.WordLevel({'[UNK]': 0, 'left': 1, 'ALPHA': 2, 'gap': 3, 'BETA': 4},
                                         unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')
    text = 'left ALPHA gap BETA'
    case = dict(split='train', task='composition', prefix=text,
                fact_positions=[dict(char_start=6, char_end=9), dict(char_start=16, char_end=18)])
    ids = tokenizer.encode(text, add_special_tokens=False)
    _, record = sample(candidate, case, tokenizer, [1000, 1001, *ids])
    assert [fact['eligible_positions'] for fact in record['facts']] == [[3], [5]]
    assert [fact['positions'] for fact in record['facts']] == [[3] * 32, [5] * 32]


def test_duplicate_accounting_is_exact_and_deterministic(candidate):
    case, tokenizer, prefix = setup_case()
    first, record = sample(candidate, case, tokenizer, prefix)
    torch.manual_seed(902)
    second, other = sample(candidate, case, tokenizer, prefix)
    assert torch.equal(first, second)
    assert record == other
    assert record['fact_duplicate_count'] == 60
    assert [fact['duplicate_count'] for fact in record['facts']] == [30, 30]
    assert record['facts'][0]['positions'].count(2) == record['facts'][0]['positions'].count(3) == 16
    assert record['duplicate_count'] == 128 - len(set(record['positions']))
    assert record['positions'][:64] == torch.linspace(2, 6, steps=64).long().tolist()


def test_uneven_quota_remainder_follows_declared_fact_order(candidate):
    spans = [dict(char_start=i, char_end=i + 2) for i in (8, 1, 5)]
    case, tokenizer, prefix = setup_case('abcdefghijkl', [(i, i + 1) for i in range(12)], spans)
    _, record = sample(candidate, case, tokenizer, prefix)
    assert [fact['sample_count'] for fact in record['facts']] == [22, 21, 21]
    assert [fact['char_start'] for fact in record['facts']] == [8, 1, 5]
    assert record['fact_sample_count'] == 64


def test_long_fact_sampling_covers_both_edges_without_repetition(candidate):
    case, tokenizer, prefix = setup_case('a' * 300, [(i, i + 1) for i in range(300)],
        [dict(char_start=10, char_end=110), dict(char_start=190, char_end=290)])
    _, record = sample(candidate, case, tokenizer, prefix)
    assert record['fact_duplicate_count'] == 0
    for fact in record['facts']:
        assert fact['positions'][0] == fact['eligible_positions'][0]
        assert fact['positions'][-1] == fact['eligible_positions'][-1]
        gaps = [b - a for a, b in zip(fact['positions'], fact['positions'][1:])]
        assert max(gaps) - min(gaps) <= 1


def test_zero_width_partial_unicode_tokens_inside_fact_are_included(candidate):
    case, tokenizer, prefix = setup_case('AéB', [(0, 1), (1, 1), (1, 2), (2, 3)],
                                         [dict(char_start=1, char_end=2)])
    _, record = sample(candidate, case, tokenizer, prefix)
    assert record['facts'][0]['eligible_positions'] == [3, 4]


@pytest.mark.parametrize('spans', [None, [], 'wrong', [{}], [None],
    [dict(char_start=True, char_end=2)], [dict(char_start=1.0, char_end=2)],
    [dict(char_start=-1, char_end=2)], [dict(char_start=3, char_end=3)],
    [dict(char_start=3, char_end=2)], [dict(char_start=0, char_end=100)],
    [dict(char_start=1, char_end=5), dict(char_start=4, char_end=6)]])
def test_invalid_fact_spans_fail_closed(candidate, spans):
    case, tokenizer, prefix = setup_case()
    case['fact_positions'] = spans
    with pytest.raises(ValueError, match='fact'):
        sample(candidate, case, tokenizer, prefix)


def test_missing_fact_spans_fail_closed(candidate):
    case, tokenizer, prefix = setup_case()
    del case['fact_positions']
    with pytest.raises(ValueError, match='fact'):
        sample(candidate, case, tokenizer, prefix)


@pytest.mark.parametrize('change', [dict(split='dev'), dict(split='final'), dict(task='longbench-v2')])
def test_fact_policy_rejects_nonsynthetic_training_cases(candidate, change):
    case, tokenizer, prefix = setup_case()
    case.update(change)
    with pytest.raises(ValueError, match='synthetic training'):
        sample(candidate, case, tokenizer, prefix)


def test_target_content_mismatch_is_rejected(candidate):
    case, tokenizer, prefix = setup_case()
    prefix[-1] += 1
    with pytest.raises(ValueError, match='actual target content'):
        sample(candidate, case, tokenizer, prefix)


def test_malformed_offsets_not_silently_used(candidate):
    case, tokenizer, prefix = setup_case()
    tokenizer.offsets[1] = (2, 100)
    with pytest.raises(ValueError):
        sample(candidate, case, tokenizer, prefix)


def test_fact_without_actual_overlapping_tokens_rejected(candidate):
    case, tokenizer, prefix = setup_case('a   b', [(0, 1), (4, 5)],
                                         [dict(char_start=1, char_end=3)])
    with pytest.raises(ValueError, match='no overlapping'):
        sample(candidate, case, tokenizer, prefix)


def test_default_backward_compatibility(candidate):
    args = candidate.parse_args(['train', '--root', 'root', '--output', 'out'])
    assert args.cache_supervision_policy == 'uniform'
    assert args.evaluation_start_index == 0
    assert args.training_budgets == list(candidate.DEFAULT_TRAINING_BUDGETS)
    assert args.training_index_policy == 'sequential'
    assert (args.dev_cases, args.learning_rate, args.steps) == (12, 1e-4, 256)


@pytest.mark.parametrize('phase,extra', [
    ('train', []), ('native-smoke', []), ('calibrate', []),
    ('natural-native', []), ('evaluate-natural', []), ('evaluate', ['--split', 'final']),
])
def test_nonzero_evaluation_start_restricted_to_synthetic_dev_evaluate(candidate, phase, extra):
    with pytest.raises(SystemExit):
        candidate.parse_args([phase, '--root', 'root', '--output', 'out',
                              '--evaluation-start-index', '12', *extra])


def test_negative_evaluation_start_rejected(candidate):
    with pytest.raises(SystemExit):
        candidate.parse_args(['evaluate', '--root', 'root', '--output', 'out',
                              '--evaluation-start-index', '-1'])


@pytest.mark.parametrize('phase,extra', [
    ('evaluate', []), ('calibrate', []), ('natural-native', []),
    ('train', ['--natural-bundle', 'frozen']),
])
def test_fact_mixed_cli_restricted_to_synthetic_train(candidate, phase, extra):
    with pytest.raises(SystemExit):
        candidate.parse_args([phase, '--root', 'root', '--output', 'out',
                              '--cache-supervision-policy', 'fact-mixed', *extra])


def test_training_schedule_unchanged_for_both_policies(candidate):
    schedules = []
    for policy in ('uniform', 'fact-mixed'):
        args = candidate.parse_args(['train', '--root', 'root', '--output', 'out',
                                    '--training-budgets', '16384', '32768',
                                    '--training-index-policy', 'per-budget',
                                    '--calibration-cases', '188', '--steps', '128',
                                    '--cache-supervision-policy', policy])
        experiment = candidate.Experiment.__new__(candidate.Experiment)
        experiment.args = args
        experiment.case = lambda split, index, budget: dict(split=split, index=index, budget=budget)
        schedules.append([experiment.training_case_for_step(step)[0] for step in range(128)])
    assert schedules[0] == schedules[1]
    for budget in (16384, 32768):
        assert [case['index'] for case in schedules[0] if case['budget'] == budget] == list(range(188, 252))


def test_fresh_dev_panel_uses_indices_12_through_35_and_first_eight_timings(candidate, tmp_path):
    experiment = candidate.Experiment.__new__(candidate.Experiment)
    experiment.out = tmp_path
    experiment.args = candidate.parse_args(['evaluate', '--root', 'root', '--output', 'out'])
    calls = []
    experiment.case = lambda split, index, budget: dict(id=f'{split}:{budget}:{index}', index=index, budget=budget)
    def evaluate_case(case, arms, latency):
        calls.append((case['index'], case['budget'], latency))
        return dict(budget=case['budget'], arms={arm: dict(exact=True, ended=True, answer_ids=[1]) for arm in arms})
    experiment.evaluate_case = evaluate_case
    experiment.status = lambda *a, **kw: None
    experiment.evaluate('dev', 24, [16384, 32768], ['native', 'mapped'], 'fresh', latency=True, start_index=12)
    for budget in (16384, 32768):
        assert [i for i, b, _ in calls if b == budget] == list(range(12, 36))
        assert [i for i, b, timed in calls if b == budget and timed] == list(range(12, 20))
    cases = [json.loads(line) for line in (tmp_path / 'fresh-cases.jsonl').read_text().splitlines()]
    assert len(cases) == 48
    calls.clear()
    experiment.evaluate('dev', 12, [2048, 16384, 32768], ['native', 'mapped'], 'selection')
    assert [i for i, b, _ in calls if b == 16384] == list(range(12))


def test_evaluate_method_also_refuses_nonzero_training_selection_offset(candidate):
    experiment = candidate.Experiment.__new__(candidate.Experiment)
    experiment.args = candidate.parse_args(['train', '--root', 'root', '--output', 'out'])
    with pytest.raises(ValueError, match='evaluate DEV'):
        experiment.evaluate('dev', 12, [16384], ['native'], 'selection', start_index=12)


def test_main_threads_evaluation_start_to_evaluate_only(candidate, monkeypatch):
    calls = []
    class FakeExperiment:
        def __init__(self, args):
            self.args = args
        def load_checkpoint(self):
            pass
        def evaluate(self, *args, **kwargs):
            calls.append((args, kwargs))
        def status(self, *args, **kwargs):
            pass
    monkeypatch.setattr(candidate, 'Experiment', FakeExperiment)
    candidate.main(['evaluate', '--root', 'root', '--output', 'out', '--split', 'dev',
                    '--evaluation-start-index', '12', '--cases', '24'])
    assert calls[0][0][:3] == ('dev', 24, [16384, 32768])
    assert calls[0][1] == dict(latency=True, start_index=12)


def test_scientific_core_unchanged_from_exact_v006():
    prepared = json.loads((HERE.parent / 'src-v006-lily-prepared.json').read_text())
    archive = HERE.parent / 'deployment-bundles' / Path(prepared['archive']).name
    with tarfile.open(archive) as bundle:
        original = ast.parse(bundle.extractfile('experiment.py').read())
    current = ast.parse((HERE / 'experiment.py').read_text())
    def methods(tree):
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Experiment')
        return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    old, new = methods(original), methods(current)
    for name in old.keys() - {'train', 'evaluate'}:
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    # Exact loss, clipping, optimizer and selection-evaluation calls remain.
    def protected_nodes(method):
        result = []
        for node in ast.walk(method):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in {
                'torch.optim.AdamW', 'supervised_objective', 'torch.nn.utils.clip_grad_norm_',
                'self.evaluate', 'self.target.token_loss_logits', 'self.save_checkpoint'}:
                result.append(ast.dump(node))
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {'loss', 'cache_loss'} for t in node.targets):
                result.append(ast.dump(node))
        return sorted(result)
    assert protected_nodes(old['train']) == protected_nodes(new['train'])
    # Fact metadata is accessed only in the training sampling helper; inference
    # methods, including tokens/translated/evaluate_case, are byte-AST identical.
    assert 'cache_supervision' in ast.unparse(new['train'])
