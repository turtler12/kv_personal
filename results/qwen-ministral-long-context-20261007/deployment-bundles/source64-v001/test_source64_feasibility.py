"""CPU contracts; no pretrained weights, downloads, or GPU access."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
import source64_feasibility as runner


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        result = {'input_ids': self.encode(text, add_special_tokens=add_special_tokens)}
        if return_offsets_mapping:
            result['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return result

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['enable_thinking'] is False
        assert kwargs['add_generation_prompt'] is True
        return [1, 2] + self.encode(messages[0]['content']) + [3, 4]


def base_config():
    return Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                       head_dim=16, max_position_embeddings=40960,
                       rope_parameters={'rope_type': 'default', 'rope_theta': 1000000.0})


def test_configs_are_distinct_preserve_theta_and_do_not_mutate_base():
    base = base_config()
    before = base.to_dict()
    native = runner.config_for_budget(base, 32768)
    yarn = runner.config_for_budget(base, 65536)
    assert base.to_dict() == before
    assert native.max_position_embeddings == 32768
    native_rope = native.to_dict().get('rope_parameters') or native.to_dict().get('rope_scaling') or {}
    yarn_rope = yarn.to_dict().get('rope_parameters') or yarn.to_dict().get('rope_scaling') or {}
    assert native_rope.get('rope_type', 'default') == 'default'
    assert yarn.max_position_embeddings == 65536
    assert yarn_rope['rope_type'] == 'yarn'
    assert yarn_rope['factor'] == 2.0
    assert yarn_rope['original_max_position_embeddings'] == 32768
    assert native_rope.get('rope_theta', native.to_dict().get('rope_theta')) == 1000000.0
    assert yarn_rope.get('rope_theta', yarn.to_dict().get('rope_theta')) == 1000000.0
    assert runner.digest(native.to_dict()) != runner.digest(yarn.to_dict())
    with pytest.raises(ValueError):
        runner.config_for_budget(base, 131072)


@pytest.mark.parametrize('budget', [32768, 65536])
def test_full_framing_source_offsets_and_frozen_hash(budget):
    tokenizer = CharacterTokenizer()
    protocol = runner.ChatProtocol.build(tokenizer)
    row = runner.freeze_case(tokenizer, protocol, index=10000, budget=budget,
                             task='composition', seed=20261013)
    assert row['validation_error'] is None
    assert row['prompt_tokens'] + 64 <= budget
    assert row['prompt_tokens'] >= 0.95 * budget
    assert row['prompt_ids'] == tokenizer.apply_chat_template(
        [{'role': 'user', 'content': row['prefix'] + row['question']}],
        enable_thinking=False, add_generation_prompt=True)
    assert row['input_sha256'] == runner.digest({k: v for k, v in row.items() if k != 'input_sha256'})
    for position in row['fact_positions']:
        start, end = position['char_start'], position['char_end']
        fact = row['prefix'][start:end]
        assert tokenizer.decode(row['prompt_ids'][position['full_prompt_token_start']:
                                                  position['full_prompt_token_end']]) == fact
        assert position['source_prefix_token_start'] == start
        assert position['source_prefix_token_end'] == end


def test_length_gates_include_decode_reservation_and_minimum_length():
    assert runner.length_gate(32768 - 64, 32768) is None
    assert runner.length_gate(32768 - 63, 32768) == 'full_prompt_plus_decode_exceeds_budget'
    assert runner.length_gate(31129, 32768) == 'observed_prompt_below_95_percent_of_budget'
    assert runner.length_gate(31130, 32768) is None


def test_freeze_inputs_covers_all_cells_and_manifest_hashes(tmp_path):
    tokenizer = CharacterTokenizer()
    args = SimpleNamespace(budgets=[32768], count=12, index_start=10000, seed=20261013)
    rows = runner.freeze_inputs(tokenizer, runner.ChatProtocol.build(tokenizer), args, tmp_path)[32768]
    assert {(r['task'], r['placement_stratum']) for r in rows} == {
        (task, stratum) for task in runner.TASKS for stratum in range(4)}
    assert len({r['input_sha256'] for r in rows}) == 12
    assert all(r['validation_error'] is None for r in rows)
    manifest = json.loads((tmp_path / 'inputs-manifest.json').read_text())
    assert manifest['frozen_before_model_load'] is True
    assert manifest['files']['32768'] == hashlib.sha256((tmp_path / '32768/inputs.jsonl').read_bytes()).hexdigest()


def test_preparation_errors_are_retained_for_all_slots(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError('deliberate preparation failure')
    monkeypatch.setattr(runner, 'freeze_case', fail)
    args = SimpleNamespace(budgets=[65536], count=12, index_start=10000, seed=20261013)
    rows = runner.freeze_inputs(None, None, args, tmp_path)[65536]
    assert len(rows) == 12
    assert all(row['validation_error'] == 'input_preparation_error' for row in rows)
    assert all('deliberate preparation failure' in row['error'] for row in rows)


def test_load_failure_is_preserved_for_every_case(tmp_path, monkeypatch):
    directory = tmp_path / '65536'
    directory.mkdir()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    inputs = [dict(index=10000 + i, task=runner.TASKS[i % 3], budget=65536, split='dev',
                   placement_stratum=i % 4, input_sha256=str(i), validation_error=None)
              for i in range(12)]
    summary = runner.run_budget(SimpleNamespace(), tmp_path, 65536, inputs, None, base_config())
    rows = [json.loads(line) for line in (directory / 'rows.jsonl').read_text().splitlines()]
    assert len(rows) == summary['errors'] == 12
    assert summary['scored'] == 0 and summary['accuracy_scored'] is None
    assert all(row['status'] == 'error' and row['exact'] is None for row in rows)
    assert all('admitted CUDA GPU' in row['error'] for row in rows)
    assert summary['transfer_pass'] is False


def test_tiny_actual_qwen_yarn_native_decode_and_freezing():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    config = runner.config_for_budget(base_config(), 65536)
    config._attn_implementation = 'sdpa'
    model = Qwen3ForCausalLM(config)
    native_model = Qwen3ForCausalLM(runner.config_for_budget(base_config(), 32768))
    assert model.model.rotary_emb.rope_type == 'yarn'
    assert native_model.model.rotary_emb.rope_type == 'default'
    assert not torch.equal(model.model.rotary_emb.inv_freq, native_model.model.rotary_emb.inv_freq)
    frozen = runner.FrozenLM(model)
    assert runner.freeze_verification(model)['trainable_parameters'] == 0
    prompt = [2, 3, 5, 7, 11]
    with torch.no_grad():
        expected = int(model(input_ids=torch.tensor([prompt])).logits[0, -1].argmax())
    # Fail loudly if the supposedly native decode ever reconstructs a cache.
    frozen.cache = lambda _: pytest.fail('native decode must not reconstruct raw cache')
    ids, ended, logits = frozen.decode(None, prompt, eos_ids=[], max_new_tokens=3)
    assert ids[0] == expected == int(logits.argmax())
    assert len(ids) == 3 and ended is False
    assert frozen.forward_lengths == [len(prompt), 1, 1, 1]
    assert torch.isfinite(logits).all()
    assert all(parameter.grad is None for parameter in model.parameters())
    model.train()
    with pytest.raises(RuntimeError, match='not frozen'):
        runner.freeze_verification(model)


def test_invalid_input_is_never_decoded():
    row = {'prompt_ids': [1, 2, 3], 'budget': 65536}
    with pytest.raises(ValueError, match='below_95'):
        runner.score_row(None, None, row, [])


@pytest.mark.parametrize('budget', [32768, 65536])
@pytest.mark.parametrize('shape', ['legacy', 'parameters'])
def test_config_rejects_silent_theta_change(budget, shape):
    class CorruptingConfig:
        def __init__(self, **values):
            self.values = values or {'rope_theta': 1000000.0}
            if values:
                if shape == 'parameters':
                    self.values['rope_parameters'] = dict(
                        values.get('rope_scaling') or {'rope_type': 'default'}, rope_theta=10000.0)
                else:
                    self.values['rope_theta'] = 10000.0

        def to_dict(self):
            return dict(self.values)

    with pytest.raises(ValueError, match='preserve the base rope_theta'):
        runner.config_for_budget(CorruptingConfig(), budget)


@pytest.mark.parametrize('outcome', ['scored', 'error', 'invalid', 'missing'])
def test_main_exit_contract_retains_both_budget_summaries(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(sys, 'argv', ['source64_feasibility.py', '--root', str(tmp_path),
                                     '--output', 'attempt'])
    tokenizer = CharacterTokenizer()
    monkeypatch.setattr(runner.AutoTokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    monkeypatch.setattr(runner.AutoConfig, 'from_pretrained', lambda *a, **k: base_config())
    monkeypatch.setattr(runner, 'freeze_inputs', lambda *a: {32768: [], 65536: []})
    visited = []

    def fake_budget(args, output, budget, inputs, tokenizer, base):
        visited.append(budget)
        rows = [dict(status='scored', exact=False, ended=True) for _ in range(12)]
        # The first failed budget must not prevent the second budget's attempt.
        if budget == 32768 and outcome in ('error', 'invalid'):
            rows[0] = dict(status=outcome)
        if budget == 32768 and outcome == 'missing':
            rows.pop()
        return runner.summarize(rows, 12)

    monkeypatch.setattr(runner, 'run_budget', fake_budget)
    result = runner.main()
    assert result == (0 if outcome == 'scored' else 1)
    assert visited == [32768, 65536]
    summary = json.loads((tmp_path / 'attempt/summary.json').read_text())
    status = json.loads((tmp_path / 'attempt/status.json').read_text())
    assert set(summary['budgets']) == {'32768', '65536'}
    assert summary['computationally_complete'] is (outcome == 'scored')
    assert summary['transfer_pass'] is False
    assert status['stage'] == ('complete' if outcome == 'scored' else 'failed')
    # Wrong answers are scored outcomes, not a computational failure or a pass.
    assert summary['budgets']['65536']['correct'] == 0
    assert summary['budgets']['65536']['scored'] == 12
