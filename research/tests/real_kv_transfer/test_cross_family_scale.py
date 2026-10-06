# pyright: reportMissingImports=false
"""Data leakage and accumulated answer-gradient tests for the scaling runner."""
import copy
import re

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from router.research.real_kv_transfer.cross_family_multigpu import CrossFamilyMultiGpuRuntime
from router.research.real_kv_transfer.cross_family_scale import train_update
from router.research.real_kv_transfer.cross_family_prefill import make_cases
from router.research.real_kv_transfer.cross_family_scale_data import (
    expand_questions, generate_splits, identity, validate_splits,
)


class ToyTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + sum(map(ord, t)) % 37 for t in re.findall(r'\w+|[^\w\s]', text)]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        text = ''.join(f"{m['role']}:\n{m['content']}\n" for m in messages)
        return text + ('assistant:\n' if add_generation_prompt else '')


def test_qwen_history_is_split_from_the_complete_prompt():
    class StatefulTemplate(ToyTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            rendered = []
            for index, message in enumerate(messages):
                content = message['content']
                if message['role'] == 'assistant' and index == len(messages) - 1:
                    content = '<think>\n\n</think>\n\n' + content
                rendered.append(f"<|im_start|>{message['role']}\n{content}<|im_end|>\n")
            return ''.join(rendered) + ('<|im_start|>assistant\n<think>\n\n</think>\n\n' if add_generation_prompt else '')
    tokenizer = StatefulTemplate()
    with pytest.raises(ValueError, match='prefix is not stable'):
        make_cases(tokenizer, 17, 1, 8)
    case = make_cases(tokenizer, 17, 1, 8, stable_history=True)[0]
    assert '<think>' not in case['prefix']
    assert case['suffix'].startswith('<|im_start|>user\nWhat color')
    assert case['suffix'].endswith('<think>\n\n</think>\n\n')
    assert tokenizer.encode(case['prefix']) + tokenizer.encode(case['suffix']) == tokenizer.encode(case['prefix'] + case['suffix'])


def test_fact_identity_excludes_filler_and_detects_swapped_split_leakage():
    tok = ToyTokenizer()
    splits = generate_splits(tok, tok, seed=17, train_count=2, dev_count=1,
                              test_count=2, warmup_count=1, buckets=(128, 256))
    validate_splits(splits)
    a, b = splits['train'][:2]
    assert identity(a['prefix']) == identity(b['prefix'])
    assert a['filler_count'] != b['filler_count']
    assert len(expand_questions([a])) == 8
    contaminated = copy.deepcopy(splits)
    contaminated['test'][0]['prefix'] = a['wrong_prefix']
    with pytest.raises(ValueError, match='leak'):
        validate_splits(contaminated)


def test_generate_splits_skips_historical_fact_identities():
    tok = ToyTokenizer()
    baseline = generate_splits(
        tok, tok, seed=23, train_count=1, dev_count=1, test_count=1,
        warmup_count=1, buckets=(128,)
    )
    excluded = {
        identity(baseline['train'][0]['prefix']),
        identity(baseline['train'][0]['wrong_prefix']),
    }
    regenerated = generate_splits(
        tok, tok, seed=23, train_count=1, dev_count=1, test_count=1,
        warmup_count=1, buckets=(128,), excluded_identities=excluded
    )
    observed = {
        identity(case[field])
        for cases in regenerated.values()
        for case in cases
        for field in ('prefix', 'wrong_prefix')
    }
    assert observed.isdisjoint(excluded)
    assert regenerated == generate_splits(
        tok, tok, seed=23, train_count=1, dev_count=1, test_count=1,
        warmup_count=1, buckets=(128,), excluded_identities=excluded
    )


def test_sequential_all_question_update_reaches_mapper_only():
    torch.manual_seed(11)
    tok = ToyTokenizer()
    case = generate_splits(tok, tok, seed=9, train_count=1, dev_count=1,
                            test_count=1, warmup_count=1, buckets=(128,))['train'][0]
    source = LlamaForCausalLM(LlamaConfig(vocab_size=41, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8))
    target = Qwen3ForCausalLM(Qwen3Config(vocab_size=41, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=40))
    runtime = CrossFamilyMultiGpuRuntime(source, target, tok, tok, source_device='cpu', mapper_device='cpu', rank=2)
    capture = {'source': torch.randn(1, 7, 16), 'target': torch.randn(2, 7, 16)}
    with torch.no_grad():
        runtime.mapper.weight.normal_(std=.03)
    before = runtime.mapper.weight.detach().clone()
    target_before = next(target.parameters()).detach().clone()
    optimizer = torch.optim.AdamW(runtime.mapper.parameters(), lr=1e-4)
    metrics = train_update(runtime, case, capture, optimizer)
    assert metrics['questions'] == 8
    assert metrics['gradient_norm'] > 0
    assert torch.isfinite(torch.tensor(metrics['loss']))
    assert not torch.equal(runtime.mapper.weight, before)
    assert torch.equal(next(target.parameters()), target_before)
    assert all(p.grad is None for p in source.parameters())
    assert all(p.grad is None for p in target.parameters())
