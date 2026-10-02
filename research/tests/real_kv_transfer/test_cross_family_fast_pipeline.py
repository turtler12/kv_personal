# pyright: reportMissingImports=false
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from router.research.real_kv_transfer import cross_family_prefill as frozen
from router.research.real_kv_transfer.cross_family_fast_pipeline import (
    mapped_prefill,
    mapped_prefill_from_state,
    prepare_source_prefix,
)
from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor


class Tokenizer:
    def __init__(self, width):
        self.width = width

    def __call__(self, text, **kwargs):
        spans = [(i, min(len(text), i + self.width)) for i in range(0, len(text), self.width)]
        return {"input_ids": [3 + sum(map(ord, text[a:b])) % 35 for a, b in spans], "offset_mapping": spans}

    def encode(self, text, **kwargs):
        return self(text)["input_ids"]


@pytest.mark.parametrize("control", ["mapped", "sourcezero", "targetzero"])
def test_real_receiver_cache_logits_and_greedy_tokens_preserved(control):
    torch.set_num_threads(1)
    torch.manual_seed(103)
    common = dict(vocab_size=41, hidden_size=32, intermediate_size=64,
                  num_attention_heads=4, head_dim=8, max_position_embeddings=64,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    source = LlamaForCausalLM(LlamaConfig(**common, num_hidden_layers=2, num_key_value_heads=1)).eval()
    target = Qwen3ForCausalLM(Qwen3Config(**common, num_hidden_layers=3, num_key_value_heads=2)).eval()
    mapper = frozen.CacheTranslator(2, 16, 3, 32, 4).eval()
    exp = SimpleNamespace(source=source, target=target, mapper=mapper, device=torch.device("cpu"),
                          args=SimpleNamespace(alignment="overlap", normalize_keys=False),
                          source_tokenizer=Tokenizer(2), target_tokenizer=Tokenizer(3))
    exp.ids = lambda tokenizer, text: torch.tensor([tokenizer.encode(text)])
    lengths = []
    hook = target.register_forward_pre_hook(lambda module, args, kw: lengths.append(kw["input_ids"].shape[-1]), with_kwargs=True)
    outcomes = []
    try:
        with torch.no_grad():
            for mode, overlap, warm in [("dense", False, False), ("sparse", False, False),
                                        ("sparse", True, False), ("dense", False, True), ("sparse", True, True)]:
                with PrefixPreprocessor(exp.source_tokenizer, exp.target_tokenizer,
                                        source_fingerprint="test-source", target_fingerprint="test-target",
                                        renderer_version="test", alignment=mode) as pre:
                    if warm:
                        pre.prepare("abcdefghijkl")
                    lengths.clear()
                    result = mapped_prefill(exp, frozen, pre, "abcdefghijkl", "xyz", overlap=overlap, control=control)
                    assert lengths == [1]  # Receiver never receives the four prefix IDs.
                    first_logits = result.output.logits.clone()
                    output = result.output
                    tokens = []
                    for _ in range(4):
                        token = output.logits[:, -1].argmax(-1)
                        tokens.append(int(token))
                        output = target(input_ids=token[:, None], past_key_values=output.past_key_values, use_cache=True)
                    outcomes.append((result.raw_content, result.aligned_content, result.mapped_content, first_logits, tokens))
        for item in outcomes[1:]:
            for actual, expected in zip(item[:4], outcomes[0][:4], strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            assert item[4] == outcomes[0][4]
    finally:
        hook.remove()


def test_resident_source_prefix_reuses_source_and_preserves_receiver_output():
    torch.set_num_threads(1)
    torch.manual_seed(211)
    common = dict(vocab_size=41, hidden_size=32, intermediate_size=64,
                  num_attention_heads=4, head_dim=8, max_position_embeddings=64,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    source = LlamaForCausalLM(
        LlamaConfig(**common, num_hidden_layers=2, num_key_value_heads=1)
    ).eval()
    target = Qwen3ForCausalLM(
        Qwen3Config(**common, num_hidden_layers=3, num_key_value_heads=2)
    ).eval()
    mapper = frozen.CacheTranslator(2, 16, 3, 32, 4).eval()
    exp = SimpleNamespace(source=source, target=target, mapper=mapper,
                          device=torch.device("cpu"),
                          args=SimpleNamespace(alignment="overlap", normalize_keys=False),
                          source_tokenizer=Tokenizer(2), target_tokenizer=Tokenizer(3))
    exp.ids = lambda tokenizer, text: torch.tensor([tokenizer.encode(text)])
    source_forwards = 0

    def count_source(module, args, kwargs):
        nonlocal source_forwards
        source_forwards += 1

    hook = source.register_forward_pre_hook(count_source, with_kwargs=True)
    try:
        with PrefixPreprocessor(exp.source_tokenizer, exp.target_tokenizer,
                                source_fingerprint="test-source", target_fingerprint="test-target",
                                renderer_version="test", alignment="sparse") as pre:
            state = prepare_source_prefix(exp, frozen, pre, "abcdefghijkl", overlap=True)
            first = mapped_prefill_from_state(exp, frozen, state, "xyz")
            second = mapped_prefill_from_state(exp, frozen, state, "uvw")
            cold = mapped_prefill(exp, frozen, pre, "abcdefghijkl", "xyz", overlap=True)

        assert source_forwards == 2
        torch.testing.assert_close(first.output.logits, cold.output.logits)
        torch.testing.assert_close(first.raw_content, cold.raw_content)
        torch.testing.assert_close(first.aligned_content, cold.aligned_content)
        torch.testing.assert_close(first.mapped_content, cold.mapped_content)
        assert second.output.logits.shape == first.output.logits.shape
    finally:
        hook.remove()
