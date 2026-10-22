"""Tiny exact tests for the Qwen3.5 typed hybrid cache."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    import transformers

    HAVE_QWEN35 = hasattr(transformers, "Qwen3_5ForCausalLM")
except ImportError:  # pragma: no cover
    HAVE_QWEN35 = False


class _FullLayer:
    def __init__(self) -> None:
        self.keys = None
        self.values = None
        self.is_initialized = False

    def lazy_initialization(self, keys, values) -> None:
        self.keys = torch.empty(0, dtype=keys.dtype, device=keys.device)
        self.values = torch.empty(0, dtype=values.dtype, device=values.device)
        self.device, self.dtype = keys.device, keys.dtype
        self.is_initialized = True


class _LinearLayer:
    def __init__(self) -> None:
        self.conv_states = {0: None}
        self.recurrent_states = {0: None}
        self.is_conv_states_initialized = {0: False}
        self.is_recurrent_states_initialized = {0: False}
        self.has_previous_state = {0: False}
        self.conv_kernel_size = {0: None}
        self.device = None
        self.dtype = None
        self.record_past = False


class _DynamicCache:
    def __init__(self, config) -> None:
        self.layers = [
            _LinearLayer() if kind == "linear_attention" else _FullLayer()
            for kind in config.layer_types
        ]

    def get_seq_length(self) -> int:
        for layer in self.layers:
            if isinstance(layer, _FullLayer) and layer.keys is not None:
                return int(layer.keys.shape[-2])
        return 0


class _FakeModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(layer_types=["linear_attention", "full_attention"])
        self._embedding = SimpleNamespace(weight=torch.empty(1))
        self.calls: list[tuple[list[int], list[int]]] = []

    def get_input_embeddings(self):
        return self._embedding

    def __call__(self, *, input_ids, past_key_values, position_ids, **_kwargs):
        self.calls.append((input_ids[0].tolist(), position_ids[0].tolist()))
        linear, full = past_key_values.layers
        batch = input_ids.shape[0]
        signal = input_ids.to(torch.float32).sum(dim=1)
        if linear.conv_states[0] is None:
            linear.conv_states[0] = torch.zeros(batch, 3, 2)
            linear.recurrent_states[0] = torch.zeros(batch, 2, 2, 2)
            linear.is_conv_states_initialized[0] = True
            linear.is_recurrent_states_initialized[0] = True
            linear.conv_kernel_size[0] = 2
            linear.device, linear.dtype = linear.conv_states[0].device, linear.conv_states[0].dtype
        linear.conv_states[0].add_(signal.reshape(batch, 1, 1))
        linear.recurrent_states[0].add_(signal.reshape(batch, 1, 1, 1))
        linear.has_previous_state[0] = True

        piece = input_ids.to(torch.float32).view(batch, 1, -1, 1).expand(-1, 2, -1, 2)
        values = piece + 100
        if full.keys is None:
            full.lazy_initialization(piece, values)
            full.keys, full.values = piece, values
        else:
            full.keys = torch.cat((full.keys, piece), dim=-2)
            full.values = torch.cat((full.values, values), dim=-2)
        logits = torch.nn.functional.one_hot(input_ids, num_classes=32).to(torch.float32)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class _FakeCausalModel:
    """Causal-LM wrapper whose base model produces the transferable cache."""

    def __init__(self) -> None:
        self.model = _FakeModel()
        self.config = SimpleNamespace(
            model_type="qwen3_5_text",
            layer_types=self.model.config.layer_types,
        )
        self.model.config = self.config
        self.lm_head_calls = 0

    @property
    def base_model(self):
        return self.model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def __call__(self, **kwargs):
        output = self.model(**kwargs)
        self.lm_head_calls += 1
        return output


@unittest.skipIf(torch is None, "PyTorch required")
class HybridCacheUnitTest(unittest.TestCase):
    def _native(self):
        dyn = _DynamicCache(SimpleNamespace(layer_types=["linear_attention", "full_attention"]))
        linear, full = dyn.layers
        linear.conv_states[0] = torch.arange(6.0).reshape(1, 3, 2).requires_grad_()
        linear.recurrent_states[0] = torch.arange(8.0).reshape(1, 2, 2, 2).requires_grad_()
        linear.is_conv_states_initialized[0] = True
        linear.is_recurrent_states_initialized[0] = True
        linear.has_previous_state[0] = True
        linear.conv_kernel_size[0] = 2
        linear.device, linear.dtype = linear.conv_states[0].device, linear.conv_states[0].dtype
        keys = torch.arange(12.0).reshape(1, 2, 3, 2).requires_grad_()
        values = keys + 50
        full.lazy_initialization(keys, values)
        full.keys, full.values = keys, values
        return dyn

    def test_exact_round_trip_detach_and_parent_immutability(self) -> None:
        from kvt.qwen35 import FullAttentionState, LinearAttentionState, from_dynamic, to_dynamic

        dyn = self._native()
        typed = from_dynamic(dyn)
        self.assertEqual(typed.length, 3)
        self.assertIsInstance(typed[0], LinearAttentionState)
        self.assertIsInstance(typed[1], FullAttentionState)
        self.assertTrue(typed[0].is_conv_state_initialized)
        self.assertTrue(typed[0].is_recurrent_state_initialized)
        self.assertTrue(typed[0].has_previous_state)
        self.assertTrue(typed[1].is_initialized)

        fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            rebuilt = to_dynamic(SimpleNamespace(layer_types=["linear_attention", "full_attention"]), typed)

        torch.testing.assert_close(rebuilt.layers[0].conv_states[0], typed[0].conv_state)
        torch.testing.assert_close(rebuilt.layers[0].recurrent_states[0], typed[0].recurrent_state)
        self.assertIsNot(rebuilt.layers[0].conv_states[0], typed[0].conv_state)
        self.assertIsNot(rebuilt.layers[0].recurrent_states[0], typed[0].recurrent_state)
        self.assertTrue(rebuilt.layers[0].conv_states[0].requires_grad)
        self.assertTrue(rebuilt.layers[0].recurrent_states[0].requires_grad)
        self.assertIs(rebuilt.layers[1].keys, typed[1].keys)
        self.assertIs(rebuilt.layers[1].values, typed[1].values)
        self.assertEqual(rebuilt.layers[0].conv_kernel_size[0], 2)

        before = typed[0].conv_state.clone()
        rebuilt.layers[0].conv_states[0].add_(1000)
        torch.testing.assert_close(typed[0].conv_state, before)
        detached = typed.detach()
        self.assertFalse(detached[0].conv_state.requires_grad)
        self.assertFalse(detached[1].keys.requires_grad)
        self.assertEqual(detached.length, typed.length)

    def test_one_step_transition_is_exact_differentiable_and_parent_safe(self) -> None:
        from kvt.qwen35 import from_dynamic, one_step_transition

        parent = from_dynamic(self._native())
        parent_conv = parent[0].conv_state.detach().clone()
        model = _FakeModel()
        fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            extended = one_step_transition(model, 7, parent)

        self.assertEqual(model.calls, [([7], [3])])
        self.assertEqual(extended.length, 4)
        torch.testing.assert_close(parent[0].conv_state, parent_conv)
        torch.testing.assert_close(extended[0].conv_state, parent_conv + 7)
        extended[0].recurrent_state.sum().backward()
        self.assertIsNotNone(parent[0].recurrent_state.grad)
        self.assertGreater(int(torch.count_nonzero(parent[0].recurrent_state.grad)), 0)

    def test_multi_step_transition_replays_one_native_sequence_forward(self) -> None:
        from kvt.qwen35 import from_dynamic, multi_step_transition

        parent = from_dynamic(self._native())
        parent_conv = parent[0].conv_state.detach().clone()
        model = _FakeModel()
        fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            extended = multi_step_transition(model, [7, 8, 9], parent)

        self.assertEqual(model.calls, [([7, 8, 9], [3, 4, 5])])
        self.assertEqual(extended.length, 6)
        torch.testing.assert_close(parent[0].conv_state, parent_conv)
        torch.testing.assert_close(extended[0].conv_state, parent_conv + 24)
        extended[0].recurrent_state.sum().backward()
        self.assertIsNotNone(parent[0].recurrent_state.grad)
        self.assertGreater(int(torch.count_nonzero(parent[0].recurrent_state.grad)), 0)

    def test_prefill_and_forward_on_cache_extend_without_mutating_parent(self) -> None:
        from kvt.qwen35 import forward_on_cache, from_dynamic, prefill

        parent = from_dynamic(self._native()).detach()
        parent_conv = parent[0].conv_state.clone()
        model = _FakeModel()
        fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            logits, extended = prefill(model, [7, 8, 9], parent, chunk=2)
            forwarded = forward_on_cache(model, [10], extended)

        self.assertEqual(model.calls, [([7, 8], [3, 4]), ([9], [5]), ([10], [6])])
        self.assertEqual(tuple(logits.shape), (1, 32))
        self.assertEqual(extended.length, 6)
        self.assertEqual(tuple(forwarded.logits.shape), (1, 1, 32))
        self.assertEqual(forwarded.past_key_values.length, 7)
        torch.testing.assert_close(parent[0].conv_state, parent_conv)

    def test_cache_only_prefill_is_exact_and_skips_causal_lm_wrapper(self) -> None:
        from kvt.qwen35 import FullAttentionState, LinearAttentionState, prefill, prefill_cache

        model = _FakeCausalModel()
        fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            _logits, reference = prefill(model, [7, 8, 9], chunk=2)
            self.assertEqual(model.lm_head_calls, 2)
            optimized = prefill_cache(model, [7, 8, 9], chunk=2)

        self.assertEqual(model.lm_head_calls, 2)
        self.assertEqual(optimized.length, reference.length)
        for got, expected in zip(optimized.layers, reference.layers, strict=True):
            self.assertIs(type(got), type(expected))
            if isinstance(expected, LinearAttentionState):
                torch.testing.assert_close(got.conv_state, expected.conv_state, rtol=0, atol=0)
                torch.testing.assert_close(got.recurrent_state, expected.recurrent_state, rtol=0, atol=0)
                self.assertEqual(got.is_conv_state_initialized, expected.is_conv_state_initialized)
                self.assertEqual(got.is_recurrent_state_initialized, expected.is_recurrent_state_initialized)
                self.assertEqual(got.has_previous_state, expected.has_previous_state)
            else:
                self.assertIsInstance(expected, FullAttentionState)
                torch.testing.assert_close(got.keys, expected.keys, rtol=0, atol=0)
                torch.testing.assert_close(got.values, expected.values, rtol=0, atol=0)
                self.assertEqual(got.is_initialized, expected.is_initialized)

    def test_continuous_generation_is_independent_of_slots_and_refills(self) -> None:
        from kvt.qwen35 import generate, prefill
        from kvt.reason import GenJob, item_seed

        prompts = [[3, 4], [7, 8, 9, 10], [11]]

        def run(slots: int, order: list[int]):
            model = _FakeModel()
            got = {}

            def start(prompt):
                return prefill(model, prompt)

            jobs = [
                GenJob(
                    key=index,
                    seed=item_seed(0, f"q{index}"),
                    length=len(prompts[index]),
                    budget=5,
                    start=lambda prompt=prompts[index]: start(prompt),
                )
                for index in order
            ]
            fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
            with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
                stats = generate(
                    model,
                    jobs,
                    slots=slots,
                    stop_ids=set(),
                    on_done=lambda job, tokens, finished: got.__setitem__(job.key, (list(tokens), finished)),
                )
            self.assertEqual(stats["jobs"], len(prompts))
            return got

        reference = run(1, [0, 1, 2])
        self.assertEqual(run(2, [2, 0, 1]), reference)


def _tiny_qwen35():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        pad_token_id=0,
        eos_token_id=1,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(config).eval()


@unittest.skipUnless(HAVE_QWEN35 and torch is not None, "Transformers with Qwen3.5 required")
class TinyQwen35ExactTest(unittest.TestCase):
    def test_chunked_prefix_continuation_and_round_trip(self) -> None:
        from kvt.qwen35 import (
            LinearAttentionState,
            forward_on_cache,
            from_dynamic,
            multi_step_transition,
            one_step_transition,
            prefill,
            prefill_cache,
            to_dynamic,
        )

        model = _tiny_qwen35()
        ids = torch.tensor([[2, 3, 5, 7, 11, 13, 17, 19]])
        full_logits, full = prefill(model, ids, chunk=100)
        with mock.patch.object(model.lm_head, "forward", side_effect=AssertionError("LM head ran")):
            cache_only = prefill_cache(model, ids, chunk=100)
        _prefix_logits, prefix = prefill(model, ids[:, :5], chunk=2)
        _one_step_logits, expected_one_step = prefill(model, ids[:, :6], chunk=100)
        continued = forward_on_cache(model, ids[:, 5:], prefix)
        one_step = one_step_transition(model, ids[:, 5], prefix)
        multi_step = multi_step_transition(model, ids[0, 5:], prefix)

        torch.testing.assert_close(continued.logits[:, 0], full_logits, rtol=1e-4, atol=1e-4)
        self.assertEqual(full.length, ids.shape[1])
        for got, expected in zip(cache_only.layers, full.layers, strict=True):
            if isinstance(expected, LinearAttentionState):
                torch.testing.assert_close(got.conv_state, expected.conv_state, rtol=0, atol=0)
                torch.testing.assert_close(got.recurrent_state, expected.recurrent_state, rtol=0, atol=0)
            else:
                torch.testing.assert_close(got.keys, expected.keys, rtol=0, atol=0)
                torch.testing.assert_close(got.values, expected.values, rtol=0, atol=0)
        self.assertEqual(one_step.length, prefix.length + 1)
        for got, expected in zip(one_step.layers, expected_one_step.layers, strict=True):
            if isinstance(expected, LinearAttentionState):
                torch.testing.assert_close(got.conv_state, expected.conv_state)
                torch.testing.assert_close(got.recurrent_state, expected.recurrent_state)
            else:
                torch.testing.assert_close(got.keys, expected.keys)
                torch.testing.assert_close(got.values, expected.values)
        for got, expected in zip(multi_step.layers, full.layers, strict=True):
            if isinstance(expected, LinearAttentionState):
                torch.testing.assert_close(got.conv_state, expected.conv_state, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(
                    got.recurrent_state, expected.recurrent_state, rtol=1e-4, atol=1e-4
                )
            else:
                torch.testing.assert_close(got.keys, expected.keys, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(got.values, expected.values, rtol=1e-4, atol=1e-4)
        self.assertTrue(all(isinstance(full[i], LinearAttentionState) for i in range(3)))
        for layer in full.layers[:3]:
            self.assertTrue(layer.is_conv_state_initialized)
            self.assertTrue(layer.is_recurrent_state_initialized)
            self.assertTrue(layer.has_previous_state)

        round_trip = from_dynamic(to_dynamic(model, full))
        self.assertEqual(round_trip.length, full.length)
        for got, expected in zip(round_trip.layers, full.layers, strict=True):
            if isinstance(expected, LinearAttentionState):
                torch.testing.assert_close(got.conv_state, expected.conv_state)
                torch.testing.assert_close(got.recurrent_state, expected.recurrent_state)
                self.assertEqual(got.has_previous_state, expected.has_previous_state)
            else:
                torch.testing.assert_close(got.keys, expected.keys)
                torch.testing.assert_close(got.values, expected.values)


if __name__ == "__main__":
    unittest.main()
