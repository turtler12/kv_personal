"""CPU exactness tests for kvt/qwen35_specdec.py on fake hybrid-cache models.

The fake models reuse the contract of tests/kvt/test_qwen35.py: one linear
layer (in-place conv/recurrent updates, like real DeltaNet) and one full
layer (concatenated K/V).  Logits are a deterministic function of the full
history, so greedy continuations exercise real accept/reject behavior and
any cache corruption (double update, missed token, parent mutation) changes
the output tokens.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

if torch is not None:
    from kvt.qwen35 import prefill_cache
    from kvt.qwen35_specdec import native_greedy, spec_decode


VOCAB = 17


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


class _HybridCore:
    """Deterministic stateful base model; distinct ``seed`` gives distinct greedy paths."""

    def __init__(self, seed: float) -> None:
        self.seed = float(seed)
        self.config = SimpleNamespace(
            model_type="qwen3_5_text",
            layer_types=["linear_attention", "full_attention"],
        )
        self._embedding = SimpleNamespace(weight=torch.empty(1))
        self.forwards = 0

    def get_input_embeddings(self):
        return self._embedding

    def __call__(self, *, input_ids, past_key_values, position_ids, **_kwargs):
        self.forwards += 1
        linear, full = past_key_values.layers
        batch, n = input_ids.shape
        tokens = input_ids.to(torch.float32)

        if linear.conv_states[0] is None:
            linear.conv_states[0] = torch.zeros(batch, 2, 4)
            linear.recurrent_states[0] = torch.zeros(batch, 1, 2, 2)
            linear.is_conv_states_initialized[0] = True
            linear.is_recurrent_states_initialized[0] = True
            linear.conv_kernel_size[0] = 4
            linear.device = linear.conv_states[0].device
            linear.dtype = linear.conv_states[0].dtype
        # In-place recurrent update over each token (order matters, like DeltaNet).
        for j in range(n):
            value = tokens[:, j].reshape(batch, 1, 1, 1)
            linear.recurrent_states[0].mul_(0.5).add_(value)
            linear.conv_states[0].add_(value.reshape(batch, 1, 1) * 0.25)
        linear.has_previous_state[0] = True

        rows = tokens.reshape(batch, 1, n, 1).expand(-1, 1, -1, 2)
        if full.keys is None or full.keys.numel() == 0:
            full.lazy_initialization(rows, rows)
            full.keys, full.values = rows, rows + 1
        else:
            full.keys = torch.cat((full.keys, rows), dim=-2)
            full.values = torch.cat((full.values, rows + 1), dim=-2)

        # Logits at position j depend on the full history up to j through the
        # recurrent scalar and the attention-row sum: cache bugs change tokens.
        logits = torch.zeros(batch, n, VOCAB)
        key_prefix = full.keys[..., :-n, 0].sum() if full.keys.shape[-2] > n else torch.tensor(0.0)
        rec = linear.recurrent_states[0].reshape(-1)[0]
        for j in range(n):
            hist = key_prefix + tokens[:, : j + 1].sum() + rec * 0.001
            nxt = int(
                (hist * 7.0 + self.seed * 13.0 + float(position_ids[0, j].item())) % VOCAB
            )
            logits[:, j, nxt] = 1.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class _HybridModel:
    """Causal-LM wrapper around :class:`_HybridCore` (same shape as _FakeCausalModel)."""

    def __init__(self, seed: float) -> None:
        self.model = _HybridCore(seed)
        self.config = self.model.config

    @property
    def base_model(self):
        return self.model

    @property
    def forwards(self) -> int:
        return self.model.forwards

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def __call__(self, **kwargs):
        kwargs.pop("logits_to_keep", None)
        return self.model(**kwargs)


@unittest.skipIf(torch is None, "PyTorch required")
class SpecDecodeExactnessTest(unittest.TestCase):
    PROMPT = [3, 1, 4, 1, 5]
    MAX_NEW = 24

    def setUp(self) -> None:
        # Same pattern as tests/kvt/test_qwen35.py: kvt.qwen35.to_dynamic imports
        # DynamicCache from `transformers` lazily, so substitute the fake module.
        fake_transformers = SimpleNamespace(DynamicCache=_DynamicCache)
        patcher = mock.patch.dict(sys.modules, {"transformers": fake_transformers})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_identical_models_accept_everything(self) -> None:
        verifier, draft = _HybridModel(2.0), _HybridModel(2.0)
        native = native_greedy(_HybridModel(2.0), self.PROMPT, max_new=self.MAX_NEW)
        for k in (1, 2, 4, 8):
            result = spec_decode(verifier, draft, self.PROMPT, k=k, max_new=self.MAX_NEW)
            self.assertEqual(result.tokens, native.tokens, f"k={k}")
            self.assertEqual(result.acceptance_rate, 1.0, f"k={k}")

    def test_disjoint_models_commit_native_verifier_tokens(self) -> None:
        native = native_greedy(_HybridModel(2.0), self.PROMPT, max_new=self.MAX_NEW)
        for seed in (3.0, 5.0, 11.0):
            for k in (1, 2, 3, 4, 8):
                result = spec_decode(
                    _HybridModel(2.0), _HybridModel(seed), self.PROMPT, k=k, max_new=self.MAX_NEW
                )
                self.assertEqual(result.tokens, native.tokens, f"seed={seed} k={k}")

    def test_zero_acceptance_draft_still_exact(self) -> None:
        # A draft whose greedy path never matches: offset seed guarantees mostly
        # rejections; the committed stream must still be the verifier's.
        native = native_greedy(_HybridModel(0.0), self.PROMPT, max_new=self.MAX_NEW)
        result = spec_decode(_HybridModel(0.0), _HybridModel(9.5), self.PROMPT, k=4, max_new=self.MAX_NEW)
        self.assertEqual(result.tokens, native.tokens)
        self.assertLess(result.acceptance_rate, 1.0)

    def test_mapped_cache_arm_is_exact_even_with_wrong_state(self) -> None:
        # Arm M with a deliberately wrong draft cache (built from a different
        # prompt): acceptance may collapse, exactness must not.
        verifier, draft = _HybridModel(2.0), _HybridModel(2.0)
        wrong = prefill_cache(_HybridModel(2.0), [9, 9, 9, 9, 9])
        native = native_greedy(_HybridModel(2.0), self.PROMPT, max_new=self.MAX_NEW)
        result = spec_decode(
            verifier, draft, self.PROMPT, k=4, max_new=self.MAX_NEW, draft_cache=wrong
        )
        self.assertEqual(result.tokens, native.tokens)

    def test_builder_arm_and_timing_fields(self) -> None:
        verifier, draft = _HybridModel(2.0), _HybridModel(2.0)
        calls: list[bool] = []

        def builder(v_cache):
            calls.append(v_cache is not None)
            return prefill_cache(_HybridModel(2.0), self.PROMPT)

        result = spec_decode(
            verifier, draft, self.PROMPT, k=4, max_new=self.MAX_NEW, draft_cache_builder=builder
        )
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(result.draft_setup_ms, 0.0)
        self.assertGreater(result.total_ms, 0.0)
        self.assertEqual(
            result.tokens, native_greedy(_HybridModel(2.0), self.PROMPT, max_new=self.MAX_NEW).tokens
        )

    def test_eos_stops_both_paths_identically(self) -> None:
        native = native_greedy(_HybridModel(2.0), self.PROMPT, max_new=self.MAX_NEW)
        eos = native.tokens[7]  # stop mid-stream on a real token
        native_eos = native_greedy(_HybridModel(2.0), self.PROMPT, max_new=self.MAX_NEW, eos_ids=[eos])
        self.assertTrue(native_eos.stopped_on_eos)
        for k in (1, 3, 8):
            result = spec_decode(
                _HybridModel(2.0), _HybridModel(2.0), self.PROMPT, k=k, max_new=self.MAX_NEW, eos_ids=[eos]
            )
            self.assertEqual(result.tokens, native_eos.tokens, f"k={k}")
            self.assertTrue(result.stopped_on_eos)

    def test_verifier_forward_rounds_scale_with_k(self) -> None:
        # The whole point of speculation: fewer verifier forwards at larger k
        # when acceptance is high.
        slow, fast = _HybridModel(2.0), _HybridModel(2.0)
        spec_decode(slow, fast, self.PROMPT, k=8, max_new=self.MAX_NEW)
        high_k = slow.forwards
        slow2 = _HybridModel(2.0)
        spec_decode(slow2, _HybridModel(2.0), self.PROMPT, k=1, max_new=self.MAX_NEW)
        self.assertLess(high_k, slow2.forwards)


if __name__ == "__main__":
    unittest.main()
