from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

TRANSFER_ROOT = Path(__file__).resolve().parents[1]
if str(TRANSFER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRANSFER_ROOT))
RESEARCH_ROOT = Path(__file__).resolve().parents[3] / "research"
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair import (  # noqa: E402
    prefill_selected_at_original_positions,
)
from sparse_context.runtime import (  # noqa: E402
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    _generation_finish_reason,
    _sync,
    _truncation_metadata,
    _validate_model_reference,
)


class CapturingBackbone:
    def __init__(self):
        self.call = None

    def __call__(self, **kwargs):
        self.call = kwargs
        return kwargs


class FakeModel:
    def __init__(self):
        self.model = CapturingBackbone()
        self.parameter = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.parameter


class RuntimeContractTests(unittest.TestCase):
    def test_generation_config_only_eos_reports_stop(self):
        class Tokenizer:
            eos_token_id = 1

        class GenerationConfig:
            eos_token_id = [2, 3]

        class Model:
            generation_config = GenerationConfig()

        self.assertEqual(_generation_finish_reason([9, 3], Tokenizer(), Model()), "stop")
        self.assertEqual(_generation_finish_reason([9, 4], Tokenizer(), Model()), "length")

    def test_output_limit_is_reported_as_truncation(self):
        self.assertEqual(
            _truncation_metadata("length"),
            {
                "context_truncated": False,
                "output_truncated": True,
                "truncated": True,
            },
        )
        self.assertFalse(_truncation_metadata("stop")["truncated"])

    def test_timing_syncs_every_visible_gpu(self):
        class FakeCuda:
            def __init__(self):
                self.synchronized = []

            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 2

            def synchronize(self, device):
                self.synchronized.append(device)

        class FakeTorch:
            cuda = FakeCuda()

        _sync(FakeTorch)
        self.assertEqual(FakeTorch.cuda.synchronized, [0, 1])

    def test_model_revision_cannot_drift(self):
        _validate_model_reference(
            SOURCE_MODEL_ID,
            SOURCE_REVISION,
            expected_model=SOURCE_MODEL_ID,
            expected_revision=SOURCE_REVISION,
        )
        with self.assertRaisesRegex(ValueError, "remain pinned"):
            _validate_model_reference(
                SOURCE_MODEL_ID,
                "main",
                expected_model=SOURCE_MODEL_ID,
                expected_revision=SOURCE_REVISION,
            )

    def test_selected_tokens_keep_original_rope_positions(self):
        model = FakeModel()
        selected = torch.tensor([[11, 22, 33]], dtype=torch.long)
        original = torch.tensor([2, 65, 130], dtype=torch.long)
        prefill_selected_at_original_positions(model, selected, original)
        call = model.model.call
        self.assertIsNotNone(call)
        self.assertEqual(call["position_ids"].tolist(), [[2, 65, 130]])
        self.assertEqual(call["cache_position"].tolist(), [0, 1, 2])

    def test_original_positions_must_be_strictly_increasing(self):
        model = FakeModel()
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            prefill_selected_at_original_positions(
                model,
                torch.tensor([[11, 22]], dtype=torch.long),
                torch.tensor([4, 4], dtype=torch.long),
            )


if __name__ == "__main__":
    unittest.main()
