import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

MODULE_PATH = Path(__file__).parents[1] / "experimental" / "query_aware_deltanet_selector.py"
SPEC = importlib.util.spec_from_file_location("query_aware_deltanet_selector", MODULE_PATH)
selector_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = selector_module
assert SPEC.loader is not None
SPEC.loader.exec_module(selector_module)

QueryAwareDeltaNetSelector = selector_module.QueryAwareDeltaNetSelector
SelectorConfig = selector_module.SelectorConfig


class QueryAwareDeltaNetSelectorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = SelectorConfig(vocab_size=64, model_dim=4, chunk_size=2, top_k=1)
        self.model = QueryAwareDeltaNetSelector(self.config).cpu()

    def test_delta_recurrence_is_prediction_error_update(self):
        with torch.no_grad():
            self.model.key.weight.copy_(torch.eye(4))
            self.model.value.weight.copy_(torch.eye(4))
            self.model.write_gate.weight.zero_()
            self.model.write_gate.bias.zero_()  # sigmoid(0) = beta 0.5
        summaries = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
        reads, state = self.model.delta_recurrence(summaries)
        # First write stores 0.5. The second corrects the residual by 0.25,
        # unlike an additive outer product update, which would produce 1.0.
        self.assertTrue(torch.allclose(reads[:, 0], torch.tensor([0.5, 0.75])))
        self.assertAlmostEqual(float(state[0, 0].detach()), 0.75)

    def test_selection_retains_head_tail_and_top_k_in_original_order(self):
        document = list(range(1, 11))  # five chunks
        fake_scores = torch.tensor([0.0, 0.2, 0.9, 0.1, 0.0])
        chunks = [document[i : i + 2] for i in range(0, 10, 2)]
        with mock.patch.object(self.model, "score", return_value=(fake_scores, chunks)):
            result = self.model.select(document, [3], head_chunks=1, tail_chunks=1, top_k=1)
        self.assertEqual(result.retained_chunk_indices, [0, 2, 4])
        self.assertEqual(result.token_ids, [1, 2, 5, 6, 9, 10])
        self.assertEqual(result.telemetry.original_token_count, 10)
        self.assertEqual(result.telemetry.retained_token_count, 6)
        self.assertEqual(result.telemetry.retained_chunk_count, 3)
        self.assertGreaterEqual(result.telemetry.selector_latency_ms, 0.0)

    def test_accepts_text_and_integer_ids(self):
        text_result = self.model.select("alpha beta gamma delta", "gamma", top_k=1)
        id_result = self.model.select([1, 2, 3, 4], [3], top_k=1)
        self.assertEqual(text_result.telemetry.original_token_count, 4)
        self.assertEqual(id_result.telemetry.original_chunk_count, 2)

    def test_checkpoint_round_trip_preserves_scores(self):
        expected, _ = self.model.score([1, 2, 3, 4, 5, 6], [5])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selector.pt"
            self.model.save_checkpoint(path)
            restored = QueryAwareDeltaNetSelector.load_checkpoint(path)
            actual, _ = restored.score([1, 2, 3, 4, 5, 6], [5])
        self.assertEqual(restored.config, self.config)
        self.assertTrue(torch.equal(expected, actual))

    def test_synthetic_training_runs_on_cpu_and_updates_parameters(self):
        before = self.model.key.weight.detach().clone()
        losses = self.model.fit_synthetic(steps=2, batch_size=2, chunks=3, seed=11)
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertFalse(torch.equal(before, self.model.key.weight.detach()))
        self.assertEqual(self.model.embedding.weight.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
