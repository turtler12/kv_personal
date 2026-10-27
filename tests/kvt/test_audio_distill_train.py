"""CPU-only tests for :mod:`kvt.audio_distill_train`."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

from kvt.audio_distill_train import (
    MODEL_REVISION,
    TrainConfig,
    build_parser,
    cosine_schedule,
    is_lora_target,
    load_jsonl,
    lora_target_names,
    optimizer_steps,
    sparse_distillation_loss,
    validate_record,
)


def record(**changes):
    value = {
        "id": "one",
        "domain": "audio",
        "split": "train",
        "prompt": "transcribe",
        "reference": "hello",
        "task_type": "asr",
        "teacher_token_ids": [4, 5],
        "teacher_topk_ids": [[4, 2], [5, 3]],
        "teacher_topk_logprobs": [[-0.1, -2.0], [-0.2, -1.5]],
    }
    value.update(changes)
    return value


class TestValidation(unittest.TestCase):
    def test_valid_record_and_pin(self):
        got = validate_record(record())
        self.assertEqual(got.teacher_token_ids, (4, 5))
        self.assertEqual(MODEL_REVISION, "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")

    def test_rejects_missing_alignment_duplicates_and_split(self):
        cases = []
        missing = record()
        del missing["prompt"]
        cases.append(missing)
        cases.append(record(teacher_topk_ids=[[4, 2]]))
        cases.append(record(teacher_topk_ids=[[4, 4], [5, 3]]))
        cases.append(record(split="test"))
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_record(value)

    def test_emitted_schema_and_campaign_splits(self):
        emitted = record()
        emitted.pop("teacher_topk_ids")
        emitted.pop("teacher_topk_logprobs")
        emitted["teacher_token_topk"] = [
            {"topk_token_ids": [4, 2], "topk_logprobs": [-0.1, -2.0]},
            {"topk_token_ids": [5, 3], "topk_logprobs": [-0.2, -1.5]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            splits = ("train", "val", "id_test", "ood_subject", "ood_task")
            rows = [
                json.dumps(dict(emitted, id=f"row-{index}", split=split))
                for index, split in enumerate(splits)
            ]
            path.write_text("\n".join(rows) + "\n")
            got = load_jsonl(path)
        self.assertEqual([item.split for item in got], list(splits))
        self.assertEqual(got[0].teacher_topk_ids, ((4, 2), (5, 3)))

    def test_train_domains_cli(self):
        args = build_parser().parse_args(
            [
                "--input",
                "in.jsonl",
                "--output",
                "out",
                "--train-domains",
                "asr, speech",
                "--init-adapter",
                "seed/adapter.safetensors",
            ]
        )
        self.assertEqual(args.train_domains, ("asr", "speech"))
        self.assertEqual(args.init_adapter, Path("seed/adapter.safetensors"))

    def test_resume_and_init_adapter_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            TrainConfig(
                input=Path("in.jsonl"),
                output=Path("out"),
                resume=True,
                init_adapter=Path("seed.safetensors"),
            )

    def test_jsonl_duplicate_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text(json.dumps(record()) + "\n" + json.dumps(record()) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_jsonl(path)


class TestSchedule(unittest.TestCase):
    def test_steps_round_up_and_cap(self):
        self.assertEqual(optimizer_steps(10, 3, 8), 4)
        self.assertEqual(optimizer_steps(10, 3, 8, 2), 2)

    def test_warmup_and_cosine(self):
        self.assertAlmostEqual(cosine_schedule(0, 10, 2), 0.5)
        self.assertAlmostEqual(cosine_schedule(1, 10, 2), 1.0)
        self.assertAlmostEqual(cosine_schedule(2, 10, 2), 1.0)
        self.assertAlmostEqual(cosine_schedule(10, 10, 2), 0.0)
        self.assertGreater(cosine_schedule(5, 10, 2), cosine_schedule(8, 10, 2))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestSparseKD(unittest.TestCase):
    def test_sparse_ce_matches_manual(self):
        logits = torch.tensor([[[1.0, 2.0, -1.0, 0.5]]])
        ids = torch.tensor([[[1, 3]]])
        teacher_lp = torch.tensor([[[math.log(0.75), math.log(0.25)]]])
        got = sparse_distillation_loss(logits, ids, teacher_lp, objective="ce")
        logp = torch.log_softmax(logits[0, 0], 0)
        expected = -(0.75 * logp[1] + 0.25 * logp[3])
        self.assertTrue(torch.allclose(got, expected))

    def test_sparse_kl_zero_for_matching_topk_and_mask(self):
        logits = torch.tensor([[[0.0, 2.0, 1.0], [8.0, -2.0, 1.0]]])
        ids = torch.tensor([[[1, 2], [0, 2]]])
        teacher_lp = torch.tensor([[[2.0, 1.0], [0.0, 0.0]]])
        mask = torch.tensor([[True, False]])
        got = sparse_distillation_loss(logits, ids, teacher_lp, mask, objective="kl")
        self.assertAlmostEqual(float(got), 0.0, places=6)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTargets(unittest.TestCase):
    def test_target_name_selection(self):
        self.assertTrue(is_lora_target("model.layers.0.self_attn.q_proj"))
        self.assertTrue(is_lora_target("model.layers.0.mlp.down_proj"))
        self.assertFalse(is_lora_target("lm_head"))

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(3, 3)
                self.gate_proj = torch.nn.Linear(3, 4)
                self.lm_head = torch.nn.Linear(3, 8)

        self.assertEqual(lora_target_names(Tiny()), ["q_proj", "gate_proj"])


if __name__ == "__main__":
    unittest.main()
