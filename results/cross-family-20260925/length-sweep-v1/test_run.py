from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


SCRIPT = Path(__file__).with_name("run.py")
SPEC = importlib.util.spec_from_file_location("length_sweep_run", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [sum(map(ord, word)) for word in text.split()]


class CharacterTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) % 31 + 1 for character in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        del add_special_tokens
        result: dict[str, Any] = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result

    def decode(self, tokens, skip_special_tokens=True):
        del tokens, skip_special_tokens
        return ""


def test_protocol_has_paired_balanced_frozen_design():
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    assert protocol["checkpoint"]["sha256"] == RUN.V8_BEST_SHA256
    assert protocol["checkpoint"]["step"] == 512
    assert RUN.canonical_sha(protocol["cases"]) == protocol["cases_sha256"]
    assert RUN.canonical_sha(protocol["warmups"]) == protocol["warmups_sha256"]
    assert len(protocol["cases"]) == 64 and len(protocol["warmups"]) == 4
    for target in (90, 256, 512, 1024):
        bucket = [case for case in protocol["cases"] if case["bucket_target_tokens"] == target]
        assert len(bucket) == 16
        assert {case["query_record_index"] for case in bucket} == set(range(8))
        assert max(case["token_audit"]["source_total_tokens"] for case in bucket) <= 2048
        placements = [sum(case["filler_placement"] == name for case in bucket)
                      for name in ("before", "after", "between")]
        assert max(placements) - min(placements) <= 1
        for case in bucket:
            assert sorted(case["arm_order"]) == sorted(RUN.ARMS)
            assert abs(case["token_audit"]["target_prefix_tokens"] - target) <= 8
    for pair_id in {case["pair_id"] for case in protocol["cases"]}:
        paired = [case for case in protocol["cases"] if case["pair_id"] == pair_id]
        assert len(paired) == 4
        assert len({RUN.canonical_sha((case["facts"], case["query_record_index"]))
                    for case in paired}) == 1


def test_audit_case_checks_target_boundary_geometry_and_source_limit():
    tokenizer = WordTokenizer()
    case = {
        "id": "case",
        "prefix": "alpha beta ",
        "suffix": "question",
        "wrong_prefix": "gamma delta ",
        "answer": "red",
    }
    audit = RUN.audit_case(case, tokenizer, tokenizer, enforce_limit=True)
    assert audit["target_prefix_tokens"] == 2
    assert audit["target_suffix_tokens"] == 1
    changed = {**case, "wrong_prefix": "one two three "}
    with pytest.raises(ValueError, match="geometry"):
        RUN.audit_case(changed, tokenizer, tokenizer, enforce_limit=True)


def test_arm_orders_are_deterministic_permutations_and_block_balanced():
    first = RUN.balanced_arm_orders(18, 51)
    assert first == RUN.balanced_arm_orders(18, 51)
    assert all(sorted(order) == sorted(RUN.ARMS) for order in first)
    for arm in RUN.ARMS:
        positions = [sum(order[index] == arm for order in first) for index in range(len(RUN.ARMS))]
        assert max(positions) - min(positions) == 0


class FakeMapper:
    def __init__(self):
        self.last_input = None

    def __call__(self, value):
        self.last_input = value.detach().clone()
        return value


class FakeSource:
    def __call__(self, *, input_ids, use_cache, logits_to_keep):
        del use_cache, logits_to_keep
        return SimpleNamespace(past_key_values=(input_ids.shape[-1],))


class FakeTarget:
    dtype = torch.float32
    generation_config = SimpleNamespace(eos_token_id=2)

    def __init__(self, trace):
        self.trace = trace

    def __call__(self, *, input_ids, past_key_values=None, use_cache=True, logits_to_keep=1):
        del use_cache, logits_to_keep
        self.trace.append(int(input_ids.shape[-1]))
        logits = torch.zeros((1, input_ids.shape[-1], 8))
        logits[:, -1, 2] = 10
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class FakeImplementation:
    @staticmethod
    def token_overlap_weights(source, target, *, text_length):
        del text_length
        assert len(source) == len(target)
        return [[float(row == column) for column in range(len(source))]
                for row in range(len(target))]

    @staticmethod
    def content_cache(cache, model):
        del model
        length = cache[0]
        return torch.ones((1, length, 2))

    @staticmethod
    def cache_from_content(content, model, normalize_keys):
        del model, normalize_keys
        length = content.shape[1]
        tensor = torch.zeros((1, 1, length, 1))
        return ((tensor, tensor.clone()),)

    @staticmethod
    def pairs(cache):
        return tuple(cache)


def test_sourcezero_is_applied_before_mapper_and_receiver_is_suffix_only():
    tokenizer = CharacterTokenizer()
    trace = []
    mapper = FakeMapper()
    exp = SimpleNamespace(
        target_forward_lengths=trace,
        source_tokenizer=tokenizer,
        target_tokenizer=tokenizer,
        device=torch.device("cpu"),
        source=FakeSource(),
        target=FakeTarget(trace),
        mapper=mapper,
        args=SimpleNamespace(normalize_keys=False, max_new_tokens=3),
        sync=lambda: None,
        ids=lambda selected, text: torch.tensor([selected.encode(text)]),
    )
    case = {
        "id": "sourcezero",
        "pair_id": "pair",
        "bucket_target_tokens": 90,
        "prefix": "abcd",
        "wrong_prefix": "wxyz",
        "suffix": "?",
        "empty": "empty?",
        "answer": "red",
        "wrong_answer": "blue",
        "arm_order": list(RUN.ARMS),
    }
    with torch.inference_mode():
        row = RUN.run_arm(exp, FakeImplementation, case, "sourcezero")
    assert mapper.last_input is not None
    assert torch.count_nonzero(mapper.last_input) == 0
    assert row["cache_seq_length_before_first_forward"] == len(case["prefix"])
    assert row["target_forward_lengths"] == [len(case["suffix"])]
    assert row["target_prefix_forwarded"] is False
    assert row["pipeline_to_first_token_ms"] > 0
    assert row["first_logits"].requires_grad is False

    trace.clear()
    with torch.inference_mode():
        native = RUN.run_arm(exp, FakeImplementation, case, "native")
    assert native["target_forward_lengths"] == [
        len(case["prefix"] + case["suffix"])
    ]
    assert native["target_prefix_forwarded"] is True
    assert native["cache_seq_length_before_first_forward"] is None
    assert native["stage_ms"]["native_full_first_forward_ms"] is not None
    assert native["stage_ms"]["recipient_first_forward_ms"] is None
    with pytest.raises(RuntimeError, match="autograd disabled"):
        RUN.run_arm(exp, FakeImplementation, case, "mapped")


def test_summary_pairs_per_case_pipeline_values_and_excludes_no_context():
    rows = []
    for bucket in (90, 256, 512, 1024):
        for case_index in range(2):
            for arm in RUN.ARMS:
                rows.append({
                    "case_id": f"{bucket}-{case_index}",
                    "bucket_target_tokens": bucket,
                    "arm": arm,
                    "correct": True,
                    "terminated_with_eos": True,
                    "pipeline_to_first_token_ms": 20.0 if arm == "mapped" else 10.0,
                    "stage_ms": {"recipient_first_forward_ms": 1.0},
                })
    summary = RUN.summarize(rows)
    assert summary["paired_mapped_vs_native"]["90"] == {
        "count": 2,
        "median_mapped_minus_native_ms": 10.0,
        "median_mapped_over_native_ratio": 2.0,
        "computed_from_per_case_synchronized_pipeline_values": True,
    }
    assert summary["buckets"]["90"]["no_context"]["pipeline_latency_comparable"] is False


def test_freeze_experiment_disables_every_parameter_gradient():
    exp = SimpleNamespace(
        source=torch.nn.Linear(2, 2),
        target=torch.nn.Linear(2, 2),
        mapper=torch.nn.Linear(2, 2),
    )
    RUN.freeze_experiment(exp)
    assert all(not module.training for module in (exp.source, exp.target, exp.mapper))
    assert all(
        not parameter.requires_grad
        for module in (exp.source, exp.target, exp.mapper)
        for parameter in module.parameters()
    )
