from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


DEMO = Path(__file__).parents[1] / "demos/onetriangle-transfer"
sys.path.insert(0, str(DEMO))
SPEC = importlib.util.spec_from_file_location("domain_ablation_qa", DEMO / "domain_ablation_qa.py")
assert SPEC and SPEC.loader
qa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qa)


class ByteTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode()

    def get_vocab(self):
        return {f"byte-{index}": index for index in range(256)}


def manifest(split="dev", identity="doc-1", context="The launch code is blue heron. Keep it safe."):
    return {
        "id": identity,
        "domain": "support",
        "split": split,
        "group_id": identity,
        "prefix_token_ids": list(context.encode()),
        "continuation_token_ids": list(b" trailing"),
        "source_sha256": "a" * 64,
    }


def provenance(**extra):
    tokenizer = ByteTokenizer()
    return {
        "method": "native_target_greedy_authoring",
        "model_id": qa.TARGET_ID,
        "revision": qa.TARGET_REVISION,
        "tokenizer_model_id": qa.TARGET_ID,
        "tokenizer_revision": qa.TARGET_REVISION,
        "tokenizer_vocab_sha256": qa.tokenizer_vocab_sha256(tokenizer),
        "prompt_sha256": "b" * 64,
        **extra,
    }


def candidate(identity="doc-1", answer="blue heron"):
    return {
        "manifest_id": identity,
        "generation": '{"question":"What is the launch code?","answer":"' + answer + '"}',
        "provenance": provenance(),
    }


def tokenizer_identity():
    return qa.tokenizer_provenance(ByteTokenizer())


def fixture(identity="doc-1", context="The launch code is blue heron. Keep it safe.", answer="blue heron"):
    return qa.admit_candidate(
        manifest(identity=identity, context=context),
        candidate(identity, answer)["generation"],
        ByteTokenizer(),
        generation=provenance(),
        tokenizer_identity=tokenizer_identity(),
    )


def test_admission_freezes_exact_prefix_and_suffix_without_outcome_filtering():
    item = fixture()
    assert item["answer"] == "blue heron"
    assert item["prefix_token_sha256"] == qa.token_sha256(manifest()["prefix_token_ids"])
    assert bytes(item["query_suffix_token_ids"]).decode().startswith("\n\nQuestion:")
    assert "<|im_" not in bytes(item["query_suffix_token_ids"]).decode()
    assert item["query_suffix_format"] == qa.PLAIN_SUFFIX_VERSION
    assert item["tokenizer_provenance"] == tokenizer_identity()
    assert item["diagnostic_label"] == qa.DIAGNOSTIC_LABEL
    assert "target_with_context" not in item
    assert "target_without_context" not in item


@pytest.mark.parametrize(
    "generation,match",
    [
        ('{"question":"Where is it?","answer":"missing quote"}', "unique exact character"),
        ('{"question":"Is blue heron the launch code?","answer":"blue heron"}', "must not contain"),
    ],
)
def test_admission_rejects_ungrounded_or_leaking_candidates(generation, match):
    with pytest.raises(ValueError, match=match):
        qa.admit_candidate(
            manifest(), generation, ByteTokenizer(), generation=provenance(),
            tokenizer_identity=tokenizer_identity(),
        )


def test_admission_rejects_mapper_in_generation_provenance():
    with pytest.raises(ValueError, match="mapper state"):
        qa.admit_candidate(
            manifest(), candidate()["generation"], ByteTokenizer(),
            generation=provenance(mapper_checkpoint="forbidden.pt"),
            tokenizer_identity=tokenizer_identity(),
        )


def test_test_split_stays_sealed_until_explicit_final_evaluation():
    with pytest.raises(ValueError, match="sealed"):
        qa.build_fixtures(
            [manifest(split="test")], [candidate()], ByteTokenizer(),
            tokenizer_identity=tokenizer_identity(),
        )
    accepted, rejected = qa.build_fixtures(
        [manifest(split="test")], [candidate()], ByteTokenizer(),
        tokenizer_identity=tokenizer_identity(), allow_test=True
    )
    assert len(accepted) == 1
    assert rejected == []


def test_candidate_admission_does_not_depend_on_native_answer_success():
    authored = candidate()
    authored["target_with_context"] = "wrong"
    authored["target_without_context"] = "blue heron"
    accepted, rejected = qa.build_fixtures(
        [manifest()], [authored], ByteTokenizer(), tokenizer_identity=tokenizer_identity()
    )
    assert len(accepted) == 1
    assert rejected == []


def test_runtime_validation_enforces_zero_target_prefix_forward():
    item = fixture()
    row = {
        "fixture_id": item["fixture_id"],
        "arm": "mapped",
        "condition": "base",
        "prediction": "blue heron",
        "prefix_token_sha256": item["prefix_token_sha256"],
        "query_suffix_token_sha256": item["query_suffix_token_sha256"],
        "captured_prefix_tokens": len(item["prefix_token_ids"]),
        "target_prefill_tokens": 0,
        "target_forward_lengths": [len(item["query_suffix_token_ids"]), 1],
        "mapper": {
            "sha256": "c" * 64,
            "metadata": {
                "source_model_id": qa.SOURCE_ID,
                "source_revision": qa.SOURCE_REVISION,
                "target_model_id": qa.TARGET_ID,
                "target_revision": qa.TARGET_REVISION,
                "test_accessed": False,
            },
        },
    }
    qa.validate_runtime_row(row, item)
    bad = dict(row, target_prefill_tokens=1)
    with pytest.raises(AssertionError, match="target prefix"):
        qa.validate_runtime_row(bad, item)


def test_summary_reports_quality_by_domain_arm_and_condition():
    first = fixture()
    second = fixture(
        identity="doc-2",
        context="The launch code is red falcon. Keep it safe.",
        answer="red falcon",
    )

    def mapper_evidence():
        return {
            "sha256": "c" * 64,
            "metadata": {
                "source_model_id": qa.SOURCE_ID,
                "source_revision": qa.SOURCE_REVISION,
                "target_model_id": qa.TARGET_ID,
                "target_revision": qa.TARGET_REVISION,
                "test_accessed": False,
            },
        }

    rows = []
    for item, wrong, target_prediction in (
        (first, second, "blue heron"),
        (second, first, "wrong"),
    ):
        common = {
            "fixture_id": item["fixture_id"],
            "prefix_token_sha256": item["prefix_token_sha256"],
            "query_suffix_token_sha256": item["query_suffix_token_sha256"],
            "captured_prefix_tokens": len(item["prefix_token_ids"]),
        }
        native_common = {
            **common,
            "native_prefix_forward_lengths": [len(item["prefix_token_ids"])],
        }
        rows.extend(
            [
                {**native_common, "arm": "source_native", "condition": "base", "prediction": item["answer"]},
                {
                    **common,
                    "arm": "mapped",
                    "condition": "base",
                    "prediction": item["answer"],
                    "target_prefill_tokens": 0,
                    "target_forward_lengths": [len(item["query_suffix_token_ids"])],
                    "mapper": mapper_evidence(),
                },
                {**native_common, "arm": "target_native", "condition": "base", "prediction": target_prediction},
                {**common, "arm": "target_native", "condition": "no_context", "prediction": "unknown"},
                {
                    **common,
                    "arm": "mapped",
                    "condition": "wrong_cache",
                    "prediction": "unknown",
                    "wrong_cache_fixture_id": wrong["fixture_id"],
                    "target_prefill_tokens": 0,
                    "target_forward_lengths": [len(item["query_suffix_token_ids"])],
                    "mapper": mapper_evidence(),
                },
            ]
        )
    result = qa.summarize_results([first, second], rows)
    indexed = {(item["arm"], item["condition"]): item for item in result["metrics"]}
    assert indexed[("source_native", "base")]["normalized_exact"] == 1.0
    assert indexed[("target_native", "no_context")]["token_f1"] == 0.0
    assert result["primary"]["fixtures"] == 2
    assert result["secondary"]["fixtures"] == 1
    assert result["secondary"]["excluded_native_incorrect"] == 1
    assert result["controls"] == {
        "target_no_context_complete": True,
        "wrong_cache_complete": True,
        "changed_fact_implemented": False,
    }
    assert result["diagnostic_label"] == qa.DIAGNOSTIC_LABEL


def test_runtime_preflight_recomputes_tokenizer_and_all_frozen_query_fields():
    item = fixture()
    qa.validate_fixtures_for_runtime([item], ByteTokenizer())
    tampered = dict(item, query_suffix_token_ids=[1, 2, 3])
    with pytest.raises(AssertionError, match="suffix token IDs"):
        qa.validate_fixtures_for_runtime([tampered], ByteTokenizer())


def test_summary_requires_paired_no_context_and_wrong_cache_controls():
    item = fixture()
    with pytest.raises(AssertionError, match="missing required QA rows"):
        qa.summarize_results([item], [])


def test_mapper_audit_hooks_both_target_surfaces():
    class Handle:
        def __init__(self, hooks, callback):
            self.hooks = hooks
            self.callback = callback

        def remove(self):
            self.hooks.remove(self.callback)

    class Hookable:
        def __init__(self):
            self.hooks = []

        def register_forward_pre_hook(self, callback, with_kwargs=False):
            self.hooks.append(callback)
            return Handle(self.hooks, callback)

        def forward(self):
            for callback in list(self.hooks):
                callback(self, (), {"input_ids": type("Ids", (), {"shape": (1, 7)})()})

    target = Hookable()
    target.model = Hookable()

    class Mapper:
        def __init__(self, invoked):
            self.invoked = invoked

        def map(self, source_cache):
            self.invoked.forward()
            return source_cache

    with pytest.raises(AssertionError, match="target.model"):
        qa._map_with_target_audit(Mapper(target.model), target, "cache")
    assert target.hooks == [] and target.model.hooks == []
