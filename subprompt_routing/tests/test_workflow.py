from dataclasses import dataclass
import time

import pytest

from subprompt_routing.data import case_hash, make_cases, score
from subprompt_routing.workflow import Router, append_tokens


class Tokenizer:
    def encode(self, text, **_):
        return list(text.encode())


@dataclass
class Prefix:
    kind: str
    length: int
    resident_bytes: int = 0


class Backend:
    tokenizer = Tokenizer()
    device = "cpu"

    def __init__(self, role):
        self.role = role
        self.prefills = []
        self.prompts = []

    def reset_metrics(self):
        pass

    def metrics(self):
        return {}

    def prefill(self, ids):
        self.prefills.append(ids)
        return Prefix("native", len(ids))

    def generate(self, prefix, ids, max_new_tokens):
        prompt = bytes(ids).decode()
        self.prompts.append((prefix.kind, prompt))
        if self.role == "checker":
            text = "PASS" if "Candidate answer (untrusted): correct\n" in prompt else "FAIL"
        else:
            text = "correct" if prefix.kind == "native" else "bad"
        return {"text": text, "truncated": False, "first_token_at": time.perf_counter()}


class Transfer:
    def reset_metrics(self):
        pass

    def metrics(self):
        return {}

    def apply(self, prefix):
        return Prefix("mapped", prefix.length)


def test_adaptive_replays_native_once_and_keeps_checker_native():
    source, target = Backend("checker"), Backend("worker")
    router = Router(source, target, Transfer(), {"max_new_tokens": 20, "checker_tokens": 8})
    result = router.run("document", ["one", "two"], arm="adaptive")
    assert result["fallback_count"] == 2
    assert result["accepted"]
    assert [a["text"] for a in result["answers"]] == ["correct", "correct"]
    assert len(target.prefills) == 1
    assert all(kind == "native" for kind, _ in source.prompts)
    assert [kind for kind, _ in target.prompts] == ["mapped", "native", "mapped", "native"]
    assert all(len(a["attempts"]) == 2 for a in result["answers"])


def test_native_baseline_prefills_each_model_once_for_two_branches():
    source, target = Backend("checker"), Backend("worker")
    router = Router(source, target, Transfer(), {"max_new_tokens": 20, "checker_tokens": 8})
    result = router.run("document", ["one", "two"], arm="native_cached")
    assert len(source.prefills) == len(target.prefills) == 1
    assert source.prefills[0] == target.prefills[0]
    assert result["fallback_count"] == 0


def test_data_seeds_are_reproducible_and_disjoint_and_truncation_fails():
    a = make_cases(5, seed=1)
    assert case_hash(a) == case_hash(make_cases(5, seed=1))
    assert case_hash(a) != case_hash(make_cases(5, seed=2))
    case = a[0]
    answers = [{"text": t["scorer"]["expected"], "truncated": True} for t in case["tasks"]]
    quality, scored = score(case, answers)
    assert quality == 0
    assert not any(r["correct"] for r in scored)


def test_unstable_token_boundary_is_rejected():
    class MergingTokenizer:
        def encode(self, text, **_):
            return [999] if text == "ab" else list(text.encode())
    with pytest.raises(ValueError, match="frozen prefix"):
        append_tokens(MergingTokenizer(), "a", "b")


@pytest.mark.parametrize("raw,complete", [
    ("correct", False),
    ("reasoning</think>\n ", False),
    ("reasoning</think>correct", True),
])
def test_thinking_requires_closed_reasoning_and_nonempty_final_answer(raw, complete):
    class Thinker(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            return {"text": raw, "truncated": False, "first_token_at": time.perf_counter()}

    class ApprovingChecker(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            return {"text": "PASS", "truncated": False, "first_token_at": time.perf_counter()}

    router = Router(ApprovingChecker("checker"), Thinker("worker"), Transfer(),
                    {"max_new_tokens": 20, "checker_tokens": 8, "worker_thinking": True})
    result = router.run("document", ["question"], arm="mapped")
    answer = result["answers"][0]
    assert answer["raw_text"] == raw
    assert answer["format_complete"] == complete
    assert result["accepted"] == complete
    case = {"tasks": [{"scorer": {"type": "exact", "expected": "correct"}}]}
    quality, _ = score(case, result["answers"])
    assert quality == float(complete)


def test_adaptive_retries_incomplete_thinking_and_preserves_failed_attempt():
    class Thinker(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            text = "correct" if prefix.kind == "mapped" else "reasoning</think>correct"
            return {"text": text, "truncated": False, "first_token_at": time.perf_counter()}

    router = Router(Backend("checker"), Thinker("worker"), Transfer(),
                    {"max_new_tokens": 20, "checker_tokens": 8, "worker_thinking": True})
    result = router.run("document", ["question"], arm="adaptive")
    assert result["fallback_count"] == 1
    assert result["accepted"]
    assert result["format_incomplete"] and not result["final_format_incomplete"]
    attempts = result["answers"][0]["attempts"]
    assert [a["format_complete"] for a in attempts] == [False, True]


class ChoiceBackend(Backend):
    def __init__(self, role, source_choice=0):
        super().__init__(role)
        self.source_choice = source_choice

    def choose(self, prefix, ids, labels):
        self.prompts.append((prefix.kind, bytes(ids).decode()))
        index = self.source_choice if self.role == "checker" else int(prefix.kind == "mapped")
        return {"text": labels[index], "truncated": False, "first_token_at": time.perf_counter()}

    def metrics(self):
        return {"model_forward_flops": 100 * len(self.prompts)}


def test_agreement_checker_is_candidate_blind_native_and_reused_after_fallback():
    source, target = ChoiceBackend("checker"), ChoiceBackend("worker")
    router = Router(source, target, Transfer(), {"max_new_tokens": 20, "checker_tokens": 8,
                                               "checker_mode": "source_choice_agreement"})
    result = router.run("document", ["question"], choices=[["correct", "bad"]], arm="adaptive")
    assert len(source.prompts) == 1 and len(target.prompts) == 2
    assert source.prompts[0] == ("native", target.prompts[0][1])
    assert "Candidate answer" not in source.prompts[0][1]
    assert result["estimated_flops"] == 300
    assert result["fallback_count"] == 1 and result["accepted"]
    attempts = result["answers"][0]["attempts"]
    assert [a["checker_pass"] for a in attempts] == [False, True]
    assert attempts[0]["checker_reference"] == attempts[1]["checker_reference"]
    assert attempts[1]["suffix_hash"] == attempts[1]["checker_reference"]["suffix_hash"]


def test_wrong_choice_agreement_is_retained_as_false_accept():
    source, target = ChoiceBackend("checker", source_choice=1), ChoiceBackend("worker")
    router = Router(source, target, Transfer(), {"max_new_tokens": 20, "checker_tokens": 8,
                                               "checker_mode": "source_choice_agreement"})
    result = router.run("document", ["question"], choices=[["correct", "bad"]], arm="mapped")
    assert result["accepted"]
    case = {"tasks": [{"scorer": {"type": "exact", "expected": "correct"}}]}
    quality, answers = score(case, result["answers"])
    assert quality == 0
    assert answers[0]["checker_pass"] and not answers[0]["correct"]


def test_choice_agreement_rejects_free_generation():
    router = Router(Backend("checker"), Backend("worker"), Transfer(),
                    {"checker_mode": "source_choice_agreement"})
    with pytest.raises(ValueError, match="requires closed-choice"):
        router.run("document", ["question"], arm="mapped")


def test_canonical_free_agreement_uses_one_independent_answer_for_retry():
    source, target = Backend("reference"), Backend("worker")
    router = Router(source, target, Transfer(), {"max_new_tokens": 20, "checker_tokens": 32,
        "checker_mode": "source_answer_agreement", "canonical_answers": True})
    result = router.run("document", ["question"], arm="adaptive")
    assert result["accepted"] and result["fallback_count"] == 1
    assert len(source.prompts) == 1 and "Candidate answer" not in source.prompts[0][1]
    assert result["answers"][0]["checker_reference"]["text"] == "correct"
    assert len(result["answers"][0]["attempts"]) == 2


def test_canonical_free_agreement_rejects_truncated_reference():
    class TruncatedReference(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            return {"text": "correct", "truncated": True, "first_token_at": time.perf_counter()}

    router = Router(TruncatedReference("reference"), Backend("worker"), Transfer(),
        {"max_new_tokens": 20, "checker_tokens": 32, "checker_mode": "source_answer_agreement",
         "canonical_answers": True})
    result = router.run("document", ["question"], arm="native_cached")
    assert result["answers"][0]["text"] == "correct"
    assert not result["accepted"]
    assert result["checker_reference_truncated"]
    assert not result["truncated"]


def test_canonical_free_agreement_rejects_equal_but_truncated_worker():
    class TruncatedWorker(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            return {"text": "correct", "truncated": True, "first_token_at": time.perf_counter()}

    router = Router(Backend("reference"), TruncatedWorker("worker"), Transfer(),
        {"max_new_tokens": 20, "checker_tokens": 32, "checker_mode": "source_answer_agreement",
         "canonical_answers": True})
    result = router.run("document", ["question"], arm="native_cached")
    answer = result["answers"][0]
    assert answer["text"] == answer["checker_reference"]["text"] == "correct"
    assert not answer["checker_pass"]
    assert answer["checker_text"] == "FAIL"
    assert not answer["attempts"][0]["checker_pass"]
    assert not result["accepted"]


def test_free_agreement_requires_explicit_canonical_answer_contract():
    router = Router(Backend("reference"), Backend("worker"), Transfer(),
                    {"checker_mode": "source_answer_agreement"})
    with pytest.raises(ValueError, match="canonical_answers"):
        router.run("document", ["question"], arm="mapped")


def test_ledger_evidence_uses_native_fact_queries_once_across_retry():
    class FactSource(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            prompt = bytes(ids).decode()
            self.prompts.append((prefix.kind, prompt))
            text = "44" if "item-aaaaaaaa" in prompt else "55"
            return {"text": text, "truncated": False, "generated_tokens": 3,
                    "first_token_at": time.perf_counter()}

    class SumWorker(Backend):
        def generate(self, prefix, ids, max_new_tokens):
            self.prompts.append((prefix.kind, bytes(ids).decode()))
            return {"text": "99" if prefix.kind == "native" else "98",
                    "truncated": False, "first_token_at": time.perf_counter()}

    source, target = FactSource("reference"), SumWorker("worker")
    router = Router(source, target, Transfer(), {
        "max_new_tokens": 20, "checker_tokens": 32,
        "checker_mode": "ledger_evidence", "canonical_answers": True})
    result = router.run("document", [
        "Add the values of item-aaaaaaaa and item-bbbbbbbb. Return only the integer sum."
    ], arm="adaptive")
    assert result["accepted"] and result["fallback_count"] == 1
    assert len(source.prompts) == len(target.prompts) == 2
    assert all(kind == "native" and "Task: What is the value" in prompt
               and "Candidate answer" not in prompt for kind, prompt in source.prompts)
    answer = result["answers"][0]
    assert answer["checker_reference"]["text"] == "99"
    assert answer["checker_reference"]["reference_kind"] == "computed_from_model_evidence"
    assert [attempt["checker_pass"] for attempt in answer["attempts"]] == [False, True]
    assert answer["attempts"][0]["checker_reference"] == answer["attempts"][1]["checker_reference"]
    assert result["checker_evidence_call_count"] == 2
    assert not result["checker_reference_truncated"]
    assert not result["checker_reference_format_incomplete"]
