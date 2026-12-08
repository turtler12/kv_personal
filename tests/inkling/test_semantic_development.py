import copy

import torch
from test_selective_donor import Tokenizer, original, positions

from kvt_vllm import inkling_semantic_development as d
from kvt_vllm.inkling_selective_donor import validate_job
from kvt_vllm.inkling_semantic_selector import design


def state():
    generator = torch.Generator().manual_seed(14)
    return dict(
        table=torch.randn(9000, 64, generator=generator).bfloat16(),
        idf=torch.ones(9000),
        center=torch.zeros(132),
        scale=torch.ones(132),
        weight=torch.randn(132, generator=generator),
        strength=1.0,
    )


def test_selected_spans_preserve_native_budget_and_identical_control_suffix():
    job, model, tokenizer = original(), state(), Tokenizer()
    result = d.select(job, tokenizer, model)
    validate_job(result)
    reference = design(job["boundary"]["input_ids"], 12, job["prefix_length"], tokenizer, model["table"], model["idf"])
    selected = result["semantic_selector"]["selected_spans"]
    assert sum(b - a for a, b in selected) == sum(b - a for a, b in reference["baseline_spans"])
    assert positions(selected) == positions(result["selective"]["small_native_evidence_spans"])
    assert result["replay"]["compressed_input_ids"][12:] == result["boundary"]["input_ids"][result["prefix_length"] :]
    assert result["generation"] == job["generation"]
    assert result["semantic_selector"]["frozen_baseline_route"].keys() == {"route", "reason"}
    assert result["semantic_selector"]["policy"]["baseline_router_changed"] is False


def test_no_answer_or_message_field_enters_selection():
    job, model, tokenizer = original(), state(), Tokenizer()
    other = copy.deepcopy(job)
    other["answer"] = "do not select using this"
    other["messages"] = [{"content": "changed labels"}]
    left, right = d.select(job, tokenizer, model), d.select(other, tokenizer, model)
    for key in ["semantic_selector", "selective", "memory", "boundary"]:
        assert left[key] == right[key]
