"""Reconstruct the deterministic native document tail from the original frozen plan."""

import copy

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import digest


def fractional_tail(original, numerator, denominator):
    """Increase Small's final contiguous document span by a length-only rule."""
    pilot.check_plan(original)
    assert 0 < numerator < denominator
    plan = copy.deepcopy(original)
    del plan["plan_sha256"]
    plan["prior_tail_plan_sha256"] = original["plan_sha256"]
    plan["repair_policy"] = dict(numerator=numerator, denominator=denominator, keep_existing_tail=True)
    rows = []
    for j in plan["items"]:
        boundary = j["boundary"]
        h = boundary["native_head_tokens"]
        start, stop = boundary["mapped_token_slice"]
        prior = j["repair"]["native_recomputed_original_tokens"]
        doc_length = boundary["mapped_context_tokens"] + prior
        assert start == h and stop - start == doc_length and stop - prior == j["prefix_length"]
        tail = max(prior, doc_length * numerator // denominator)
        n = stop - tail
        boundary.update(mapped_context_tokens=n - h, native_suffix_tokens=len(boundary["input_ids"]) - n)
        j.update(prefix_length=n, source_artifact="mini-" + digest(boundary["input_ids"][:n]))
        j["repair"] = dict(
            native_recomputed_original_tokens=tail,
            source_prefix_tokens=n,
            native_recomputed_document_fraction=tail / doc_length,
            input_ids_unchanged=True,
        )
        assert 0 < n - h and h + boundary["mapped_context_tokens"] + boundary["native_suffix_tokens"] == len(
            boundary["input_ids"]
        )
        rows.append(boundary)
    ledger = plan["quality"]["ledger"]
    ledger["items"] = rows
    ledger["n"] = len(rows)
    if "ledger_sha256" in ledger:
        ledger["ledger_sha256"] = digest({k: v for k, v in ledger.items() if k != "ledger_sha256"})
    return pilot.freeze_plan(plan)
