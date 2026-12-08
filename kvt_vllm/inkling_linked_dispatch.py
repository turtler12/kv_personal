"""Posthoc input-only choice between two already measured linked selectors."""

from __future__ import annotations

from kvt_vllm.inkling_linked_anchors import occurrences

POLICY = dict(
    name="linked-repeated-multiword-dispatch-v1",
    branch="v2 iff an existing rare query phrase of at least two words occurs in two distinct context cells; otherwise v1",
    chunk_tokens=128,
    minimum_phrase_words=2,
    minimum_distinct_cells=2,
    original_lexical_router_unchanged=True,
    posthoc_development=True,
    parameter_sweep=False,
    task_id_answer_or_output_features=False,
)


def from_cells(texts, question):
    anchors = occurrences(texts, question)
    repeated = [
        a
        for a in anchors
        if len(a["phrase"]) >= POLICY["minimum_phrase_words"]
        and len({r["cells"][0] for r in a["occurrences"]}) >= POLICY["minimum_distinct_cells"]
    ]
    return dict(
        variant="v2" if repeated else "v1",
        reason="repeated_multiword_query_anchor" if repeated else "no_repeated_multiword_query_anchor",
        matched_anchors=repeated,
        rare_anchor_count=len(anchors),
    )


def dispatch(input_ids, native_head_tokens, prefix_length, tokenizer):
    """Only actual prompt IDs/positions enter; no metadata, labels or model outputs."""
    if not 0 <= native_head_tokens < prefix_length < len(input_ids):
        raise ValueError("invalid original head/context/question boundary")
    spans = [
        (a, min(a + POLICY["chunk_tokens"], prefix_length))
        for a in range(native_head_tokens, prefix_length, POLICY["chunk_tokens"])
    ]
    texts = tokenizer.decode_batch([input_ids[a:b] for a, b in spans], skip_special_tokens=False)
    question = tokenizer.decode(input_ids[prefix_length:], skip_special_tokens=False)
    return dict(from_cells(texts, question), context_cells=len(spans))
