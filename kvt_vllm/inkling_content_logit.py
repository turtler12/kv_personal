"""Fixed native answer-content decisions, excluding deterministic chat markers."""

import hashlib

QUOTAS = {
    "fit": {"legal_train": 5, "quality_train": 14, "wiki_train": 13},
    "calibration": {"legal_train": 3, "quality_train": 7, "wiki_train": 6},
}
ORDINALS = (1, 8, 32, 64)
GENERATION_TOKENS = 96


def select_rows(records):
    """Membership is fixed by UID hash, never by generated outputs or loss."""
    chosen = []
    assert len({r["uid"] for r in records}) == len(records)
    for split, quotas in QUOTAS.items():
        for family, count in quotas.items():
            group = [r for r in records if r["split"] == split and r["family"] == family]
            assert len(group) >= count
            chosen += sorted(group, key=lambda r: hashlib.sha256(r["uid"].encode()).hexdigest())[:count]
    return chosen


def content_terminals(prompt, generated, tokenizer, special_ids):
    """Use fixed ordinary-token ordinals on the actual native reasoning/answer stream."""
    assert prompt and prompt[-1] == 200010
    assert generated and len(generated) <= GENERATION_TOKENS
    if generated[0] != 200001:
        return dict(eligible=False, reason="native response did not begin message_model", terminals=[])
    lexical = []
    channel = None
    for offset, token in enumerate(generated[1:], start=1):
        if token in (200008, 200004):
            channel = "reasoning" if token == 200008 else "answer"
            continue
        if token in (200006, 200010, 199999):
            break
        if token in special_ids or channel is None:
            return dict(eligible=False, reason="unsupported native channel/control sequence", terminals=[])
        if tokenizer.decode([token], skip_special_tokens=False).strip():
            lexical.append((offset, channel))
    terminals = []
    for ordinal in ORDINALS:
        if len(lexical) >= ordinal:
            offset, channel = lexical[ordinal - 1]
            terminals.append(
                dict(
                    kind=f"native_{channel}_{ordinal}",
                    channel=channel,
                    length=len(prompt) + offset,
                    next_gold_id=generated[offset],
                    generated_offset=offset,
                    content_ordinal=ordinal,
                )
            )
    return dict(
        eligible=bool(terminals),
        terminals=terminals,
        available_content_tokens=len(lexical),
        missing_ordinals=[n for n in ORDINALS if len(lexical) < n],
        reason=None if terminals else "no ordinary content token",
    )
