"""Fixed native answer-content decisions, excluding deterministic chat markers."""

import hashlib

QUOTAS = {
    "fit": {"legal_train": 5, "quality_train": 14, "wiki_train": 13},
    "calibration": {"legal_train": 3, "quality_train": 7, "wiki_train": 6},
}
ORDINALS = (1, 4, 8)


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
    """Score the 1st/4th/8th non-whitespace answer-text token on native history."""
    assert prompt and prompt[-1] == 200010  # pinned end_message
    assert generated and len(generated) <= 64
    # This experiment is for plain answer text, never a tool/XML/thinking stream.
    if generated[0] != 200001:
        return dict(eligible=False, reason="native response did not begin message_model", terminals=[])
    try:
        start = generated.index(200004) + 1  # pinned content_text
    except ValueError:
        return dict(eligible=False, reason="no native answer-text header within64 tokens", terminals=[])
    if 200008 in generated[:start]:
        return dict(eligible=False, reason="thinking before answer text; excluded by fixed protocol", terminals=[])
    lexical = []
    for offset in range(start, len(generated)):
        token = generated[offset]
        if token in special_ids:
            break
        if tokenizer.decode([token], skip_special_tokens=False).strip():
            lexical.append(offset)
    terminals = []
    for ordinal in ORDINALS:
        if len(lexical) >= ordinal:
            offset = lexical[ordinal - 1]
            terminals.append(
                dict(
                    kind=f"native_content_{ordinal}",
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
        header_ids=generated[:start],
        reason=None if terminals else "no ordinary content token",
    )
