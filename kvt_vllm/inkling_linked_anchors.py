"""Posthoc development variant: preserve occurrences of rare input query phrases.

Only original token IDs and the tokenizer enter selection. Direct phrase hits
get their containing cell plus the following cell, so associated values survive
cell boundaries. Remaining cells retain the linked graph and uniform coverage.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter

from kvt_vllm.inkling_evidence_replay import STOP, merge_ranges
from kvt_vllm.inkling_linked_evidence import POLICY as LINKED_POLICY
from kvt_vllm.inkling_linked_evidence import rank_cells
from kvt_vllm.inkling_linked_evidence import select as linked_select
from kvt_vllm.inkling_selective_donor import selected_job

POLICY = dict(
    LINKED_POLICY,
    name="linked-rare-phrase-3072-v2",
    direct_fraction=0.5,
    remaining_graph_fraction=0.5,
    phrase_words=4,
    maximum_anchors=8,
    occurrence_limit=12,
    neighboring_cells_after=1,
    posthoc_development=True,
)


def occurrences(texts, question):
    """Return rare phrase occurrences, including hits crossing decoded cell edges."""
    text = "".join(texts).casefold()
    ends, position = [], 0
    for piece in texts:
        position += len(piece.casefold())
        ends.append(position)
    words = re.findall(r"\w+", question.casefold())
    candidates = []
    seen = set()
    for width in range(POLICY["phrase_words"], 0, -1):
        for q in range(len(words) - width + 1):
            phrase = tuple(words[q : q + width])
            informative = [w for w in phrase if len(w) > 1 and w not in STOP]
            if (
                phrase in seen
                or (width > 1 and len(informative) < 2)
                or (width == 1 and (not informative or len(phrase[0]) < 4))
            ):
                continue
            seen.add(phrase)
            pattern = re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, phrase)) + r"(?!\w)")
            hits = []
            for match in pattern.finditer(text):
                hits.append((match.start(), match.end()))
                if len(hits) > POLICY["occurrence_limit"]:
                    break
            if hits and len(hits) <= POLICY["occurrence_limit"]:
                candidates.append((phrase, hits, q))
    candidates.sort(key=lambda r: (-len(r[0]), len(r[1]), r[2]))
    anchors, covered = [], []
    for phrase, hits, _ in candidates:
        # A shorter phrase must not spend the budget twice on the same hits.
        remaining = [(a, b) for a, b in hits if not any(c <= a and b <= d for c, d in covered)]
        if not remaining:
            continue
        rows = []
        for a, b in remaining:
            first, last = bisect.bisect_right(ends, a), bisect.bisect_right(ends, b - 1)
            rows.append(dict(chars=[a, b], cells=list(range(first, last + 1)), neighbor=min(len(texts) - 1, last + 1)))
        anchors.append(dict(phrase=list(phrase), occurrences=rows))
        covered.extend(remaining)
        if len(anchors) == POLICY["maximum_anchors"]:
            break
    return anchors


def choose(texts, question, slots):
    if slots < 2 or slots > len(texts):
        raise ValueError("invalid linked cell budget")
    direct, distance = rank_cells(texts, question)
    ranked = sorted(range(len(texts)), key=lambda i: (distance.get(i, 99), -direct[i], i))
    anchors = occurrences(texts, question)
    chosen = {0, len(texts) - 1}
    direct_limit = min(slots - 2, int(slots * POLICY["direct_fraction"]))
    added = []
    # Keep each occurrence and its value-neighbor together. Phrase anchors
    # precede singleton terms; overlapping phrase hits spend the budget once.
    covered = []
    for minimum, maximum in ((2, POLICY["phrase_words"]), (1, 1)):
        hits = [a["occurrences"] for a in anchors if minimum <= len(a["phrase"]) <= maximum]
        ordered = [rows[k] for k in range(max(map(len, hits), default=0)) for rows in hits if k < len(rows)]
        for row in ordered:
            a, b = row["chars"]
            if any(max(a, c) < min(b, d) for c, d in covered):
                continue
            extra = set([*row["cells"], row["neighbor"]]) - chosen
            if len(added) + len(extra) <= direct_limit:
                chosen.update(extra)
                added.extend(sorted(extra))
                covered.append((a, b))
    graph_quota = int((slots - len(chosen)) * POLICY["remaining_graph_fraction"])
    graph = [i for i in ranked if i not in chosen and (i in distance or direct[i] > 0)][:graph_quota]
    chosen.update(graph)
    count = slots - len(chosen)
    for k in range(count):
        chosen.add((2 * k + 1) * len(texts) // (2 * count))
    for i in ranked:
        if len(chosen) == slots:
            break
        chosen.add(i)
    scores = [direct[i] + (8 / (1 + distance[i]) if i in distance else 0) for i in range(len(texts))]
    return (
        sorted(chosen),
        scores,
        dict(
            anchors=anchors, direct_cells=added, graph_cells=graph, reached=len(distance), selected_cells=sorted(chosen)
        ),
    )


def select(job, tokenizer):
    b = job["boundary"]
    ids, head, end = b["input_ids"], b["native_head_tokens"], job["prefix_length"]
    budget = min(POLICY["evidence_budget"], (end - head) // 2)
    width = POLICY["chunk_tokens"]
    cells = [(p, min(p + width, end)) for p in range(head, end, width)]
    texts = tokenizer.decode_batch([ids[a:z] for a, z in cells], skip_special_tokens=False)
    chosen, scores, diagnostic = choose(texts, tokenizer.decode(ids[end:], skip_special_tokens=False), budget // width)
    if not diagnostic["anchors"]:
        # No rare query match: preserve the established graph/uniform policy exactly.
        baseline = linked_select(job, tokenizer)
        chosen = baseline["linked_evidence"]["selected_cells"]
        diagnostic["selected_cells"] = chosen
        diagnostic["no_anchor_baseline_fallback"] = True
    selection = dict(
        ranges=merge_ranges(cells[i] for i in chosen),
        ranking=[dict(range=list(span), score=scores[i]) for i, span in enumerate(cells)],
    )
    actual = selected_job(job, tokenizer, selection, policy=POLICY)
    actual["phrase_anchors"] = dict(
        diagnostic,
        budget=budget,
        cells=len(cells),
        input_only=True,
        posthoc_development=True,
        anchor_counts=dict(Counter(len(a["phrase"]) for a in diagnostic["anchors"])),
    )
    return actual
