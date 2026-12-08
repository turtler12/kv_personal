"""CPU token-embedding chunk scorer; consumes model-visible IDs only.

The original BM25 quarter-budget seed and half-budget limit stay fixed. Only
ordering of the additional evidence changes. No teacher state is read here.
"""

from __future__ import annotations

import torch

from kvt_vllm.inkling_evidence_replay import merge_ranges, select_spans
from kvt_vllm.inkling_worker import _require


def expand_seed(selection, order, budget):
    spans = selection["ranges"]
    for i in order:
        candidate = merge_ranges([*spans, selection["ranking"][i]["range"]])
        if sum(b - a for a, b in candidate) <= budget:
            spans = candidate
    return spans


def design(ids, head, end, tokenizer, table, idf):
    selection = select_spans(ids, head, end, tokenizer, budget=8192)
    budget = min(8192, (end - head) // 2)
    token_ids = torch.tensor(ids, dtype=torch.long)
    _require(
        int(token_ids.max()) < len(table) and table.ndim == 2 and table.shape[1] <= 128,
        "invalid compact vocabulary table",
    )
    vectors = table[token_ids].float()
    weights = idf[token_ids].float()
    query = (vectors[end:] * weights[end:, None]).sum(0) / weights[end:].sum().clamp_min(1e-6)
    query = torch.nn.functional.normalize(query, dim=0)
    features = []
    scores = torch.tensor([row["score"] for row in selection["ranking"]])
    for row in selection["ranking"]:
        a, b = row["range"]
        chunk = (vectors[a:b] * weights[a:b, None]).sum(0) / weights[a:b].sum().clamp_min(1e-6)
        chunk = torch.nn.functional.normalize(chunk, dim=0)
        distance = (end - (a + b) / 2) / max(1, end - head)
        features.append(
            torch.cat(
                (
                    query * chunk,
                    (query - chunk).abs(),
                    torch.tensor(
                        [float(torch.log1p(torch.tensor(row["score"]))), distance, distance**2, (b - a) / 256]
                    ),
                )
            )
        )
    baseline_order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return dict(
        features=torch.stack(features),
        selection=selection,
        budget=budget,
        baseline_order=baseline_order,
        baseline_spans=expand_seed(selection, baseline_order, budget),
    )


def choose(row, scores, strength):
    _require(strength in (0.0, 0.25, 0.5, 1.0), "unfrozen semantic mixture")
    if strength == 0:
        return row["baseline_spans"]
    baseline = {i: r for r, i in enumerate(row["baseline_order"])}
    learned = {i: r for r, i in enumerate(sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i)))}
    order = sorted(baseline, key=lambda i: (-((1 - strength) / (5 + baseline[i]) + strength / (5 + learned[i])), i))
    target = sum(b - a for a, b in row["baseline_spans"])
    spans = expand_seed(row["selection"], order, target)
    left = target - sum(b - a for a, b in spans)
    # Spend exactly the reference token count; preserve the original seed.
    for i in order:
        if not left:
            break
        a, b = row["selection"]["ranking"][i]["range"]
        cursor = a
        for c, d in [*spans, [b, b]]:
            if d <= cursor:
                continue
            stop = min(b, c)
            if stop > cursor and left:
                take = min(left, stop - cursor)
                spans = merge_ranges([*spans, [cursor, cursor + take]])
                left -= take
            cursor = max(cursor, d)
            if cursor >= b:
                break
    _require(left == 0, "semantic selector failed exact reference token count")
    return spans


def mass_in(spans, starts, ends, mass):
    return sum(
        float(p) * sum(max(0, min(b, d) - max(a, c)) for a, b in spans) / (d - c)
        for c, d, p in zip(starts, ends, mass, strict=True)
    )
