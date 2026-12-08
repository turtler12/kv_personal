"""Question-conditioned multi-hop retrieval using only original input tokens.

A rare term shared by two passages can connect a direct question match to
otherwise unrelated evidence. Reserve part of the budget for uniform coverage
of documents where the answer depends on a global distribution.
"""

from collections import Counter, defaultdict
from math import log1p

from kvt_vllm.inkling_evidence_replay import merge_ranges, terms
from kvt_vllm.inkling_selective_donor import POLICY as BASE_POLICY
from kvt_vllm.inkling_selective_donor import selected_job

POLICY = dict(
    BASE_POLICY,
    name="linked-evidence-3072-v1",
    evidence_budget=3072,
    evidence_fraction=0.5,
    chunk_tokens=128,
    graph_hops=5,
    graph_fraction=0.625,
    donor_total_budget=1024,
)


def rank_cells(documents, question):
    counts = [Counter(terms(text)) for text in documents]
    postings = defaultdict(list)
    for i, counts_i in enumerate(counts):
        for term in counts_i:
            postings[term].append(i)
    n = len(counts)
    query = set(terms(question))
    direct = [
        sum(log1p(n / len(postings[w])) * min(counts_i[w], 2) for w in query.intersection(counts_i))
        for counts_i in counts
    ]
    # Expand only infrequent, directly matched query anchors. Common query
    # words still contribute to lexical ranking, but cannot seed the graph.
    limit = min(12, max(2, n // 32))
    frontier = {i for w in query if 0 < len(postings[w]) <= limit for i in postings[w]}
    distance = {i: 0 for i in frontier}
    for hop in range(1, POLICY["graph_hops"] + 1):
        reached = set()
        for i in frontier:
            for w in counts[i]:
                if 2 <= len(postings[w]) <= limit:
                    reached.update(postings[w])
        frontier = reached.difference(distance)
        if not frontier:
            break
        distance.update({i: hop for i in frontier})
    return direct, distance


def select(job, tokenizer):
    b = job["boundary"]
    ids, head, end = b["input_ids"], b["native_head_tokens"], job["prefix_length"]
    budget = min(POLICY["evidence_budget"], (end - head) // 2)
    width = POLICY["chunk_tokens"]
    cells = [(p, min(p + width, end)) for p in range(head, end, width)]
    texts = tokenizer.decode_batch([ids[a:z] for a, z in cells], skip_special_tokens=False)
    direct, distance = rank_cells(texts, tokenizer.decode(ids[end:], skip_special_tokens=False))
    ranked = sorted(range(len(cells)), key=lambda i: (distance.get(i, 99), -direct[i], i))
    slots = budget // width
    if slots < 2:
        raise ValueError("linked evidence requires at least two context cells")
    # Always include the document's opening and ending instructions. Fill
    # the reserved coverage slots with the midpoints of uniform intervals.
    chosen = {0, len(cells) - 1}
    graph_slots = int(slots * POLICY["graph_fraction"])
    hot = [i for i in ranked if i in distance or direct[i] > 0]
    chosen.update([i for i in hot if i not in chosen][: min(graph_slots, slots - len(chosen))])
    count = slots - len(chosen)
    for k in range(count):
        chosen.add((2 * k + 1) * len(cells) // (2 * count))
    for i in ranked:
        if len(chosen) == slots:
            break
        chosen.add(i)
    ranking = [
        dict(range=list(span), score=direct[i] + (8 / (1 + distance[i]) if i in distance else 0))
        for i, span in enumerate(cells)
    ]
    spans = merge_ranges(cells[i] for i in sorted(chosen))
    actual = selected_job(job, tokenizer, dict(ranges=spans, ranking=ranking), policy=POLICY)
    actual["linked_evidence"] = dict(
        budget=budget, cells=len(cells), reached=len(distance), selected_cells=sorted(chosen), hops=POLICY["graph_hops"]
    )
    return actual
