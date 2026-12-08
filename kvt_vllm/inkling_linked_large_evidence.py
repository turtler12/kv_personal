"""Single larger-budget linked-v1 ablation; selection algorithm and source budget unchanged."""

from kvt_vllm.inkling_evidence_replay import merge_ranges
from kvt_vllm.inkling_linked_evidence import POLICY as BASE_POLICY
from kvt_vllm.inkling_linked_evidence import rank_cells
from kvt_vllm.inkling_selective_donor import selected_job

POLICY = dict(BASE_POLICY, name="linked-evidence-8192-v1", evidence_budget=8192)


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
