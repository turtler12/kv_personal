"""Full-position global memory from deterministic token tables and genuine compressed Small K/V."""

import torch

from kvt_vllm.inkling_periodic_aux import match_previous


def lexical_rows(embeddings, weights):
    current, previous = weights["word"].split(embeddings.shape[-1], dim=0)
    assert embeddings.ndim == 2 and current.shape == previous.shape
    return embeddings @ current, embeddings @ previous


def coarse_rows(native, weights):
    xs = native.reshape(len(native), 8, 2048).transpose(0, 1).contiguous()
    return torch.stack(
        [(torch.bmm(xs, weights["coarse"][:, k]) + weights["coarse_bias"][:, k, None]).transpose(0, 1) for k in (0, 1)],
        1,
    )


def gather_globals(ids, current_table, previous_table, anchors, coarse, bias, lo, hi):
    pos = torch.arange(lo, hi, device=ids.device)
    source = match_previous(anchors, pos)
    exact = (anchors[source] == pos).long()
    word = current_table[ids[lo:hi]].float()
    prior = previous_table[ids[(pos - 1).clamp_min(0)]].float()
    prior[pos == 0] = 0
    lexical = (word + prior + bias.float()).bfloat16().reshape(-1, 8, 2048)
    return (lexical.float() + coarse[source, exact].float()).bfloat16()
