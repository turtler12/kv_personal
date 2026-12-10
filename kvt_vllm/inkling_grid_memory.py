"""Map complete Mini document blocks into the fixed compressed Small token grid."""

import torch


def group_indices(n, head, anchors):
    """Distribute each completed block among its slots. Fold a slotless suffix into the last slot."""
    assert anchors.ndim == 1 and anchors.tolist()[:head] == list(range(head)) and 0 < head <= n
    group = torch.arange(n, device=anchors.device)
    slot = head
    for start in range(head, n, 64):
        length = min(64, n - start)
        count = max(0, length - 56)
        expected = list(range(start + min(56, length), start + length))
        assert anchors[slot : slot + count].tolist() == expected
        if count:
            group[start : start + length] = slot + torch.arange(length, device=anchors.device) * count // length
            slot += count
        else:
            group[start:] = slot - 1
    assert slot == len(anchors)
    return group


def pool(values, group, count):
    result = torch.zeros((count, *values.shape[1:]), dtype=torch.float32, device=values.device)
    result.index_add_(0, group, values.float())
    return result / torch.bincount(group, minlength=count).clamp_min(1).view(-1, *([1] * (values.ndim - 1)))


def projected(source, projection):
    assert source.shape[1] == 8704 and projection.shape[0] == 6656
    x = torch.cat([source[:, :1024], source[:, 2048:3072], source[:, 4096:]], 1)
    return x.bfloat16() @ projection


def token_features(mini, pos, group):
    return torch.cat([pool(mini, group, len(pos)), mini[pos].float()], 1)


def features(tokens, kv):
    return torch.cat([tokens, kv.flatten(1).float(), torch.ones_like(tokens[:, :1])], 1)


def apply_weights(tokens, kv, head, k_map, v_map):
    """Keep native opening and all native compact local/conv states."""
    x = features(tokens, kv)
    out = kv.float().clone()
    out[head:, 0] += x[head:] @ k_map.float()
    out[head:, 1] += x[head:] @ v_map.float()
    return out.bfloat16()
