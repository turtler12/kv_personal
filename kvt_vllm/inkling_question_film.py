"""Question-only scalar FiLM on fixed-grid global value corrections."""

import torch


def question_feature(ids, positions, table, projection):
    """Caller verifies positions against original rendered user-question spans."""
    assert positions == sorted(set(positions)) and positions
    assert all(type(i) is int and 0 <= i < len(ids) for i in positions)
    rows = table[torch.tensor([ids[i] for i in positions])].float()
    rows = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-6)
    mean = rows.mean(0)
    mean = mean / mean.norm().clamp_min(1e-6)
    return mean @ projection.float()


def gains(feature, weights, *, conditional):
    if conditional:
        z = (feature - weights["mean"]) / weights["scale"]
        x = torch.cat([torch.ones(1), z])
        delta = weights["conditional"] @ x
    else:
        delta = weights["unconditional"]
    return (1 + delta).clamp(0, 2)


def apply(tokens, kv, head, k_map, v_map, value_gain):
    from kvt_vllm.inkling_grid_memory import features

    assert torch.isfinite(torch.as_tensor(value_gain)).all() and 0 <= float(value_gain) <= 2
    x = features(tokens, kv)
    result = kv.float().clone()
    result[head:, 0] += x[head:] @ k_map.float()
    result[head:, 1] += (x[head:] @ v_map.float()) * value_gain
    return result.bfloat16()
