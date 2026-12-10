"""Causal fixed-grid Small features refining a full-position shallow Small map."""

import torch

WIDTH = 801
ABLATION = tuple(range(256)) + tuple(range(768, WIDTH))


def previous_slots(length, positions):
    assert positions.ndim == 1 and positions[0] == 0
    assert bool((positions[1:] > positions[:-1]).all()) and int(positions[-1]) < length
    slots = torch.searchsorted(positions, torch.arange(length), right=True) - 1
    assert bool((positions[slots] <= torch.arange(length)).all())
    return slots


def lexical(embeddings, projection):
    assert embeddings.shape[1] == 4608 and projection.shape == (4608, 32)
    return torch.cat([embeddings[i : i + 512].bfloat16() @ projection for i in range(0, len(embeddings), 512)]).float()


def features(early, compact_early, compact_late, positions, slots, lexical_rows, rows, head):
    """No future coarse anchor enters the feature for an original token."""
    at = slots[rows]
    prior = positions[at]
    assert bool((prior <= rows).all())
    drift = compact_early[at].float() - early[prior].float()
    # The protected opening is independently native-prefilled in deployment.
    # Do not depend on its full-prefix vs short-prefill rounding differences.
    drift[prior < head] = 0
    return torch.cat(
        [
            early[rows].flatten(1).float(),
            compact_late[at].flatten(1).float(),
            drift.flatten(1),
            lexical_rows[rows].float(),
            torch.ones(len(rows), 1),
        ],
        1,
    )


def ablated_features(early, lexical_rows):
    """Use shallow state and embeddings only; no compact Small inputs needed."""
    assert early.shape == (len(lexical_rows), 2, 128)
    assert lexical_rows.shape[1] == 32
    return torch.cat(
        [early.flatten(1).float(), torch.zeros(len(early), 512), lexical_rows.float(), torch.ones(len(early), 1)],
        1,
    )


def predict(parent, design, weight, alpha, head, rows):
    out = parent.float().clone()
    selected = rows >= head
    # Keep the calibration GEMM shape, including the protected opening rows.
    delta = (design @ weight.float()).reshape(-1, 2, 128)
    out[selected] += alpha * delta[selected]
    return out.bfloat16()
