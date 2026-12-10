"""Calibrate Mini-to-Small residuals on a deterministic native opening of this request."""

import torch


def prefix_budget(n, head):
    full, extra = divmod(n - head, 64)
    keep = 8 * full + max(0, extra - 56)
    return min(256, head + (keep + 1) // 2)


def design(z, scale):
    a = z.float() / scale
    return torch.cat([a, torch.ones_like(a[:, :1])], 1)


def correction(ids, phi, residual, target_ids, target_phi, penalty):
    """Shrink a document-specific affine correction toward the frozen cross-document prior."""
    assert len(ids) == len(phi) == len(residual) > 0 and len(target_ids) == len(target_phi)
    gram = phi.T @ phi
    gram.diagonal().add_(len(phi) * penalty)
    projection = torch.cholesky_solve(phi.T @ residual, torch.linalg.cholesky(gram))
    affine = target_phi @ projection
    # Every target receives its predicted cache. Repeated token types additionally have
    # an exact-token residual estimate from the native opening, shrunk toward zero.
    vocab, inv = ids.unique(sorted=True, return_inverse=True)
    means = torch.zeros(len(vocab), residual.shape[1], dtype=torch.float32, device=ids.device)
    means.index_add_(0, inv, residual - phi @ projection)
    means /= (torch.bincount(inv, minlength=len(vocab)).float() + 2).unsqueeze(1)
    idx = torch.searchsorted(vocab, target_ids).clamp_max(len(vocab) - 1)
    lexical = means[idx] * (vocab[idx] == target_ids)[:, None]
    return affine, lexical


def predict(ids, z, base, native_opening, prefix_base, weights, selection):
    """Return the prior and the per-request K/V predictions, both with the same true opening."""
    b = len(native_opening)
    assert 0 < b < len(ids) and prefix_base.shape == native_opening.shape
    assert base.shape == (len(ids), 16 * 1024) and z.shape == (len(ids), 64)
    phi = design(z, weights["scale"])
    prior_delta = phi @ weights["prior"]
    residual = native_opening.float() - prefix_base.float() - prior_delta[:b]
    prior = (base.float() + prior_delta).bfloat16()
    adapted = prior.clone()
    ids = torch.as_tensor(ids)
    for parity, choice in enumerate(selection):
        if choice == "prior":
            continue
        penalty, strength, memory = map(float, choice.split("/"))
        group = residual.reshape(b, 16, 1024)[:, parity::2].reshape(b, -1)
        affine, memo = correction(ids[:b], phi[:b], group, ids[b:], phi[b:], penalty)
        original = (base[b:].float() + prior_delta[b:]).reshape(-1, 16, 1024)[:, parity::2]
        adapted[b:].view(-1, 16, 1024)[:, parity::2] = (
            original + (strength * affine + memory * memo).reshape_as(original)
        ).bfloat16()
    for target in (prior, adapted):
        target[:b] = native_opening
    return prior, adapted
