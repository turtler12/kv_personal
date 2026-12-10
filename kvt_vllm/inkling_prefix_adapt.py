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
