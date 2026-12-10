"""Numerical differences for complete state tensors, never an equivalence waiver."""

import math

import torch

from kvt_vllm.inkling_worker import _require


def difference(actual, expected):
    _require(actual.shape == expected.shape and actual.dtype == expected.dtype,
             'state geometry or dtype differs')
    a, b = actual.detach().cpu().double(), expected.detach().cpu().double()
    finite = torch.isfinite(a) & torch.isfinite(b)
    bad = int((~finite).sum())
    delta = a[finite]-b[finite]
    count = delta.numel()
    error = float(delta.square().sum())
    energy = float(b[finite].square().sum())
    return dict(exact=torch.equal(actual.cpu(), expected.cpu()), elements=a.numel(),
                finite_elements=count, nonfinite_elements=bad,
                unequal_elements=int((a != b).sum()), squared_error=error,
                reference_squared_norm=energy,
                max_absolute_error=float(delta.abs().max()) if count else None,
                rms_error=math.sqrt(error/count) if count else None,
                relative_l2=math.sqrt(error/energy) if energy else (0.0 if error == 0 else None))
