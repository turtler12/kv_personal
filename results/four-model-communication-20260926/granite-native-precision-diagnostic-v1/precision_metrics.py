"""Pure matched metrics for the Granite load-precision diagnostic."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _targets(values: Sequence[Any]) -> list[int]:
    result = list(values)
    if len(result) != 64 or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in result
    ):
        raise ValueError("target IDs must be exactly 64 nonnegative integers")
    return result


def tensor_sha256(value: Any, torch: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + tensor.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def summarize_logits(
    logits: Any, target_ids: Sequence[Any], torch: Any
) -> dict[str, Any]:
    targets = _targets(target_ids)
    if (
        not isinstance(logits, torch.Tensor)
        or tuple(logits.shape[:2]) != (1, 64)
        or logits.ndim != 3
        or logits.shape[-1] <= max(targets)
        or not logits.is_floating_point()
        or not bool(torch.isfinite(logits).all())
    ):
        raise ValueError("logits must be finite floating [1,64,vocab]")
    values = logits.detach().float()
    labels = torch.tensor(targets, dtype=torch.long, device=values.device).reshape(
        1, -1
    )
    log_prob = torch.nn.functional.log_softmax(values, dim=-1)
    gold = log_prob.gather(-1, labels[..., None]).squeeze(-1)
    nll = -gold.mean()
    top_scores, top_ids = torch.topk(values, k=2, dim=-1)
    argmax = top_ids[..., 0]
    result = {
        "logits_sha256": tensor_sha256(values, torch),
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "nll": float(nll.item()),
        "gold_log_probabilities": [float(v) for v in gold[0].cpu().tolist()],
        "argmax_ids": [int(v) for v in argmax[0].cpu().tolist()],
        "target_matches": [bool(v) for v in (argmax == labels)[0].cpu().tolist()],
        "target_match_count": int((argmax == labels).sum().item()),
        "top2_ids": [[int(v) for v in row] for row in top_ids[0].cpu().tolist()],
        "top2_scores": [
            [float(v) for v in row] for row in top_scores[0].cpu().tolist()
        ],
        "top2_margins": [
            float(v)
            for v in (top_scores[..., 0] - top_scores[..., 1])[0].cpu().tolist()
        ],
        "target_ids_sha256": canonical([targets]),
    }
    if not math.isfinite(result["nll"]):
        raise ValueError("NLL is nonfinite")
    return result


def compare_logits(
    historical: Any, bf16_loaded: Any, target_ids: Sequence[Any], torch: Any
) -> dict[str, Any]:
    targets = _targets(target_ids)
    if (
        not isinstance(historical, torch.Tensor)
        or not isinstance(bf16_loaded, torch.Tensor)
        or historical.shape != bf16_loaded.shape
        or tuple(historical.shape[:2]) != (1, 64)
    ):
        raise ValueError("matched logits must have identical [1,64,vocab] geometry")
    left, right = historical.detach().float(), bf16_loaded.detach().float()
    if not bool(torch.isfinite(left).all()) or not bool(torch.isfinite(right).all()):
        raise ValueError("matched logits are nonfinite")
    labels = torch.tensor(targets, dtype=torch.long, device=left.device).reshape(1, -1)
    left_log = torch.nn.functional.log_softmax(left, dim=-1)
    right_log = torch.nn.functional.log_softmax(right, dim=-1)
    left_prob, right_prob = left_log.exp(), right_log.exp()
    delta = right - left
    gold_delta = (right_log - left_log).gather(-1, labels[..., None]).squeeze(-1)
    values = {
        "bf16_minus_historical_nll": float(
            (
                -right_log.gather(-1, labels[..., None]).mean()
                + left_log.gather(-1, labels[..., None]).mean()
            ).item()
        ),
        "kl_historical_to_bf16": float(
            torch.nn.functional.kl_div(
                right_log, left_prob, reduction="batchmean"
            ).item()
            / 64
        ),
        "kl_bf16_to_historical": float(
            torch.nn.functional.kl_div(
                left_log, right_prob, reduction="batchmean"
            ).item()
            / 64
        ),
        "maximum_absolute_logit_delta": float(delta.abs().max().item()),
        "rms_logit_delta": float(delta.square().mean().sqrt().item()),
        "gold_log_probability_deltas": [float(v) for v in gold_delta[0].cpu().tolist()],
        "argmax_agreement": [
            bool(v) for v in (left.argmax(-1) == right.argmax(-1))[0].cpu().tolist()
        ],
    }
    if any(not math.isfinite(v) for k, v in values.items() if isinstance(v, float)):
        raise ValueError("matched logit metric is nonfinite")
    return values


def tensor_energy(value: Any, torch: Any, *, gram: bool = False) -> dict[str, Any]:
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError("energy input must be a finite floating tensor")
    work = value.detach().to(dtype=torch.float64)
    rows = work.reshape(-1, work.shape[-1]) if work.ndim >= 2 else work.reshape(-1, 1)
    centered = rows - rows.mean(dim=0, keepdim=True)
    nonzero = torch.count_nonzero(work)
    absolute = work.abs()
    positive = absolute[absolute > 0]
    result = {
        "shape": list(work.shape),
        "dtype": str(value.dtype),
        "finite": True,
        "nonzero": int(nonzero.item()),
        "minimum_nonzero_absolute": float(positive.min().item())
        if positive.numel()
        else None,
        "maximum_absolute": float(absolute.max().item()),
        "rms": float(work.square().mean().sqrt().item()),
        "sum_squares": float(work.square().sum().item()),
        "centered_energy": float(centered.square().sum().item()),
    }
    if gram:
        result["centered_gram_norm"] = float(
            (centered @ centered.T).square().sum().sqrt().item()
        )
    return result


def paired_bootstrap(
    deltas: Sequence[float], *, seed: int, samples: int = 10_000
) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(tuple(deltas), dtype=np.float64)
    if (
        values.ndim != 1
        or values.size < 2
        or not np.isfinite(values).all()
        or samples <= 0
    ):
        raise ValueError("bootstrap requires at least two finite paired deltas")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(samples, values.size))
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "cases": int(values.size),
        "samples": samples,
        "seed": seed,
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "lower": float(lower),
        "upper": float(upper),
        "excludes_zero": bool(lower > 0 or upper < 0),
    }
