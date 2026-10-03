"""Rank-four objective adapter over the frozen coverage training core."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


RANK4_ARM = "rank4"
RANKING_COEFFICIENT = 4.0


def _variant_backward(
    torch: Any,
    base: Any,
    runtime: Any,
    adapter: Any,
    matching: Any,
    crossed: Any,
    *,
    purpose_prefix: str,
) -> dict[str, float]:
    return base._variant_backward(
        torch, runtime, adapter, matching, crossed,
        ranking_coefficient=RANKING_COEFFICIENT, purpose_prefix=purpose_prefix,
    )


def run_matched_arm(
    torch: Any,
    base: Any,
    runtime: Any,
    adapter: Any,
    pairs: Sequence[Any],
    *,
    arm: str,
    schedule: Sequence[str],
    observer: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the frozen broad schedule with ranking coefficient four."""

    base.validate_pairs(torch, pairs)
    if arm != RANK4_ARM:
        raise base.PairTrainingError("rank4 trainer accepts only the rank4 arm")
    parameters = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    if not parameters or any(
        parameter.dtype != torch.float32 or not bool(torch.isfinite(parameter).all())
        for parameter in parameters
    ):
        raise base.PairTrainingError("adapter trainable parameters must be finite FP32")
    indexed = {pair.case_id: pair for pair in pairs}
    if len(schedule) != base.UPDATES or any(case_id not in indexed for case_id in schedule):
        raise base.PairTrainingError("rank4 schedule changed")
    optimizer = torch.optim.AdamW(
        parameters, lr=base.LR, eps=1e-6, weight_decay=0.01, foreach=False
    )
    adapter.train()
    records = []
    for step, case_id in enumerate(schedule, 1):
        pair = indexed[case_id]
        optimizer.zero_grad(set_to_none=True)
        original = _variant_backward(
            torch, base, runtime, adapter, pair.original, pair.counterfactual,
            purpose_prefix=f"step-{step:05d}:original",
        )
        counterfactual = _variant_backward(
            torch, base, runtime, adapter, pair.counterfactual, pair.original,
            purpose_prefix=f"step-{step:05d}:counterfactual",
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters, base.CLIP_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        preclip = float(grad_norm)
        record = {
            "step": step, "epoch": 1 + (step - 1) // base.PAIR_COUNT,
            "case_id": pair.case_id, "category": pair.category, "arm": arm,
            "ranking_coefficient": RANKING_COEFFICIENT,
            "ranking_margin": base.RANKING_MARGIN, "grad_norm": preclip,
            "pre_clip_grad_norm": preclip,
            "clip_norm": base.CLIP_NORM,
            "clip_applied": preclip > base.CLIP_NORM,
            "clip_scale": min(1.0, base.CLIP_NORM / (preclip + 1e-6)),
            "original": original, "counterfactual": counterfactual,
            "mapped_forward_count": 4, "teacher_forward_count": 2,
            "optimizer_updates": 1,
        }
        if not math.isfinite(preclip):
            raise base.PairTrainingError("rank4 gradient norm became nonfinite")
        records.append(record)
        if observer is not None:
            observer(record)
    return {
        "arm": arm, "updates": len(records), "epochs": base.EPOCHS,
        "case_count": len(pairs), "schedule_case_ids": list(schedule),
        "ranking_coefficient": RANKING_COEFFICIENT, "fresh_optimizer": True,
        "optimizer": {"name": "AdamW", "lr": base.LR, "eps": 1e-6,
                      "weight_decay": 0.01, "foreach": False},
        "mapped_forward_count": 4 * len(records),
        "teacher_forward_count": 2 * len(records), "records": records,
        "quality_certified": False, "promotion_allowed": False,
    }


def rank4_core(base: Any) -> Any:
    """Return a module-shaped compatibility object without mutating the frozen core."""

    required = (
        "PairTrainingError", "PairVariant", "PairedCase", "TeacherResult",
        "MappedResult", "PairRuntime", "validate_pairs", "token_normalized_ranking_loss",
        "_variant_backward", "UPDATES", "EPOCHS", "PAIR_COUNT", "LR", "CLIP_NORM",
        "RANKING_MARGIN",
    )
    if any(not hasattr(base, name) for name in required):
        raise RuntimeError("frozen coverage pair core is incomplete")
    values = {name: getattr(base, name) for name in required}
    values.update({
        "ARMS": {RANK4_ARM: RANKING_COEFFICIENT},
        "run_matched_arm": lambda torch, runtime, adapter, pairs, **kwargs: run_matched_arm(
            torch, base, runtime, adapter, pairs, **kwargs
        ),
    })
    return SimpleNamespace(**values)


__all__ = ["RANK4_ARM", "RANKING_COEFFICIENT", "rank4_core", "run_matched_arm"]
