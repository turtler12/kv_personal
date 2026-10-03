"""Matched fixed/routed training core for learned source-layer routing."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Callable, Mapping, Sequence


UPDATES = 128
OPTIMIZATION_CASES = 32
EPOCHS = 4
BASE_LR = 3e-5
ROUTER_LR = 3e-3
EPS = 1e-6
WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
ARMS = ("fixed", "routed")
CATEGORIES = ("comparison", "lookup", "prose", "relation")


class RoutingTrainingError(RuntimeError):
    """The fixed/routed training contract changed."""


def validate_schedule(pairs: Sequence[Any], schedule: Sequence[str]) -> dict[str, Any]:
    if len(pairs) != OPTIMIZATION_CASES:
        raise RoutingTrainingError("training requires exactly 32 optimization cases")
    indexed_any = {getattr(pair, "case_id", None): pair for pair in pairs}
    if len(indexed_any) != OPTIMIZATION_CASES or None in indexed_any:
        raise RoutingTrainingError("optimization case IDs must be distinct and nonempty")
    indexed = {str(case_id): pair for case_id, pair in indexed_any.items()}
    counts = {category: 0 for category in CATEGORIES}
    for pair in pairs:
        category = getattr(pair, "category", None)
        if category not in counts:
            raise RoutingTrainingError("optimization category changed")
        counts[category] += 1
    if counts != {category: 8 for category in CATEGORIES}:
        raise RoutingTrainingError("training requires eight cases per category")
    if (
        len(schedule) != UPDATES
        or any(case_id not in indexed for case_id in schedule)
        or any(schedule.count(case_id) != EPOCHS for case_id in indexed)
    ):
        raise RoutingTrainingError("training schedule must use every case exactly four times")
    return indexed


def _finite_parameters(torch: Any, parameters: Sequence[Any], label: str) -> None:
    if not parameters or any(
        parameter.dtype != torch.float32 or not bool(torch.isfinite(parameter).all())
        for parameter in parameters
    ):
        raise RoutingTrainingError(f"{label} parameters must be finite FP32")


def _gradient_norm(torch: Any, parameters: Sequence[Any]) -> float:
    squares = [parameter.grad.detach().float().square().sum() for parameter in parameters
               if parameter.grad is not None]
    if not squares:
        return 0.0
    return float(torch.stack(squares).sum().sqrt())


def build_optimizer(
    torch: Any, base_parameters: Sequence[Any], router_parameters: Sequence[Any], arm: str
) -> Any:
    """Construct the exact arm-specific optimizer parameter groups."""

    if arm not in ARMS:
        raise RoutingTrainingError("unknown routing arm")
    groups: list[dict[str, Any]] = [{
        "params": list(base_parameters),
        "lr": BASE_LR,
        "weight_decay": WEIGHT_DECAY,
        "name": "base_adapter",
    }]
    if arm == "routed":
        groups.append({
            "params": list(router_parameters),
            "lr": ROUTER_LR,
            "weight_decay": 0.0,
            "name": "source_layer_router",
        })
    optimizer = torch.optim.AdamW(groups, eps=EPS, foreach=False)
    observed = [
        {
            "name": group.get("name"),
            "lr": group["lr"],
            "weight_decay": group["weight_decay"],
            "parameter_count": sum(parameter.numel() for parameter in group["params"]),
        }
        for group in optimizer.param_groups
    ]
    expected = [{
        "name": "base_adapter", "lr": BASE_LR, "weight_decay": WEIGHT_DECAY,
        "parameter_count": sum(parameter.numel() for parameter in base_parameters),
    }]
    if arm == "routed":
        expected.append({
            "name": "source_layer_router", "lr": ROUTER_LR, "weight_decay": 0.0,
            "parameter_count": sum(parameter.numel() for parameter in router_parameters),
        })
    if observed != expected or optimizer.defaults.get("eps") != EPS:
        raise RoutingTrainingError("optimizer parameter groups changed")
    return optimizer


def run_routing_arm(
    torch: Any,
    pair_train: Any,
    runtime: Any,
    adapter: Any,
    pairs: Sequence[Any],
    schedule: Sequence[str],
    *,
    arm: str,
    pair_loader: Callable[[str], Any] | None = None,
    observer: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one exact 128-update fixed or routed arm."""

    if arm not in ARMS:
        raise RoutingTrainingError("unknown routing arm")
    indexed = validate_schedule(pairs, schedule)
    base_parameters = [parameter for parameter in adapter.base.parameters() if parameter.requires_grad]
    router_parameters = list(adapter.router.parameters())
    _finite_parameters(torch, base_parameters, "base adapter")
    _finite_parameters(torch, router_parameters, "router")
    route_initial = adapter.router.route_weights.detach().clone()
    if not torch.equal(route_initial, adapter.router.initial_routes):
        raise RoutingTrainingError("routing arm did not start at exact parent selection")
    for parameter in router_parameters:
        parameter.requires_grad_(arm == "routed")
    optimizer = build_optimizer(torch, base_parameters, router_parameters, arm)
    trainable = base_parameters + (router_parameters if arm == "routed" else [])
    records = []
    adapter.train()
    for step, case_id in enumerate(schedule, 1):
        expected_pair = indexed[case_id]
        context = nullcontext(expected_pair) if pair_loader is None else pair_loader(case_id)
        with context as pair:
            if pair is None:
                raise RoutingTrainingError("streamed pair loader returned no pair")
            if (
                getattr(pair, "case_id", None) != case_id
                or getattr(pair, "category", None) != getattr(expected_pair, "category", None)
            ):
                raise RoutingTrainingError("streamed pair identity or category changed")
            optimizer.zero_grad(set_to_none=True)
            original = pair_train._variant_backward(
                torch, runtime, adapter, pair.original, pair.counterfactual,
                ranking_coefficient=1.0, purpose_prefix=f"step-{step:05d}:original",
            )
            counterfactual = pair_train._variant_backward(
                torch, runtime, adapter, pair.counterfactual, pair.original,
                ranking_coefficient=1.0, purpose_prefix=f"step-{step:05d}:counterfactual",
            )
        del pair
        route_grad = adapter.router.route_weights.grad
        if arm == "routed":
            if (
                route_grad is None
                or not bool(torch.isfinite(route_grad).all())
                or int(torch.count_nonzero(route_grad)) == 0
            ):
                raise RoutingTrainingError("routed update lacks a finite nonzero routing gradient")
            route_grad_norm = float(torch.linalg.vector_norm(route_grad.float()))
            route_grad_nonzero = int(torch.count_nonzero(route_grad))
            route_row_norms = torch.linalg.vector_norm(route_grad.float(), dim=1)
            route_grad_nonzero_rows = int(torch.count_nonzero(route_row_norms))
            route_grad_min_row_norm = float(route_row_norms.min())
            route_grad_max_row_norm = float(route_row_norms.max())
        else:
            if route_grad is not None:
                raise RoutingTrainingError("fixed-arm router accumulated a gradient")
            route_grad_norm = 0.0
            route_grad_nonzero = 0
            route_grad_nonzero_rows = 0
            route_grad_min_row_norm = 0.0
            route_grad_max_row_norm = 0.0
        base_preclip = _gradient_norm(torch, base_parameters)
        router_preclip = _gradient_norm(torch, router_parameters) if arm == "routed" else 0.0
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable, CLIP_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        if arm == "routed":
            adapter.project_router_()
        if not torch.allclose(
            adapter.router.route_weights.sum(1),
            torch.ones(adapter.router.target_layers, device=adapter.router.route_weights.device),
            atol=1e-6,
            rtol=0,
        ) or bool((adapter.router.route_weights < 0).any()):
            raise RoutingTrainingError("post-step routing projection failed")
        preclip = float(grad_norm)
        if not math.isfinite(preclip) or preclip <= 0:
            raise RoutingTrainingError("combined gradient norm must be finite and positive")
        record = {
            "step": step,
            "epoch": 1 + (step - 1) // OPTIMIZATION_CASES,
            "case_id": case_id,
            "category": expected_pair.category,
            "arm": arm,
            "ranking_coefficient": 1.0,
            "pre_clip_grad_norm": preclip,
            "base_pre_clip_grad_norm": base_preclip,
            "router_pre_clip_grad_norm": router_preclip,
            "clip_norm": CLIP_NORM,
            "clip_applied": preclip > CLIP_NORM,
            "route_grad_norm": route_grad_norm,
            "route_grad_nonzero": route_grad_nonzero,
            "route_grad_nonzero_rows": route_grad_nonzero_rows,
            "route_grad_min_row_norm": route_grad_min_row_norm,
            "route_grad_max_row_norm": route_grad_max_row_norm,
            "route_projected": arm == "routed",
            "original": original,
            "counterfactual": counterfactual,
            "mapped_forward_count": 4,
            "teacher_forward_count": 2,
            "optimizer_updates": 1,
        }
        if observer is not None:
            observer(record)
        records.append(record)
    changed = int(torch.count_nonzero(adapter.router.route_weights.detach() != route_initial))
    if arm == "fixed" and changed != 0:
        raise RoutingTrainingError("fixed arm changed routing weights")
    if arm == "routed" and changed == 0:
        raise RoutingTrainingError("routed arm never left the parent route")
    return {
        "arm": arm,
        "updates": UPDATES,
        "epochs": EPOCHS,
        "case_count": OPTIMIZATION_CASES,
        "schedule_case_ids": list(schedule),
        "ranking_coefficient": 1.0,
        "fresh_optimizer": True,
        "optimizer": {
            "name": "AdamW",
            "eps": EPS,
            "foreach": False,
            "base_lr": BASE_LR,
            "base_weight_decay": WEIGHT_DECAY,
            "router_lr": ROUTER_LR if arm == "routed" else None,
            "router_weight_decay": 0.0 if arm == "routed" else None,
            "parameter_groups": [
                {
                    "name": group.get("name"),
                    "lr": group["lr"],
                    "weight_decay": group["weight_decay"],
                    "parameter_count": sum(parameter.numel() for parameter in group["params"]),
                }
                for group in optimizer.param_groups
            ],
        },
        "mapped_forward_count": 4 * UPDATES,
        "teacher_forward_count": 2 * UPDATES,
        "route_changed_coefficients": changed,
        "records": records,
        "quality_certified": False,
        "promotion_allowed": False,
    }


__all__ = [
    "ARMS",
    "BASE_LR",
    "CLIP_NORM",
    "ROUTER_LR",
    "RoutingTrainingError",
    "build_optimizer",
    "run_routing_arm",
    "validate_schedule",
]
