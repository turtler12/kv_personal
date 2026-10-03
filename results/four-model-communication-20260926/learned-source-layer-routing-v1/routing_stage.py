"""Runtime bridge and stage boundary for the source-layer routing study."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


PREPARED_SCHEMA = "learned-source-layer-routing-prepared/v1"
CATEGORIES = ("comparison", "lookup", "prose", "relation")
ARMS = ("fixed", "routed")


class RoutingStageError(RuntimeError):
    """Prepared inputs, runtime behavior, or stage evidence changed."""


def _append(stream: Any, value: Mapping[str, Any]) -> None:
    stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate_prepared(prepared: Mapping[str, Any], canonical_sha256: Callable[[Any], str]) -> None:
    """Validate the frozen 64-case optimization/internal-validation split."""

    if (
        set(prepared) != {
            "corpus", "diagnostic_contract", "directions", "execution_authorized",
            "pairs", "prepared_sha256", "quality_certified", "schedules", "schema",
            "scope", "selection", "source_capture_contract",
        }
        or prepared.get("schema") != PREPARED_SCHEMA
        or prepared.get("quality_certified") is not False
        or prepared.get("execution_authorized") is not False
    ):
        raise RoutingStageError("prepared routing schema changed")
    internal_hash = prepared.get("prepared_sha256")
    body = {key: value for key, value in prepared.items() if key != "prepared_sha256"}
    if not isinstance(internal_hash, str) or canonical_sha256(body) != internal_hash:
        raise RoutingStageError("prepared routing canonical hash changed")
    pairs = prepared.get("pairs")
    selection = prepared.get("selection")
    schedules = prepared.get("schedules")
    directions = prepared.get("directions")
    if (
        not isinstance(pairs, list)
        or len(pairs) != 64
        or not isinstance(selection, Mapping)
        or not isinstance(schedules, Mapping)
        or not isinstance(directions, list)
        or len(directions) != 128
    ):
        raise RoutingStageError("prepared routing inventory changed")
    indexed = {
        row.get("case_id"): row for row in pairs
        if isinstance(row, Mapping) and isinstance(row.get("case_id"), str)
    }
    optimization = selection.get("optimization_case_ids")
    internal = selection.get("internal_validation_case_ids")
    if (
        set(selection) != {
            "all_case_ids", "all_case_ids_sha256", "category_counts_by_split",
            "internal_validation_case_ids", "internal_validation_case_ids_sha256",
            "optimization_case_ids", "optimization_case_ids_sha256", "split_counts",
            "template_families", "template_family_counts_by_split",
        }
        or set(schedules) != {
            "epochs", "fixed", "routed", "schedule_sha256", "updates_per_arm",
        }
        or len(indexed) != 64
        or not isinstance(optimization, list)
        or not isinstance(internal, list)
        or len(optimization) != 32
        or len(internal) != 32
        or len(set(optimization)) != 32
        or len(set(internal)) != 32
        or set(optimization).intersection(internal)
        or set(optimization).union(internal) != set(indexed)
        or selection.get("all_case_ids") != list(indexed)
        or selection.get("all_case_ids_sha256") != canonical_sha256(list(indexed))
        or selection.get("optimization_case_ids_sha256") != canonical_sha256(optimization)
        or selection.get("internal_validation_case_ids_sha256") != canonical_sha256(internal)
        or selection.get("split_counts")
        != {"optimization": 32, "one_use_internal_validation": 32}
        or selection.get("category_counts_by_split")
        != {
            "optimization": {category: 8 for category in CATEGORIES},
            "one_use_internal_validation": {category: 8 for category in CATEGORIES},
        }
    ):
        raise RoutingStageError("prepared routing split changed")
    for case_id, row in indexed.items():
        if set(row) != {
            "case", "case_id", "case_sha256", "category", "question", "split",
            "template_family", "variants",
        } or row.get("case_id") != case_id or not isinstance(row.get("question"), str):
            raise RoutingStageError("prepared pair record changed")
        variants = row.get("variants")
        if not isinstance(variants, Mapping) or set(variants) != {"original", "counterfactual"}:
            raise RoutingStageError("prepared variant inventory changed")
        for variant_name, variant in variants.items():
            if not isinstance(variant, Mapping) or set(variant) != {
                "answer", "answer_boundary", "answer_sha256", "counterfactual",
                "source_geometry", "target_geometry",
            } or variant.get("counterfactual") is not (variant_name == "counterfactual"):
                raise RoutingStageError("prepared variant record changed")
            source_geometry = variant.get("source_geometry")
            target_geometry = variant.get("target_geometry")
            if (
                not isinstance(source_geometry, Mapping)
                or not isinstance(target_geometry, Mapping)
                or source_geometry.get("content_shape", [None, None, None])[::2] != [36, 2048]
                or target_geometry.get("content_shape", [None, None, None])[::2] != [32, 6144]
                or source_geometry.get("content_dtype") != "float32"
                or target_geometry.get("content_dtype") != "float32"
                or source_geometry.get("prefix_ids", {}).get("count")
                != source_geometry.get("content_shape", [None, None])[1]
                or target_geometry.get("prefix_ids", {}).get("count")
                != target_geometry.get("content_shape", [None, None])[1]
            ):
                raise RoutingStageError("prepared source/target geometry changed")
    for split, ids in (("optimization", optimization), ("one_use_internal_validation", internal)):
        counts = {category: 0 for category in CATEGORIES}
        for case_id in ids:
            row = indexed.get(case_id)
            if not isinstance(row, Mapping) or row.get("split") != split:
                raise RoutingStageError("prepared split label changed")
            category = row.get("category")
            if category not in counts:
                raise RoutingStageError("prepared category changed")
            counts[str(category)] += 1
        if counts != {category: 8 for category in CATEGORIES}:
            raise RoutingStageError("prepared split is not category balanced")
    for arm in ARMS:
        schedule = schedules.get(arm)
        if (
            not isinstance(schedule, list)
            or len(schedule) != 128
            or schedule != optimization * 4
        ):
            raise RoutingStageError("fixed/routed schedule changed")
    if schedules["fixed"] != schedules["routed"]:
        raise RoutingStageError("fixed and routed schedules differ")
    if (
        schedules.get("epochs") != 4
        or schedules.get("updates_per_arm") != 128
        or schedules.get("schedule_sha256") != canonical_sha256(schedules["fixed"])
    ):
        raise RoutingStageError("schedule metadata changed")
    expected_directions = {
        (case_id, variant)
        for case_id in indexed
        for variant in ("original", "counterfactual")
    }
    actual_directions = set()
    for row in directions:
        if not isinstance(row, Mapping) or set(row) != {
            "answer_boundary", "case_id", "category", "crossed_source_variant",
            "direction_id", "own_source_variant", "physical_source_zero_required",
            "split", "teacher_reference_key", "template_family", "variant",
        }:
            raise RoutingStageError("diagnostic direction is not an object")
        key = (row.get("case_id"), row.get("variant"))
        case = indexed.get(key[0])
        if (
            key in actual_directions
            or key not in expected_directions
            or not isinstance(case, Mapping)
            or row.get("split") != case.get("split")
            or row.get("category") != case.get("category")
            or row.get("template_family") != case.get("template_family")
            or row.get("physical_source_zero_required") is not True
            or row.get("own_source_variant") != key[1]
            or row.get("crossed_source_variant")
            != ("counterfactual" if key[1] == "original" else "original")
            or row.get("direction_id") != f"{key[0]}:{key[1]}"
            or row.get("teacher_reference_key") != f"{key[0]}:{key[1]}:teacher"
            or row.get("answer_boundary")
            != case.get("variants", {}).get(str(key[1]), {}).get("answer_boundary")
        ):
            raise RoutingStageError("diagnostic direction contract changed")
        actual_directions.add(key)
    if actual_directions != expected_directions:
        raise RoutingStageError("diagnostic direction inventory changed")


def build_pair_runtime(
    pair_train: Any,
    base_runtime: Any,
    *,
    map_content: Callable[[Any, Any, Any], Any],
    content_to_cache: Callable[[Any], Any],
    active_device: Any,
) -> Any:
    """Replace only the map boundary while retaining frozen suffix auditing."""

    def map_source(adapter: Any, source: Any, alignment: Any) -> Any:
        active_source = source.to(active_device)
        active_alignment = alignment.to(active_device)
        content = map_content(adapter, active_source, active_alignment)
        cache = content_to_cache(content)
        return pair_train.MappedResult(content, cache)

    return pair_train.PairRuntime(
        base_runtime.ids,
        base_runtime.teacher,
        map_source,
        base_runtime.prefix_mse,
        base_runtime.forward_cached_training,
        getattr(base_runtime, "source_fingerprint", None),
    )


def _logits(value: Any) -> Any:
    return value.get("logits") if isinstance(value, Mapping) else getattr(value, "logits", value)


def _validate_optimizer_audit(result: Mapping[str, Any], arm: str) -> dict[str, Any]:
    optimizer = result.get("optimizer")
    if (
        result.get("fresh_optimizer") is not True
        or not isinstance(optimizer, Mapping)
        or set(optimizer) != {
            "name", "eps", "foreach", "base_lr", "base_weight_decay",
            "router_lr", "router_weight_decay", "parameter_groups",
        }
        or optimizer.get("name") != "AdamW"
        or optimizer.get("eps") != 1e-6
        or optimizer.get("foreach") is not False
        or optimizer.get("base_lr") != 3e-5
        or optimizer.get("base_weight_decay") != 0.01
    ):
        raise RoutingStageError("fresh optimizer audit changed")
    groups = optimizer.get("parameter_groups")
    if not isinstance(groups, list):
        raise RoutingStageError("optimizer parameter groups changed")
    expected_names = ["base_adapter"] + (
        ["source_layer_router"] if arm == "routed" else []
    )
    if (
        [group.get("name") for group in groups if isinstance(group, Mapping)]
        != expected_names
        or len(groups) != len(expected_names)
        or any(
            not isinstance(group, Mapping)
            or set(group) != {"name", "lr", "weight_decay", "parameter_count"}
            or not isinstance(group.get("parameter_count"), int)
            or isinstance(group.get("parameter_count"), bool)
            or int(group["parameter_count"]) <= 0
            for group in groups
        )
    ):
        raise RoutingStageError("optimizer parameter groups changed")
    base, *router = groups
    if base.get("lr") != 3e-5 or base.get("weight_decay") != 0.01:
        raise RoutingStageError("base optimizer group changed")
    if arm == "routed":
        if (
            optimizer.get("router_lr") != 3e-3
            or optimizer.get("router_weight_decay") != 0.0
            or router[0].get("lr") != 3e-3
            or router[0].get("weight_decay") != 0.0
            or router[0].get("parameter_count") != 1152
        ):
            raise RoutingStageError("router optimizer group changed")
    elif (
        optimizer.get("router_lr") is not None
        or optimizer.get("router_weight_decay") is not None
        or router
    ):
        raise RoutingStageError("fixed arm unexpectedly has a router optimizer group")
    return {"fresh_optimizer": True, "optimizer": dict(optimizer)}


def teacher_reference(runtime: Any, variant: Any) -> Any:
    """Compute one reusable native teacher reference for a direction."""

    return runtime.teacher(variant)


def diagnose_direction(
    torch: Any,
    pair_train: Any,
    runtime: Any,
    adapter: Any,
    matching: Any,
    crossed: Any,
    *,
    checkpoint_role: str,
    teacher: Any,
) -> dict[str, Any]:
    """Measure own/crossed/physical-zero source NLL for one frozen direction."""

    functional = torch.nn.functional
    source_snapshot = getattr(pair_train, "_source_snapshot", None)
    matching_before = source_snapshot(runtime, matching.source) if callable(source_snapshot) else None
    crossed_before = source_snapshot(runtime, crossed.source) if callable(source_snapshot) else None
    own = runtime.map_source(adapter, matching.source, matching.alignment)
    other = runtime.map_source(adapter, crossed.source, crossed.alignment)
    physical_zero = torch.zeros_like(matching.source)
    if float(physical_zero.abs().max()) != 0.0:
        raise RoutingStageError("physical source-zero construction failed")
    zero = runtime.map_source(adapter, physical_zero, matching.alignment)
    input_ids = runtime.ids(matching.suffix_ids + matching.gold_ids[:-1])
    labels = runtime.ids(matching.gold_ids)

    def forward(mapped: Any, label: str) -> Any:
        return _logits(runtime.forward_cached_training(
            input_ids, mapped.cache, len(matching.gold_ids),
            f"diagnostic:{checkpoint_role}:{matching.metadata['case_id']}:{matching.name}:{label}",
        )).float()

    own_logits = forward(own, "own")
    crossed_logits = forward(other, "crossed")
    zero_logits = forward(zero, "sourcezero")
    expected = (1, len(matching.gold_ids))
    if (
        tuple(own_logits.shape[:-1]) != expected
        or tuple(crossed_logits.shape) != tuple(own_logits.shape)
        or tuple(zero_logits.shape) != tuple(own_logits.shape)
        or tuple(teacher.logits.shape) != tuple(own_logits.shape)
        or not all(bool(torch.isfinite(value).all()) for value in (
            own_logits, crossed_logits, zero_logits, teacher.logits
        ))
    ):
        raise RoutingStageError("diagnostic recipient or teacher logits changed")
    own_nll = functional.cross_entropy(own_logits.reshape(-1, own_logits.shape[-1]), labels.flatten())
    crossed_nll = functional.cross_entropy(
        crossed_logits.reshape(-1, crossed_logits.shape[-1]), labels.flatten()
    )
    zero_nll = functional.cross_entropy(zero_logits.reshape(-1, zero_logits.shape[-1]), labels.flatten())
    teacher_kl = functional.kl_div(
        own_logits.log_softmax(-1), teacher.logits.float().softmax(-1), reduction="batchmean"
    ) / len(matching.gold_ids)
    teacher_ids = teacher.logits.argmax(-1)
    flat_labels = labels.reshape(1, -1)
    answer_match = bool(torch.equal(teacher_ids[:, :-1], flat_labels[:, :-1]))
    eos_match = bool(torch.equal(teacher_ids[:, -1:], flat_labels[:, -1:]))
    own_exact_eos = bool(torch.equal(own_logits.argmax(-1), flat_labels))
    physical_source_zero_exact_eos = bool(
        torch.equal(zero_logits.argmax(-1), flat_labels)
    )
    values = [float(value.detach()) for value in (own_nll, crossed_nll, zero_nll, teacher_kl)]
    if any(not math.isfinite(value) for value in values):
        raise RoutingStageError("diagnostic metric became nonfinite")
    if callable(source_snapshot) and (
        source_snapshot(runtime, matching.source) != matching_before
        or source_snapshot(runtime, crossed.source) != crossed_before
    ):
        raise RoutingStageError("source capture mutated during diagnostics")
    return {
        "checkpoint_role": checkpoint_role,
        "case_id": matching.metadata["case_id"],
        "split": matching.metadata["split"],
        "category": matching.metadata["category"],
        "variant": matching.name,
        "answer_tokens_including_eos": len(matching.gold_ids),
        "own_nll": values[0],
        "crossed_nll": values[1],
        "physical_source_zero_nll": values[2],
        "margin": values[1] - values[0],
        "teacher_kl": values[3],
        "teacher_answer_argmax_all_match": answer_match,
        "teacher_eos_argmax_match": eos_match,
        "native_exact_eos": answer_match and eos_match,
        "own_exact_eos": own_exact_eos,
        "physical_source_zero_exact_eos": physical_source_zero_exact_eos,
        "physical_source_zero_before_adapter": True,
        "mapped_forward_count": 3,
        "teacher_reference_reused": True,
    }


def run_routing_stage(
    output: Path,
    prepared: Mapping[str, Any],
    pairs: Sequence[Any],
    base_adapter: Any,
    *,
    arm: str,
    core: Mapping[str, Any],
    schedule: Sequence[str],
    initial_direction_ids: Sequence[str],
    parity_examples: Sequence[tuple[Any, Any]],
    cuda_nll_replay: Callable[[Any], Mapping[str, Any]],
    parameter_manifest: Callable[[Any], Mapping[str, Any]],
    save_endpoint: Callable[[Any, str], Mapping[str, Any]],
    pair_loader: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Execute one arm after coordinator-owned loading and binding validation."""

    required = {
        "torch", "pair_train", "routing_train", "routing", "routing_adapter",
        "runtime", "canonical_sha256",
    }
    if set(core) != required or arm not in ARMS or not output.is_dir():
        raise RoutingStageError("stage core, arm, or exclusive output changed")
    if any((output / name).exists() for name in ("training.jsonl", "stage-result.json")):
        raise RoutingStageError("refusing to overwrite routing stage evidence")
    validate_prepared(prepared, core["canonical_sha256"])
    torch = core["torch"]
    router = core["routing"].from_adapter(base_adapter)
    adapter = core["routing_adapter"].RoutedPositionAdapter(base_adapter, router)
    parity = core["routing_adapter"].exact_initial_parity(
        base_adapter, adapter, parity_examples
    )
    if parity.get("examples") != 8:
        raise RoutingStageError("CUDA initial parity must cover eight frozen directions")
    nll_replay = dict(cuda_nll_replay(adapter))
    replay_rows = nll_replay.get("rows")
    replay_rows_list = replay_rows if isinstance(replay_rows, list) else []
    frozen_optimization_directions = {
        row["direction_id"] for row in prepared["directions"] if row["split"] == "optimization"
    }
    expected_initial_ids = []
    for category in CATEGORIES:
        case_id = next(
            row["case_id"] for row in prepared["pairs"]
            if row["split"] == "optimization" and row["category"] == category
        )
        expected_initial_ids.extend((f"{case_id}:original", f"{case_id}:counterfactual"))
    valid_rows = isinstance(replay_rows, list) and len(replay_rows_list) == 8
    maximum_replayed_delta = float("inf")
    if valid_rows:
        valid_rows = (
            list(initial_direction_ids) == expected_initial_ids
            and len(set(initial_direction_ids)) == 8
            and set(initial_direction_ids).issubset(frozen_optimization_directions)
            and [row.get("direction_id") for row in replay_rows_list] == list(initial_direction_ids)
            and all(
                row.get("cache_exact") is True
                and isinstance(row.get("parent_own_nll"), (int, float))
                and isinstance(row.get("candidate_own_nll"), (int, float))
                and math.isfinite(float(row["parent_own_nll"]))
                and math.isfinite(float(row["candidate_own_nll"]))
                and abs(float(row["parent_own_nll"]) - float(row["candidate_own_nll"])) <= 1e-5
                for row in replay_rows_list
            )
        )
        if valid_rows:
            maximum_replayed_delta = max(
                abs(float(row["parent_own_nll"]) - float(row["candidate_own_nll"]))
                for row in replay_rows_list
            )
    if (
        not valid_rows
        or nll_replay.get("directions") != 8
        or not math.isfinite(float(nll_replay.get("maximum_abs_nll_delta", float("inf"))))
        or abs(float(nll_replay["maximum_abs_nll_delta"]) - maximum_replayed_delta) > 1e-12
        or maximum_replayed_delta > 1e-5
        or nll_replay.get("cache_exact") is not True
        or nll_replay.get("passed") is not True
    ):
        raise RoutingStageError("CUDA initial mapped NLL replay failed")
    before = dict(parameter_manifest(adapter))
    with (output / "training.jsonl").open("x") as stream:
        result = core["routing_train"].run_routing_arm(
            torch,
            core["pair_train"],
            core["runtime"],
            adapter,
            pairs,
            schedule,
            arm=arm,
            pair_loader=pair_loader,
            observer=lambda row: _append(stream, row),
        )
    after = dict(parameter_manifest(adapter))
    if before == after:
        raise RoutingStageError("training did not change the routed adapter state")
    route = core["routing_adapter"].route_audit(router)
    if (
        route["maximum_row_sum_error"] > 1e-6
        or route["minimum"] < 0
        or (arm == "fixed" and route["changed_coefficients"] != 0)
        or (arm == "routed" and route["changed_coefficients"] == 0)
    ):
        raise RoutingStageError("endpoint routing audit failed")
    if (
        result.get("updates") != 128
        or len(result.get("records", [])) != 128
        or result.get("teacher_forward_count") != 256
        or result.get("mapped_forward_count") != 512
        or result.get("schedule_case_ids") != list(schedule)
    ):
        raise RoutingStageError("training result coverage or forward counts changed")
    optimizer_audit = _validate_optimizer_audit(result, arm)
    checkpoint = dict(save_endpoint(adapter, arm))
    if (
        checkpoint.get("schema") != "learned-source-layer-routing-endpoint/v1"
        or checkpoint.get("step") != 128
        or checkpoint.get("arm") != arm
        or checkpoint.get("parent_checkpoint_sha256")
        != "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
        or not isinstance(checkpoint.get("sha256"), str)
        or len(checkpoint["sha256"]) != 64
        or not isinstance(checkpoint.get("bytes"), int)
        or checkpoint["bytes"] <= 0
    ):
        raise RoutingStageError("endpoint checkpoint evidence changed")
    summary = {
        "schema": "learned-source-layer-routing-training-stage-result/v1",
        "arm": arm,
        "prepared_sha256": prepared.get("prepared_sha256"),
        "updates": result["updates"],
        "training_rows": len(result["records"]),
        "teacher_training_forwards": result["teacher_forward_count"],
        "mapped_training_forwards": result["mapped_forward_count"],
        **optimizer_audit,
        "initial_output_parity": parity,
        "initial_cuda_nll_replay": nll_replay,
        "route_audit": route,
        "adapter_before": before,
        "adapter_after": after,
        "checkpoint": checkpoint,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    _write_new(output / "stage-result.json", summary)
    return summary


__all__ = [
    "PREPARED_SCHEMA",
    "RoutingStageError",
    "build_pair_runtime",
    "diagnose_direction",
    "run_routing_stage",
    "teacher_reference",
    "validate_prepared",
]
