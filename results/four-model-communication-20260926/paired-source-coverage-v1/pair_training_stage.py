"""Production bridge for one matched paired-source CUDA training arm."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"


class TrainingStageError(RuntimeError):
    """The paired training bridge or its bound evidence changed."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _append(stream: Any, value: Mapping[str, Any]) -> None:
    stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _required_core(core: Mapping[str, Any]) -> dict[str, Any]:
    names = {
        "mesh_campaign",
        "mesh_adapter",
        "mesh_architectures",
        "mesh_rendering",
        "pair_train",
        "pair_capture",
        "runtime_cache",
    }
    if not names.issubset(core):
        raise TrainingStageError(f"training core is missing {sorted(names - set(core))}")
    return {name: core[name] for name in names}


def _binding_matches(path: Path, record: Any) -> bool:
    return (
        isinstance(record, Mapping)
        and set(record) == {"path", "sha256", "bytes"}
        and path.resolve() == Path(str(record["path"])).resolve()
        and path.is_file()
        and path.stat().st_size == record["bytes"]
        and _file_sha256(path) == record["sha256"]
    )


def _hash_ids(pair_capture: Any, values: Sequence[int]) -> str:
    return pair_capture.canonical_sha256([int(value) for value in values])


def _validate_prepared(pair_capture: Any, prepared: Mapping[str, Any]) -> None:
    if prepared.get("schema") != "paired-source-coverage-prepared/v1":
        raise TrainingStageError("prepared-pairs schema changed")
    body = {key: value for key, value in prepared.items() if key != "prepared_sha256"}
    if prepared.get("prepared_sha256") != pair_capture.canonical_sha256(body):
        raise TrainingStageError("prepared-pairs internal hash changed")
    pairs = prepared.get("pairs")
    selection = prepared.get("selection")
    schedules = prepared.get("schedules")
    if not isinstance(pairs, list) or len(pairs) != 29:
        raise TrainingStageError("prepared pair inventory changed")
    if not isinstance(selection, Mapping) or not isinstance(schedules, Mapping):
        raise TrainingStageError("prepared selection or schedules changed")
    broad = selection.get("broad_case_ids")
    repetition = selection.get("repetition_case_ids")
    indexed = {pair.get("case_id"): pair for pair in pairs if isinstance(pair, Mapping)}
    category_order = {name: index for index, name in enumerate(
        ("comparison", "lookup", "prose", "relation")
    )}

    def case_sort(case_id: Any) -> tuple[int, str]:
        category = str(indexed[case_id].get("category", ""))
        return category_order.get(category, 99), str(case_id)
    if (
        set(selection) != {
            "broad_case_ids", "repetition_case_ids", "broad_case_ids_sha256",
            "repetition_case_ids_sha256", "broad_case_count", "repetition_case_count",
            "category_counts",
        }
        or set(schedules) != {
            "broad", "repetition", "broad_sha256", "repetition_sha256",
            "category_sequence_sha256", "category_counts",
        }
        or not isinstance(broad, list) or len(broad) != 29 or len(set(broad)) != 29
        or any(not isinstance(case_id, str) or not case_id for case_id in broad)
        or list(indexed) != broad
        or broad != sorted(broad, key=case_sort)
        or not isinstance(repetition, list) or len(repetition) != 16
        or any(not isinstance(case_id, str) or not case_id for case_id in repetition)
        or len(set(repetition)) != 16 or not set(repetition).issubset(broad)
        or selection.get("broad_case_count") != 29
        or selection.get("repetition_case_count") != 16
        or selection.get("broad_case_ids_sha256") != pair_capture.canonical_sha256(broad)
        or selection.get("repetition_case_ids_sha256")
        != pair_capture.canonical_sha256(repetition)
        or selection.get("category_counts") != {
            "broad": {"comparison": 7, "lookup": 4, "prose": 7, "relation": 11},
            "repetition": {"comparison": 4, "lookup": 4, "prose": 4, "relation": 4},
        }
        or {
            category: sum(indexed[case_id]["category"] == category for case_id in repetition)
            for category in category_order
        } != {category: 4 for category in category_order}
    ):
        raise TrainingStageError("prepared selection changed")
    category_sequence = []
    for arm in ("broad", "repetition"):
        schedule = schedules.get(arm)
        if (
            not isinstance(schedule, list) or len(schedule) != 116
            or any(case_id not in indexed for case_id in schedule)
            or schedules.get(f"{arm}_sha256") != pair_capture.canonical_sha256(schedule)
        ):
            raise TrainingStageError("prepared schedule changed")
        categories = [indexed[case_id]["category"] for case_id in schedule]
        if not category_sequence:
            category_sequence = categories
        elif categories != category_sequence:
            raise TrainingStageError("paired category sequence changed")
    repetition_by_category = {
        category: [case_id for case_id in repetition if indexed[case_id]["category"] == category]
        for category in category_order
    }
    counters = {category: 0 for category in category_order}
    expected_repetition = []
    for case_id in schedules["broad"]:
        category = indexed[case_id]["category"]
        expected_repetition.append(
            repetition_by_category[category][counters[category] % 4]
        )
        counters[category] += 1
    if (
        schedules.get("category_sequence_sha256")
        != pair_capture.canonical_sha256(category_sequence)
        or schedules.get("category_counts")
        != {"comparison": 28, "lookup": 16, "prose": 28, "relation": 44}
        or any(case_id not in repetition for case_id in schedules["repetition"])
        or schedules["broad"] != broad * 4
        or schedules["repetition"] != expected_repetition
    ):
        raise TrainingStageError("prepared paired schedule changed")


def _adapter_domain(torch: Any, adapter: Any) -> dict[str, Any]:
    values = [value for value in adapter.state_dict().values() if value.is_floating_point()]
    if (
        not values
        or any(value.dtype != torch.float32 for value in values)
        or any(str(value.device) != "cuda:0" for value in values)
        or any(not bool(torch.isfinite(value).all()) for value in values)
    ):
        raise TrainingStageError("adapter is not finite FP32 on cuda:0")
    return {"dtype": "torch.float32", "device": "cuda:0", "finite": True}


def _validate_recipient_runtime(runtime: Any) -> None:
    if str(runtime.device) != "cuda:0" or runtime.identity != TARGET_IDENTITY:
        raise TrainingStageError("recipient runtime identity or device changed")


def _validate_target_render(
    pair_capture: Any,
    rendered: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    case_id: str,
    variant: str,
) -> None:
    arrays = {
        "prefix_ids": [int(value) for value in rendered["prefix_ids"]],
        "suffix_ids": [int(value) for value in rendered["suffix_ids"]],
        "empty_ids": [int(value) for value in rendered["empty_ids"]],
    }
    derived = {
        name: {"count": len(values), "sha256": _hash_ids(pair_capture, values)}
        for name, values in arrays.items()
    }
    derived["attention_mask"] = {
        "count": len(arrays["prefix_ids"]),
        "sha256": _hash_ids(pair_capture, [1] * len(arrays["prefix_ids"])),
    }
    derived["token_positions"] = {
        "count": len(arrays["prefix_ids"]),
        "sha256": _hash_ids(pair_capture, list(range(len(arrays["prefix_ids"])))),
    }
    if any(derived[name] != expected.get(name) for name in derived):
        raise TrainingStageError(f"target rendering drift: {case_id}:{variant}")
    semantic = pair_capture.canonical_sha256(rendered["geometry"])
    if semantic != expected.get("semantic_coordinates_sha256"):
        raise TrainingStageError(f"target semantic geometry drift: {case_id}:{variant}")


def _load_pairs(
    torch: Any,
    modules: Mapping[str, Any],
    runtime: Any,
    prepared: Mapping[str, Any],
    capture_manifest_path: Path,
) -> tuple[list[Any], dict[str, Any]]:
    pair_capture = modules["pair_capture"]
    pair_train = modules["pair_train"]
    runtime_cache = modules["runtime_cache"]
    rendering = modules["mesh_rendering"]
    _validate_prepared(pair_capture, prepared)
    manifest = pair_capture.validate_capture_manifest(
        capture_manifest_path, prepared=prepared
    )
    captures = {
        (row["case_id"], row["variant"]): row for row in manifest["captures"]
    }
    pairs = []
    for pair in prepared["pairs"]:
        case_id = str(pair["case_id"])
        variants = {}
        for variant in ("original", "counterfactual"):
            expected = pair["variants"][variant]
            row = captures[(case_id, variant)]
            if (
                row.get("category") != pair["category"]
                or row.get("source_geometry") != expected["source_geometry"]
                or row.get("target_geometry") != expected["target_geometry"]
                or row.get("answer") != expected["answer"]
                or row.get("answer_boundary") != expected["answer_boundary"]
            ):
                raise TrainingStageError(f"capture/prepared crosslink changed: {case_id}:{variant}")
            artifact = row.get("artifact")
            if not isinstance(artifact, dict):
                raise TrainingStageError("capture artifact record is missing")
            metadata = artifact.get("metadata")
            if not isinstance(metadata, dict):
                raise TrainingStageError(f"capture metadata changed: {case_id}:{variant}")
            semantic = metadata.get("semantic_geometry")
            if not isinstance(semantic, Mapping):
                raise TrainingStageError(f"capture metadata changed: {case_id}:{variant}")
            if (
                metadata.get("case_id") != case_id
                or metadata.get("category") != pair["category"]
                or metadata.get("variant") != variant
                or metadata.get("prepared_sha256") != prepared["prepared_sha256"]
                or metadata.get("case_sha256") != pair["case_sha256"]
                or metadata.get("question_sha256")
                != pair_capture.canonical_sha256(pair["question"])
                or metadata.get("source_geometry") != expected["source_geometry"]
                or metadata.get("target_geometry") != expected["target_geometry"]
                or pair_capture.canonical_sha256(semantic.get("source"))
                != expected["source_geometry"].get("semantic_coordinates_sha256")
                or pair_capture.canonical_sha256(semantic.get("target"))
                != expected["target_geometry"].get("semantic_coordinates_sha256")
            ):
                raise TrainingStageError(f"capture metadata changed: {case_id}:{variant}")
            source = runtime_cache.load_content(artifact["path"], artifact, mmap=True)
            if (
                source.device.type != "cpu"
                or source.dtype != torch.float32
                or list(source.shape) != expected["source_geometry"]["content_shape"]
            ):
                raise TrainingStageError(f"loaded source domain changed: {case_id}:{variant}")
            rendered = runtime.render(
                pair["case"], counterfactual=(variant == "counterfactual")
            )
            _validate_target_render(
                pair_capture,
                rendered,
                expected["target_geometry"],
                case_id=case_id,
                variant=variant,
            )
            if semantic["target"] != rendered["geometry"]:
                raise TrainingStageError(f"captured target semantic geometry changed: {case_id}:{variant}")
            answer_ids = modules["mesh_campaign"].exact_answer_ids(
                runtime, rendered, expected["answer"]
            )
            boundary = expected["answer_boundary"]
            if (
                answer_ids[-1] != runtime.primary_eos_id
                or len(answer_ids[:-1]) != boundary["count"]
                or _hash_ids(pair_capture, answer_ids[:-1]) != boundary["sha256"]
            ):
                raise TrainingStageError(f"target answer boundary changed: {case_id}:{variant}")
            alignment = rendering.alignment_plan(
                semantic["source"], semantic["target"], device="cpu"
            )
            variants[variant] = pair_train.PairVariant(
                variant,
                source,
                alignment,
                int(expected["source_geometry"]["prefix_ids"]["count"]),
                tuple(int(value) for value in rendered["prefix_ids"]),
                tuple(int(value) for value in rendered["suffix_ids"]),
                tuple(int(value) for value in answer_ids),
                int(runtime.primary_eos_id),
                {"rendered": rendered, "artifact": artifact},
            )
        pairs.append(pair_train.PairedCase(
            case_id,
            str(pair["category"]),
            str(pair["question"]),
            variants["original"],
            variants["counterfactual"],
        ))
    pair_train.validate_pairs(torch, pairs)
    return pairs, manifest


def _audit_state() -> dict[str, Any]:
    return {
        "forward_calls": 0,
        "teacher_training_calls": 0,
        "mapped_training_calls": 0,
        "mapped_evaluation_calls": 0,
        "native_evaluation_calls": 0,
        "cached_gradient_calls": 0,
        "cached_evaluation_calls": 0,
        "uncached_calls": 0,
        "maximum_cache_tokens": 0,
        "cache_connected_tensors": 0,
        "cache_total_tensors": 0,
        "samples": [],
    }


def _pair_runtime(
    torch: Any,
    modules: Mapping[str, Any],
    runtime: Any,
) -> Any:
    pair_train = modules["pair_train"]
    campaign = modules["mesh_campaign"]
    adapter_api = modules["mesh_adapter"]
    architectures = modules["mesh_architectures"]

    def teacher(variant: Any) -> Any:
        rendered = variant.metadata["rendered"]
        suffix = list(variant.suffix_ids + variant.gold_ids[:-1])
        logits, target = campaign.online_target_supervision(
            runtime, rendered, suffix, list(variant.gold_ids)
        )
        return pair_train.TeacherResult(logits, target)

    def map_source(adapter: Any, source: Any, alignment: Any) -> Any:
        active_source = source.to(runtime.device)
        active_alignment = alignment.to(runtime.device)
        content = adapter_api.map_content(adapter, active_source, active_alignment)
        cache = architectures.content_to_cache(content, runtime.model)
        return pair_train.MappedResult(content, cache)

    def prefix_mse(adapter: Any, predicted: Any, target: Any) -> Any:
        return campaign.normalized_cache_mse(predicted, target, adapter.y_scale)

    def forward_cached(input_ids: Any, cache: Any, logits_to_keep: int, purpose: str) -> Any:
        expected_cache = int(cache.get_seq_length())
        before = len(runtime.trace)
        runtime._native_prefix_length = 0
        runtime._forward_purpose = purpose
        try:
            output = runtime.model(
                input_ids=input_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=logits_to_keep,
            )
        finally:
            runtime._native_prefix_length = 0
            runtime._forward_purpose = None
        if len(runtime.trace) != before + 1:
            raise TrainingStageError("cached recipient forward trace count changed")
        trace = runtime.trace[-1]
        if (
            trace.get("cache_present") is not True
            or trace.get("cache_seq_length") != expected_cache
            or trace.get("input_tokens") != int(input_ids.shape[-1])
            or trace.get("input_ids_sha256") != campaign.digest(input_ids.detach().cpu().tolist())
            or trace.get("prefix_tokens_forwarded") != 0
            or trace.get("used_native_prefix") is not False
            or trace.get("generated_native_prefix") is not False
            or trace.get("purpose") != purpose
        ):
            raise TrainingStageError("recipient forward was not exact source-only suffix execution")
        return output

    return pair_train.PairRuntime(
        runtime.ids,
        teacher,
        map_source,
        prefix_mse,
        forward_cached,
    )


def _training_margins(
    torch: Any,
    pair_train: Any,
    bridge: Any,
    adapter: Any,
    pairs: Sequence[Any],
    stream: Any,
    runtime: Any,
    trained_case_ids: set[str],
    original_subset: set[str],
) -> dict[str, Any]:
    rows = []
    with torch.no_grad():
        for pair in pairs:
            for matching, crossed in (
                (pair.original, pair.counterfactual),
                (pair.counterfactual, pair.original),
            ):
                own = bridge.map_source(adapter, matching.source, matching.alignment)
                other = bridge.map_source(adapter, crossed.source, crossed.alignment)
                inputs = matching.suffix_ids + matching.gold_ids[:-1]
                labels = bridge.ids(matching.gold_ids)
                own_logits = bridge.forward_cached_training(
                    bridge.ids(inputs), own.cache, len(matching.gold_ids),
                    f"margin:{pair.case_id}:{matching.name}:own",
                ).logits.float()
                crossed_logits = bridge.forward_cached_training(
                    bridge.ids(inputs), other.cache, len(matching.gold_ids),
                    f"margin:{pair.case_id}:{matching.name}:crossed",
                ).logits.float()
                _, own_nll, crossed_nll = pair_train.token_normalized_ranking_loss(
                    torch, own_logits, crossed_logits, labels
                )
                margin = float((crossed_nll - own_nll).detach())
                if not math.isfinite(margin):
                    raise TrainingStageError("TRAIN margin became nonfinite")
                row = {
                    "case_id": pair.case_id,
                    "category": pair.category,
                    "variant": matching.name,
                    "answer_tokens_including_eos": len(matching.gold_ids),
                    "own_nll": float(own_nll),
                    "crossed_nll": float(crossed_nll),
                    "margin": margin,
                    "positive": margin > 0,
                    "fully_satisfied": margin >= 1,
                    "trained_in_arm": pair.case_id in trained_case_ids,
                    "original_subset": pair.case_id in original_subset,
                }
                _append(stream, row)
                rows.append(row)
                del own, other, own_logits, crossed_logits
            runtime.sync()
    original_rows = [row for row in rows if row["original_subset"]]
    new_rows = [row for row in rows if not row["original_subset"]]
    return {
        "directions": len(rows),
        "positive_margins": sum(row["positive"] for row in rows),
        "fully_satisfied_margins": sum(row["fully_satisfied"] for row in rows),
        "original_subset_directions": len(original_rows),
        "original_subset_positive_margins": sum(row["positive"] for row in original_rows),
        "original_subset_fully_satisfied_margins": sum(
            row["fully_satisfied"] for row in original_rows
        ),
        "new_subset_directions": len(new_rows),
        "new_subset_positive_margins": sum(row["positive"] for row in new_rows),
        "new_subset_fully_satisfied_margins": sum(
            row["fully_satisfied"] for row in new_rows
        ),
        "untrained_case_count": len({
            row["case_id"] for row in rows if not row["trained_in_arm"]
        }),
    }


def _changed_tensors(before: Mapping[str, Any], after: Mapping[str, Any]) -> int:
    left = {row["name"]: row for row in before["tensors"]}
    right = {row["name"]: row for row in after["tensors"]}
    if set(left) != set(right):
        raise TrainingStageError("adapter parameter inventory changed")
    return sum(
        left[name]["canonical_fp32_sha256"] != right[name]["canonical_fp32_sha256"]
        for name in left
    )


class _StateDictView:
    def __init__(self, state: Mapping[str, Any]) -> None:
        self._state = state

    def state_dict(self) -> Mapping[str, Any]:
        return self._state


def _maximum_target_prefix(prepared: Mapping[str, Any]) -> int:
    values = [
        int(variant["target_geometry"]["prefix_ids"]["count"])
        for pair in prepared["pairs"]
        for variant in pair["variants"].values()
    ]
    if len(values) != 58 or min(values) < 1:
        raise TrainingStageError("prepared target-prefix inventory changed")
    return max(values)


def run_training_stage(
    output: Path,
    plan: Mapping[str, Any],
    core: Mapping[str, Any],
    device: Any,
    pilot_runtime: Any,
    prepared: Mapping[str, Any],
    capture_manifest_path: Path,
    parent_checkpoint_path: Path,
    arm: str,
) -> dict[str, Any]:
    """Run one broad or repetition arm from the exact step-4608 parent."""

    import torch

    if not output.is_dir():
        raise TrainingStageError("training output must be an existing exclusive directory")
    modules = _required_core(core)
    pair_train = modules["pair_train"]
    campaign = modules["mesh_campaign"]
    checkpoint_binding = plan.get("bindings", {}).get("checkpoint")
    protocol_binding = plan.get("bindings", {}).get("protocol")
    if (
        arm not in pair_train.ARMS
        or not _binding_matches(parent_checkpoint_path, checkpoint_binding)
        or not isinstance(protocol_binding, Mapping)
        or set(protocol_binding) != {"path", "sha256", "bytes"}
        or plan.get("plan_sha256") is None
    ):
        raise TrainingStageError("arm, parent checkpoint, protocol, or plan binding changed")
    if any((output / name).exists() for name in (
        "training.jsonl", "train-margins.jsonl", "endpoint.pt", "training-summary.json"
    )):
        raise TrainingStageError("refusing to overwrite paired training evidence")

    runtime: Any = None
    adapter: Any = None
    pairs: Any = None
    saved: Any = None
    bridge: Any = None
    handles: tuple[Any, ...] = ()
    cleanup_record: dict[str, Any] | None = None
    primary_error: BaseException | None = None
    summary: dict[str, Any] | None = None
    try:
        runtime = device.build_runtime(plan, modules, output, "recipient")
        _validate_recipient_runtime(runtime)
        if any(parameter.requires_grad for parameter in runtime.model.parameters()):
            raise TrainingStageError("recipient parameters were not frozen before training")
        target_before = device.parameter_manifest(torch, runtime.model)
        with device.wrap_adapter_loader(plan, campaign, output):
            adapter, saved = campaign.load_adapter(
                parent_checkpoint_path,
                str(runtime.device),
                source_identity=SOURCE_IDENTITY,
                target_identity=TARGET_IDENTITY,
            )
        if (
            saved.get("step") != 4608
            or saved.get("schema") != "mesh-directed-adapter/v2"
            or any("optim" in key.lower() for key in saved)
        ):
            raise TrainingStageError("parent is not the exact optimizer-free step-4608 adapter")
        adapter_domain = _adapter_domain(torch, adapter)
        adapter_before = device.parameter_manifest(torch, adapter)
        pairs, capture_manifest = _load_pairs(
            torch, modules, runtime, prepared, capture_manifest_path
        )
        audit = _audit_state()
        handles = tuple(pilot_runtime._install_forward_audit(torch, runtime, audit))
        bridge = _pair_runtime(torch, modules, runtime)
        schedule = prepared["schedules"][arm]
        training_path = output / "training.jsonl"
        with training_path.open("x") as training_stream:
            def observe(record: Mapping[str, Any]) -> None:
                runtime.sync()
                _append(training_stream, record)
                device.record_memory(
                    plan,
                    output,
                    "training",
                    f"update_{record['step']:05d}",
                    runtime.device,
                    arm=arm,
                    case_id=record["case_id"],
                    loss=record["original"]["loss"] + record["counterfactual"]["loss"],
                    grad_norm=record["grad_norm"],
                )

            result = pair_train.run_matched_arm(
                torch, bridge, adapter, pairs, arm=arm, schedule=schedule,
                observer=observe,
            )
        if (
            result.get("updates") != 116
            or any(row["grad_norm"] <= 0 or not math.isfinite(row["grad_norm"])
                   for row in result["records"])
            or audit["teacher_training_calls"] != 232
            or audit["mapped_training_calls"] != 464
            or audit["cached_gradient_calls"] != 464
        ):
            raise TrainingStageError("paired update, gradient, teacher, or cache audit failed")
        adapter_after = device.parameter_manifest(torch, adapter)
        if _adapter_domain(torch, adapter) != adapter_domain:
            raise TrainingStageError("adapter dtype, device, or finite contract changed")
        changed = _changed_tensors(adapter_before, adapter_after)
        if changed < 1:
            raise TrainingStageError("paired training did not change an adapter tensor")
        margins_path = output / "train-margins.jsonl"
        with margins_path.open("x") as margin_stream:
            margins = _training_margins(
                torch, pair_train, bridge, adapter, pairs, margin_stream, runtime,
                set(schedule), set(prepared["selection"]["repetition_case_ids"]),
            )
        if margins["directions"] != 58 or audit["mapped_evaluation_calls"] != 116:
            raise TrainingStageError("final TRAIN margin inventory changed")
        fit_validity = {
            "original_subset_positive_28_of_32": (
                margins["original_subset_positive_margins"] >= 28
            ),
            "new_subset_positive_23_of_26": (
                margins["new_subset_positive_margins"] >= 23
            ) if arm == "broad" else None,
            "all_positive_51_of_58": (
                margins["positive_margins"] >= 51
            ) if arm == "broad" else None,
        }
        if (
            audit["forward_calls"] != 812
            or audit["teacher_training_calls"] != 232
            or audit["mapped_training_calls"] != 464
            or audit["mapped_evaluation_calls"] != 116
            or audit["native_evaluation_calls"] != 0
            or audit["uncached_calls"] != 232
            or audit["cached_gradient_calls"] != 464
            or audit["cached_evaluation_calls"] != 116
            or audit["cache_connected_tensors"] != 29_696
            or audit["cache_total_tensors"] != 29_696
            or audit["maximum_cache_tokens"] != _maximum_target_prefix(prepared)
        ):
            raise TrainingStageError("complete forward connectivity or cache-length audit failed")
        adapter_post_evaluation = device.parameter_manifest(torch, adapter)
        if adapter_post_evaluation != adapter_after:
            raise TrainingStageError("margin evaluation changed adapter parameters")
        target_after = device.parameter_manifest(torch, runtime.model)
        if target_after != target_before or any(
            parameter.grad is not None for parameter in runtime.model.parameters()
        ):
            raise TrainingStageError("frozen Phi changed or accumulated gradients")
        if not _binding_matches(parent_checkpoint_path, checkpoint_binding):
            raise TrainingStageError("parent checkpoint changed during paired training")
        provenance = dict(saved["provenance"])
        provenance.update({
            "parent_checkpoint_sha256": checkpoint_binding["sha256"],
            "paired_source_coverage": {
                "arm": arm,
                "relative_step": 116,
                "parent_checkpoint_sha256": checkpoint_binding["sha256"],
                "ranking_coefficient": pair_train.ARMS[arm],
                "ranking_margin": 1.0,
                "prepared_sha256": prepared["prepared_sha256"],
                "capture_manifest_sha256": capture_manifest["manifest_sha256"],
                "training_plan_sha256": plan["plan_sha256"],
                "training_protocol_sha256": protocol_binding["sha256"],
                "protocol": dict(protocol_binding),
                "source_identity": SOURCE_IDENTITY,
                "target_identity": TARGET_IDENTITY,
                "fresh_optimizer": True,
                "optimizer_resumed": False,
                "quality_certified": False,
            },
        })
        endpoint = output / "endpoint.pt"
        campaign.checkpoint(adapter, endpoint, step=116, provenance=provenance)
        descriptor = os.open(endpoint, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        descriptor = os.open(endpoint.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        endpoint_header = torch.load(endpoint, map_location="cpu", weights_only=True)
        if (
            endpoint_header.get("step") != 116
            or endpoint_header.get("provenance", {}).get("paired_source_coverage", {}).get("arm") != arm
            or any("optim" in key.lower() for key in endpoint_header)
        ):
            raise TrainingStageError("endpoint checkpoint provenance changed")
        endpoint_state = endpoint_header.get("state_dict")
        if (
            not isinstance(endpoint_state, Mapping)
            or any(
                not isinstance(value, torch.Tensor)
                or (value.is_floating_point() and (
                    value.dtype != torch.float32 or not bool(torch.isfinite(value).all())
                ))
                for value in endpoint_state.values()
            )
        ):
            raise TrainingStageError("endpoint checkpoint state is not finite FP32 tensors")
        endpoint_manifest = device.parameter_manifest(
            torch, _StateDictView(endpoint_state)
        )
        if endpoint_manifest != adapter_after:
            raise TrainingStageError("endpoint checkpoint state differs from trained adapter")
        summary = {
            "schema": "paired-source-coverage-training-stage-result/v1",
            "arm": arm,
            "training_protocol_sha256": protocol_binding["sha256"],
            "plan_sha256": plan["plan_sha256"],
            "parent_checkpoint_sha256": checkpoint_binding["sha256"],
            "source_identity": SOURCE_IDENTITY,
            "target_identity": TARGET_IDENTITY,
            "updates": 116,
            "epochs": 4,
            "case_count": 29,
            "training_rows": 116,
            "mapped_training_forwards": 464,
            "teacher_training_forwards": 232,
            "mapped_margin_forwards": 116,
            "adapter_changed_tensors": changed,
            "gradients_finite_nonzero": True,
            "train_margins": margins,
            "train_fit_validity": fit_validity,
            "parent_checkpoint": dict(checkpoint_binding),
            "checkpoint": {
                "path": str(endpoint.resolve()),
                "sha256": _file_sha256(endpoint),
                "bytes": endpoint.stat().st_size,
                "step": 116,
                "source_identity": SOURCE_IDENTITY,
                "target_identity": TARGET_IDENTITY,
                "state_manifest": endpoint_manifest,
            },
            "adapter": {
                **adapter_domain,
                "state_manifest": adapter_after,
                "changed_tensors": changed,
            },
            "capture_manifest_sha256": capture_manifest["manifest_sha256"],
            "prepared_sha256": prepared["prepared_sha256"],
            "target_parameters_unchanged": True,
            "adapter_unchanged_by_margin_evaluation": True,
            "optimizer_resumed": False,
            "quality_certified": False,
            "promotion_allowed": False,
            "forward_audit": audit,
        }
    except BaseException as error:
        primary_error = error
    finally:
        for handle in handles:
            handle.remove()
        handles = ()
        bridge = pairs = adapter = saved = runtime = None
        gc.collect()
        try:
            cleanup_record = device.cleanup(plan, output, "training", final=True)
        except BaseException as error:
            if primary_error is None:
                primary_error = error
            else:
                primary_error = TrainingStageError(
                    f"training failed with {primary_error!r}; final cleanup failed with {error!r}"
                )
    if primary_error is not None:
        raise primary_error
    if summary is None or cleanup_record is None:
        raise TrainingStageError("training stage ended without summary or cleanup evidence")
    if cleanup_record.get("allocated_after_cublas_clear") != 0:
        raise TrainingStageError("final CUDA cleanup retained a live allocation")
    summary["final_cleanup"] = cleanup_record
    _write_new(output / "training-summary.json", summary)
    return summary


__all__ = ["TrainingStageError", "run_training_stage"]
