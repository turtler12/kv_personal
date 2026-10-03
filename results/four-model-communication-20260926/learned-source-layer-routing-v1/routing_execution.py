"""Concrete recipient execution for the learned source-layer routing study."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, Sequence


class RoutingExecutionError(RuntimeError):
    """The bound recipient execution or its evidence changed."""


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append(stream: Any, value: Mapping[str, Any]) -> None:
    stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _hash_ids(canonical_sha256: Callable[[Any], str], values: Sequence[int]) -> str:
    return canonical_sha256([int(value) for value in values])


def _cache_tensors(cache: Any) -> list[tuple[Any, Any]]:
    if hasattr(cache, "to_legacy_cache"):
        rows = list(cache.to_legacy_cache())
    elif hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        rows = list(zip(cache.key_cache, cache.value_cache, strict=True))
    else:
        rows = list(cache)
    if not rows or any(not isinstance(row, (tuple, list)) or len(row) != 2 for row in rows):
        raise RoutingExecutionError("recipient cache representation changed")
    return [(row[0], row[1]) for row in rows]


def _cache_exact(torch: Any, left: Any, right: Any) -> bool:
    left_rows, right_rows = _cache_tensors(left), _cache_tensors(right)
    return len(left_rows) == len(right_rows) and all(
        torch.equal(left_value, right_value)
        for left_row, right_row in zip(left_rows, right_rows, strict=True)
        for left_value, right_value in zip(left_row, right_row, strict=True)
    )


def _pair_factory(
    torch: Any,
    pair_row: Mapping[str, Any],
    sources: Mapping[str, Any],
    *,
    runtime: Any,
    modules: Mapping[str, Any],
) -> Any:
    pair_capture = modules["routing_capture"]
    pair_train = modules["pair_train"]
    rendering = modules["mesh_rendering"]
    campaign = modules["mesh_campaign"]
    variants = {}
    for variant in ("original", "counterfactual"):
        expected = pair_row["variants"][variant]
        capture = modules["capture_rows"][(pair_row["case_id"], variant)]
        artifact = capture["artifact"]
        metadata = artifact["metadata"]
        semantic = metadata["semantic_geometry"]
        if (
            capture.get("source_geometry") != expected["source_geometry"]
            or capture.get("target_geometry") != expected["target_geometry"]
            or metadata.get("prepared_sha256") != modules["prepared_sha256"]
            or metadata.get("case_sha256") != pair_row["case_sha256"]
            or pair_capture.canonical_sha256(semantic["source"])
            != expected["source_geometry"]["semantic_coordinates_sha256"]
            or pair_capture.canonical_sha256(semantic["target"])
            != expected["target_geometry"]["semantic_coordinates_sha256"]
        ):
            raise RoutingExecutionError(
                f"capture/prepared semantic crosslink changed: {pair_row['case_id']}:{variant}"
            )
        rendered = runtime.render(
            pair_row["case"], counterfactual=(variant == "counterfactual")
        )
        modules["coverage_stage"]._validate_target_render(
            pair_capture,
            rendered,
            expected["target_geometry"],
            case_id=pair_row["case_id"],
            variant=variant,
        )
        if semantic["target"] != rendered["geometry"]:
            raise RoutingExecutionError("captured and rendered target geometry differ")
        gold = campaign.exact_answer_ids(runtime, rendered, expected["answer"])
        boundary = expected["answer_boundary"]
        if (
            not gold
            or gold[-1] != runtime.primary_eos_id
            or len(gold[:-1]) != boundary["count"]
            or _hash_ids(pair_capture.canonical_sha256, gold[:-1]) != boundary["sha256"]
        ):
            raise RoutingExecutionError("answer boundary changed")
        source = sources[variant]
        if (
            source.device.type != "cpu"
            or source.dtype != torch.float32
            or list(source.shape) != expected["source_geometry"]["content_shape"]
        ):
            raise RoutingExecutionError("source capture domain changed")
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
            tuple(int(value) for value in gold),
            int(runtime.primary_eos_id),
            {
                "rendered": rendered,
                "artifact": artifact,
                "case_id": pair_row["case_id"],
                "split": pair_row["split"],
                "category": pair_row["category"],
            },
        )
    pair = pair_train.PairedCase(
        str(pair_row["case_id"]),
        str(pair_row["category"]),
        str(pair_row["question"]),
        variants["original"],
        variants["counterfactual"],
    )
    # The frozen validator is inventory-sized; enforce its per-pair invariants here.
    pair_train._validate_variant(torch, pair.original, "original")
    pair_train._validate_variant(torch, pair.counterfactual, "counterfactual")
    if (
        pair.original.prefix_ids == pair.counterfactual.prefix_ids
        or len(pair.original.prefix_ids) != len(pair.counterfactual.prefix_ids)
        or pair.original.suffix_ids != pair.counterfactual.suffix_ids
        or pair.original.gold_ids == pair.counterfactual.gold_ids
        or pair.original.source_tokens != pair.counterfactual.source_tokens
        or pair.original.source.shape != pair.counterfactual.source.shape
    ):
        raise RoutingExecutionError("streamed pair geometry changed")
    return pair


def _instrument_runtime(
    pair_train: Any,
    base: Any,
    campaign: Any,
    journal: list[dict[str, Any]],
    expected_inputs: Mapping[tuple[str, str], tuple[int, ...]],
    expected_cache_lengths: Mapping[tuple[str, str], int],
    training_steps: Mapping[int, str],
    allowed_purposes: set[str],
    journal_stream: Any | None = None,
) -> Any:
    def forward(input_ids: Any, cache: Any, keep: int, purpose: str) -> Any:
        if purpose not in allowed_purposes:
            raise RoutingExecutionError("mapped recipient purpose changed")
        fields = purpose.split(":")
        if fields[0].startswith("step-") and len(fields) == 3:
            case_id = training_steps[int(fields[0][5:])]
            variant = fields[1]
        elif fields[0] == "initial" and len(fields) == 5:
            case_id, variant = fields[2], fields[3]
        elif fields[0] == "diagnostic" and len(fields) == 5:
            case_id, variant = fields[2], fields[3]
        else:
            raise RoutingExecutionError("mapped recipient purpose changed")
        expected = expected_inputs.get((case_id, variant))
        actual = tuple(int(value) for value in input_ids.detach().cpu().tolist()[0])
        cache_length = int(cache.get_seq_length())
        if (
            expected is None
            or actual != expected
            or cache_length != expected_cache_lengths.get((case_id, variant))
        ):
            raise RoutingExecutionError("mapped recipient suffix IDs changed")
        output = base.forward_cached_training(input_ids, cache, keep, purpose)
        values = input_ids.detach().cpu().tolist()
        record = {
            "execution_id": purpose,
            "purpose": purpose,
            "input_tokens": int(input_ids.shape[-1]),
            "input_ids_sha256": campaign.digest(values),
            "input_ids": list(actual),
            "case_id": case_id,
            "variant": variant,
            "cache_length": cache_length,
            "cache_present": True,
            "sourcezero_before_adapter": purpose.endswith(":sourcezero"),
        }
        journal.append(record)
        if journal_stream is not None:
            _append(journal_stream, record)
        return output

    return pair_train.PairRuntime(
        base.ids,
        base.teacher,
        base.map_source,
        base.prefix_mse,
        forward,
        getattr(base, "source_fingerprint", None),
    )


def _metadata(prepared: Mapping[str, Any]) -> list[Any]:
    return [
        SimpleNamespace(case_id=row["case_id"], category=row["category"])
        for row in prepared["pairs"]
    ]


def _initial_ids(prepared: Mapping[str, Any]) -> list[str]:
    values = []
    for category in ("comparison", "lookup", "prose", "relation"):
        case_id = next(
            row["case_id"] for row in prepared["pairs"]
            if row["split"] == "optimization" and row["category"] == category
        )
        values.extend((f"{case_id}:original", f"{case_id}:counterfactual"))
    return values


def _variant(pair: Any, name: str) -> Any:
    return pair.original if name == "original" else pair.counterfactual


def _initial_replay(
    torch: Any,
    ids: Sequence[str],
    *,
    arm: str,
    adapter: Any,
    base_adapter: Any,
    pair_loader: Callable[[str], Any],
    base_runtime: Any,
    routed_runtime: Any,
) -> dict[str, Any]:
    rows = []
    for direction_id in ids:
        case_id, variant_name = direction_id.rsplit(":", 1)
        with pair_loader(case_id) as pair:
            variant = _variant(pair, variant_name)
            source = variant.source.to(next(adapter.parameters()).device)
            alignment = variant.alignment.to(source.device)
            with torch.no_grad():
                parent = base_runtime.map_source(base_adapter, variant.source, variant.alignment)
                candidate = routed_runtime.map_source(adapter, variant.source, variant.alignment)
                if (
                    not torch.equal(parent.content, candidate.content)
                    or not _cache_exact(torch, parent.cache, candidate.cache)
                ):
                    raise RoutingExecutionError("initial routed cache differs from parent")
                input_ids = routed_runtime.ids(variant.suffix_ids + variant.gold_ids[:-1])
                logits = routed_runtime.forward_cached_training(
                    input_ids,
                    candidate.cache,
                    len(variant.gold_ids),
                    f"initial:{arm}:{case_id}:{variant_name}:own",
                ).logits.float()
                labels = routed_runtime.ids(variant.gold_ids)
                nll = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.flatten()
                )
            nll_value = float(nll)
            del source, alignment, variant, parent, candidate, input_ids, logits, labels, nll
            rows.append({
                "direction_id": direction_id,
                "cache_exact": True,
                "candidate_own_nll": nll_value,
                "parent_replay_deferred_until_postfreeze_diagnostic": True,
            })
    return {"directions": 8, "cache_exact": True, "rows": rows}


def _audit_summary(
    audit: Mapping[str, Any],
    journal: Sequence[Mapping[str, Any]],
    expected_maximum_cache_tokens: int,
    expected_purposes: Sequence[str],
) -> dict[str, Any]:
    expected = {
        "forward_calls": 2832,
        "teacher_training_calls": 640,
        "mapped_training_calls": 1024,
        "mapped_evaluation_calls": 1168,
        "native_evaluation_calls": 0,
        "cached_gradient_calls": 1024,
        "cached_evaluation_calls": 1168,
        "uncached_calls": 640,
    }
    if any(audit.get(name) != value for name, value in expected.items()):
        raise RoutingExecutionError("recipient forward inventory changed")
    if audit.get("maximum_cache_tokens") != expected_maximum_cache_tokens:
        raise RoutingExecutionError("maximum recipient cache length changed")
    if (
        len(journal) != 2192
        or [row.get("purpose") for row in journal] != list(expected_purposes)
        or sum(row["sourcezero_before_adapter"] for row in journal) != 384
        or any(
            row["cache_present"] is not True
            or row["input_tokens"] != len(row["input_ids"])
            or row["cache_length"] < 1
            for row in journal
        )
    ):
        raise RoutingExecutionError("mapped suffix hook inventory changed")
    if (
        audit.get("cache_total_tensors") != audit.get("cache_connected_tensors")
        or audit.get("cache_total_tensors") != 65536
    ):
        raise RoutingExecutionError("training cache gradient connectivity changed")
    return {**expected, "mapped_hook_rows": len(journal), "sourcezero_rows": 384,
            "cache_connected_tensors": 65536, "cache_total_tensors": 65536}


def _expected_purposes(prepared: Mapping[str, Any]) -> list[str]:
    initial_ids = _initial_ids(prepared)
    values = []
    for arm in ("fixed", "routed"):
        values.extend(
            f"initial:{arm}:{direction_id}:own" for direction_id in initial_ids
        )
        values.extend(
            f"step-{step:05d}:{variant}:{source_role}"
            for step in range(1, 129)
            for variant in ("original", "counterfactual")
            for source_role in ("own", "crossed")
        )
    values.extend(
        f"diagnostic:{role}:{row['case_id']}:{row['variant']}:{source_role}"
        for role in ("parent", "fixed", "routed")
        for row in prepared["directions"]
        for source_role in ("own", "crossed", "sourcezero")
    )
    if len(values) != 2192:
        raise RoutingExecutionError("expected mapped purpose inventory changed")
    return values


def _cleanup_resources(handles: Sequence[Any], journal_stream: Any) -> list[str]:
    errors = []
    for handle in handles:
        try:
            handle.remove()
        except BaseException as error:
            errors.append(f"hook.remove: {error!r}")
    if journal_stream is not None:
        try:
            journal_stream.close()
        except BaseException as error:
            errors.append(f"journal.close: {error!r}")
    return errors


def _load_parent_checkpoint(
    torch: Any,
    parent_path: Path,
    parent_binding: Mapping[str, Any],
    *,
    modules: Mapping[str, Any],
    active_device: Any,
    parameter_manifest: Callable[[Any], Mapping[str, Any]],
) -> tuple[Any, Mapping[str, Any]]:
    """Load the reviewed step-116 parent through its strict recipient boundary."""

    return modules["routing_recipient"].load_fresh_parent(
        torch,
        parent_path,
        parent_binding,
        campaign=modules["mesh_campaign"],
        device=active_device,
        parameter_manifest=parameter_manifest,
    )


def run_recipient_study(
    output: Path,
    plan: Mapping[str, Any],
    core: Mapping[str, Any],
    device: Any,
    pilot_runtime: Any,
    prepared: Mapping[str, Any],
    capture_manifest: Path,
    parentbinding: Mapping[str, Any],
    modules: Mapping[str, Any],
) -> dict[str, Any]:
    """Run both fresh-parent arms and the post-freeze three-role diagnostic."""

    import torch

    required = {
        "routing_recipient", "routing_stage", "routing_adapter", "routing_train",
        "routing_diagnostic", "routing_capture", "runtime_cache", "pair_train",
        "coverage_stage", "mesh_campaign", "mesh_rendering", "mesh_adapter",
        "mesh_architectures", "routing",
    }
    if not output.is_dir() or not required.issubset(modules):
        raise RoutingExecutionError("execution output or module closure changed")
    if any((output / name).exists() for name in (
        "fixed", "routed", "diagnostic", "execution-result.json"
    )):
        raise RoutingExecutionError("refusing to overwrite routing execution evidence")
    canonical = modules["routing_capture"].canonical_sha256
    modules["routing_stage"].validate_prepared(prepared, canonical)
    store = modules["routing_recipient"].VerifiedCaptureStore(
        prepared,
        capture_manifest,
        routing_capture=modules["routing_capture"],
        runtime_cache=modules["runtime_cache"],
    )
    capture_evidence = store.verify_all()
    execution_modules = dict(modules)
    execution_modules["capture_rows"] = {
        (row["case_id"], row["variant"]): row for row in store.manifest["captures"]
    }
    execution_modules["prepared_sha256"] = prepared["prepared_sha256"]
    runtime, recipient_before = modules["routing_recipient"].build_frozen_recipient(
        torch, plan, core, device, output
    )
    journal: list[dict[str, Any]] = []
    expected_inputs: dict[tuple[str, str], tuple[int, ...]] = {}
    expected_cache_lengths: dict[tuple[str, str], int] = {}
    audit = modules["coverage_stage"]._audit_state()
    parent_path = Path(str(parentbinding.get("path", "")))
    pair_metadata = _metadata(prepared)

    def pair_factory(row: Mapping[str, Any], sources: Mapping[str, Any]) -> Any:
        pair = _pair_factory(
            torch, row, sources, runtime=runtime, modules=execution_modules
        )
        expected_inputs[(pair.case_id, "original")] = (
            pair.original.suffix_ids + pair.original.gold_ids[:-1]
        )
        expected_inputs[(pair.case_id, "counterfactual")] = (
            pair.counterfactual.suffix_ids + pair.counterfactual.gold_ids[:-1]
        )
        expected_cache_lengths[(pair.case_id, "original")] = len(pair.original.prefix_ids)
        expected_cache_lengths[(pair.case_id, "counterfactual")] = len(
            pair.counterfactual.prefix_ids
        )
        return pair

    def pair_loader(case_id: str) -> Any:
        return store.open_pair(case_id, pair_factory)

    schedule = prepared["schedules"]["fixed"]
    if schedule != prepared["schedules"]["routed"]:
        raise RoutingExecutionError("fixed and routed schedules differ")
    training_steps = {step: case_id for step, case_id in enumerate(schedule, 1)}
    expected_purposes = _expected_purposes(prepared)
    allowed_purposes = set(expected_purposes)
    raw_bridge = modules["coverage_stage"]._pair_runtime(torch, modules, runtime)
    journal_stream: Any = None
    handles: tuple[Any, ...] = ()
    primary: BaseException | None = None
    cleanup_errors: list[str] = []
    final_result: dict[str, Any] | None = None
    try:
        journal_stream = (output / "mapped-forward-journal.jsonl").open("x")
        handles = tuple(pilot_runtime._install_forward_audit(torch, runtime, audit))
        base_bridge = _instrument_runtime(
            modules["pair_train"],
            raw_bridge,
            modules["mesh_campaign"],
            journal,
            expected_inputs,
            expected_cache_lengths,
            training_steps,
            allowed_purposes,
            journal_stream,
        )
        routed_bridge = modules["routing_stage"].build_pair_runtime(
            modules["pair_train"],
            base_bridge,
            map_content=lambda adapter, source, alignment: adapter(source, alignment),
            content_to_cache=lambda content: modules["mesh_architectures"].content_to_cache(
                content, runtime.model
            ),
            active_device=runtime.device,
        )
    
        def load_parent() -> tuple[Any, Mapping[str, Any]]:
            return _load_parent_checkpoint(
                torch,
                parent_path,
                parentbinding,
                modules=modules,
                active_device=runtime.device,
                parameter_manifest=lambda value: device.parameter_manifest(torch, value),
            )

        manifests: dict[str, Mapping[str, Any]] = {}
        endpoint_bindings: dict[str, Mapping[str, Any]] = {}
        initial: dict[str, Mapping[str, Any]] = {}
        training: dict[str, Mapping[str, Any]] = {}
        initial_ids = _initial_ids(prepared)
        optimization = [row for row in pair_metadata if row.case_id in set(
            prepared["selection"]["optimization_case_ids"]
        )]
        for arm in ("fixed", "routed"):
            arm_output = output / arm
            arm_output.mkdir(exist_ok=False)
            base_adapter, parent_manifest = load_parent()
            router = modules["routing"].from_adapter(base_adapter)
            adapter = modules["routing_adapter"].RoutedPositionAdapter(base_adapter, router)
            initial[arm] = _initial_replay(
                torch,
                initial_ids,
                arm=arm,
                adapter=adapter,
                base_adapter=base_adapter,
                pair_loader=pair_loader,
                base_runtime=base_bridge,
                routed_runtime=routed_bridge,
            )
            before = device.parameter_manifest(torch, adapter)
            with (arm_output / "training.jsonl").open("x") as stream:
                result = modules["routing_train"].run_routing_arm(
                    torch,
                    modules["pair_train"],
                    routed_bridge,
                    adapter,
                    optimization,
                    prepared["schedules"][arm],
                    arm=arm,
                    pair_loader=pair_loader,
                    observer=lambda row: _append(stream, row),
                )
            optimizer_audit = modules["routing_stage"]._validate_optimizer_audit(
                result, arm
            )
            after = device.parameter_manifest(torch, adapter)
            route_audit = modules["routing_adapter"].route_audit(router)
            if (
                before == after
                or result.get("updates") != 128
                or len(result.get("records", [])) != 128
                or result.get("teacher_forward_count") != 256
                or result.get("mapped_forward_count") != 512
                or result.get("schedule_case_ids") != list(prepared["schedules"][arm])
                or route_audit["maximum_row_sum_error"] > 1e-6
                or route_audit["minimum"] < 0
                or (arm == "fixed" and route_audit["changed_coefficients"] != 0)
                or (arm == "routed" and route_audit["changed_coefficients"] == 0)
            ):
                raise RoutingExecutionError("training coverage or route audit changed")
            endpoint = modules["routing_recipient"].save_endpoint(
                torch, arm_output / "endpoint.pt", adapter, arm=arm
            )
            manifests[arm] = after
            endpoint_bindings[arm] = endpoint
            training[arm] = {
                "updates": result["updates"],
                "teacher_forwards": result["teacher_forward_count"],
                "mapped_forwards": result["mapped_forward_count"],
                **optimizer_audit,
                "parent_parameter_manifest": parent_manifest,
                "adapter_before": before,
                "adapter_after": after,
                "route_audit": route_audit,
                "checkpoint": endpoint,
            }
            _write_new(arm_output / "stage-result.json", {
                "schema": "learned-source-layer-routing-training-stage-result/v1",
                "arm": arm,
                **training[arm],
                "initial_replay": initial[arm],
                "quality_certified": False,
                "promotion_allowed": False,
            })
            del adapter, router, base_adapter

        diagnostic_output = output / "diagnostic"
        diagnostic_output.mkdir(exist_ok=False)

        @contextmanager
        def load_role(role: str) -> Iterator[Any]:
            base, manifest = load_parent()
            if role == "parent":
                adapter = modules["routing_adapter"].RoutedPositionAdapter(
                    base, modules["routing"].from_adapter(base)
                )
            else:
                adapter = modules["routing_recipient"].load_endpoint(
                    torch,
                    Path(endpoint_bindings[role]["path"]),
                    endpoint_bindings[role],
                    base,
                    routing=modules["routing"],
                    routing_adapter=modules["routing_adapter"],
                )
            try:
                yield adapter
            finally:
                del adapter, base, manifest

        parent_adapter, parent_manifest = load_parent()
        parent_routed = modules["routing_adapter"].RoutedPositionAdapter(
            parent_adapter, modules["routing"].from_adapter(parent_adapter)
        )
        parent_routed_manifest = device.parameter_manifest(torch, parent_routed)
        del parent_routed, parent_adapter
        evidence = {
            "parent": {
                "fixed": True, "role": "parent", "step": 116, "arm": "broad",
                "sha256": parentbinding["sha256"],
                "parameter_manifest": parent_routed_manifest,
            },
            **{
                arm: {
                    "fixed": True, "role": arm, "step": 128, "arm": arm,
                    "sha256": endpoint_bindings[arm]["sha256"],
                    "parameter_manifest": manifests[arm],
                }
                for arm in ("fixed", "routed")
            },
        }
        diagnostic = modules["routing_diagnostic"].run_diagnostics(
            torch,
            diagnostic_output,
            prepared,
            pair_metadata,
            pair_loader=pair_loader,
            endpoint_loaders={
                role: (lambda role=role: load_role(role))
                for role in ("parent", "fixed", "routed")
            },
            runtime=routed_bridge,
            pair_train=modules["pair_train"],
            routing_stage=modules["routing_stage"],
            parameter_manifest=lambda value: device.parameter_manifest(torch, value),
            endpoint_evidence=evidence,
            canonical_sha256=canonical,
        )
        diagnostic_rows = [
            json.loads(line)
            for line in (diagnostic_output / "diagnostic.jsonl").read_text().splitlines()
        ]
        parent_nll = {
            f"{row['case_id']}:{row['variant']}": row["own_nll"]
            for row in diagnostic_rows if row["checkpoint_role"] == "parent"
        }
        for arm in ("fixed", "routed"):
            for row in initial[arm]["rows"]:
                delta = abs(row["candidate_own_nll"] - parent_nll[row["direction_id"]])
                if not math.isfinite(delta) or delta > 1e-5:
                    raise RoutingExecutionError("initial CUDA own-NLL replay failed")
                row["parent_own_nll"] = parent_nll[row["direction_id"]]
                row["absolute_nll_delta"] = delta
        recipient_after = device.parameter_manifest(torch, runtime.model)
        if recipient_after != recipient_before:
            raise RoutingExecutionError("frozen recipient changed during study")
        maximum_cache_tokens = max(
            int(variant["target_geometry"]["prefix_ids"]["count"])
            for pair in prepared["pairs"]
            for variant in pair["variants"].values()
        )
        audit_summary = _audit_summary(
            audit, journal, maximum_cache_tokens, expected_purposes
        )
        result = {
            "schema": "learned-source-layer-routing-recipient-study/v1",
            "prepared_sha256": prepared["prepared_sha256"],
            "capture_verification": capture_evidence,
            "training": training,
            "initial_replay": initial,
            "diagnostic": diagnostic,
            "recipient_parameter_manifest": recipient_before,
            "recipient_unchanged": True,
            "source_tensors_verified_immutable_per_forward": True,
            "forward_audit": audit_summary,
            "quality_certified": False,
            "promotion_allowed": False,
        }
        _write_new(output / "execution-result.json", result)
        final_result = result
    except BaseException as error:
        primary = error
    finally:
        cleanup_errors.extend(_cleanup_resources(handles, journal_stream))
    if primary is not None:
        if cleanup_errors:
            raise primary.with_traceback(primary.__traceback__) from RoutingExecutionError(
                "recipient cleanup errors: " + "; ".join(cleanup_errors)
            )
        raise primary.with_traceback(primary.__traceback__)
    if cleanup_errors:
        raise RoutingExecutionError(
            "recipient cleanup failed: " + "; ".join(cleanup_errors)
        )
    if final_result is None:
        raise RoutingExecutionError("recipient execution produced no result")
    return final_result


__all__ = ["RoutingExecutionError", "run_recipient_study"]
