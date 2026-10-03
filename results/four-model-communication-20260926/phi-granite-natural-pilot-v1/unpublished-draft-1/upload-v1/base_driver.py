"""Shared Phi-source capture and Granite-recipient measurement helpers."""

from __future__ import annotations

import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import resource_guard as guard

SOURCE_ALIAS = "phi3"
TARGET_ALIAS = "granite"
SOURCE_LAYERS = 32
SOURCE_WIDTH = 6144
ARMS = [
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
]


def checked_render(
    runtime: Any, case: dict[str, Any], rendering: Any
) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"][runtime.alias]
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        values = rendered[key]
        if (
            len(values) != expected[key]["count"]
            or rendering_sha(values) != expected[key]["sha256"]
        ):
            raise ValueError(
                f"{runtime.alias}: tokenization drift for {case['id']}/{key}"
            )
    if (
        len(rendered["prefix_ids"]) > 1024
        or len(rendered["prefix_ids"]) + len(rendered["continuation_ids"]) > 1200
    ):
        raise ValueError("context limit exceeded")
    return rendered


def rendering_sha(value: Any) -> str:
    import roster_runtime

    return roster_runtime.canonical_sha256(value)


def cleanup(torch: Any, runtime: Any, destination: Path) -> None:
    import roster_runtime

    record = roster_runtime._final_cleanup(torch, runtime)
    guard.write(destination, record)
    if not record["strict_zero"]:
        raise ValueError("CUDA allocations survived stage cleanup")


def frozen_after(torch: Any, runtime: Any, before: dict[str, Any], out: Path) -> None:
    import roster_runtime

    after = roster_runtime.parameter_manifest(torch, runtime.model)
    guard.write(out, after)
    if not before["finite"] or before != after:
        raise ValueError("frozen model changed or became nonfinite")


def capture_sources(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    manifest: Any,
    output: Path,
    torch: Any,
    transformers: Any,
    monitor: Any,
) -> dict[str, Any]:
    import mesh_rendering as rendering
    import roster_runtime as roster
    import continuation_scoring as scoring
    import transfer_runtime as runtime_api

    out = output / "source"
    out.mkdir()
    projected_bytes = sum(
        row["render_checks"]["phi3"]["prefix_tokens"] * SOURCE_LAYERS * SOURCE_WIDTH * 4
        for row in payload["cases"]
    ) + (64 << 20)
    if (
        shutil.disk_usage(out).free
        < projected_bytes + protocol["cuda"]["disk_reserve_bytes"]
    ):
        raise ValueError("source output budget would consume disk reserve")
    guard.write(
        out / "disk-budget.json",
        {
            "projected_capture_bytes": projected_bytes,
            "free_bytes": shutil.disk_usage(out).free,
            "reserve_bytes": protocol["cuda"]["disk_reserve_bytes"],
        },
    )
    runtime = runtime_api.SourceRuntime(
        torch, transformers, rendering, manifest, SOURCE_ALIAS, "cuda:0"
    )
    before = roster.parameter_manifest(torch, runtime.model)
    guard.write(out / "parameter-before.json", before)
    captures = {}
    try:
        for index, case in enumerate(payload["cases"]):
            rendered = checked_render(runtime, case, rendering)
            runtime.sync()
            start = time.perf_counter()
            content = runtime_api.capture_source(runtime, rendered)
            runtime.sync()
            seconds = time.perf_counter() - start
            evidence = scoring.validate_prefill(
                runtime.trace, rendered["prefix_ids"], model_id=SOURCE_ALIAS
            )
            cpu_content = content.detach().float().cpu()
            del content
            if list(cpu_content.shape) != [
                SOURCE_LAYERS,
                len(rendered["prefix_ids"]),
                SOURCE_WIDTH,
            ]:
                raise ValueError("Phi source capture geometry changed")
            path = out / f"{index:03d}.pt"
            if (
                shutil.disk_usage(out).free
                < cpu_content.numel() * cpu_content.element_size()
                + (2 << 20)
                + protocol["cuda"]["disk_reserve_bytes"]
            ):
                raise ValueError("source publication would consume disk reserve")
            with path.open("xb") as stream:
                torch.save(
                    {
                        "source": cpu_content,
                        "case_id": case["id"],
                        "article_sha256": case["article_sha256"],
                        "source_geometry": rendered["geometry"],
                        "prefix_ids": rendered["prefix_ids"],
                        "prefix_sha256": rendered["prefix_sha256"],
                    },
                    stream,
                )
            captures[case["id"]] = {
                "file": guard.binding(path),
                "shape": list(cpu_content.shape),
                "source_only_trace": runtime.trace.copy(),
                "prefill_proof": evidence,
                "source_prefill_seconds": seconds,
                "article_sha256": case["article_sha256"],
            }
            del cpu_content
            monitor(
                {
                    "stage": "source_capture",
                    "completed": index + 1,
                    "total": len(payload["cases"]),
                }
            )
        frozen_after(torch, runtime, before, out / "parameter-after.json")
        guard.write(out / "captures.json", captures)
        return captures
    except BaseException as error:
        guard.write(
            out / "stage-error.json",
            {"error": str(error), "traceback": traceback.format_exc()},
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        content = None  # noqa: F841 - release a partial capture before CUDA cleanup
        cleanup(torch, runtime, out / "cleanup.json")


def measure_case(
    runtime: Any,
    case: dict[str, Any],
    protocol: dict[str, Any],
    payload: Any,
    captures: Any,
    adapters: Any,
    torch: Any,
) -> dict[str, Any]:
    import mesh_rendering as rendering
    import mesh_architectures as architectures
    import mesh_adapter
    import continuation_scoring as scoring
    import transfer_controls as controls
    import transfer_runtime as runtime_api
    import roster_runtime as roster

    rendered = checked_render(runtime, case, rendering)
    scoring.validate_target_ids(rendered["continuation_ids"], rendered["target_ids"])
    native = runtime_api.continuation_logits(runtime, rendered, purpose="native_full")
    native_trace = runtime.trace.copy()
    native_proof = scoring.validate_execution(
        native_trace,
        len(rendered["prefix_ids"]),
        rendered["continuation_ids"],
        execution_kind="native_full",
        prefix_ids=rendered["prefix_ids"],
        model_id=TARGET_ALIAS,
        purpose="native_full",
    )
    native_sha, native_finite = roster._tensor_digest(torch, native)
    if not native_finite:
        raise ValueError("nonfinite native logits")
    cache = runtime_api.prefix_cache(runtime, rendered, purpose="native_prefix")
    prefix_trace = runtime.trace.copy()
    scoring.validate_prefill(
        prefix_trace,
        rendered["prefix_ids"],
        model_id=TARGET_ALIAS,
        purpose="native_prefix",
    )
    cached = runtime_api.continuation_logits(
        runtime, rendered, cache, purpose="native_cached"
    )
    cached_trace = runtime.trace.copy()
    scoring.validate_execution(
        cached_trace,
        len(rendered["prefix_ids"]),
        rendered["continuation_ids"],
        execution_kind="cached_suffix",
        model_id=TARGET_ALIAS,
        purpose="native_cached",
    )
    metrics = scoring.score_logits(native, cached, rendered["target_ids"], torch)
    parity = {
        "maximum_abs_logit_delta": float((native - cached).abs().max()),
        "exact_argmax": bool(torch.equal(native.argmax(-1), cached.argmax(-1))),
        "maximum_abs_nll_delta": abs(metrics["nll_delta"]),
        "kl": metrics["kl_native_to_arm"],
    }
    parity["passed"] = (
        parity["maximum_abs_nll_delta"] <= protocol["parity"]["nll_tolerance"]
        and abs(parity["kl"]) <= protocol["parity"]["kl_tolerance"]
        and parity["exact_argmax"]
    )
    arms = {
        "native_cached": {"metrics": metrics, "trace": cached_trace, "parity": parity}
    }
    del cached, cache
    if not parity["passed"]:
        raise ValueError(f"native cached parity failed: {case['id']}: {parity}")
    if adapters is None:
        raise ValueError("adapter endpoints are required")
    if adapters is not None:
        parent, untrained = adapters
        captured = captures[case["id"]]
        saved = torch.load(
            guard.check(captured["file"]), map_location="cpu", weights_only=True
        )
        if (
            saved["case_id"] != case["id"]
            or saved["article_sha256"] != case["article_sha256"]
        ):
            raise ValueError("source capture case binding changed")
        source = saved["source"].to("cuda:0")
        plan = rendering.alignment_plan(
            saved["source_geometry"], rendered["geometry"], device="cuda:0"
        )
        wrong_id = payload["wrong_source_ids"][case["id"]]
        wrong_saved = torch.load(
            guard.check(captures[wrong_id]["file"]),
            map_location="cpu",
            weights_only=True,
        )
        if (
            wrong_saved["case_id"] != wrong_id
            or wrong_saved["article_sha256"] == saved["article_sha256"]
        ):
            raise ValueError("wrong-source control is not a different bound article")
        selected = None
        for arm in ARMS[1:]:
            selected = parent
            control = {"source_case_id": case["id"], "source_file": captured["file"]}
            if arm == "physical_source_zero":
                arm_source, extra = controls.physical_zero(source, torch)
                control.update(extra)
            elif arm == "shuffled_source":
                arm_source, extra = controls.resample_wrong_source(
                    wrong_saved["source"].to("cuda:0"), source.shape[1], torch
                )
                control.update(extra)
                control.update(
                    {
                        "source_case_id": wrong_id,
                        "source_file": captures[wrong_id]["file"],
                        "binding": next(
                            row
                            for row in payload["wrong_source_evidence"]
                            if row["case_id"] == case["id"]
                        ),
                        "alignment_geometry": "correct-source geometry after donor token-axis resampling",
                    }
                )
            else:
                arm_source = source
                if arm == "frozen_untrained_mapper":
                    selected = untrained
            runtime.sync()
            start = time.perf_counter()
            mapped = mesh_adapter.map_content(selected, arm_source, plan)
            cache = architectures.content_to_cache(mapped, runtime.model)
            runtime.sync()
            map_seconds = time.perf_counter() - start
            logits = runtime_api.continuation_logits(
                runtime, rendered, cache, purpose=arm
            )
            trace = runtime.trace.copy()
            proof = scoring.validate_execution(
                trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id=TARGET_ALIAS,
                purpose=arm,
            )
            arms[arm] = {
                "metrics": scoring.score_logits(
                    native, logits, rendered["target_ids"], torch
                ),
                "trace": trace,
                "suffix_only_proof": proof,
                "control": control,
                "alignment_and_adapter_frozen": True,
                "map_and_cache_seconds": map_seconds,
            }
            del logits, cache, mapped, arm_source
        del source, plan, saved, wrong_saved, selected, parent, untrained
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "prefix_bucket": case["prefix_bucket"],
        "model": runtime.alias,
        "prefix_tokens": len(rendered["prefix_ids"]),
        "scored_tokens": 64,
        "target_ids": rendered["target_ids"],
        "target_ids_sha256": rendering_sha(rendered["target_ids"]),
        "native_logits_sha256": native_sha,
        "native_argmax": native.argmax(-1).cpu().tolist(),
        "native_nll": metrics["native_nll"],
        "native_trace": native_trace,
        "native_proof": native_proof,
        "native_prefix_trace": prefix_trace,
        "arms": arms,
        "quality_certified": False,
    }
