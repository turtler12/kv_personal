"""Real-model held-out quality, latency, and verdict execution stages."""

# The execution boundary operates on lazy Transformers/Datasets/Torch objects.
# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportArgumentType=false, reportIndexIssue=false, reportCallIssue=false

from __future__ import annotations

import gc
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import write_artifact_json, write_json_atomic
from .cache_adapter import create_dynamic_cache, slice_cache, to_legacy_cache
from .data import select_deterministic_samples
from .evaluate import (
    EvaluationResult,
    RolloutCollapseMetrics,
    RolloutQualityMetrics,
    VariantEvaluation,
    bootstrap_ci,
    build_evaluation_result,
    clamp_cosine_roundoff,
    kl_divergence_from_logits,
    rollout_quality_metrics,
    top1_agreement,
    top_k_overlap,
)
from .latency import (
    LatencyBenchmarkResult,
    PhaseTimingSummary,
    benchmark_transfer_phases,
    synchronized_benchmark,
    torch_cuda_synchronizer,
)
from .mapper import (
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    nearest_layer_copy,
)
from .modeling import QwenRotaryAdapter
from .pipeline import (
    PipelineError,
    RealKvTransferPipeline,
    StageResult,
    _capture_attention_outputs,
    _decode_boundary,
    _empty_cuda,
    _model_device,
    _runtime_dtype,
    _smoke_token_batches,
    _torch,
)
from .report import (
    ImplementationEvidence,
    LatencyThresholds,
    PlanThresholds,
    QualityThresholds,
    build_verdict_report,
)
from .residual_rollout import _cache_to_device, _source_cache_rope_for_device

_VARIANTS = ("oracle", "reinjection", "direct", "mapped")


@dataclass(slots=True)
class BoundaryVariants:
    """Target boundary outputs for the four required comparison paths."""

    logits: dict[str, Any]
    caches: dict[str, Any]
    attentions: dict[str, list[Any]]


def run_evaluation(pipeline: RealKvTransferPipeline) -> StageResult:
    """Run frozen WikiText, HellaSwag, PIQA, next-token, and rollout evaluation."""

    pipeline._require_passed("fit")
    torch = _torch()
    split_devices = torch.cuda.is_available() and torch.cuda.device_count() >= 2
    source_loaded = pipeline._load_model(pipeline.config.source, device_index=0)
    target_loaded = pipeline._load_model(
        pipeline.config.target, device_index=1 if split_devices else 0
    )
    source_model = source_loaded.model.eval()
    target_model = target_loaded.model.eval()
    device = _model_device(target_model)
    source_rope = QwenRotaryAdapter(source_model)
    target_rope = QwenRotaryAdapter(target_model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=source_model,
        target_model=target_model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=str(_model_device(source_model)),
        target_device=str(device),
    )
    mapper = load_mapper_artifact(
        pipeline.selected_mapper_path(), device=str(device), dtype=_runtime_dtype(pipeline.config)
    )

    wiki_chunks, wiki_ids = _wikitext_chunks(pipeline, target_loaded.tokenizer)
    nlls: dict[str, list[float]] = {name: [] for name in _VARIANTS}
    next_kl: dict[str, list[float]] = {name: [] for name in _VARIANTS}
    next_top1: dict[str, list[float]] = {name: [] for name in _VARIANTS}
    next_top5: dict[str, list[float]] = {name: [] for name in _VARIANTS}
    attention: dict[str, list[float]] = {name: [] for name in _VARIANTS}
    per_layer_attention: dict[str, list[list[float]]] = {name: [] for name in _VARIANTS}
    rollout: dict[str, list[dict[str, Any]]] = {name: [] for name in _VARIANTS}

    continuation_count = pipeline.config.counts.eval_prompts
    for index, token_ids in enumerate(wiki_chunks):
        prefix_length = pipeline.data.wikitext_prefix_length
        tokens = torch.tensor([token_ids], device=device, dtype=torch.long)
        prefix = tokens[:, :prefix_length]
        continuation = tokens[:, prefix_length:]
        variants = _boundary_variants(
            source_model,
            target_model,
            mapper,
            prefix,
            source_rope=mapping_source_rope,
            target_rope=target_rope,
        )
        reference_logits = variants.logits["oracle"].float().cpu()
        for name in _VARIANTS:
            candidate_logits = variants.logits[name].float().cpu()
            next_kl[name].append(
                kl_divergence_from_logits(reference_logits.numpy(), candidate_logits.numpy())
            )
            next_top1[name].append(
                top1_agreement(reference_logits.numpy(), candidate_logits.numpy())
            )
            next_top5[name].append(
                top_k_overlap(reference_logits.numpy(), candidate_logits.numpy(), k=5)
            )
            layer_cosines = _attention_cosines_by_layer(
                variants.attentions["oracle"], variants.attentions[name]
            )
            per_layer_attention[name].append(layer_cosines)
            attention[name].append(float(np.mean(layer_cosines)))
            if index < continuation_count:
                nlls[name].append(
                    _score_continuation(
                        target_model,
                        variants.logits[name],
                        variants.caches[name],
                        continuation,
                    )
                )
        if index < pipeline.data.rollout_prompts:
            oracle_tokens = _greedy_rollout(
                target_model,
                variants.logits["oracle"],
                variants.caches["oracle"],
                tokens=pipeline.data.rollout_tokens,
            )
            for name in ("oracle", "direct", "mapped"):
                candidate_tokens = (
                    oracle_tokens
                    if name == "oracle"
                    else _greedy_rollout(
                        target_model,
                        variants.logits[name],
                        variants.caches[name],
                        tokens=pipeline.data.rollout_tokens,
                    )
                )
                common = _common_prefix_length(oracle_tokens, candidate_tokens)
                repetition = 1.0 - len(set(candidate_tokens)) / max(len(candidate_tokens), 1)
                rollout[name].append(
                    {
                        "common_prefix_tokens": common,
                        "token_agreement": _token_agreement(oracle_tokens, candidate_tokens),
                        "repetition_rate": repetition,
                        # Retain the legacy field for artifact compatibility, but
                        # define it only as early exact-oracle divergence. The old
                        # unique-token heuristic labeled the oracle itself as
                        # collapsed on normal text and is no longer used.
                        "collapsed": bool(common < 8),
                        "oracle_token_ids": oracle_tokens,
                        "candidate_token_ids": candidate_tokens,
                    }
                )
        del variants, tokens, prefix, continuation
        _empty_cuda()
        similarity_diagnostics = _build_similarity_diagnostics(
            sample_ids=wiki_ids,
            next_kl=next_kl,
            next_top1=next_top1,
            next_top5=next_top5,
            attention=attention,
            per_layer_attention=per_layer_attention,
        )
        write_artifact_json(
            pipeline.run_dir / "evaluation" / "similarity_diagnostics.json",
            similarity_diagnostics,
        )
        _write_evaluation_progress(
            pipeline,
            status="in_progress",
            phase="wikitext",
            wiki_ids=wiki_ids,
            nlls=nlls,
            next_kl=next_kl,
            next_top1=next_top1,
            next_top5=next_top5,
            attention=attention,
            per_layer_attention=per_layer_attention,
            rollout=rollout,
        )

    # QA arms viewed as (prefill -> decode): oracle/reinjection = B->B, direct/mapped
    # = A->B (raw copy / learned map), native_source = A->A (small-model floor). The
    # A->A arm is QA-only; LM metrics stay A->B (mapped) vs B->B (oracle).
    _QA_ARMS = (*_VARIANTS, "native_source")
    task_correct: dict[str, dict[str, list[float]]] = {
        name: {arm: [] for arm in _QA_ARMS} for name in ("hellaswag", "piqa")
    }
    task_details: dict[str, list[dict[str, Any]]] = {name: [] for name in ("hellaswag", "piqa")}
    task_ids: dict[str, list[str]] = {}
    task_rows = _task_rows(pipeline)
    task_expected = {name: len(rows) for name, rows in task_rows.items()}
    for task_name, rows in task_rows.items():
        task_ids[task_name] = [row["exact_id"] for row in rows]
        for row in rows:
            prompt_ids = target_loaded.tokenizer.encode(row["prompt"], add_special_tokens=False)
            if len(prompt_ids) < 2:
                prompt_ids = target_loaded.tokenizer.encode(
                    "Question: " + row["prompt"], add_special_tokens=False
                )
            prompt = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            variants = _boundary_variants(
                source_model,
                target_model,
                mapper,
                prompt,
                source_rope=mapping_source_rope,
                target_rope=target_rope,
            )
            choices = [
                torch.tensor(
                    [target_loaded.tokenizer.encode(choice, add_special_tokens=False)],
                    device=device,
                    dtype=torch.long,
                )
                for choice in row["choices"]
            ]
            sample_detail: dict[str, Any] = {
                "exact_id": row["exact_id"],
                "label": row["label"],
                "variants": {},
            }
            for variant in _VARIANTS:
                scores = [
                    _score_continuation(
                        target_model,
                        variants.logits[variant],
                        variants.caches[variant],
                        choice,
                    )
                    for choice in choices
                ]
                predicted = int(np.argmin(np.asarray(scores)))
                task_correct[task_name][variant].append(float(predicted == row["label"]))
                sample_detail["variants"][variant] = {
                    "choice_nll": scores,
                    "predicted_choice": predicted,
                    "correct": predicted == row["label"],
                }
            # A->A baseline: the source (small) model prefills AND decodes natively.
            # Independent of the transfer machinery; uses the source tokenizer/device.
            try:
                src_prompt_ids = source_loaded.tokenizer.encode(
                    row["prompt"], add_special_tokens=False
                )
                if len(src_prompt_ids) < 2:
                    src_prompt_ids = source_loaded.tokenizer.encode(
                        "Question: " + row["prompt"], add_special_tokens=False
                    )
                src_device = _model_device(source_model)
                src_prompt = torch.tensor([src_prompt_ids], device=src_device, dtype=torch.long)
                with torch.inference_mode():
                    src_out = source_model(input_ids=src_prompt, use_cache=True)
                src_logits = src_out.logits[:, -1, :].detach()
                src_cache = tuple(
                    (key.detach(), value.detach())
                    for key, value in to_legacy_cache(src_out.past_key_values)
                )
                src_scores = [
                    _score_continuation(
                        source_model,
                        src_logits,
                        src_cache,
                        torch.tensor(
                            [source_loaded.tokenizer.encode(choice, add_special_tokens=False)],
                            device=src_device,
                            dtype=torch.long,
                        ),
                    )
                    for choice in row["choices"]
                ]
                src_predicted = int(np.argmin(np.asarray(src_scores)))
                src_correct = float(src_predicted == row["label"])
                sample_detail["variants"]["native_source"] = {
                    "choice_nll": src_scores,
                    "predicted_choice": src_predicted,
                    "correct": src_predicted == row["label"],
                }
                del src_prompt, src_out, src_logits, src_cache
            except Exception as exc:  # never let the A->A baseline sink the whole eval
                src_correct = float("nan")
                sample_detail["variants"]["native_source"] = {"error": str(exc)}
            task_correct[task_name]["native_source"].append(src_correct)
            task_details[task_name].append(sample_detail)
            del prompt, variants, choices
            _empty_cuda()
            _write_evaluation_progress(
                pipeline,
                status="in_progress",
                phase=task_name,
                wiki_ids=wiki_ids,
                nlls=nlls,
                next_kl=next_kl,
                next_top1=next_top1,
                next_top5=next_top5,
                attention=attention,
                per_layer_attention=per_layer_attention,
                rollout=rollout,
                task_correct=task_correct,
                task_details=task_details,
                task_ids=task_ids,
                task_expected=task_expected,
            )

    task_scores = {
        variant: {task: float(np.mean(values[variant])) for task, values in task_correct.items()}
        for variant in _VARIANTS
    }
    native_source_task_scores = {
        task: float(np.nanmean(values["native_source"])) for task, values in task_correct.items()
    }
    evaluations: dict[str, VariantEvaluation] = {}
    for name in _VARIANTS:
        mean_nll = float(np.mean(nlls[name]))
        rollout_metrics = _rollout_metrics(rollout[name], pipeline.data.rollout_tokens)
        rollout_quality = _rollout_quality(rollout[name])
        evaluations[name] = VariantEvaluation(
            name=name,  # type: ignore[arg-type]
            prefix_nll=mean_nll,
            prefix_perplexity=float(math.exp(min(mean_nll, 700.0))),
            next_token_kl_from_oracle=float(np.mean(next_kl[name])),
            next_token_top1_agreement=float(np.mean(next_top1[name])),
            next_token_topk_overlap={5: float(np.mean(next_top5[name]))},
            attention_output_cosine=float(np.mean(attention[name])),
            per_layer_attention_output_cosine=tuple(
                float(value) for value in np.mean(np.asarray(per_layer_attention[name]), axis=0)
            ),
            task_scores=task_scores[name],
            rollout_collapse=rollout_metrics,
            rollout_quality=rollout_quality,
            metric_cis={
                "continuation_nll": bootstrap_ci(nlls[name], n_resamples=2_000),
                "next_token_kl": bootstrap_ci(next_kl[name], n_resamples=2_000),
                "next_token_top1": bootstrap_ci(next_top1[name], n_resamples=2_000),
                "attention_output_cosine": bootstrap_ci(attention[name], n_resamples=2_000),
            },
        )
    evaluation = build_evaluation_result(
        oracle=evaluations["oracle"],
        reinjection=evaluations["reinjection"],
        direct=evaluations["direct"],
        mapped=evaluations["mapped"],
        chance_floors={"hellaswag": 0.25, "piqa": 0.50},
        min_oracle_margin=0.01,
    )
    eval_dict = evaluation.to_dict()
    eval_dict["native_source_task_scores"] = native_source_task_scores
    # Clean (prefill -> decode) view of the QA arms, for direct A->A / A->B / B->B comparison.
    eval_dict["qa"] = {
        task: {
            "B->B": task_scores["oracle"][task],
            "A->B_mapped": task_scores["mapped"][task],
            "A->B_direct": task_scores["direct"][task],
            "A->A": native_source_task_scores[task],
        }
        for task in task_scores["oracle"]
    }
    write_artifact_json(pipeline.run_dir / "evaluation.json", eval_dict)
    write_artifact_json(
        pipeline.run_dir / "evaluation_sample_ids.json",
        {"wikitext": wiki_ids, **task_ids},
    )
    _write_evaluation_progress(
        pipeline,
        status="complete",
        phase="complete",
        wiki_ids=wiki_ids,
        nlls=nlls,
        next_kl=next_kl,
        next_top1=next_top1,
        next_top5=next_top5,
        attention=attention,
        per_layer_attention=per_layer_attention,
        rollout=rollout,
        task_correct=task_correct,
        task_details=task_details,
        task_ids=task_ids,
        task_expected=task_expected,
    )

    mapped = evaluation.mapped
    direct = evaluation.direct
    oracle = evaluation.oracle
    errors: list[str] = []
    if mapped.prefix_perplexity is None or oracle.prefix_perplexity is None:
        errors.append("mapped or oracle perplexity is missing")
    elif (
        mapped.prefix_perplexity / oracle.prefix_perplexity
        > pipeline.config.thresholds.perplexity_ratio
    ):
        errors.append("mapped perplexity ratio exceeds the acceptance threshold")
    if (
        mapped.next_token_top1_agreement is None
        or mapped.next_token_top1_agreement < pipeline.config.thresholds.top_token_agreement
    ):
        errors.append("mapped next-token agreement is below the acceptance threshold")
    if (
        evaluation.mean_floor_normalized_task_retention is None
        or evaluation.mean_floor_normalized_task_retention
        < pipeline.config.thresholds.floor_normalized_retention
    ):
        errors.append("floor-normalized task retention is below the acceptance threshold")
    if not _mapped_beats_direct(mapped, direct):
        errors.append("mapped transfer does not beat direct injection on all three quality metrics")
    result = StageResult(
        "evaluate",
        not errors,
        {
            "evaluation": evaluation.to_dict(),
            "quality_errors": errors,
            "progress_path": str(pipeline.run_dir / "evaluation" / "progress.json"),
            "similarity_diagnostics_path": str(
                pipeline.run_dir / "evaluation" / "similarity_diagnostics.json"
            ),
        },
        tuple(errors),
    )
    pipeline._record(result)
    del mapper, source_model, target_model, source_loaded, target_loaded
    gc.collect()
    _empty_cuda()
    return result


def run_latency(pipeline: RealKvTransferPipeline) -> StageResult:
    """Run the frozen L40S transfer-versus-prefill latency sweep."""

    pipeline._require_passed("evaluate")
    torch = _torch()
    source_loaded = pipeline._load_model(pipeline.config.source)
    source_model = source_loaded.model.eval()
    source_tokenizer = source_loaded.tokenizer
    device = _model_device(source_model)
    maximum = max(pipeline.config.sequence.lengths)
    token_ids = _smoke_token_batches(source_tokenizer, length=maximum, count=1)[0]
    all_tokens = torch.tensor([token_ids], device=device, dtype=torch.long)
    source_rope = QwenRotaryAdapter(source_model)
    with torch.inference_mode():
        source_output = source_model(input_ids=all_tokens[:, :-1], use_cache=True)
    post_rope = to_legacy_cache(source_output.past_key_values)
    positions = torch.arange(maximum - 1, device=device)
    content_cache = tuple(
        (
            source_rope.strip_keys(key.float(), positions)
            .to(dtype=_runtime_dtype(pipeline.config))
            .cpu(),
            value.to(dtype=_runtime_dtype(pipeline.config)).cpu(),
        )
        for key, value in post_rope
    )
    del source_output, post_rope, source_model, source_loaded, source_rope
    _empty_cuda()

    target_loaded = pipeline._load_model(pipeline.config.target)
    target_model = target_loaded.model.eval()
    device = _model_device(target_model)
    tokens = all_tokens.to(device=device)
    del all_tokens
    target_rope = QwenRotaryAdapter(target_model)
    mapper_artifact = load_mapper_artifact(
        pipeline.selected_mapper_path(), device=str(device), dtype=_runtime_dtype(pipeline.config)
    )
    resident_content = tuple(
        (key.to(device=device), value.to(device=device)) for key, value in content_cache
    )
    del content_cache
    synchronize = torch_cuda_synchronizer(device)
    results: list[LatencyBenchmarkResult] = []
    for prefix_length in pipeline.config.sequence.lengths:
        prefix_content = slice_cache(resident_content, end=prefix_length - 1)
        position_ids = torch.arange(prefix_length - 1, device=device)
        boundary_token = tokens[:, prefix_length - 1 : prefix_length]
        full_prefix = tokens[:, :prefix_length]

        def mapper(
            prefix_content: Any = prefix_content,
            position_ids: Any = position_ids,
        ) -> tuple[Any, ...]:
            mapped = map_source_cache_to_target_cache(
                prefix_content,
                mapper_artifact,
                positions=position_ids,
                source_rope=None,
                target_rope=target_rope,
            )
            return tuple((layer.keys, layer.values) for layer in mapped)

        def boundary(mapped_cache: tuple[Any, ...], boundary_token: Any = boundary_token) -> Any:
            return _decode_boundary(target_model, boundary_token, mapped_cache).logits[:, -1, :]

        def baseline(full_prefix: Any = full_prefix) -> Any:
            with torch.inference_mode():
                return target_model(input_ids=full_prefix, use_cache=True).logits[:, -1, :]

        torch.cuda.reset_peak_memory_stats()
        result = benchmark_transfer_phases(
            mapper=mapper,
            boundary=boundary,
            baseline_prefill=baseline,
            prefix_length=prefix_length,
            warmups=50,
            repetitions=100,
            synchronize=synchronize,
            peak_vram_bytes=None,
            metadata={
                "batch_size": 1,
                "source_prefill_included": False,
                "gpu": torch.cuda.get_device_name(device),
            },
        )
        cold_mapper_load = None
        if prefix_length == 8192:
            cold_mapper_load = synchronized_benchmark(
                lambda: load_mapper_artifact(
                    pipeline.selected_mapper_path(),
                    device=str(device),
                    dtype=_runtime_dtype(pipeline.config),
                ),
                phase="cold_mapper_load",
                warmups=0,
                repetitions=3,
                synchronize=synchronize,
            )
        result = LatencyBenchmarkResult(
            prefix_length=result.prefix_length,
            mapper=result.mapper,
            boundary=result.boundary,
            transfer=result.transfer,
            baseline_prefill=result.baseline_prefill,
            peak_vram_bytes=torch.cuda.max_memory_allocated(device),
            cold_mapper_load=cold_mapper_load,
            metadata=result.metadata,
        )
        results.append(result)
        _empty_cuda()

    payload = [result.to_dict(include_samples=True) for result in results]
    write_artifact_json(pipeline.run_dir / "latency.json", payload)
    _write_latency_plot(results, pipeline.run_dir / "latency.png")
    cell = next(result for result in results if result.prefix_length == 8192)
    errors: list[str] = []
    if cell.transfer.p50_ms > pipeline.config.thresholds.transfer_p50_ms:
        errors.append("8K transfer p50 exceeds threshold")
    if cell.transfer.p95_ms > pipeline.config.thresholds.transfer_p95_ms:
        errors.append("8K transfer p95 exceeds threshold")
    if cell.speedup_p50 < pipeline.config.thresholds.speedup:
        errors.append("8K p50 speedup is below threshold")
    if cell.speedup_p95 < pipeline.config.thresholds.speedup:
        errors.append("8K p95 speedup is below threshold")
    stage = StageResult(
        "latency",
        not errors,
        {"cells": payload, "latency_errors": errors},
        tuple(errors),
    )
    pipeline._record(stage)
    _empty_cuda()
    return stage


def run_report(pipeline: RealKvTransferPipeline) -> StageResult:
    """Build the strict one-page final verdict from frozen artifacts."""

    evaluation = _load_evaluation(pipeline.run_dir / "evaluation.json")
    latency_path = pipeline.run_dir / "latency.json"
    latency = _load_latency(latency_path) if latency_path.exists() else _missing_latency()
    stage0 = _stage_passed(pipeline, "stage0")
    smoke = _stage_passed(pipeline, "smoke")
    controls = _stage_payload(pipeline, "controls")
    fit = _stage_payload(pipeline, "fit")
    implementation = ImplementationEvidence(
        existing_controls_passed=stage0,
        compatibility_passed=smoke,
        target_cache_reinjection_passed=bool(controls.get("passed")),
        negative_controls_detected=bool(controls.get("passed")),
        finite_held_out_r2=bool(fit.get("metrics", {}).get("finite_r2")),
        mapper_serialization_deterministic=all(
            bool(item["deterministic"]) for item in fit.get("metrics", {}).get("mappers", [])
        ),
    )
    thresholds = PlanThresholds(
        quality=QualityThresholds(
            mapped_perplexity_ratio_max=pipeline.config.thresholds.perplexity_ratio,
            mapped_top1_agreement_min=pipeline.config.thresholds.top_token_agreement,
            mean_floor_normalized_retention_min=(
                pipeline.config.thresholds.floor_normalized_retention
            ),
        ),
        latency=LatencyThresholds(
            prefix_length=8192,
            transfer_p50_max_ms=pipeline.config.thresholds.transfer_p50_ms,
            transfer_p95_max_ms=pipeline.config.thresholds.transfer_p95_ms,
            speedup_p50_min=pipeline.config.thresholds.speedup,
            speedup_p95_min=pipeline.config.thresholds.speedup,
        ),
    )
    verdict = build_verdict_report(
        evaluation=evaluation,
        latency=latency,
        implementation=implementation,
        thresholds=thresholds,
    )
    write_artifact_json(pipeline.run_dir / "verdict.json", verdict.to_dict())
    write_json_atomic(
        pipeline.run_dir / "verdict.md.json",
        {"markdown": verdict.to_markdown()},
    )
    (pipeline.run_dir / "verdict.md").write_text(verdict.to_markdown() + "\n", encoding="utf-8")
    result = StageResult(
        "report",
        verdict.passed,
        {"verdict": verdict.to_dict()},
        () if verdict.passed else (f"POC verdict: {verdict.outcome}",),
    )
    pipeline._record(result)
    return result


def _boundary_variants(
    source_model: Any,
    target_model: Any,
    mapper: TransferMapArtifact,
    prompt_tokens: Any,
    *,
    source_rope: QwenRotaryAdapter,
    target_rope: QwenRotaryAdapter,
) -> BoundaryVariants:
    torch = _torch()
    if prompt_tokens.shape[1] < 2:
        raise ValueError("a transfer prompt must contain at least two tokens")
    prefix = prompt_tokens[:, :-1]
    boundary = prompt_tokens[:, -1:]
    try:
        source_device = _model_device(source_model)
    except StopIteration:
        source_device = prompt_tokens.device
    try:
        target_device = _model_device(target_model)
    except StopIteration:
        target_device = prompt_tokens.device
    source_prefix = prefix.to(device=source_device)
    with torch.inference_mode():
        source_output = source_model(input_ids=source_prefix, use_cache=True)
        target_output = target_model(input_ids=prefix, use_cache=True)
    moved_source_cache = _cache_to_device(
        to_legacy_cache(source_output.past_key_values), target_device
    )
    source_cache = tuple((layer.keys, layer.values) for layer in moved_source_cache)
    target_cache = to_legacy_cache(target_output.past_key_values)
    positions = torch.arange(prefix.shape[1], device=target_device)
    mapped = map_source_cache_to_target_cache(
        source_cache,
        mapper,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
    )
    mapped_cache = tuple((layer.keys, layer.values) for layer in mapped)
    cache_inputs = {
        "reinjection": target_cache,
        "direct": tuple(
            (layer.keys, layer.values)
            for layer in nearest_layer_copy(source_cache, len(mapper.layer_maps))
        ),
        "mapped": mapped_cache,
    }
    logits: dict[str, Any] = {}
    caches: dict[str, Any] = {}
    attentions: dict[str, list[Any]] = {}

    # The oracle must traverse the actual full-target-prefill path. Decoding the
    # boundary token from a target prefix cache is the reinjection control, not an
    # independent oracle, and using it for both variants could hide a cache API or
    # position-handling defect.
    with _capture_attention_outputs(target_model) as captured, torch.inference_mode():
        oracle_output = target_model(input_ids=prompt_tokens, use_cache=True)
    logits["oracle"] = oracle_output.logits[:, -1, :].detach()
    caches["oracle"] = tuple(
        (key.detach(), value.detach())
        for key, value in to_legacy_cache(oracle_output.past_key_values)
    )
    attentions["oracle"] = list(captured)

    for name in ("reinjection", "direct", "mapped"):
        with _capture_attention_outputs(target_model) as captured:
            output = _decode_boundary(target_model, boundary, cache_inputs[name])
        logits[name] = output.logits[:, -1, :].detach()
        caches[name] = tuple(
            (key.detach(), value.detach()) for key, value in to_legacy_cache(output.past_key_values)
        )
        attentions[name] = list(captured)
    return BoundaryVariants(logits=logits, caches=caches, attentions=attentions)


def _score_continuation(
    model: Any,
    boundary_logits: Any,
    boundary_cache: Any,
    continuation: Any,
    *,
    chunk_size: int = 64,
) -> float:
    torch = _torch()
    if continuation.ndim != 2 or continuation.shape[0] != 1 or continuation.shape[1] < 1:
        raise ValueError("continuation must have shape [1, tokens] with at least one token")
    total_nll = torch.nn.functional.cross_entropy(
        boundary_logits.float(), continuation[:, 0], reduction="sum"
    )
    token_count = 1
    if continuation.shape[1] == 1:
        return float(total_nll.item())
    cache = create_dynamic_cache(_clone_legacy(boundary_cache))
    prefix_length = int(to_legacy_cache(boundary_cache)[0][0].shape[2])
    feed = continuation[:, :-1]
    labels = continuation[:, 1:]
    for start in range(0, feed.shape[1], chunk_size):
        end = min(start + chunk_size, feed.shape[1])
        positions = torch.arange(
            prefix_length + start,
            prefix_length + end,
            device=feed.device,
            dtype=torch.long,
        )
        with torch.inference_mode():
            output = model(
                input_ids=feed[:, start:end],
                past_key_values=cache,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
                use_cache=True,
            )
        cache = output.past_key_values
        logits = output.logits.float().reshape(-1, output.logits.shape[-1])
        expected = labels[:, start:end].reshape(-1)
        total_nll = total_nll + torch.nn.functional.cross_entropy(logits, expected, reduction="sum")
        token_count += int(expected.numel())
    return float((total_nll / token_count).item())


def _greedy_rollout(model: Any, logits: Any, cache: Any, *, tokens: int) -> list[int]:
    torch = _torch()
    dynamic = create_dynamic_cache(_clone_legacy(cache))
    position = int(to_legacy_cache(cache)[0][0].shape[2])
    next_logits = logits
    generated: list[int] = []
    for offset in range(tokens):
        token = torch.argmax(next_logits, dim=-1, keepdim=True)
        generated.append(int(token.item()))
        cache_position = torch.tensor([position + offset], device=token.device)
        with torch.inference_mode():
            output = model(
                input_ids=token,
                past_key_values=dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        dynamic = output.past_key_values
        next_logits = output.logits[:, -1, :]
    return generated


def _wikitext_chunks(
    pipeline: RealKvTransferPipeline, tokenizer: Any
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    from datasets import load_dataset

    pin = pipeline.data.wikitext
    dataset = load_dataset(
        pin.dataset_id,
        name=pin.name,
        split=pin.split,
        revision=pin.revision,
    )
    text = "\n\n".join(str(row[pin.text_key]) for row in dataset if row[pin.text_key].strip())
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    chunk_length = pipeline.data.wikitext_prefix_length + pipeline.data.wikitext_continuation_length
    required = max(
        pipeline.config.counts.eval_prompts,
        pipeline.data.next_token_prompts,
        pipeline.data.rollout_prompts,
    )
    chunks: list[list[int]] = []
    ids: list[dict[str, Any]] = []
    import hashlib

    for index in range(required):
        start = (pipeline.data.wikitext_chunk_offset + index) * chunk_length
        chunk = token_ids[start : start + chunk_length]
        if len(chunk) != chunk_length:
            raise PipelineError(f"WikiText only supplied {len(chunks)} complete held-out chunks")
        chunks.append([int(token) for token in chunk])
        digest = hashlib.sha256(",".join(str(token) for token in chunk).encode("utf-8")).hexdigest()
        ids.append({"token_offset": start, "token_sha256": digest})
    return chunks, ids


def _task_rows(pipeline: RealKvTransferPipeline) -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    result: dict[str, list[dict[str, Any]]] = {}
    for task, pin, count in (
        ("hellaswag", pipeline.data.hellaswag, pipeline.data.hellaswag_examples),
        ("piqa", pipeline.data.piqa, pipeline.data.piqa_examples),
    ):
        dataset = load_dataset(
            pin.dataset_id,
            name=pin.name,
            split=pin.split,
            revision=pin.revision,
        )
        metadata_keys = ("endings", "label") if task == "hellaswag" else ("sol1", "sol2", "label")
        selected = select_deterministic_samples(
            dataset,
            dataset_name=pin.dataset_id,
            split=pin.split,
            count=count,
            text_key=pin.text_key,
            id_key=pin.id_key,
            namespace=f"qwen3-kv-transfer-{task}-v1",
            metadata_keys=metadata_keys,
        )
        rows = []
        for sample in selected.samples:
            if task == "hellaswag":
                choices = [" " + str(value) for value in sample.metadata["endings"]]
            else:
                choices = [
                    " " + str(sample.metadata["sol1"]),
                    " " + str(sample.metadata["sol2"]),
                ]
            rows.append(
                {
                    "exact_id": sample.exact_id,
                    "prompt": sample.text,
                    "choices": choices,
                    "label": int(sample.metadata["label"]),
                }
            )
        result[task] = rows
    return result


def _rollout_metrics(
    rows: list[dict[str, Any]], continuation_tokens: int
) -> RolloutCollapseMetrics | None:
    if not rows:
        return None
    collapsed = sum(bool(row["collapsed"]) for row in rows)
    return RolloutCollapseMetrics(
        prompts=len(rows),
        continuation_tokens=continuation_tokens,
        collapsed_prompts=collapsed,
        collapse_rate=collapsed / len(rows),
        mean_tokens_before_collapse=float(
            np.mean([float(row["common_prefix_tokens"]) for row in rows])
        ),
        repetition_rate=float(np.mean([float(row["repetition_rate"]) for row in rows])),
        notes=(
            "Legacy compatibility metric: collapse now means exact oracle common prefix below "
            "eight tokens. Use rollout_quality for fidelity and degeneration analysis.",
        ),
    )


def _rollout_quality(rows: list[dict[str, Any]]) -> RolloutQualityMetrics | None:
    """Aggregate exact fidelity and oracle-relative loop diagnostics."""

    if not rows:
        return None
    oracle = np.asarray([row["oracle_token_ids"] for row in rows], dtype=np.int64)
    candidate = np.asarray([row["candidate_token_ids"] for row in rows], dtype=np.int64)
    return rollout_quality_metrics(oracle, candidate)


def _mapped_beats_direct(mapped: VariantEvaluation, direct: VariantEvaluation) -> bool:
    return bool(
        mapped.next_token_kl_from_oracle is not None
        and direct.next_token_kl_from_oracle is not None
        and mapped.next_token_kl_from_oracle < direct.next_token_kl_from_oracle
        and mapped.prefix_perplexity is not None
        and direct.prefix_perplexity is not None
        and mapped.prefix_perplexity < direct.prefix_perplexity
        and mapped.attention_output_cosine is not None
        and direct.attention_output_cosine is not None
        and mapped.attention_output_cosine > direct.attention_output_cosine
    )


def _clone_legacy(cache: Any) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (key.detach().clone(), value.detach().clone()) for key, value in to_legacy_cache(cache)
    )


def _attention_cosines_by_layer(reference: list[Any], candidate: list[Any]) -> list[float]:
    torch = _torch()
    result = []
    for ref, cand in zip(reference, candidate, strict=True):
        if ref is None or cand is None:
            raise PipelineError("attention capture is incomplete")
        measured = float(
            torch.nn.functional.cosine_similarity(ref.double(), cand.double(), dim=-1).mean()
        )
        result.append(clamp_cosine_roundoff(measured))
    return result


def _build_similarity_diagnostics(
    *,
    sample_ids: Sequence[Any],
    next_kl: dict[str, list[float]],
    next_top1: dict[str, list[float]],
    next_top5: dict[str, list[float]],
    attention: dict[str, list[float]],
    per_layer_attention: dict[str, list[list[float]]],
) -> dict[str, Any]:
    """Describe the improvement from initial direct injection to final mapped transfer."""

    completed = len(attention["direct"])
    if completed == 0:
        raise ValueError("similarity diagnostics require at least one completed sample")
    compared_series = {
        "attention_output_cosine": (attention["direct"], attention["mapped"], True),
        "next_token_kl_from_oracle": (next_kl["direct"], next_kl["mapped"], False),
        "next_token_top1_agreement": (next_top1["direct"], next_top1["mapped"], True),
        "next_token_top5_overlap": (next_top5["direct"], next_top5["mapped"], True),
    }
    for name, (initial, final, _higher_is_better) in compared_series.items():
        if len(initial) != completed or len(final) != completed:
            raise ValueError(f"{name} does not cover every completed similarity sample")

    initial_layers = np.asarray(per_layer_attention["direct"], dtype=float)
    final_layers = np.asarray(per_layer_attention["mapped"], dtype=float)
    if initial_layers.shape != final_layers.shape or initial_layers.shape[0] != completed:
        raise ValueError("initial and final per-layer similarity shapes differ")

    aggregate: dict[str, dict[str, Any]] = {}
    for name, (initial, final, higher_is_better) in compared_series.items():
        initial_mean = float(np.mean(initial))
        final_mean = float(np.mean(final))
        difference = final_mean - initial_mean
        aggregate[name] = {
            "initial_direct_mean": initial_mean,
            "final_mapped_mean": final_mean,
            "difference_final_minus_initial": difference,
            "improvement": difference if higher_is_better else -difference,
            "higher_is_better": higher_is_better,
        }

    per_layer = []
    for layer in range(initial_layers.shape[1]):
        initial_mean = float(np.mean(initial_layers[:, layer]))
        final_mean = float(np.mean(final_layers[:, layer]))
        per_layer.append(
            {
                "target_layer": layer,
                "initial_direct_attention_output_cosine": initial_mean,
                "final_mapped_attention_output_cosine": final_mean,
                "difference_final_minus_initial": final_mean - initial_mean,
            }
        )

    per_sample = []
    for index in range(completed):
        per_sample.append(
            {
                "sample_index": index,
                "sample_id": sample_ids[index],
                "attention_output_cosine": {
                    "initial_direct": attention["direct"][index],
                    "final_mapped": attention["mapped"][index],
                    "difference_final_minus_initial": (
                        attention["mapped"][index] - attention["direct"][index]
                    ),
                },
                "next_token_kl_from_oracle": {
                    "initial_direct": next_kl["direct"][index],
                    "final_mapped": next_kl["mapped"][index],
                },
                "next_token_top1_agreement": {
                    "initial_direct": next_top1["direct"][index],
                    "final_mapped": next_top1["mapped"][index],
                },
                "next_token_top5_overlap": {
                    "initial_direct": next_top5["direct"][index],
                    "final_mapped": next_top5["mapped"][index],
                },
            }
        )

    return {
        "schema_version": "kv-transfer-similarity-diagnostics/v1",
        "status": "complete" if completed == len(sample_ids) else "in_progress",
        "completed_samples": completed,
        "expected_samples": len(sample_ids),
        "definitions": {
            "initial": "unmapped source KV cache directly injected into the target model",
            "final": "source KV cache transformed by the selected mapper before target injection",
            "reference": "the target model's full-prefill oracle output",
        },
        "aggregate": aggregate,
        "per_layer_attention_output_cosine": per_layer,
        "per_sample": per_sample,
    }


def _write_evaluation_progress(
    pipeline: RealKvTransferPipeline,
    *,
    status: str,
    phase: str,
    wiki_ids: Sequence[Any],
    nlls: dict[str, list[float]],
    next_kl: dict[str, list[float]],
    next_top1: dict[str, list[float]],
    next_top5: dict[str, list[float]],
    attention: dict[str, list[float]],
    per_layer_attention: dict[str, list[list[float]]],
    rollout: dict[str, list[dict[str, float | int | bool]]],
    task_correct: dict[str, dict[str, list[float]]] | None = None,
    task_details: dict[str, list[dict[str, Any]]] | None = None,
    task_ids: dict[str, list[str]] | None = None,
    task_expected: dict[str, int] | None = None,
) -> None:
    """Atomically checkpoint raw evaluation observations after each expensive sample."""

    completed_wiki = len(next_kl["oracle"])
    task_correct = task_correct or {}
    task_details = task_details or {}
    task_ids = task_ids or {}
    task_expected = task_expected or {}
    tasks = {
        task: {
            "completed_samples": len(values["oracle"]),
            "expected_samples": task_expected.get(task),
            "completed_sample_ids": task_ids.get(task, [])[: len(values["oracle"])],
            "correct": values,
            "samples": task_details.get(task, []),
        }
        for task, values in task_correct.items()
    }
    payload = {
        "schema_version": "kv-transfer-evaluation-progress/v1",
        "status": status,
        "phase": phase,
        "selected_mapper_path": str(pipeline.selected_mapper_path()),
        "wikitext": {
            "completed_samples": completed_wiki,
            "expected_samples": len(wiki_ids),
            "completed_sample_ids": list(wiki_ids[:completed_wiki]),
            "continuation_nll": nlls,
            "next_token_kl_from_oracle": next_kl,
            "next_token_top1_agreement": next_top1,
            "next_token_top5_overlap": next_top5,
            "attention_output_cosine": attention,
            "per_layer_attention_output_cosine": per_layer_attention,
            "rollout": rollout,
        },
        "tasks": tasks,
    }
    write_artifact_json(pipeline.run_dir / "evaluation" / "progress.json", payload)


def _common_prefix_length(first: Sequence[int], second: Sequence[int]) -> int:
    count = 0
    for left, right in zip(first, second, strict=True):
        if left != right:
            break
        count += 1
    return count


def _token_agreement(first: Sequence[int], second: Sequence[int]) -> float:
    return sum(left == right for left, right in zip(first, second, strict=True)) / len(first)


def _stage_payload(pipeline: RealKvTransferPipeline, name: str) -> dict[str, Any]:
    import json

    return json.loads((pipeline.run_dir / "stages" / f"{name}.json").read_text(encoding="utf-8"))


def _stage_passed(pipeline: RealKvTransferPipeline, name: str) -> bool:
    return bool(_stage_payload(pipeline, name).get("passed"))


def _load_evaluation(path: Path) -> EvaluationResult:
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    variants = {}
    for name in _VARIANTS:
        item = raw[name]
        rollout_raw = item.get("rollout_collapse")
        rollout = RolloutCollapseMetrics(**rollout_raw) if rollout_raw else None
        quality_raw = item.get("rollout_quality")
        rollout_quality = None
        if quality_raw:
            rollout_quality = RolloutQualityMetrics(
                fidelity=quality_raw["fidelity"],
                ngram_diagnostics={
                    int(key): value
                    for key, value in quality_raw.get("ngram_diagnostics", {}).items()
                },
                notes=tuple(quality_raw.get("notes", ())),
            )
        variants[name] = VariantEvaluation(
            name=name,  # type: ignore[arg-type]
            prefix_nll=item.get("prefix_nll"),
            prefix_perplexity=item.get("prefix_perplexity"),
            next_token_kl_from_oracle=item.get("next_token_kl_from_oracle"),
            next_token_top1_agreement=item.get("next_token_top1_agreement"),
            next_token_topk_overlap={
                int(key): float(value)
                for key, value in item.get("next_token_topk_overlap", {}).items()
            },
            attention_output_cosine=item.get("attention_output_cosine"),
            per_layer_attention_output_cosine=tuple(
                item.get("per_layer_attention_output_cosine", ())
            ),
            task_scores=item.get("task_scores", {}),
            rollout_collapse=rollout,
            rollout_quality=rollout_quality,
            oracle_forced_fidelity=item.get("oracle_forced_fidelity"),
        )
    return build_evaluation_result(
        oracle=variants["oracle"],
        reinjection=variants["reinjection"],
        direct=variants["direct"],
        mapped=variants["mapped"],
        chance_floors={"hellaswag": 0.25, "piqa": 0.50},
        min_oracle_margin=0.01,
    )


def _load_latency(path: Path) -> list[LatencyBenchmarkResult]:
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    results = []
    for item in raw:

        def phase(name: str, item: dict[str, Any] = item) -> PhaseTimingSummary:
            value = item[name]
            return PhaseTimingSummary(
                phase=name,
                warmups=int(value["warmups"]),
                repetitions=int(value["repetitions"]),
                samples_ms=tuple(float(sample) for sample in value["samples_ms"]),
                p50_ms=float(value["p50_ms"]),
                p95_ms=float(value["p95_ms"]),
                p99_ms=float(value["p99_ms"]),
                mean_ms=float(value["mean_ms"]),
                std_ms=float(value["std_ms"]),
                min_ms=float(value["min_ms"]),
                max_ms=float(value["max_ms"]),
            )

        results.append(
            LatencyBenchmarkResult(
                prefix_length=int(item["prefix_length"]),
                mapper=phase("mapper"),
                boundary=phase("boundary"),
                transfer=phase("transfer"),
                baseline_prefill=phase("baseline_prefill"),
                peak_vram_bytes=item.get("peak_vram_bytes"),
                metadata=item.get("metadata"),
            )
        )
    return results


def _write_latency_plot(results: Sequence[LatencyBenchmarkResult], path: Path) -> None:
    import matplotlib.pyplot as plt

    lengths = [result.prefix_length for result in results]
    transfer = [result.transfer.p50_ms for result in results]
    prefill = [result.baseline_prefill.p50_ms for result in results]
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(lengths, transfer, marker="o", label="mapped transfer + boundary")
    axis.plot(lengths, prefill, marker="o", label="target full prefill")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("Prefix tokens")
    axis.set_ylabel("p50 latency (ms)")
    axis.set_title("Qwen3 target prefill versus KV-cache transfer")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _missing_latency() -> list[LatencyBenchmarkResult]:
    """Represent a deliberately skipped latency stage in a quality-failure verdict."""

    unavailable = 1.0e12

    def phase(name: str) -> PhaseTimingSummary:
        return PhaseTimingSummary.from_samples(name, (unavailable,), warmups=0)

    return [
        LatencyBenchmarkResult(
            prefix_length=8192,
            mapper=phase("mapper"),
            boundary=phase("boundary"),
            transfer=phase("transfer"),
            baseline_prefill=phase("baseline_prefill"),
            metadata={"status": "not run because the quality gate failed"},
        )
    ]
