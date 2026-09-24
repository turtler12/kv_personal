"""Gated real-checkpoint execution pipeline for the Qwen3 KV-transfer POC."""

# This optional integration boundary deliberately uses lazy, dynamically typed
# Hugging Face and Torch objects that are absent from the gateway environment.
# pyright: reportMissingImports=false, reportMissingModuleSource=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportArgumentType=false, reportIndexIssue=false, reportReturnType=false, reportGeneralTypeIssues=false

from __future__ import annotations

import gc
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_artifact_json
from .cache_adapter import (
    create_dynamic_cache,
    load_cache_safetensors,
    save_cache_safetensors,
    slice_cache,
    to_legacy_cache,
)
from .compatibility import (
    apply_compatibility_policy,
    build_compatibility_manifest,
)
from .config import ModelPin, RealKvTransferConfig
from .controls import logits_close, max_abs_error
from .data import load_and_select_dataset_samples, tokenize_samples
from .doctor import inspect_environment
from .evaluate import clamp_cosine_roundoff
from .layer_selection import score_source_target_layer_matrix
from .mapper import (
    CacheLayer,
    apply_negative_control,
    fit_transfer_map,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    save_mapper_artifact,
)
from .modeling import LoadedCheckpoint, PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .ridge import fit_centered_ridge

_LAYER_SCORING_REGULARIZATION = 1e-6
_QWEN3_LAYER_COUNTS = {
    "Qwen/Qwen3-0.6B": 28,
    "Qwen/Qwen3-1.7B": 28,
    "Qwen/Qwen3-4B": 36,
    "Qwen/Qwen3-8B": 36,
    "Qwen/Qwen3-14B": 40,
    "Qwen/Qwen3-32B": 64,
    "Qwen/Qwen3-4B-Instruct-2507": 36,
    "Qwen/Qwen3-4B-Thinking-2507": 36,
    "Qwen/Qwen3-30B-A3B-Instruct-2507": 48,
    "Qwen/Qwen3-30B-A3B-Thinking-2507": 48,
    "NousResearch/Meta-Llama-3.1-8B": 32,
    "NousResearch/Meta-Llama-3.1-8B-Instruct": 32,
    "nvidia/Llama-3.1-Minitron-4B-Width-Base": 32,
    "mlx-community/Llama-3.3-70B-Instruct-bf16": 80,
}
_QWEN3_KV_HEAD_COUNTS = {
    "Qwen/Qwen3-0.6B": 8,
    "Qwen/Qwen3-1.7B": 8,
    "Qwen/Qwen3-4B": 8,
    "Qwen/Qwen3-8B": 8,
    "Qwen/Qwen3-14B": 8,
    "Qwen/Qwen3-32B": 8,
    "Qwen/Qwen3-4B-Instruct-2507": 8,
    "Qwen/Qwen3-4B-Thinking-2507": 8,
    "Qwen/Qwen3-30B-A3B-Instruct-2507": 4,
    "Qwen/Qwen3-30B-A3B-Thinking-2507": 4,
    "NousResearch/Meta-Llama-3.1-8B": 8,
    "NousResearch/Meta-Llama-3.1-8B-Instruct": 8,
    "nvidia/Llama-3.1-Minitron-4B-Width-Base": 8,
    "mlx-community/Llama-3.3-70B-Instruct-bf16": 8,
}
_QWEN3_POSITIONAL_CONFIGS = {
    "Qwen/Qwen3-0.6B": (1_000_000.0, 40_960),
    "Qwen/Qwen3-1.7B": (1_000_000.0, 40_960),
    "Qwen/Qwen3-4B": (1_000_000.0, 40_960),
    "Qwen/Qwen3-8B": (1_000_000.0, 40_960),
    "Qwen/Qwen3-14B": (1_000_000.0, 40_960),
    "Qwen/Qwen3-32B": (1_000_000.0, 40_960),
    "Qwen/Qwen3-4B-Instruct-2507": (5_000_000.0, 262_144),
    "Qwen/Qwen3-4B-Thinking-2507": (5_000_000.0, 262_144),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (10_000_000.0, 262_144),
    "Qwen/Qwen3-30B-A3B-Thinking-2507": (10_000_000.0, 262_144),
    "NousResearch/Meta-Llama-3.1-8B": (500_000.0, 131_072),
    "NousResearch/Meta-Llama-3.1-8B-Instruct": (500_000.0, 131_072),
    "nvidia/Llama-3.1-Minitron-4B-Width-Base": (500_000.0, 131_072),
    "mlx-community/Llama-3.3-70B-Instruct-bf16": (500_000.0, 131_072),
}


class PipelineError(RuntimeError):
    """Raised when a fail-fast experiment gate does not pass."""


def _expected_qwen3_layer_count(model_id: str) -> int:
    """Return the pinned decoder depth for a supported checkpoint."""

    try:
        return _QWEN3_LAYER_COUNTS[model_id]
    except KeyError as exc:
        raise PipelineError(f"unsupported checkpoint: {model_id}") from exc


def _expected_qwen3_kv_head_count(model_id: str) -> int:
    """Return the pinned KV-head count for a supported checkpoint."""

    try:
        return _QWEN3_KV_HEAD_COUNTS[model_id]
    except KeyError as exc:
        raise PipelineError(f"unsupported checkpoint: {model_id}") from exc


def _expected_qwen3_positional_config(model_id: str) -> tuple[float, int]:
    """Return pinned RoPE theta and context length for a supported checkpoint."""

    try:
        return _QWEN3_POSITIONAL_CONFIGS[model_id]
    except KeyError as exc:
        raise PipelineError(f"unsupported checkpoint: {model_id}") from exc


@dataclass(frozen=True, slots=True)
class StageResult:
    """Stable result envelope written by every execution stage."""

    stage: str
    passed: bool
    metrics: dict[str, Any]
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RealKvTransferPipeline:
    """Execute Stages 0 through 3 with immutable artifacts and fail-fast gates."""

    def __init__(
        self,
        config: RealKvTransferConfig,
        run_dir: str | Path,
        *,
        enforce_acceptance_hardware: bool = True,
    ) -> None:
        runtime = config.runtime
        data = config.data
        if runtime is None or data is None:
            raise ValueError("real pipeline config requires runtime and data sections")
        self.config = config
        self.runtime = runtime
        self.data = data
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.enforce_acceptance_hardware = enforce_acceptance_hardware
        self._write_run_manifest()

    def doctor(self) -> StageResult:
        """Validate GPU host resources and the locked Python environment."""

        work_root = Path(os.environ.get("KV_TRANSFER_ROOT", self.run_dir.parent))
        report = inspect_environment(
            work_root,
            acceptance_machine=self.enforce_acceptance_hardware,
        )
        result = StageResult(
            stage="doctor",
            passed=report.passed,
            metrics=report.to_dict(),
            errors=report.errors,
        )
        self._record(result)
        return result

    def stage0(self) -> StageResult:
        """Run the checked-in deterministic transfer oracle."""

        from router.research.kv_transfer import run_probe

        report = run_probe()
        metrics = asdict(report)
        metrics["passed"] = report.passed
        result = StageResult(
            stage="stage0",
            passed=report.passed,
            metrics=metrics,
            errors=() if report.passed else ("deterministic KV-transfer controls failed",),
        )
        self._record(result)
        return result

    def smoke(self) -> StageResult:
        """Download, fingerprint, and run the real-model compatibility smoke."""

        self._require_passed("doctor")
        self._require_passed("stage0")
        torch = _torch()
        source_snapshot = self._snapshot(self.config.source)
        target_snapshot = self._snapshot(self.config.target)
        source_config, source_tokenizer = self._load_config_tokenizer(self.config.source)
        target_config, target_tokenizer = self._load_config_tokenizer(self.config.target)
        manifest = build_compatibility_manifest(
            source_model_id=self.config.source.model_id,
            source_revision=self.config.source.revision,
            source_config=source_config,
            source_tokenizer=source_tokenizer,
            source_snapshot_path=source_snapshot,
            target_model_id=self.config.target.model_id,
            target_revision=self.config.target.revision,
            target_config=target_config,
            target_tokenizer=target_tokenizer,
            target_snapshot_path=target_snapshot,
            sequence_length=128,
        )
        policy_reasons, compatibility_waivers = apply_compatibility_policy(
            manifest,
            allow_chat_template_mismatch_for_raw_tokens=(
                self.runtime.allow_chat_template_mismatch_for_raw_tokens
            ),
        )
        reasons = list(policy_reasons)
        write_artifact_json(self.run_dir / "compatibility_manifest.json", manifest.to_dict())

        token_batches = _smoke_token_batches(source_tokenizer, length=128, count=8)
        target_batches = _smoke_token_batches(target_tokenizer, length=128, count=8)
        if token_batches != target_batches:
            reasons.append("source and target smoke token IDs differ")

        source_capture, source_stats = self._smoke_model(self.config.source, token_batches)
        target_capture, target_stats = self._smoke_model(self.config.target, target_batches)
        shard_write_stats = _benchmark_cache_shard_write(
            source_capture[0],
            self.run_dir / "smoke" / "source-prefix.safetensors",
        )
        source_keys, source_values = _stack_layer_caches(source_capture)
        target_keys, target_values = _stack_layer_caches(target_capture)
        source_keys = source_keys[:1].to(device="cuda")
        source_values = source_values[:1].to(device="cuda")
        target_keys = target_keys[:1].to(device="cuda")
        target_values = target_values[:1].to(device="cuda")
        source_key_design = (
            source_keys[0]
            .permute(0, 2, 1, 3)
            .reshape(-1, source_keys.shape[2] * source_keys.shape[4])
        )
        source_value_design = (
            source_values[0]
            .permute(0, 2, 1, 3)
            .reshape(-1, source_values.shape[2] * source_values.shape[4])
        )
        target_key_response = target_keys[0, :, 0].reshape(-1, target_keys.shape[4])
        target_value_response = target_values[0, :, 0].reshape(-1, target_values.shape[4])
        start = time.perf_counter()
        key_probe = fit_centered_ridge(
            source_key_design.float(),
            target_key_response.float(),
            regularization=self.config.transfer.lambda_,
        )
        value_probe = fit_centered_ridge(
            source_value_design.float(),
            target_value_response.float(),
            regularization=self.config.transfer.lambda_,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        solve_seconds = time.perf_counter() - start
        solve_finite = bool(
            torch.isfinite(key_probe.coef).all() and torch.isfinite(value_probe.coef).all()
        )
        del source_keys, source_values, target_keys, target_values, key_probe, value_probe
        _empty_cuda()

        source_expected_shape = [
            1,
            _expected_qwen3_kv_head_count(self.config.source.model_id),
            128,
            128,
        ]
        target_expected_shape = [
            1,
            _expected_qwen3_kv_head_count(self.config.target.model_id),
            128,
            128,
        ]
        cache_shapes_ok = source_stats["cache_shape"] == source_expected_shape
        cache_shapes_ok = cache_shapes_ok and target_stats["cache_shape"] == target_expected_shape
        if not cache_shapes_ok:
            reasons.append(
                "cache tensor shapes do not match the pinned source/target architectures"
            )
        peak_gib = max(source_stats["peak_vram_gib"], target_stats["peak_vram_gib"])
        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        vram_limit_gib = 0.95 * total_vram_gib
        if peak_gib >= vram_limit_gib:
            reasons.append(
                f"smoke peak VRAM {peak_gib:.2f} GiB is not below the 95% "
                f"device limit ({vram_limit_gib:.2f} GiB)"
            )
        if not solve_finite:
            reasons.append("k=1 smoke solve produced non-finite coefficients")

        capture_seconds = source_stats["elapsed_seconds"] + target_stats["elapsed_seconds"]
        captured_tokens = 2 * 8 * 128
        projected_capture_seconds = (
            capture_seconds
            * (2 * self.config.counts.train_prompts * self.data.calibration_sequence_length)
            / captured_tokens
        )
        # Layer scoring and three mapper fits dominate. Scale the measured small
        # solve conservatively by all target layers, K/V, and k candidates.
        projected_solve_seconds = (
            solve_seconds
            * _expected_qwen3_layer_count(self.config.target.model_id)
            * 2
            * len(self.config.transfer.k_candidates)
            * 16
        )
        projected_hours = (projected_capture_seconds + projected_solve_seconds) / 3600.0
        if projected_hours >= 12.0:
            reasons.append(f"projected pilot time {projected_hours:.2f} h is not below 12 h")

        metrics = {
            "source": source_stats,
            "target": target_stats,
            "shard_write": shard_write_stats,
            "k1_solve_seconds": solve_seconds,
            "projected_pilot_hours": projected_hours,
            "smoke_vram_limit_gib": vram_limit_gib,
            "compatibility_reasons": reasons,
            "compatibility_waivers": list(compatibility_waivers),
        }
        result = StageResult("smoke", not reasons, metrics, tuple(reasons))
        self._record(result)
        return result

    def controls(self) -> StageResult:
        """Run target self-cache, RoPE, and corruption controls."""

        self._require_passed("stage0")
        self._require_passed("smoke")
        torch = _torch()
        loaded = self._load_model(self.config.target)
        model = loaded.model
        tokenizer = loaded.tokenizer
        device = _model_device(model)
        token_ids = _smoke_token_batches(tokenizer, length=128, count=1)[0]
        full = torch.tensor([token_ids], device=device, dtype=torch.long)
        prefix = full[:, :-1]
        boundary = full[:, -1:]
        with torch.inference_mode():
            oracle = model(input_ids=full, use_cache=True)
            prefix_output = model(input_ids=prefix, use_cache=True)
        expected = oracle.logits[:, -1, :]
        legacy = to_legacy_cache(prefix_output.past_key_values)
        cache_reference_logits = _decode_boundary(model, boundary, legacy).logits[:, -1, :]
        control_cache_path = self.run_dir / "controls" / "target_prefix.safetensors"
        save_cache_safetensors(legacy, control_cache_path, metadata={"control": "target_self"})
        reloaded = load_cache_safetensors(control_cache_path)

        positive_logits = _decode_boundary(model, boundary, reloaded).logits[:, -1, :]
        atol = self.config.thresholds.same_model_max_logit_error
        positive_error = max_abs_error(positive_logits, cache_reference_logits)
        positive_passed = logits_close(
            positive_logits, cache_reference_logits, atol=atol, rtol=1e-3
        )
        prefill_cache_error = max_abs_error(cache_reference_logits, expected)
        prefill_cache_nrmse = _tensor_nrmse(cache_reference_logits.float(), expected.float())
        expected_log_probs = torch.log_softmax(expected.float(), dim=-1)
        cached_log_probs = torch.log_softmax(cache_reference_logits.float(), dim=-1)
        prefill_cache_kl = float(
            (
                expected_log_probs.exp()
                * (expected_log_probs - cached_log_probs)
            )
            .sum(dim=-1)
            .mean()
            .item()
        )
        # Fused full-prefill and one-token cached decode kernels need not produce
        # elementwise-identical BF16 logits. Accept either the legacy normalized
        # logit bound or a tight behavioral distribution bound, while always
        # requiring the same top-1 token.
        prefill_cache_kl_threshold = 0.01
        prefill_cache_top1_agreement = bool(
            torch.argmax(cache_reference_logits, dim=-1).eq(torch.argmax(expected, dim=-1)).all()
        )
        prefill_cache_passed = (
            (
                prefill_cache_nrmse <= self.config.thresholds.same_model_cache_nrmse
                or prefill_cache_kl <= prefill_cache_kl_threshold
            )
            and prefill_cache_top1_agreement
        )

        negatives: dict[str, dict[str, Any]] = {}
        mapper_layers = tuple(CacheLayer(keys=key, values=value) for key, value in reloaded)
        for name in ("layer", "head", "position"):
            corrupted = apply_negative_control(mapper_layers, name)
            corrupt_legacy = tuple((layer.keys, layer.values) for layer in corrupted)
            logits = _decode_boundary(model, boundary, corrupt_legacy).logits[:, -1, :]
            error = max_abs_error(logits, cache_reference_logits)
            negatives[name] = {"detected": error > atol, "max_abs_logit_error": error}

        rotary = QwenRotaryAdapter(model)
        key = legacy[0][0]
        positions = torch.arange(key.shape[2], device=key.device)
        restored = rotary.apply_keys(rotary.strip_keys(key.float(), positions), positions)
        rope_error = max_abs_error(restored, key.float())
        rope_passed_fp32 = logits_close(restored, key.float(), atol=1e-5, rtol=1e-5)
        restored_bf16 = rotary.apply_keys(
            rotary.strip_keys(key.to(torch.bfloat16), positions), positions
        )
        bf16_reference = key.to(torch.bfloat16).float()
        rope_bf16_error = max_abs_error(restored_bf16.float(), bf16_reference)
        rope_bf16_nrmse = _tensor_nrmse(restored_bf16.float(), bf16_reference)
        # A real pinned Qwen3 cache has large key magnitudes (up to roughly 446 in
        # the measured control). Elementwise atol=0.02 incorrectly failed a valid
        # BF16 round trip whose NRMSE was 3.65e-4. Bound both normalized error and
        # the worst BF16 quantization-sized outlier instead of relaxing the check
        # to an unbounded relative comparison.
        rope_bf16_max_abs_threshold = 0.5
        # Llama 3.1's lower-magnitude key space makes the same bounded BF16
        # quantization error larger after normalization than Qwen3's. The max
        # absolute bound and the near-exact FP32 round trip remain mandatory.
        rope_bf16_nrmse_threshold = 5e-3
        rope_passed_bf16 = (
            rope_bf16_error <= rope_bf16_max_abs_threshold
            and rope_bf16_nrmse <= rope_bf16_nrmse_threshold
        )

        passed = (
            positive_passed
            and prefill_cache_passed
            and all(bool(value["detected"]) for value in negatives.values())
            and rope_passed_fp32
            and rope_passed_bf16
        )
        errors: list[str] = []
        if not positive_passed:
            errors.append("serialized target cache changed cached-decode boundary logits")
        if not prefill_cache_passed:
            errors.append("target cached decode exceeded the same-model BF16 drift bound")
        for name, value in negatives.items():
            if not value["detected"]:
                errors.append(f"{name} negative control was not detected")
        if not rope_passed_fp32 or not rope_passed_bf16:
            errors.append("RoPE strip/reapply round trip failed")
        result = StageResult(
            "controls",
            passed,
            {
                "positive_max_abs_logit_error": positive_error,
                "prefill_cache_max_abs_logit_error": prefill_cache_error,
                "prefill_cache_nrmse": prefill_cache_nrmse,
                "prefill_cache_nrmse_threshold": self.config.thresholds.same_model_cache_nrmse,
                "prefill_cache_kl": prefill_cache_kl,
                "prefill_cache_kl_threshold": prefill_cache_kl_threshold,
                "prefill_cache_top1_agreement": prefill_cache_top1_agreement,
                "negative_controls": negatives,
                "rope_fp32_max_abs_error": rope_error,
                "rope_bfloat16_max_abs_error": rope_bf16_error,
                "rope_bfloat16_nrmse": rope_bf16_nrmse,
                "rope_bfloat16_max_abs_threshold": rope_bf16_max_abs_threshold,
                "rope_bfloat16_nrmse_threshold": rope_bf16_nrmse_threshold,
            },
            tuple(errors),
        )
        self._record(result)
        del loaded, model, oracle, prefix_output, legacy, reloaded
        _empty_cuda()
        return result

    def capture(self) -> StageResult:
        """Capture content-space calibration caches and full selection source caches."""

        self._require_passed("controls")
        samples = self._calibration_samples()
        train_count = self.config.counts.train_prompts
        selection_count = self.data.selection_prompts
        if len(samples) < train_count + selection_count:
            raise PipelineError("not enough immutable tokenized samples for train and selection")
        sample_payload = {
            "dataset": self.data.calibration.to_dict(),
            "train": [asdict(sample) for sample in samples[:train_count]],
            "selection": [
                asdict(sample) for sample in samples[train_count : train_count + selection_count]
            ],
        }
        write_artifact_json(self.run_dir / "sample_ids.json", sample_payload)
        self._write_positional_encoding_diagnostics()

        source_stats = self._capture_checkpoint(
            self.config.source,
            samples[: train_count + selection_count],
            train_count=train_count,
            keep_selection_full=True,
        )
        target_stats = self._capture_checkpoint(
            self.config.target,
            samples[:train_count],
            train_count=train_count,
            keep_selection_full=False,
        )
        result = StageResult(
            "capture",
            True,
            {
                "source": source_stats,
                "target": target_stats,
                "positional_encoding_path": str(self.run_dir / "positional_encoding.json"),
            },
        )
        self._record(result)
        return result

    def fit(self) -> StageResult:
        """Score every layer pair and fit every configured mapper width."""

        self._require_passed("capture")
        torch = _torch()
        source_keys, source_values = self._load_capture_stack("source", "train")
        target_keys, target_values = self._load_capture_stack("target", "train")
        device = torch.device("cuda")
        source_keys = source_keys.to(device=device)
        source_values = source_values.to(device=device)
        target_keys = target_keys.to(device=device)
        target_values = target_values.to(device=device)

        score_start = time.perf_counter()
        scores = score_source_target_layer_matrix(
            source_keys,
            source_values,
            target_keys,
            target_values,
            regularization=_LAYER_SCORING_REGULARIZATION,
        )
        torch.cuda.synchronize()
        score_seconds = time.perf_counter() - score_start
        score_payload = [asdict(score) for score in scores]
        write_artifact_json(self.run_dir / "fit" / "layer_scores.json", score_payload)
        finite_scores = all(math.isfinite(score.mean_r2) for score in scores)

        mapper_summaries: list[dict[str, Any]] = []
        selected_layers_by_k: dict[int, dict[int, Sequence[int]]] = {}
        for k in self.config.transfer.k_candidates:
            start = time.perf_counter()
            artifact = fit_transfer_map(
                source_keys,
                source_values,
                target_keys,
                target_values,
                layer_scores=scores,
                k=k,
                ridge_lambda=self.config.transfer.lambda_,
                solve_dtype=self.config.transfer.solve_dtype,
                standardize=self.config.transfer.standardize,
                source_model_id=self.config.source.model_id,
                source_revision=self.config.source.revision,
                target_model_id=self.config.target.model_id,
                target_revision=self.config.target.revision,
            )
            torch.cuda.synchronize()
            fit_seconds = time.perf_counter() - start
            path = self.run_dir / "fit" / f"mapper-k{k}.safetensors"
            save_mapper_artifact(artifact, path)
            layer_diagnostics_path = self.run_dir / "fit" / f"layer_diagnostics-k{k}.json"
            selected_by_target = {
                layer_map.target_layer: layer_map.source_layers for layer_map in artifact.layer_maps
            }
            selected_layers_by_k[k] = selected_by_target
            layer_diagnostics = _build_layer_diagnostics(
                scores,
                k=k,
                selected_source_layers_by_target=selected_by_target,
            )
            layer_diagnostics["calibration"] = {
                "train_sequences": self.config.counts.train_prompts,
                "sequence_length_before_stride": self.data.calibration_sequence_length,
                "capture_stride": self.config.transfer.capture_stride,
                "source_cache_shape": list(source_keys.shape),
                "target_cache_shape": list(target_keys.shape),
                "probe_regularization": _LAYER_SCORING_REGULARIZATION,
            }
            write_artifact_json(
                layer_diagnostics_path,
                layer_diagnostics,
            )
            first_hash = sha256_file(path)
            check_path = self.run_dir / "fit" / f"mapper-k{k}.repeat.safetensors"
            save_mapper_artifact(artifact, check_path)
            deterministic = first_hash == sha256_file(check_path)
            check_path.unlink()
            mapper_summaries.append(
                {
                    "k": k,
                    "fit_seconds": fit_seconds,
                    "path": str(path),
                    "sha256": first_hash,
                    "size_bytes": path.stat().st_size,
                    "deterministic": deterministic,
                    "digest": artifact.digest(),
                    "layer_diagnostics_path": str(layer_diagnostics_path),
                }
            )
            del artifact
            gc.collect()
            _empty_cuda()
        del source_keys, source_values, target_keys, target_values
        _empty_cuda()

        selection = self._select_mapper_candidate(mapper_summaries)
        write_artifact_json(self.run_dir / "fit" / "selection.json", selection)
        selected_k = int(selection["selected_k"])
        _write_layer_score_heatmap(
            scores,
            self.run_dir / "fit" / "layer_scores.png",
            selected_source_layers_by_target=selected_layers_by_k[selected_k],
            selected_k=selected_k,
        )
        errors: list[str] = []
        if not finite_scores:
            errors.append("calibration layer R-squared contains non-finite values")
        if not all(bool(summary["deterministic"]) for summary in mapper_summaries):
            errors.append("mapper serialization is not deterministic")
        result = StageResult(
            "fit",
            not errors,
            {
                "layer_scoring_seconds": score_seconds,
                "layer_scores_path": str(self.run_dir / "fit" / "layer_scores.json"),
                "layer_score_heatmap_path": str(self.run_dir / "fit" / "layer_scores.png"),
                "positional_encoding_path": str(self.run_dir / "positional_encoding.json"),
                "mappers": mapper_summaries,
                "selection": selection,
                "finite_r2": finite_scores,
            },
            tuple(errors),
        )
        self._record(result)
        return result

    def selected_mapper_path(self) -> Path:
        selection = _read_json(self.run_dir / "fit" / "selection.json")
        return Path(str(selection["selected_path"]))

    def _select_mapper_candidate(self, summaries: list[dict[str, Any]]) -> dict[str, Any]:
        """Select k on separate prefixes using NLL, attention cosine, and map time."""

        torch = _torch()
        loaded = self._load_model(self.config.target)
        model = loaded.model
        model.eval()
        rotary = QwenRotaryAdapter(model)
        device = _model_device(model)
        samples_manifest = _read_json(self.run_dir / "sample_ids.json")
        selection_samples = samples_manifest["selection"]
        metrics: list[dict[str, Any]] = []
        raw_candidates: list[dict[str, Any]] = []
        for summary in summaries:
            artifact = load_mapper_artifact(
                summary["path"], device=str(device), dtype=_runtime_dtype(self.config)
            )
            nll_values: list[float] = []
            cosine_values: list[float] = []
            mapping_ms: list[float] = []
            sample_metrics: list[dict[str, Any]] = []
            invalid_reason: str | None = None
            for index, sample in enumerate(selection_samples):
                tokens = torch.tensor([sample["token_ids"]], device=device, dtype=torch.long)
                if tokens.shape[1] < 3:
                    raise PipelineError("selection sample is too short for boundary protocol")
                source_content = load_cache_safetensors(
                    self.run_dir / "captures" / "source" / "selection" / f"{index:05d}.safetensors"
                )
                source_content = tuple(
                    (key.to(device=device), value.to(device=device))
                    for key, value in source_content
                )
                prefix_content = slice_cache(source_content, end=tokens.shape[1] - 2)
                positions = torch.arange(tokens.shape[1] - 2, device=device)
                torch.cuda.synchronize()
                started = time.perf_counter()
                mapped_layers = map_source_cache_to_target_cache(
                    prefix_content,
                    artifact,
                    positions=positions,
                    source_rope=None,
                    target_rope=rotary,
                )
                torch.cuda.synchronize()
                mapping_ms.append((time.perf_counter() - started) * 1000.0)
                mapped_legacy = tuple((layer.keys, layer.values) for layer in mapped_layers)
                with _capture_attention_outputs(model) as mapped_attention:
                    candidate = _decode_boundary(model, tokens[:, -2:-1], mapped_legacy)
                with (
                    _capture_attention_outputs(model) as oracle_attention,
                    torch.inference_mode(),
                ):
                    oracle = model(input_ids=tokens[:, :-1], use_cache=False)
                label = tokens[:, -1]
                nll = torch.nn.functional.cross_entropy(candidate.logits[:, -1, :], label)
                nll_value = float(nll.item())
                try:
                    if not math.isfinite(nll_value):
                        raise ValueError("next-token NLL must be finite")
                    layer_cosines = _attention_cosines(oracle_attention, mapped_attention)
                except ValueError as error:
                    invalid_reason = f"sample {index}: {error}"
                    break
                cosine_value = _mean(layer_cosines)
                nll_values.append(nll_value)
                cosine_values.append(cosine_value)
                sample_metrics.append(
                    {
                        "sample_index": index,
                        "exact_id": sample.get("exact_id"),
                        "token_hash": sample.get("token_hash"),
                        "prefix_tokens": int(tokens.shape[1] - 2),
                        "next_token_nll": nll_value,
                        "attention_output_cosine": cosine_value,
                        "per_layer_attention_output_cosine": layer_cosines,
                        "mapping_ms": mapping_ms[-1],
                    }
                )
                write_artifact_json(
                    self.run_dir / "fit" / "selection_progress.json",
                    {
                        "schema_version": "kv-transfer-selection-diagnostics/v1",
                        "status": "in_progress",
                        "completed_candidates": raw_candidates,
                        "active_candidate": {
                            "k": summary["k"],
                            "completed_samples": len(sample_metrics),
                            "expected_samples": len(selection_samples),
                            "samples": sample_metrics,
                        },
                    },
                )
                del source_content, prefix_content, mapped_layers, mapped_legacy, candidate, oracle
                _empty_cuda()
            if invalid_reason is not None:
                raw_candidates.append(
                    {
                        "k": summary["k"],
                        "path": summary["path"],
                        "layer_diagnostics_path": summary["layer_diagnostics_path"],
                        "valid": False,
                        "invalid_reason": invalid_reason,
                        "samples": sample_metrics,
                    }
                )
                del artifact
                _empty_cuda()
                continue
            candidate_metrics = {
                "k": summary["k"],
                "mean_selection_nll": _mean(nll_values),
                "mean_attention_output_cosine": _mean(cosine_values),
                "mean_mapping_ms": _mean(mapping_ms),
                "path": summary["path"],
                "layer_diagnostics_path": summary["layer_diagnostics_path"],
                "valid": True,
            }
            metrics.append(candidate_metrics)
            raw_candidates.append({**candidate_metrics, "samples": sample_metrics})
            del artifact
            _empty_cuda()
        if not metrics:
            raise PipelineError("every mapper candidate failed finite selection metrics")
        selected = min(
            metrics,
            key=lambda item: (
                item["mean_selection_nll"],
                -item["mean_attention_output_cosine"],
                item["mean_mapping_ms"],
                item["k"],
            ),
        )
        del model, loaded
        _empty_cuda()
        selection = {
            "selection_rule": "lowest prefix NLL, then highest attention cosine, then mapping time",
            "candidates": metrics,
            "selected_k": selected["k"],
            "selected_path": selected["path"],
            "selected_layer_diagnostics_path": selected["layer_diagnostics_path"],
            "selection_details_path": str(self.run_dir / "fit" / "selection_details.json"),
        }
        write_artifact_json(
            self.run_dir / "fit" / "selection_details.json",
            {
                "schema_version": "kv-transfer-selection-diagnostics/v1",
                "status": "complete",
                "selection": selection,
                "candidates": raw_candidates,
            },
        )
        write_artifact_json(
            self.run_dir / "fit" / "selection_progress.json",
            {
                "schema_version": "kv-transfer-selection-diagnostics/v1",
                "status": "complete",
                "completed_candidates": raw_candidates,
                "selected_k": selected["k"],
            },
        )
        return selection

    def _calibration_samples(self) -> tuple[Any, ...]:
        data = self.data
        assert data is not None
        pin = data.calibration
        requested = self.config.counts.train_prompts + data.selection_prompts
        source_config, tokenizer = self._load_config_tokenizer(self.config.source)
        del source_config
        # FineWeb documents vary widely in length. In the pinned 10k-row window,
        # selecting exactly 75 rows before tokenization retained only 17 examples
        # at the required 1,024-token length. Hash-rank a larger deterministic
        # candidate prefix first, then take the first 75 tokenizer-eligible rows.
        candidate_count = min(requested * 8, data.scan_limit)
        manifest = load_and_select_dataset_samples(
            path=pin.dataset_id,
            name=pin.name,
            split=pin.split,
            count=candidate_count,
            text_key=pin.text_key,
            id_key=pin.id_key,
            streaming=True,
            max_rows=data.scan_limit,
            loader_kwargs={"revision": pin.revision},
        )
        tokenized = tokenize_samples(
            manifest.samples,
            tokenizer,
            sequence_length=data.calibration_sequence_length,
            add_special_tokens=False,
            require_exact_length=True,
        )
        if len(tokenized) < requested:
            raise PipelineError(
                f"only {len(tokenized)} deterministic rows reached "
                f"{data.calibration_sequence_length} tokens; need {requested}"
            )
        return tokenized[:requested]

    def _capture_checkpoint(
        self,
        pin: ModelPin,
        samples: tuple[Any, ...],
        *,
        train_count: int,
        keep_selection_full: bool,
    ) -> dict[str, Any]:
        torch = _torch()
        loaded = self._load_model(pin)
        model = loaded.model
        device = _model_device(model)
        rotary = QwenRotaryAdapter(model)
        role = "source" if pin.model_id == self.config.source.model_id else "target"
        root = self.run_dir / "captures" / role
        train_dir = root / "train"
        selection_dir = root / "selection"
        started = time.perf_counter()
        bytes_written = 0
        torch.cuda.reset_peak_memory_stats()
        for index, sample in enumerate(samples):
            input_ids = torch.tensor([sample.token_ids], device=device, dtype=torch.long)
            with torch.inference_mode():
                output = model(input_ids=input_ids, use_cache=True)
            legacy = to_legacy_cache(output.past_key_values)
            positions = torch.arange(input_ids.shape[1], device=device)
            content_cache = tuple(
                (
                    rotary.strip_keys(key.float(), positions).to(dtype=_runtime_dtype(self.config)),
                    value.to(dtype=_runtime_dtype(self.config)),
                )
                for key, value in legacy
            )
            if index < train_count:
                sampled = tuple(
                    (
                        key[:, :, :: self.config.transfer.capture_stride, :],
                        value[:, :, :: self.config.transfer.capture_stride, :],
                    )
                    for key, value in content_cache
                )
                path = train_dir / f"{index:05d}.safetensors"
                save_cache_safetensors(
                    sampled,
                    path,
                    metadata={
                        "exact_id": sample.exact_id,
                        "token_hash": sample.token_hash,
                        "space": "content",
                        "stride": str(self.config.transfer.capture_stride),
                    },
                )
                bytes_written += path.stat().st_size
                del sampled
            elif keep_selection_full:
                selection_index = index - train_count
                path = selection_dir / f"{selection_index:05d}.safetensors"
                save_cache_safetensors(
                    content_cache,
                    path,
                    metadata={
                        "exact_id": sample.exact_id,
                        "token_hash": sample.token_hash,
                        "space": "content",
                        "stride": "1",
                    },
                )
                bytes_written += path.stat().st_size
            del input_ids, output, legacy, content_cache
            _empty_cuda()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        stats = {
            "model_id": pin.model_id,
            "revision": pin.revision,
            "train_sequences": min(train_count, len(samples)),
            "selection_sequences": max(0, len(samples) - train_count) if keep_selection_full else 0,
            "elapsed_seconds": elapsed,
            "bytes_written": bytes_written,
            "write_mib_per_second": bytes_written / (1024**2) / max(elapsed, 1e-9),
            "peak_vram_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "host_rss_gib": _host_rss_gib(),
            "host_peak_rss_gib": _host_peak_rss_gib(),
        }
        del model, loaded
        _empty_cuda()
        return stats

    def _load_capture_stack(self, role: str, split: str) -> tuple[Any, Any]:
        paths = sorted((self.run_dir / "captures" / role / split).glob("*.safetensors"))
        if not paths:
            raise PipelineError(f"no {role}/{split} cache shards were found")
        samples = [load_cache_safetensors(path) for path in paths]
        layer_count = len(samples[0])
        keys = []
        values = []
        for layer in range(layer_count):
            keys.append(_torch().cat([sample[layer][0] for sample in samples], dim=2))
            values.append(_torch().cat([sample[layer][1] for sample in samples], dim=2))
        return _torch().stack(keys), _torch().stack(values)

    def _smoke_model(
        self, pin: ModelPin, batches: tuple[tuple[int, ...], ...]
    ) -> tuple[tuple[tuple[Any, Any], ...], dict[str, Any]]:
        torch = _torch()
        loaded = self._load_model(pin)
        model = loaded.model
        device = _model_device(model)
        rotary = QwenRotaryAdapter(model)
        captures: list[tuple[tuple[Any, Any], ...]] = []
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for batch in batches:
            input_ids = torch.tensor([batch], device=device, dtype=torch.long)
            with torch.inference_mode():
                output = model(input_ids=input_ids, use_cache=True)
            positions = torch.arange(len(batch), device=device)
            legacy = to_legacy_cache(output.past_key_values)
            captures.append(
                tuple(
                    (
                        rotary.strip_keys(key.float(), positions).to(torch.bfloat16).cpu(),
                        value.to(torch.bfloat16).cpu(),
                    )
                    for key, value in legacy
                )
            )
            del input_ids, output, legacy
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        first_shape = list(captures[0][0][0].shape)
        stats = {
            "model_id": pin.model_id,
            "elapsed_seconds": elapsed,
            "tokens_per_second": len(batches) * len(batches[0]) / max(elapsed, 1e-9),
            "peak_vram_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "cache_shape": first_shape,
        }
        del model, loaded
        _empty_cuda()
        return tuple(captures), stats

    def _snapshot(self, pin: ModelPin) -> Path:
        from huggingface_hub import snapshot_download

        if pin.snapshot_path is not None:
            return pin.snapshot_path
        cache_dir = os.environ.get("HF_HUB_CACHE")
        path = snapshot_download(
            repo_id=pin.model_id,
            revision=pin.revision,
            cache_dir=cache_dir,
            token=os.environ.get("HF_TOKEN"),
            local_files_only=self.runtime.local_files_only,
        )
        return Path(path)

    def _load_config_tokenizer(self, pin: ModelPin) -> tuple[Any, Any]:
        from transformers import AutoConfig, AutoTokenizer

        pretrained_path: str | Path = pin.model_id
        if self.runtime.local_files_only:
            # Recent Transformers tokenizer loading may query Hub model metadata
            # even with local_files_only=True when given a repository ID. Resolve
            # the immutable snapshot first so the loader is unambiguously local.
            pretrained_path = self._snapshot(pin)
        kwargs = {
            "revision": pin.revision,
            "cache_dir": os.environ.get("HF_HUB_CACHE"),
            "token": os.environ.get("HF_TOKEN"),
            "local_files_only": self.runtime.local_files_only,
            "trust_remote_code": False,
        }
        return (
            AutoConfig.from_pretrained(pretrained_path, **kwargs),
            AutoTokenizer.from_pretrained(pretrained_path, **kwargs),
        )

    def _load_model(self, pin: ModelPin, *, device_index: int = 0) -> LoadedCheckpoint:
        rope_theta, max_position_embeddings = _expected_qwen3_positional_config(pin.model_id)
        spec = PinnedCheckpoint(
            model_id=pin.model_id,
            revision=pin.revision,
            expected_layers=_expected_qwen3_layer_count(pin.model_id),
            expected_kv_heads=_expected_qwen3_kv_head_count(pin.model_id),
            expected_head_dim=128,
            expected_rope_theta=rope_theta,
            expected_max_position_embeddings=max_position_embeddings,
        )
        return load_pinned_checkpoint(
            spec,
            cache_dir=os.environ.get("HF_HUB_CACHE"),
            token=os.environ.get("HF_TOKEN"),
            torch_dtype=self.runtime.dtype,
            device_map={"": device_index},
            local_files_only=self.runtime.local_files_only,
            extra_model_kwargs={"attn_implementation": self.runtime.attention_implementation},
        )

    def load_model(self, pin: ModelPin) -> LoadedCheckpoint:
        """Load a pinned checkpoint for auxiliary experiment entrypoints."""

        return self._load_model(pin)

    def _write_run_manifest(self) -> None:
        path = self.run_dir / "run_manifest.json"
        payload = {
            "config": self.config.to_dict(),
            "environment": _environment_metadata(),
        }
        if path.exists():
            existing = _read_json(path)
            if _normalize_manifest_config(existing.get("config")) != _normalize_manifest_config(
                payload["config"]
            ):
                raise PipelineError("run directory already belongs to a different config")
            return
        write_artifact_json(path, payload)

    def _write_positional_encoding_diagnostics(self) -> None:
        """Persist the exact RoPE and position-ID protocol before long-running capture."""

        compatibility = _read_json(self.run_dir / "compatibility_manifest.json")
        sequence_length = self.data.calibration_sequence_length
        stride = self.config.transfer.capture_stride
        payload = {
            "schema_version": "kv-transfer-positional-encoding/v1",
            "source": {
                "model_id": self.config.source.model_id,
                "revision": self.config.source.revision,
                "rope": compatibility["source"]["transformer"]["rope"],
            },
            "target": {
                "model_id": self.config.target.model_id,
                "revision": self.config.target.revision,
                "rope": compatibility["target"]["transformer"]["rope"],
            },
            "position_ids": {
                "dtype": "torch.long",
                "origin": 0,
                "calibration_full": {
                    "start": 0,
                    "stop_exclusive": sequence_length,
                    "step": 1,
                    "count": sequence_length,
                },
                "calibration_saved_for_fit": {
                    "start": 0,
                    "stop_exclusive": sequence_length,
                    "step": stride,
                    "count": len(range(0, sequence_length, stride)),
                },
                "selection": "torch.arange(prefix_token_count)",
                "evaluation": "torch.arange(prefix_token_count)",
                "boundary_decode": "the zero-based prefix length",
            },
            "transformations": {
                "capture": (
                    "Remove each checkpoint's native RoPE from post-RoPE keys before "
                    "subsampling; values are unchanged."
                ),
                "fit": "Fit key and value maps in position-independent content space.",
                "selection": (
                    "Load content-space source captures, leave source_rope unset, then apply "
                    "the target checkpoint's native RoPE at the original position IDs."
                ),
                "evaluation": (
                    "Remove source-model RoPE from live source keys, apply the learned map in "
                    "content space, then apply target-model RoPE at identical position IDs."
                ),
            },
        }
        write_artifact_json(self.run_dir / "positional_encoding.json", payload)

    def _record(self, result: StageResult) -> None:
        write_artifact_json(self.run_dir / "stages" / f"{result.stage}.json", result.to_dict())

    def _require_passed(self, stage: str) -> None:
        path = self.run_dir / "stages" / f"{stage}.json"
        if not path.exists():
            raise PipelineError(f"required prior stage {stage!r} has not run")
        payload = _read_json(path)
        if not payload.get("passed"):
            raise PipelineError(f"required prior stage {stage!r} did not pass")


def _decode_boundary(model: Any, boundary: Any, legacy_cache: Any) -> Any:
    torch = _torch()
    legacy = to_legacy_cache(legacy_cache)
    prefix_length = int(legacy[0][0].shape[2])
    # Safetensors cache shards are deliberately serialized and loaded on CPU.
    # Move the complete cache to the boundary/model device before constructing a
    # DynamicCache, otherwise Transformers attempts to concatenate CUDA updates
    # with CPU prefix tensors during the first target decode.
    device_legacy = tuple(
        (key.to(device=boundary.device), value.to(device=boundary.device)) for key, value in legacy
    )
    cache = create_dynamic_cache(device_legacy)
    position = torch.tensor([prefix_length], device=boundary.device, dtype=torch.long)
    with torch.inference_mode():
        return model(
            input_ids=boundary,
            past_key_values=cache,
            cache_position=position,
            position_ids=position.unsqueeze(0),
            use_cache=True,
        )


class _AttentionCapture:
    def __init__(self, model: Any) -> None:
        self.model = model
        self.values: list[Any] = []
        self._handles: list[Any] = []

    def __enter__(self) -> list[Any]:
        layers = self.model.model.layers
        self.values = [None] * len(layers)
        for index, layer in enumerate(layers):

            def hook(_module: Any, args: tuple[Any, ...], *, index: int = index) -> None:
                self.values[index] = args[0][:, -1, :].detach().float().cpu()

            self._handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook))
        return self.values

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()


def _capture_attention_outputs(model: Any) -> _AttentionCapture:
    return _AttentionCapture(model)


def _attention_cosines(reference: list[Any], candidate: list[Any]) -> list[float]:
    torch = _torch()
    values: list[float] = []
    for ref, cand in zip(reference, candidate, strict=True):
        if ref is None or cand is None:
            raise PipelineError("attention output hook did not fire")
        measured = float(
            torch.nn.functional.cosine_similarity(ref.double(), cand.double(), dim=-1).mean()
        )
        values.append(clamp_cosine_roundoff(measured))
    return values


def _stack_layer_caches(captures: tuple[tuple[tuple[Any, Any], ...], ...]) -> tuple[Any, Any]:
    torch = _torch()
    layer_count = len(captures[0])
    keys = [
        torch.cat([capture[layer][0] for capture in captures], dim=2)
        for layer in range(layer_count)
    ]
    values = [
        torch.cat([capture[layer][1] for capture in captures], dim=2)
        for layer in range(layer_count)
    ]
    return torch.stack(keys), torch.stack(values)


def _smoke_token_batches(tokenizer: Any, *, length: int, count: int) -> tuple[tuple[int, ...], ...]:
    seeds = (
        "KV cache transfer preserves an earlier fact across a model handoff. ",
        "The system instruction remains active through the next conversation turn. ",
        "A tool returned structured state that the target model must still read. ",
        "Python code uses a loop and a dictionary to aggregate deterministic values. ",
        "An ordinary dialogue refers back to a correction made several turns earlier. ",
        "The quick brown fox jumps over the lazy dog while token positions increase. ",
        "Linear maps are fitted on calibration documents and checked on held-out text. ",
        "A cache is disposable acceleration state while the transcript is authoritative. ",
    )
    batches = []
    for index in range(count):
        seed = seeds[index % len(seeds)]
        repetitions = 40
        token_ids = tokenizer.encode(seed * repetitions, add_special_tokens=False)
        while len(token_ids) < length:
            repetitions *= 2
            token_ids = tokenizer.encode(seed * repetitions, add_special_tokens=False)
        if len(token_ids) < length:
            raise PipelineError("smoke prompt did not reach the requested token length")
        batches.append(tuple(int(token) for token in token_ids[:length]))
    return tuple(batches)


def _runtime_dtype(config: RealKvTransferConfig) -> Any:
    torch = _torch()
    runtime = config.runtime
    if runtime is None:
        raise ValueError("runtime config is required")
    return torch.bfloat16 if runtime.dtype == "bfloat16" else torch.float32


def _model_device(model: Any) -> Any:
    return next(model.parameters()).device


def _tensor_nrmse(observed: Any, expected: Any) -> float:
    """Return tensor RMSE normalized by the reference RMS."""

    torch = _torch()
    difference_rms = torch.mean((observed.float() - expected.float()) ** 2).sqrt()
    reference_rms = torch.mean(expected.float() ** 2).sqrt()
    return float((difference_rms / torch.clamp(reference_rms, min=1e-12)).item())


def _environment_metadata() -> dict[str, Any]:
    packages = {}
    for package in ("torch", "transformers", "datasets", "safetensors", "accelerate"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    git_revision = None
    with suppress(FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        git_revision = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            check=True,
            capture_output=True,
            cwd=Path(__file__).resolve().parent,
            text=True,
            timeout=10,
        ).stdout.strip()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_revision": git_revision,
    }


def _benchmark_cache_shard_write(cache: Any, path: Path) -> dict[str, Any]:
    """Write one real smoke cache shard and report durable file throughput."""

    started = time.perf_counter()
    save_cache_safetensors(cache, path, metadata={"stage": "smoke", "role": "source"})
    elapsed = time.perf_counter() - started
    size_bytes = path.stat().st_size
    return {
        "path": str(path),
        "size_bytes": size_bytes,
        "elapsed_seconds": elapsed,
        "write_mib_per_second": size_bytes / (1024**2) / max(elapsed, 1e-9),
    }


def _empty_cuda() -> None:
    gc.collect()
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except RuntimeError:
        pass


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("the isolated KV-transfer environment is required") from exc
    return torch


decode_boundary = _decode_boundary
capture_attention_outputs = _capture_attention_outputs
attention_cosines = _attention_cosines
runtime_dtype = _runtime_dtype
model_device = _model_device
empty_cuda = _empty_cuda
torch_module = _torch


def _normalize_manifest_config(value: object) -> object:
    """Fill defaults that were implicit when older retained runs were created."""

    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    transfer = value.get("transfer")
    if isinstance(transfer, dict):
        normalized["transfer"] = {
            "solve_dtype": "float32",
            "standardize": False,
            **transfer,
        }
    data = value.get("data")
    if isinstance(data, dict):
        normalized["data"] = {
            **data,
            "wikitext_chunk_offset": data.get("wikitext_chunk_offset", 0),
        }
    return normalized


def _read_json(path: Path) -> dict[str, Any]:
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _mean(values: list[float]) -> float:
    if not values:
        return math.nan
    return float(sum(values) / len(values))


def _build_layer_diagnostics(
    scores: Sequence[Any],
    *,
    k: int,
    selected_source_layers_by_target: dict[int, tuple[int, ...]],
) -> dict[str, Any]:
    """Make layer R², relevance ranks, and selected sources easy to audit as JSON."""

    target_layers = sorted({int(score.target_layer) for score in scores})
    diagnostics = []
    selection_frequency: dict[int, int] = {}
    for target_layer in target_layers:
        ranked = sorted(
            (score for score in scores if int(score.target_layer) == target_layer),
            key=lambda score: (-float(score.mean_r2), int(score.source_layer)),
        )
        selected = selected_source_layers_by_target.get(target_layer)
        if selected is None:
            raise ValueError(f"missing selected source layers for target layer {target_layer}")
        if len(selected) != k:
            raise ValueError(
                f"target layer {target_layer} selected {len(selected)} layers, expected {k}"
            )
        selected_set = set(selected)
        for source_layer in selected:
            selection_frequency[source_layer] = selection_frequency.get(source_layer, 0) + 1
        candidates = [
            {
                "relevance_rank": rank,
                "source_layer": int(score.source_layer),
                "target_layer": target_layer,
                "key_r2": float(score.key_r2),
                "value_r2": float(score.value_r2),
                "mean_r2": float(score.mean_r2),
                "relevance_score": float(score.mean_r2),
                "selected": int(score.source_layer) in selected_set,
            }
            for rank, score in enumerate(ranked, start=1)
        ]
        diagnostics.append(
            {
                "target_layer": target_layer,
                "selected_source_layers": list(selected),
                "selected_sources": [
                    candidate for candidate in candidates if bool(candidate["selected"])
                ],
                "ranked_source_candidates": candidates,
            }
        )
    return {
        "schema_version": "kv-transfer-layer-diagnostics/v1",
        "k": k,
        "relevance_definition": (
            "Calibration-set same-head linear-probe mean R-squared, averaged equally over key "
            "and value R-squared; higher is more relevant."
        ),
        "selection_rule": "descending mean_r2, with lower source-layer index breaking ties",
        "target_layers": diagnostics,
        "source_layer_selection_frequency": [
            {
                "source_layer": source_layer,
                "selected_for_target_layer_count": count,
            }
            for source_layer, count in sorted(selection_frequency.items())
        ],
    }


def _host_rss_gib() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024**3))
    except ImportError:
        return None


def _host_peak_rss_gib() -> float:
    import resource

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB while macOS reports bytes.
    divisor = 1024**3 if sys.platform == "darwin" else 1024**2
    return peak / divisor


def _write_layer_score_heatmap(
    scores: Sequence[Any],
    path: Path,
    *,
    selected_source_layers_by_target: Mapping[int, Sequence[int]] | None = None,
    selected_k: int | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch, Rectangle

    target_layers = max(int(score.target_layer) for score in scores) + 1
    source_layers = max(int(score.source_layer) for score in scores) + 1
    matrix = np.full((source_layers, target_layers), np.nan, dtype=np.float64)
    for score in scores:
        matrix[int(score.source_layer), int(score.target_layer)] = float(score.mean_r2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
    if selected_source_layers_by_target is not None:
        for target_layer, source_layers_for_target in selected_source_layers_by_target.items():
            for source_layer in source_layers_for_target:
                axis.add_patch(
                    Rectangle(
                        (int(target_layer) - 0.5, int(source_layer) - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="red",
                        linewidth=1.25,
                    )
                )
        label = "Selected source layers"
        if selected_k is not None:
            label += f" (k={selected_k})"
        axis.legend(
            handles=[Patch(facecolor="none", edgecolor="red", label=label)],
            loc="upper left",
            framealpha=0.9,
        )
    axis.set_xlabel("Target layer")
    axis.set_ylabel("Source layer")
    axis.set_title("Head-averaged content-space K/V R²")
    figure.colorbar(image, ax=axis, label="mean R²")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
