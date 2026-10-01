# pyright: reportMissingImports=false
"""Reproducible four-architecture communication experiments.

Native prefill is a named reference/capture operation. Learned receivers accept
only translated cache tensors and a question suffix. This CLI never enables a
route merely because a smoke test or training run finishes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

try:
    from .mesh_adapter import (DirectedAdapter, PositionAwareAdapter, map_content,
                               map_content_layers, upgrade_adapter, parameter_count)
    from .mesh_alignment_fast import sparse_alignment_plan
    from .mesh_architectures import (cache_pairs, cache_to_content, content_layers_to_cache,
                                     content_to_cache, geometry)
    from .mesh_data import make_cases, score_answer
    from .mesh_manifest import verify_model_spec
    from .mesh_mixer import CausalMixerAdapter, MIXER_CONFIG, upgrade_mixer
    from .mesh_rendering import (AlignmentPlan, POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH,
                                 alignment_plan, render_case, render_natural)
except ImportError:
    from mesh_adapter import (DirectedAdapter, PositionAwareAdapter, map_content,
                              map_content_layers, upgrade_adapter, parameter_count)
    from mesh_alignment_fast import sparse_alignment_plan
    from mesh_architectures import (cache_pairs, cache_to_content, content_layers_to_cache,
                                    content_to_cache, geometry)
    from mesh_data import make_cases, score_answer
    from mesh_manifest import verify_model_spec
    from mesh_mixer import CausalMixerAdapter, MIXER_CONFIG, upgrade_mixer
    from mesh_rendering import (AlignmentPlan, POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH,
                                 alignment_plan, render_case, render_natural)


ALIGNMENT_BACKENDS = ("reference", "sparse")


def _alignment_plan(
    source_geometry: dict[str, Any],
    target_geometry: dict[str, Any],
    *,
    device: torch.device | str,
    backend: str,
) -> AlignmentPlan:
    if backend not in ALIGNMENT_BACKENDS:
        raise ValueError(f"alignment backend must be one of {ALIGNMENT_BACKENDS}")
    builder = alignment_plan if backend == "reference" else sparse_alignment_plan
    return builder(source_geometry, target_geometry, device=device)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def emit(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, "time": time.time(), **values}, sort_keys=True), flush=True)


def initialize_runtime(
    device: str,
    fraction: float,
    mps_memory_fraction: float | None = None,
) -> None:
    torch.set_num_threads(8)
    torch.manual_seed(20260926)
    if mps_memory_fraction is not None and not 0 < mps_memory_fraction <= 1:
        raise ValueError("MPS memory fraction must be in (0,1]")
    if device.startswith("cuda"):
        if not 0 < fraction <= 1:
            raise ValueError("GPU memory fraction must be in (0,1]")
        torch.cuda.set_per_process_memory_fraction(fraction, torch.device(device))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    elif device.startswith("mps") and mps_memory_fraction is not None:
        torch.mps.set_per_process_memory_fraction(mps_memory_fraction)


def cleanup_mps_allocator(device: torch.device, step: int, every: int) -> bool:
    """Empty unused MPS allocator blocks at the configured training cadence."""

    if every <= 0:
        raise ValueError("MPS empty-cache cadence must be positive")
    cleanup = device.type == "mps" and step % every == 0
    if cleanup:
        torch.mps.empty_cache()
    return cleanup


class _NormalizedCacheMSE(torch.autograd.Function):
    """Layer-streamed normalized MSE with gradients only for predictions."""

    @staticmethod
    def forward(
        ctx: Any,
        predicted: torch.Tensor,
        target: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        if predicted.ndim != 3 or target.shape != predicted.shape:
            raise ValueError("cache MSE requires matching [layers,tokens,width] tensors")
        if scale.shape != (predicted.shape[0], 1, predicted.shape[2]):
            raise ValueError("cache MSE scale must have [layers,1,width] shape")
        if not predicted.is_floating_point() or not target.is_floating_point() or not scale.is_floating_point():
            raise ValueError("cache MSE tensors must use floating dtypes")
        if target.requires_grad or scale.requires_grad:
            raise ValueError("cache MSE target and scale must be frozen")
        if target.device != predicted.device or scale.device != predicted.device:
            raise ValueError("cache MSE tensors must share one device")
        if target.dtype != predicted.dtype or scale.dtype != predicted.dtype:
            raise ValueError("cache MSE tensors must share one dtype")
        if predicted.numel() == 0:
            raise ValueError("cache MSE tensors must be non-empty")

        ctx.save_for_backward(predicted, target, scale)
        ctx.element_count = predicted.numel()
        total = predicted.new_zeros(())
        work = torch.empty_like(predicted[0])
        for layer in range(predicted.shape[0]):
            torch.sub(predicted[layer], target[layer], out=work)
            work.div_(scale[layer])
            work.square_()
            total.add_(work.sum())
        return total / predicted.numel()

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None]:
        (grad_output,) = grad_outputs
        if not ctx.needs_input_grad[0]:
            return None, None, None
        predicted, target, scale = ctx.saved_tensors
        gradient = torch.empty_like(predicted)
        coefficient = 2.0 / ctx.element_count
        for layer in range(predicted.shape[0]):
            torch.sub(predicted[layer], target[layer], out=gradient[layer])
            gradient[layer].div_(scale[layer])
            gradient[layer].div_(scale[layer])
            gradient[layer].mul_(coefficient)
            gradient[layer].mul_(grad_output)
        return gradient, None, None


def normalized_cache_mse(
    predicted: torch.Tensor, target: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Mean square of ``(predicted-target)/scale`` without full intermediates."""

    return cast(torch.Tensor, _NormalizedCacheMSE.apply(predicted, target, scale))


class ModelRuntime:
    """One frozen native model, including observed forward-call provenance."""

    def __init__(self, manifest: dict[str, Any], alias: str, device: str,
                 dtype: str, attention: str) -> None:
        self.alias = alias
        self.spec = manifest["models"][alias]
        if "artifact_manifest" in self.spec:
            self.spec = verify_model_spec(self.spec)
        elif manifest.get("require_model_integrity"):
            raise ValueError("frozen runtime requires a model artifact manifest")
        self.model_artifacts_sha256 = self.spec.get("artifact_manifest", {}).get("manifest_sha256")
        self.identity = self.spec["identity"]
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["path"], use_fast=True,
                                                       trust_remote_code=False)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            self.spec["path"], dtype=getattr(torch, dtype), attn_implementation=attention,
            trust_remote_code=False, use_safetensors=True,
        )
        self.model.to(self.device).eval().requires_grad_(False)
        if self.model.config.model_type != self.spec["model_type"]:
            raise ValueError("loaded architecture differs from frozen manifest")
        self.geometry = geometry(self.model)
        self.maximum_prefix = int(manifest["maximum_prefix_tokens"])
        self.maximum_total = int(manifest["maximum_total_tokens"])
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {int(eos)} if isinstance(eos, int) else {int(x) for x in (eos or [])}
        if not self.eos_ids:
            raise ValueError("receiver has no declared EOS token")
        # Generation config puts the model's normal chat terminator first. The
        # numerically smallest accepted stop token can instead be a padding ID.
        self.primary_eos_id = int(eos) if isinstance(eos, int) else int(eos[0])
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None

        def hook(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            ids = kwargs.get("input_ids")
            if ids is None:
                raise ValueError("experiment requires explicit token inputs")
            cache = kwargs.get("past_key_values")
            cache_length = int(cache.get_seq_length()) if cache is not None else 0
            record = {"model_id": alias, "process_id": os.getpid(),
                      "model_artifacts_sha256": self.model_artifacts_sha256,
                      "input_tokens": int(ids.shape[-1]),
                      "input_ids_sha256": digest(ids.detach().cpu().tolist()),
                      "cache_present": cache is not None, "cache_seq_length": cache_length,
                      "prefix_tokens_forwarded": self._native_prefix_length,
                      "used_native_prefix": bool(self._native_prefix_length),
                      "generated_native_prefix": bool(self._native_prefix_length)}
            if self._forward_purpose is not None:
                record["purpose"] = self._forward_purpose
            self.trace.append(record)

        self.model.register_forward_pre_hook(hook, with_kwargs=True)

    def ids(self, values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long, device=self.device)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def render(self, case: dict[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        natural = "continuation" in case
        if natural and counterfactual:
            raise ValueError("natural documents have no counterfactual variant")
        rendered = (render_natural(self.tokenizer, case) if natural else
                    render_case(self.tokenizer, case, counterfactual=counterfactual))
        if len(rendered["prefix_ids"]) > self.maximum_prefix:
            raise ValueError(f"{self.alias}: prefix exceeds certified context limit")
        following = (len(rendered["continuation_ids"]) if natural else len(rendered["suffix_ids"]) + 32)
        if len(rendered["prefix_ids"]) + following > self.maximum_total:
            raise ValueError(f"{self.alias}: total context exceeds certified limit")
        return rendered

    def continuation_logits(self, rendered: dict[str, Any], cache: Any = None) -> torch.Tensor:
        """Score all 64 target tokens after one unscored continuation seed.

        A mapped receiver forwards only continuation tokens. The native reference
        forwards its prefix followed by the identical continuation inputs.
        """
        continuation = rendered["continuation_ids"]
        if len(continuation) != 65:
            raise ValueError("natural evaluation requires one seed and 64 scored tokens")
        self.trace.clear()
        inputs = continuation[:-1]
        self._native_prefix_length = len(rendered["prefix_ids"]) if cache is None else 0
        try:
            if cache is None:
                inputs = rendered["prefix_ids"] + inputs
            output = self.model(input_ids=self.ids(inputs), past_key_values=cache,
                                use_cache=False, logits_to_keep=64)
        finally:
            self._native_prefix_length = 0
        return output.logits.float()

    @torch.no_grad()
    def continuation_nll(self, rendered: dict[str, Any], cache: Any = None) -> dict[str, Any]:
        logits = self.continuation_logits(rendered, cache)
        labels = self.ids(rendered["continuation_ids"][1:])
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.flatten())
        if not torch.isfinite(nll):
            raise FloatingPointError("nonfinite continuation NLL")
        return {"nll": float(nll), "scored_tokens": 64, "forward_trace": self.trace.copy()}

    @torch.no_grad()
    def capture(self, rendered: dict[str, Any]) -> torch.Tensor:
        self._native_prefix_length = len(rendered["prefix_ids"])
        try:
            output = self.model(input_ids=self.ids(rendered["prefix_ids"]),
                                use_cache=True, logits_to_keep=1)
        finally:
            self._native_prefix_length = 0
        return cache_to_content(output.past_key_values, self.model).detach()

    @torch.no_grad()
    def answer(self, rendered: dict[str, Any], *, mode: str = "native",
               content: torch.Tensor | None = None, max_new_tokens: int = 32) -> dict[str, Any]:
        self.trace.clear()
        self.sync()
        started = time.perf_counter()
        prefix_length = len(rendered["prefix_ids"])
        if mode == "native":
            self._native_prefix_length = prefix_length
            try:
                output = self.model(input_ids=self.ids(rendered["prefix_ids"] + rendered["suffix_ids"]),
                                    use_cache=True, logits_to_keep=1)
            finally:
                self._native_prefix_length = 0
        elif mode == "no_context":
            output = self.model(input_ids=self.ids(rendered["empty_ids"]),
                                use_cache=True, logits_to_keep=1)
        elif mode in {"mapped", "zero", "split_native"}:
            if mode == "split_native":
                self._native_prefix_length = prefix_length
                try:
                    prefix_output = self.model(input_ids=self.ids(rendered["prefix_ids"]),
                                               use_cache=True, logits_to_keep=1)
                finally:
                    self._native_prefix_length = 0
                cache = prefix_output.past_key_values
            else:
                if content is None:
                    raise ValueError("mapped and zero receivers require content tensors")
                cache = content_to_cache(torch.zeros_like(content) if mode == "zero" else content, self.model)
            output = self.model(input_ids=self.ids(rendered["suffix_ids"]), past_key_values=cache,
                                use_cache=True, logits_to_keep=1)
        else:
            raise ValueError(f"unknown answer mode {mode}")
        self.sync()
        first_seconds = time.perf_counter() - started
        first_logits = output.logits[:, -1:].detach().float().cpu()
        tokens, terminated = [], False
        for index in range(max_new_tokens):
            token = output.logits[:, -1].argmax(-1)
            value = int(token.item())
            if value in self.eos_ids:
                terminated = True
                break
            tokens.append(value)
            if index + 1 == max_new_tokens:
                break
            output = self.model(input_ids=token[:, None], past_key_values=output.past_key_values,
                                use_cache=True, logits_to_keep=1)
        self.sync()
        return {"response": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                "tokens": tokens, "terminated": terminated, "ttft_ms": first_seconds * 1000,
                "total_ms": (time.perf_counter() - started) * 1000,
                "forward_trace": self.trace.copy(), "first_logits": first_logits}


def checkpoint(adapter: DirectedAdapter, path: Path, *, step: int,
               provenance: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    metadata: dict[str, Any] = {"schema": "mesh-directed-adapter/v1"}
    if isinstance(adapter, PositionAwareAdapter):
        metadata = {"schema": "mesh-directed-adapter/v2",
                    "position_feature_schema": POSITION_FEATURE_SCHEMA,
                    "position_feature_width": POSITION_FEATURE_WIDTH}
    if isinstance(adapter, CausalMixerAdapter):
        metadata.update(schema="mesh-directed-adapter/v3", mixer_config=adapter.mixer_config)
    torch.save({**metadata, "dimensions": adapter.dimensions,
                "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                "step": step, "provenance": provenance, "quality_certified": False}, temporary)
    temporary.replace(path)


def load_adapter(path: Path, device: str, *, source_identity: str,
                 target_identity: str) -> tuple[DirectedAdapter, dict[str, Any]]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") not in {"mesh-directed-adapter/v1", "mesh-directed-adapter/v2", "mesh-directed-adapter/v3"}:
        raise ValueError("invalid adapter checkpoint schema")
    provenance = saved["provenance"]
    if provenance["source_identity"] != source_identity or provenance["target_identity"] != target_identity:
        raise ValueError("adapter model identities differ from route")
    adapter_class = DirectedAdapter
    if saved["schema"] in {"mesh-directed-adapter/v2", "mesh-directed-adapter/v3"}:
        if (saved.get("position_feature_schema") != POSITION_FEATURE_SCHEMA
                or saved.get("position_feature_width") != POSITION_FEATURE_WIDTH):
            raise ValueError("incompatible adapter alignment geometry schema")
        adapter_class = PositionAwareAdapter
    if saved["schema"] == "mesh-directed-adapter/v3":
        if saved.get("mixer_config") != MIXER_CONFIG:
            raise ValueError("incompatible causal mixer configuration")
        adapter_class = CausalMixerAdapter
    adapter = adapter_class(**saved["dimensions"]).to(device)
    adapter.load_state_dict(saved["state_dict"], strict=True)
    if any(tensor.is_floating_point() and not torch.isfinite(tensor).all()
           for tensor in adapter.state_dict().values()):
        raise ValueError("checkpoint has nonfinite parameters or normalization buffers")
    if bool((adapter.x_scale <= 0).any()) or bool((adapter.y_scale <= 0).any()):
        raise ValueError("checkpoint normalization scales must be positive")
    return adapter, saved


def adapter_kind(adapter: DirectedAdapter) -> str:
    if isinstance(adapter, CausalMixerAdapter):
        return "causal"
    return "position" if isinstance(adapter, PositionAwareAdapter) else "linear"


def set_training_phase(adapter: DirectedAdapter, step: int, mixer_only_steps: int) -> str:
    """Freeze the inherited map during the optional zero-residual mixer warmup."""
    mixer_only = step <= mixer_only_steps
    if mixer_only and not isinstance(adapter, CausalMixerAdapter):
        raise ValueError("mixer-only warmup requires a causal adapter")
    for name, parameter in adapter.named_parameters():
        parameter.requires_grad_(not mixer_only or name.startswith("mixer_blocks."))
    return "mixer_only" if mixer_only else "full_adapter"


def make_split(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.cases:
        cases = json.loads(args.cases.read_text())
    else:
        cases = make_cases(args.per_category, args.seed, record_counts=tuple(args.records))
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("empty or duplicate case manifest")
    return cases


def baseline(args: argparse.Namespace, manifest: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    runtime = ModelRuntime(manifest, args.model, args.device, args.dtype, args.attention)
    rows = []
    with (args.output / "rows.jsonl").open("w") as stream:
        for index, case in enumerate(cases):
            rendered = runtime.render(case)
            modes = ("native", "split_native", "no_context") if args.controls else ("native",)
            for mode in modes:
                result = runtime.answer(rendered, mode=mode, max_new_tokens=args.max_new_tokens)
                result.pop("first_logits")
                row = {"case_id": case["id"], "category": case["category"], "model_id": args.model,
                       "arm": mode, "gold": case["answer"],
                       "correct": score_answer(result["response"], case["answer"], result["terminated"]),
                       "prefix_tokens": len(rendered["prefix_ids"]), **result}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
            emit("baseline", model=args.model, done=index + 1, total=len(cases),
                 category=case["category"], response=rows[-len(modes)]["response"],
                 correct=rows[-len(modes)]["correct"])
    summary = {}
    for category in sorted({case["category"] for case in cases}):
        part = [row for row in rows if row["category"] == category and row["arm"] == "native"]
        summary[category] = {"count": len(part), "correct": sum(row["correct"] for row in part),
                             "accuracy": sum(row["correct"] for row in part) / len(part)}
    write_json(args.output / "summary.json", summary)


def capture_cases(args: argparse.Namespace, manifest: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    runtime = ModelRuntime(manifest, args.model, args.device, args.dtype, args.attention)
    tensors = args.output / "tensors"
    tensors.mkdir()
    index_rows = []
    for index, case in enumerate(cases):
        rendered = runtime.render(case)
        content = runtime.capture(rendered).cpu().to(runtime.model.dtype)
        name = digest(case) + ".pt"
        torch.save({"content": content}, tensors / name)
        index_rows.append({"case_id": case["id"], "case_sha256": digest(case), "file": "tensors/" + name,
                           "tensor_sha256": file_digest(tensors / name), "geometry": rendered["geometry"],
                           "prefix_tokens": len(rendered["prefix_ids"])})
        if index % 8 == 0 or index + 1 == len(cases):
            write_json(args.output / "index.json", index_rows)
            emit("capture", model=args.model, done=index + 1, total=len(cases), bytes=(tensors / name).stat().st_size)
        if runtime.device.type == "mps" and ((index + 1) % 8 == 0 or index + 1 == len(cases)):
            # Variable prefix shapes otherwise leave large reusable Metal blocks
            # resident across long source-only capture campaigns.
            torch.mps.empty_cache()


class CapturePair:
    def __init__(
        self, source: Path, target: Path, device: str,
        alignment_backend: str = "reference",
    ) -> None:
        if alignment_backend not in ALIGNMENT_BACKENDS:
            raise ValueError(f"alignment backend must be one of {ALIGNMENT_BACKENDS}")
        self.source_root, self.target_root, self.device = source, target, device
        self.alignment_backend = alignment_backend
        self.source = {row["case_id"]: row for row in json.loads((source / "index.json").read_text())}
        self.target = {row["case_id"]: row for row in json.loads((target / "index.json").read_text())}
        if set(self.source) != set(self.target):
            raise ValueError("capture case IDs do not match")
        if not (source / "DONE.json").exists() or not (target / "DONE.json").exists():
            raise ValueError("capture stage is incomplete")
        self._verified_files: set[Path] = set()

    def require_identities(self, source_identity: str, target_identity: str, *,
                           source_artifacts_sha256: str | None = None,
                           target_artifacts_sha256: str | None = None) -> None:
        for root, expected, artifacts in ((self.source_root, source_identity, source_artifacts_sha256),
                                           (self.target_root, target_identity, target_artifacts_sha256)):
            config = json.loads((root / "config.json").read_text())
            captured_alias = config["arguments"]["model"]
            if config["arguments"]["mode"] != "capture" or config["models"][captured_alias]["identity"] != expected:
                raise ValueError("capture model identity differs from training route")
            captured_spec = config["models"][captured_alias]
            if artifacts is not None and captured_spec.get("artifact_manifest", {}).get("manifest_sha256") != artifacts:
                raise ValueError("capture model artifacts differ from the frozen training model")

    def load(self, case: dict[str, Any]) -> dict[str, Any]:
        source, target = self.source[case["id"]], self.target[case["id"]]
        if source["case_sha256"] != digest(case) or target["case_sha256"] != digest(case):
            raise ValueError("capture content differs from immutable cases")
        for root, record in ((self.source_root, source), (self.target_root, target)):
            path = (root / record["file"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("capture tensor path escapes capture directory")
            if path not in self._verified_files:
                if file_digest(path) != record["tensor_sha256"]:
                    raise ValueError("capture tensor fingerprint mismatch")
                self._verified_files.add(path)
        x = torch.load(self.source_root / source["file"], map_location="cpu", weights_only=True)["content"]
        y = torch.load(self.target_root / target["file"], map_location="cpu", weights_only=True)["content"]
        plan = _alignment_plan(
            source["geometry"], target["geometry"], device="cpu",
            backend=self.alignment_backend,
        )
        if x.shape[1] != plan.source_tokens or y.shape[1] != plan.target_tokens:
            raise ValueError("capture tensors disagree with token geometry")
        return {
            "source": x.float(),
            "target": y,
            "alignment": plan,
            "source_tensor_sha256": source["tensor_sha256"],
            "source_case_sha256": source["case_sha256"],
            "source_geometry_sha256": digest(source["geometry"]),
        }


class SourceCaptureSet:
    """One immutable source-only capture set for online target supervision."""

    _FILES = ("config.json", "cases.json", "index.json", "DONE.json")

    def __init__(
        self, root: Path, device: str, alignment_backend: str = "reference"
    ) -> None:
        if alignment_backend not in ALIGNMENT_BACKENDS:
            raise ValueError(f"alignment backend must be one of {ALIGNMENT_BACKENDS}")
        self.root, self.device = root, device
        self.alignment_backend = alignment_backend
        missing = [name for name in self._FILES if not (root / name).is_file()]
        if missing:
            raise ValueError(f"source capture stage is incomplete: {missing}")
        try:
            self.config = json.loads((root / "config.json").read_text())
            cases = json.loads((root / "cases.json").read_text())
            rows = json.loads((root / "index.json").read_text())
            done = json.loads((root / "DONE.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("source capture metadata is invalid") from exc
        if not isinstance(done, dict):
            raise ValueError("source capture DONE metadata is invalid")
        if not isinstance(cases, list) or not cases or not isinstance(rows, list):
            raise ValueError("source capture cases/index must be non-empty lists")
        self.cases = {case["id"]: case for case in cases}
        self.source = {row["case_id"]: row for row in rows}
        if len(self.cases) != len(cases) or len(self.source) != len(rows):
            raise ValueError("source capture contains duplicate case IDs")
        if set(self.cases) != set(self.source):
            raise ValueError("source capture cases and index IDs differ")
        arguments = self.config.get("arguments", {})
        self.alias = arguments.get("model")
        models = self.config.get("models", {})
        if arguments.get("mode") != "capture" or self.alias not in models:
            raise ValueError("source capture config is not a model capture")
        self.spec = models[self.alias]
        self.lineage = {name.removesuffix(".json").lower() + "_sha256": file_digest(root / name)
                        for name in self._FILES}
        self._verified_files: set[Path] = set()
        self._identity_verified = False

    def require_identity(
        self, identity: str, *, artifacts_sha256: str | None = None
    ) -> None:
        if self.spec.get("identity") != identity:
            raise ValueError("source capture model identity differs from training route")
        captured = self.spec.get("artifact_manifest", {}).get("manifest_sha256")
        if not isinstance(artifacts_sha256, str) or not artifacts_sha256 or captured != artifacts_sha256:
            raise ValueError("source capture model artifacts differ from frozen training model")
        self._identity_verified = True

    def load(
        self, case: dict[str, Any], target_geometry: dict[str, Any]
    ) -> dict[str, Any]:
        if not self._identity_verified:
            raise ValueError("source capture identity and artifacts were not verified")
        if case["id"] not in self.source or self.cases.get(case["id"]) != case:
            raise ValueError("source capture content differs from immutable cases")
        record = self.source[case["id"]]
        case_sha256 = digest(case)
        if record.get("case_sha256") != case_sha256:
            raise ValueError("source capture case fingerprint mismatch")
        relative = record.get("file")
        if not isinstance(relative, str) or not relative:
            raise ValueError("source capture tensor path is invalid")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file():
            raise ValueError("source capture tensor path escapes capture directory or is missing")
        if path not in self._verified_files:
            if file_digest(path) != record.get("tensor_sha256"):
                raise ValueError("source capture tensor fingerprint mismatch")
            self._verified_files.add(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        source = payload.get("content") if isinstance(payload, dict) else None
        if not isinstance(source, torch.Tensor) or source.ndim != 3:
            raise ValueError("source capture tensor has invalid content geometry")
        source_geometry = record.get("geometry")
        plan = _alignment_plan(
            source_geometry, target_geometry, device="cpu",
            backend=self.alignment_backend,
        )
        prefix_tokens = record.get("prefix_tokens")
        if (
            isinstance(prefix_tokens, bool)
            or not isinstance(prefix_tokens, int)
            or prefix_tokens != plan.source_tokens
            or source.shape[1] != plan.source_tokens
        ):
            raise ValueError("source capture token count disagrees with geometry")
        return {
            "source": source.float(),
            "alignment": plan,
            "source_tensor_sha256": record["tensor_sha256"],
            "source_case_sha256": case_sha256,
            "source_geometry_sha256": digest(source_geometry),
        }


def _capture_load(
    captures: CapturePair | SourceCaptureSet,
    case: dict[str, Any],
    target_geometry: dict[str, Any],
) -> dict[str, Any]:
    if isinstance(captures, SourceCaptureSet):
        return captures.load(case, target_geometry)
    return captures.load(case)


@torch.no_grad()
def evaluate_adapter(runtime: ModelRuntime, source_runtime: ModelRuntime | None,
                     adapter: DirectedAdapter, cases: list[dict[str, Any]],
                     output: Path, *, captures: CapturePair | SourceCaptureSet | None = None,
                     max_new_tokens: int = 32,
                     alignment_backend: str = "reference") -> dict[str, Any]:
    """Development screen only; never a full mesh acceptance certificate."""
    if alignment_backend not in ALIGNMENT_BACKENDS:
        raise ValueError(f"alignment backend must be one of {ALIGNMENT_BACKENDS}")
    if captures is not None and captures.alignment_backend != alignment_backend:
        raise ValueError("capture and evaluation alignment backends differ")
    rows = []
    with output.open("w") as stream:
        for index, case in enumerate(cases):
            rendered = runtime.render(case)
            if captures is not None:
                capture = _capture_load(captures, case, rendered["geometry"])
                x = capture["source"].to(runtime.device)
                plan = capture["alignment"].to(runtime.device)
            else:
                if source_runtime is None:
                    raise ValueError("development requires source runtime or captures")
                source_rendered = source_runtime.render(case)
                x = source_runtime.capture(source_rendered).to(runtime.device).float()
                plan = _alignment_plan(
                    source_rendered["geometry"], rendered["geometry"],
                    device=runtime.device, backend=alignment_backend,
                )
            if "continuation" in case:
                mapped_nll = runtime.continuation_nll(rendered, content_to_cache(map_content(adapter, x, plan), runtime.model))
                native_nll = runtime.continuation_nll(rendered)
                row = {"case_id": case["id"], "category": "natural", "mapped": mapped_nll,
                       "native": native_nll, "nll_delta": mapped_nll["nll"] - native_nll["nll"],
                       "alignment_backend": alignment_backend}
                if any(call["used_native_prefix"] for call in mapped_nll["forward_trace"]):
                    raise AssertionError("mapped natural receiver prefills context")
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
                if index % 8 == 0:
                    emit("development_nll", done=index + 1, total=len(cases), delta=row["nll_delta"])
                del x, plan
                if runtime.device.type == "mps" and (
                    (index + 1) % 8 == 0 or index + 1 == len(cases)
                ):
                    torch.mps.empty_cache()
                continue
            mapped = runtime.answer(rendered, mode="mapped", content=map_content(adapter, x, plan), max_new_tokens=max_new_tokens)
            native = runtime.answer(rendered, max_new_tokens=max_new_tokens)
            mapped.pop("first_logits")
            native.pop("first_logits")
            row = {"case_id": case["id"], "category": case["category"], "gold": case["answer"],
                   "mapped": mapped, "native": native,
                   "mapped_correct": score_answer(mapped["response"], case["answer"], mapped["terminated"]),
                   "native_correct": score_answer(native["response"], case["answer"], native["terminated"]),
                   "alignment_backend": alignment_backend}
            if any(call["used_native_prefix"] for call in mapped["forward_trace"]):
                raise AssertionError("mapped development receiver prefills context")
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            rows.append(row)
            if index % 8 == 0:
                emit("development", done=index + 1, total=len(cases))
            del x, plan
            if runtime.device.type == "mps" and (
                (index + 1) % 8 == 0 or index + 1 == len(cases)
            ):
                torch.mps.empty_cache()
    categories = {}
    exact_rows = [row for row in rows if row["category"] != "natural"]
    natural_rows = [row for row in rows if row["category"] == "natural"]
    for category in sorted({row["category"] for row in exact_rows}):
        part = [row for row in rows if row["category"] == category]
        categories[category] = {"count": len(part),
                                "native_accuracy": sum(row["native_correct"] for row in part) / len(part),
                                "mapped_accuracy": sum(row["mapped_correct"] for row in part) / len(part),
                                "native_regressions": sum(row["native_correct"] and not row["mapped_correct"] for row in part)}
    return {"qualified": False, "scope": "development screen",
            "alignment_backend": alignment_backend, "categories": categories,
            "mapped_correct": sum(row["mapped_correct"] for row in exact_rows),
            "native_correct": sum(row["native_correct"] for row in exact_rows),
            "native_regressions": sum(row["native_correct"] and not row["mapped_correct"] for row in exact_rows),
            "natural_documents": len(natural_rows),
            "mean_nll_delta": (sum(row["nll_delta"] for row in natural_rows) / len(natural_rows)
                               if natural_rows else None)}


def selection_score(summary: dict[str, Any]) -> tuple[float, float, float]:
    """Frozen development rule: regressions, natural NLL delta, exact accuracy."""
    delta = summary.get("mean_nll_delta")
    if (summary.get("natural_documents", 0) <= 0 or not isinstance(delta, (int, float))
            or not math.isfinite(delta)):
        raise ValueError("checkpoint selection requires finite natural-text development NLL")
    return (-float(summary["native_regressions"]), -float(delta), float(summary["mapped_correct"]))


def exact_answer_ids(runtime: ModelRuntime, rendered: dict[str, Any], answer: str) -> list[int]:
    """Derive teacher-forced labels from the full native conversation boundary."""
    prompt_ids = rendered["prefix_ids"] + rendered["suffix_ids"]
    completed = runtime.tokenizer.encode(rendered["prefix"] + rendered["suffix"] + answer,
                                         add_special_tokens=False)
    if completed[:len(prompt_ids)] != prompt_ids or len(completed) <= len(prompt_ids):
        raise ValueError("answer boundary changes native prompt tokens")
    return completed[len(prompt_ids):] + [runtime.primary_eos_id]


@torch.no_grad()
def online_target_supervision(
    runtime: ModelRuntime,
    rendered: dict[str, Any],
    suffix_ids: list[int],
    answer_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce teacher logits and quantized native-prefix content in one forward."""

    prefix_ids = rendered["prefix_ids"]
    if not prefix_ids or not suffix_ids or not answer_ids:
        raise ValueError("online target supervision requires prefix, suffix, and labels")
    full_length = len(prefix_ids) + len(suffix_ids)
    config = runtime.model.config
    original = getattr(config, "original_max_position_embeddings", None)
    if (
        config.model_type == "phi3"
        and isinstance(original, int)
        and len(prefix_ids) <= original < full_length
    ):
        raise ValueError("Phi3 LongRoPE teacher crosses the native prefix position regime")
    runtime.trace.clear()
    runtime._native_prefix_length = len(prefix_ids)
    runtime._forward_purpose = "training_supervision"
    try:
        output = runtime.model(
            input_ids=runtime.ids(prefix_ids + suffix_ids),
            use_cache=True,
            logits_to_keep=len(answer_ids),
        )
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    teacher = output.logits.float()
    prefix_cache = DynamicCache()
    for layer_index, (key, value) in enumerate(cache_pairs(output.past_key_values)):
        prefix_cache.update(
            key[..., : len(prefix_ids), :],
            value[..., : len(prefix_ids), :],
            layer_index,
        )
    native_content = (
        cache_to_content(prefix_cache, runtime.model)
        .to(runtime.model.dtype)
        .float()
        .detach()
    )
    del output, prefix_cache
    return teacher, native_content


def validate_training_capture_args(args: argparse.Namespace) -> None:
    mode = getattr(args, "target_supervision", "capture")
    switch = bool(getattr(args, "switch_target_supervision", False))
    if switch and not getattr(args, "checkpoint", None):
        raise ValueError("target supervision switching requires a parent checkpoint")
    if switch and mode != "online":
        raise ValueError("target supervision switching only permits capture-to-online")
    if mode == "capture":
        if not all(
            (
                args.source_capture,
                args.target_capture,
                args.dev_source_capture,
                args.dev_target_capture,
            )
        ):
            raise ValueError("capture supervision requires source/target train and development captures")
    elif mode == "online":
        if not args.source_capture or not args.dev_source_capture:
            raise ValueError("online supervision requires source train and development captures")
        if args.target_capture or args.dev_target_capture:
            raise ValueError("online supervision rejects target capture arguments")
    else:
        raise ValueError(f"unknown target supervision mode: {mode}")


def target_supervision_transition(
    parent_mode: str,
    new_mode: str,
    *,
    switch: bool,
    parent_checkpoint_sha256: str,
) -> dict[str, str] | None:
    """Validate and describe one explicit capture-to-online warm-start."""

    supported = {"capture", "online"}
    if parent_mode not in supported or new_mode not in supported:
        raise ValueError("checkpoint has an unknown target supervision mode")
    if parent_mode == new_mode:
        if switch:
            raise ValueError("target supervision switch must change modes")
        return None
    if not switch:
        raise ValueError("resume checkpoint target supervision mode differs")
    if (parent_mode, new_mode) != ("capture", "online"):
        raise ValueError("target supervision switching only permits capture-to-online")
    return {
        "from": parent_mode,
        "to": new_mode,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
    }


def _plan_sha256(plan: AlignmentPlan) -> str:
    return digest(
        {
            "target_index": plan.target_index.cpu().tolist(),
            "source_index": plan.source_index.cpu().tolist(),
            "weight": plan.weight.cpu().tolist(),
            "edge_geometry": plan.edge_geometry.cpu().tolist(),
            "target_tokens": plan.target_tokens,
            "source_tokens": plan.source_tokens,
        }
    )


def training_queries(
    case: dict[str, Any], visit: int, count: int
) -> list[dict[str, Any]]:
    """Select one deterministic, equal-weight query window for a prefix visit."""
    if visit < 1 or count < 1:
        raise ValueError("training query visit and count must be positive")
    if "continuation" in case or case["category"] == "comparison":
        return [case]
    records = case["records"]
    original = [index for index, record in enumerate(records) if record["key"] in case["question"]]
    if len(original) != 1 or not records:
        raise ValueError("training query must identify exactly one stored fact")
    query_count = min(count, len(records))
    start = (original[0] + count * (visit - 1)) % len(records)
    return [
        {
            **case,
            "question": case["question"].replace(
                records[original[0]]["key"], selected["key"]
            ),
            "answer": selected["value"],
            "training_query_key": selected["key"],
        }
        for selected in (
            records[(start + offset) % len(records)] for offset in range(query_count)
        )
    ]


def training_query(case: dict[str, Any], visit: int) -> dict[str, Any]:
    """Preserve the original one-query-per-visit training schedule."""

    return training_queries(case, visit, 1)[0]


def scaled_query_loss(
    ce: torch.Tensor,
    kl: torch.Tensor,
    mse: torch.Tensor | None,
    *,
    query_index: int,
    query_count: int,
    kl_weight: float,
    mse_weight: float,
) -> torch.Tensor:
    """Scale one recomputed query graph for equal-query gradient accumulation."""

    if query_count < 1 or not 0 <= query_index < query_count:
        raise ValueError("query loss index or count is invalid")
    if (query_index == 0) != (mse is not None):
        raise ValueError("prefix MSE must be supplied exactly once on the first query")
    result = ce + kl_weight * kl
    if query_count != 1:
        result = result / query_count
    if mse is not None:
        result = result + mse_weight * mse
    return result


def backward_prefix_mse(
    adapter: DirectedAdapter,
    source: torch.Tensor,
    plan: AlignmentPlan,
    target: torch.Tensor,
    mse_weight: float,
) -> torch.Tensor:
    """Backpropagate the once-per-prefix MSE in a short-lived mapping graph."""

    predicted = map_content(adapter, source, plan)
    mse = normalized_cache_mse(predicted, target, adapter.y_scale)
    weighted = mse_weight * mse
    if not torch.isfinite(mse) or not torch.isfinite(weighted):
        raise FloatingPointError("nonfinite prefix MSE")
    weighted.backward()
    return mse.detach()


def release_prefix_mse_targets(
    query_index: int,
    query_target: torch.Tensor | None,
    captured_target: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Drop every native-content alias immediately after the sole MSE backward."""

    if query_index == 0:
        return None, None
    return query_target, captured_target


def train_adapter(args: argparse.Namespace, manifest: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    validate_training_capture_args(args)
    supervision_mode = getattr(args, "target_supervision", "capture")
    queries_per_prefix = getattr(args, "queries_per_prefix", 1)
    alignment_backend = getattr(args, "alignment_backend", "reference")
    if alignment_backend not in ALIGNMENT_BACKENDS:
        raise ValueError(f"alignment backend must be one of {ALIGNMENT_BACKENDS}")
    if queries_per_prefix < 1:
        raise ValueError("queries per prefix must be positive")
    source_spec, target_spec = manifest["models"][args.source], manifest["models"][args.target]
    if source_spec["model_type"] == target_spec["model_type"]:
        raise ValueError("directed experiment requires distinct architectures")
    runtime = ModelRuntime(manifest, args.target, args.device, args.dtype, args.attention)
    fingerprint_args = {"source_artifacts_sha256": source_spec.get("artifact_manifest", {}).get("manifest_sha256"),
                        "target_artifacts_sha256": runtime.model_artifacts_sha256}
    if supervision_mode == "online" and not all(
        isinstance(value, str) and value for value in fingerprint_args.values()
    ):
        raise ValueError("online supervision requires frozen source and target model artifacts")
    if supervision_mode == "capture":
        captures: CapturePair | SourceCaptureSet = CapturePair(
            args.source_capture, args.target_capture, args.device, alignment_backend
        )
        dev_captures: CapturePair | SourceCaptureSet = CapturePair(
            args.dev_source_capture, args.dev_target_capture, args.device,
            alignment_backend,
        )
        captures.require_identities(
            source_spec["identity"], target_spec["identity"], **fingerprint_args
        )
        dev_captures.require_identities(
            source_spec["identity"], target_spec["identity"], **fingerprint_args
        )
        dev_cases_path = args.dev_target_capture / "cases.json"
        source_lineage = None
        dev_source_lineage = None
    else:
        captures = SourceCaptureSet(args.source_capture, args.device, alignment_backend)
        dev_captures = SourceCaptureSet(
            args.dev_source_capture, args.device, alignment_backend
        )
        captures.require_identity(
            source_spec["identity"],
            artifacts_sha256=fingerprint_args["source_artifacts_sha256"],
        )
        dev_captures.require_identity(
            source_spec["identity"],
            artifacts_sha256=fingerprint_args["source_artifacts_sha256"],
        )
        dev_cases_path = args.dev_source_capture / "cases.json"
        source_lineage = captures.lineage
        dev_source_lineage = dev_captures.lineage
    dev_cases = json.loads(dev_cases_path.read_text())
    if {digest(case["document"]) for case in cases} & {digest(case["document"]) for case in dev_cases}:
        raise ValueError("training/development documents overlap")
    train_articles = {case["article_sha256"] for case in cases if "article_sha256" in case}
    dev_articles = {case["article_sha256"] for case in dev_cases if "article_sha256" in case}
    if train_articles & dev_articles:
        raise ValueError("training/development corpus articles overlap")
    sample_rendered = runtime.render(cases[0])
    sample = _capture_load(captures, cases[0], sample_rendered["geometry"])
    target_width = 2 * runtime.geometry.kv_heads * runtime.geometry.head_dim
    dimensions = {"source_layers": sample["source"].shape[0], "source_width": sample["source"].shape[-1],
                  "target_layers": (sample["target"].shape[0] if supervision_mode == "capture"
                                    else runtime.geometry.layers),
                  "target_width": (sample["target"].shape[-1] if supervision_mode == "capture"
                                   else target_width),
                  "rank": args.rank, "residual_rank": args.residual_rank}
    provenance = {"source_identity": source_spec["identity"], "target_identity": target_spec["identity"],
                  "source_artifacts_sha256": source_spec.get("artifact_manifest", {}).get("manifest_sha256"),
                  "target_artifacts_sha256": runtime.model_artifacts_sha256,
                  "source_capture_config_sha256": file_digest(args.source_capture / "config.json"),
                  "train_cases_sha256": digest(cases), "dev_cases_sha256": digest(dev_cases),
                  "seen_documents": sorted({digest(case["document"]) for case in cases + dev_cases}),
                  "seen_articles": sorted(train_articles | dev_articles),
                  "variant": "direct", "native_model_weights_frozen": True,
                  "alignment_backend": alignment_backend,
                  "target_supervision": {"mode": supervision_mode, "dtype": args.dtype,
                                         "attention": args.attention,
                                         "quantization": "model_dtype_then_float32"},
                  "execution_sources": {p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("mesh_*.py"))}}
    if supervision_mode == "capture":
        provenance["target_capture_config_sha256"] = file_digest(
            args.target_capture / "config.json"
        )
    else:
        provenance["source_capture_lineage"] = source_lineage
        provenance["dev_source_capture_lineage"] = dev_source_lineage
    parent_queries_per_prefix: int | None = None
    if args.checkpoint:
        adapter, saved = load_adapter(args.checkpoint, args.device, source_identity=source_spec["identity"],
                                      target_identity=target_spec["identity"])
        if adapter.dimensions != dimensions:
            raise ValueError("resume checkpoint dimensions differ")
        parent_mode = saved["provenance"].get("target_supervision", {}).get(
            "mode", "capture"
        )
        parent_checkpoint_sha256 = file_digest(args.checkpoint)
        parent_queries_per_prefix = int(
            saved["provenance"].get("training_schedule", {})
            .get("query_objective", {})
            .get("queries_per_prefix", 1)
        )
        supervision_migration = target_supervision_transition(
            parent_mode,
            supervision_mode,
            switch=bool(getattr(args, "switch_target_supervision", False)),
            parent_checkpoint_sha256=parent_checkpoint_sha256,
        )
        if supervision_migration is not None:
            provenance["target_supervision_migration"] = supervision_migration
        if args.upgrade_v1:
            if isinstance(adapter, PositionAwareAdapter) or args.adapter_kind != "position":
                raise ValueError("--upgrade-v1 requires a v1 checkpoint and --adapter-kind position")
            adapter = upgrade_adapter(adapter)
            provenance["migration"] = "v1-to-v2-zero-geometry"
        if args.upgrade_v2:
            if (not isinstance(adapter, PositionAwareAdapter)
                    or isinstance(adapter, CausalMixerAdapter) or args.adapter_kind != "causal"):
                raise ValueError("--upgrade-v2 requires a v2 checkpoint and --adapter-kind causal")
            adapter = upgrade_mixer(cast(PositionAwareAdapter, adapter))
            provenance["migration"] = "v2-to-v3-zero-mixer"
        if adapter_kind(adapter) != args.adapter_kind:
            raise ValueError("adapter kind differs from checkpoint; upgrades must be explicit")
        provenance["parent_checkpoint_sha256"] = parent_checkpoint_sha256
        provenance["parent_target_supervision_mode"] = parent_mode
        provenance["seen_documents"] = sorted(set(provenance["seen_documents"]) |
                                                set(saved["provenance"]["seen_documents"]))
        provenance["seen_articles"] = sorted(set(provenance["seen_articles"]) |
                                              set(saved["provenance"].get("seen_articles", [])))
        del saved
    else:
        if args.upgrade_v1 or args.upgrade_v2:
            raise ValueError("adapter upgrades require --checkpoint")
        adapter_class = {"linear": DirectedAdapter, "position": PositionAwareAdapter,
                         "causal": CausalMixerAdapter}[args.adapter_kind]
        adapter = adapter_class(**dimensions).to(args.device)
        initialize_count = min(args.initialize_documents, len(cases))
        # Mixed manifests can group exact and natural cases. Span the whole list
        # so the initialization includes both rather than only its first block.
        initialize_indices = [round(i * (len(cases) - 1) / max(1, initialize_count - 1))
                              for i in range(initialize_count)]
        initialization = []
        for i in initialize_indices:
            initialization_rendered = runtime.render(cases[i])
            capture = _capture_load(
                captures, cases[i], initialization_rendered["geometry"]
            )
            initialization_target = (
                capture["target"]
                if supervision_mode == "capture"
                else runtime.capture(initialization_rendered)
                .cpu()
                .to(runtime.model.dtype)
                .float()
            )
            initialization.append({"source": capture["alignment"].to_dense() @ capture["source"],
                                   "target": initialization_target})
        init_report = adapter.initialize(initialization, ridge=args.ridge, maximum_tokens=args.initialize_tokens)
        write_json(args.output / "initialization.json", init_report)
        del initialization
    query_objective = {
        "schema": "mesh-equal-query-mean/v1",
        "queries_per_prefix": queries_per_prefix,
        "query_reduction": "equal_query_mean",
        "prefix_mse_applications_per_step": 1,
        "mapped_graph_recomputed_per_query": True,
        "online_teacher_recomputed_per_query": supervision_mode == "online",
    }
    provenance["training_schedule"] = {
        "mixer_only_steps": args.mixer_only_steps,
        "mixer_lr": args.mixer_lr,
        "full_lr": args.lr,
        "query_objective": query_objective,
    }
    if parent_queries_per_prefix is not None and parent_queries_per_prefix != queries_per_prefix:
        provenance["query_objective_change"] = {
            "parent_checkpoint_sha256": provenance["parent_checkpoint_sha256"],
            "from_queries_per_prefix": parent_queries_per_prefix,
            "to_queries_per_prefix": queries_per_prefix,
        }
    emit("adapter", parameters=parameter_count(adapter), dimensions=adapter.dimensions)
    checkpoint(adapter, args.output / "initial.pt", step=0, provenance=provenance)
    initial = evaluate_adapter(runtime, None, adapter, dev_cases, args.output / "dev-step-00000.jsonl",
                               captures=dev_captures, max_new_tokens=args.max_new_tokens,
                               alignment_backend=alignment_backend)
    write_json(args.output / "dev-step-00000-summary.json", initial)
    best = selection_score(initial)
    checkpoint(adapter, args.output / "best.pt", step=0, provenance=provenance)
    selection_rule = "minimize native regressions, then natural NLL delta, then maximize mapped correct; earliest exact tie"
    write_json(args.output / "selection.json", {"step": 0, "score": best, "rule": selection_rule})
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, eps=1e-6, foreach=False)
    generator = random.Random(args.seed)
    order: list[int] = []
    visits = {case["id"]: 0 for case in cases}
    with (args.output / "training.jsonl").open("w") as stream:
        for step in range(1, args.steps + 1):
            step_started = time.perf_counter()
            phase = set_training_phase(adapter, step, args.mixer_only_steps)
            for group in optimizer.param_groups:
                group["lr"] = args.mixer_lr if phase == "mixer_only" else args.lr
            if step in {1, args.mixer_only_steps + 1}:
                emit("training_phase", step=step, phase=phase,
                     trainable_parameters=sum(p.numel() for p in adapter.parameters() if p.requires_grad))
            if not order:
                order = list(range(len(cases)))
                generator.shuffle(order)
            case = cases[order.pop()]
            visits[case["id"]] += 1
            views = training_queries(case, visits[case["id"]], queries_per_prefix)
            rendered_views = [runtime.render(view) for view in views]
            original_rendered = (
                rendered_views[0] if views[0] is case else runtime.render(case)
            )
            if any(
                rendered["prefix_ids"] != original_rendered["prefix_ids"]
                or rendered["geometry"] != original_rendered["geometry"]
                for rendered in rendered_views
            ):
                raise ValueError("augmented training question changes the cached prefix")
            capture = _capture_load(captures, case, original_rendered["geometry"])
            source = capture["source"].to(args.device)
            natural = "continuation" in case
            optimizer.zero_grad(set_to_none=True)
            plan: AlignmentPlan = capture["alignment"].to(args.device)
            captured_target = (
                capture["target"].to(args.device).float()
                if supervision_mode == "capture"
                else None
            )
            query_records: list[dict[str, Any]] = []
            ce_values: list[float] = []
            kl_values: list[float] = []
            query_loss_values: list[float] = []
            mse_value: float | None = None
            for query_index, (view, rendered) in enumerate(
                zip(views, rendered_views, strict=True)
            ):
                emit(
                    "query_start",
                    step=step,
                    case_id=case["id"],
                    query_index=query_index,
                    query_count=len(views),
                )
                if natural:
                    answer_ids = rendered["continuation_ids"][1:]
                    suffix_ids = rendered["continuation_ids"][:-1]
                else:
                    answer_ids = exact_answer_ids(runtime, rendered, view["answer"])
                    suffix_ids = rendered["suffix_ids"] + answer_ids[:-1]
                labels = runtime.ids(answer_ids)
                # Online supervision intentionally repeats its native prefix
                # forward per query, rather than retaining another full cache.
                if supervision_mode == "online":
                    teacher, query_target = online_target_supervision(
                        runtime, rendered, suffix_ids, answer_ids
                    )
                else:
                    query_target = captured_target if query_index == 0 else None
                    with torch.no_grad():
                        teacher = runtime.model(
                            input_ids=runtime.ids(rendered["prefix_ids"] + suffix_ids),
                            use_cache=False,
                            logits_to_keep=len(answer_ids),
                        ).logits.float()
                if query_index == 0 and query_target is None:
                    raise RuntimeError("training target cache is unavailable")
                mse = (
                    backward_prefix_mse(
                        adapter, source, plan, query_target, args.mse_weight
                    )
                    if query_index == 0 and query_target is not None
                    else None
                )
                if mse is not None:
                    # Materialize the detached scalar before releasing the
                    # MSE graph/target and queuing the receiver graph. On MPS
                    # this also establishes completion of the split backward.
                    mse_value = float(mse)
                    emit(
                        "prefix_mse_backward_complete",
                        step=step,
                        case_id=case["id"],
                        query_index=query_index,
                        query_count=len(views),
                        mse=mse_value,
                    )
                query_target, captured_target = release_prefix_mse_targets(
                    query_index, query_target, captured_target
                )
                if supervision_mode == "online" and query_index > 0:
                    # The online teacher returns native prefix content on every
                    # query. Later queries need only its logits because prefix
                    # MSE belongs to the objective exactly once.
                    query_target = None
                if isinstance(adapter, CausalMixerAdapter):
                    predicted: torch.Tensor | tuple[torch.Tensor, ...] = map_content(
                        adapter, source, plan
                    )
                    mapped_cache = content_to_cache(predicted, runtime.model)
                else:
                    predicted = map_content_layers(adapter, source, plan)
                    mapped_cache = content_layers_to_cache(predicted, runtime.model)
                output = runtime.model(
                    input_ids=runtime.ids(suffix_ids),
                    past_key_values=mapped_cache,
                    use_cache=True,
                    logits_to_keep=len(answer_ids),
                )
                mapped_forward_trace = dict(runtime.trace[-1])
                if (
                    mapped_forward_trace.get("cache_present") is not True
                    or mapped_forward_trace.get("cache_seq_length")
                    != len(rendered["prefix_ids"])
                    or mapped_forward_trace.get("input_tokens") != len(suffix_ids)
                    or mapped_forward_trace.get("prefix_tokens_forwarded") != 0
                    or mapped_forward_trace.get("used_native_prefix") is not False
                    or mapped_forward_trace.get("generated_native_prefix") is not False
                ):
                    raise AssertionError("mapped training query violated suffix-only cache use")
                mapped_logits = output.logits.float()
                ce = F.cross_entropy(
                    mapped_logits.reshape(-1, mapped_logits.shape[-1]), labels.flatten()
                )
                kl = F.kl_div(
                    mapped_logits.log_softmax(-1),
                    teacher.softmax(-1),
                    reduction="batchmean",
                ) / len(answer_ids)
                query_loss = scaled_query_loss(
                    ce,
                    kl,
                    mse,
                    query_index=query_index,
                    query_count=len(views),
                    kl_weight=args.kl_weight,
                    mse_weight=args.mse_weight,
                )
                if not torch.isfinite(query_loss):
                    raise FloatingPointError(
                        f"nonfinite loss at step {step}, query {query_index + 1}"
                    )
                query_loss.backward()
                backward_event: dict[str, Any] = {}
                if runtime.device.type == "mps":
                    backward_event = {
                        "mps_allocated_bytes_observed": torch.mps.current_allocated_memory(),
                        "mps_driver_bytes_observed": torch.mps.driver_allocated_memory(),
                    }
                emit(
                    "receiver_backward_complete",
                    step=step,
                    case_id=case["id"],
                    query_index=query_index,
                    query_count=len(views),
                    **backward_event,
                )
                ce_values.append(float(ce.detach()))
                kl_values.append(float(kl.detach()))
                query_loss_values.append(float(query_loss.detach()))
                query_record = {
                    "index": query_index,
                    "training_query_key": view.get("training_query_key"),
                    "answer_tokens": len(answer_ids),
                    "suffix_tokens": len(suffix_ids),
                    "ce": ce_values[-1],
                    "kl": kl_values[-1],
                    "scaled_loss": query_loss_values[-1],
                    "mapped_forward_trace": mapped_forward_trace,
                }
                if runtime.device.type == "mps":
                    query_record.update(
                        mps_allocated_bytes_observed=torch.mps.current_allocated_memory(),
                        mps_driver_bytes_observed=torch.mps.driver_allocated_memory(),
                    )
                query_records.append(query_record)
                del (
                    output,
                    teacher,
                    predicted,
                    mapped_cache,
                    mapped_logits,
                    query_loss,
                    ce,
                    kl,
                    mse,
                    labels,
                )
            if mse_value is None:
                raise RuntimeError("prefix MSE was not evaluated")
            ce_mean = sum(ce_values) / len(ce_values)
            kl_mean = sum(kl_values) / len(kl_values)
            loss_value = sum(query_loss_values)
            grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = {"step": step, "phase": phase, "case_id": case["id"], "task": "natural" if natural else case["category"],
                      "query_count": len(views),
                      "training_query_key": views[0].get("training_query_key"),
                      "training_query_keys": [view.get("training_query_key") for view in views],
                      "query_ce": ce_values, "query_kl": kl_values,
                      "query_scaled_loss": query_loss_values,
                      "query_metrics": query_records,
                      "online_teacher_forward_count": len(views) if supervision_mode == "online" else 0,
                      "online_teacher_repeated_per_query": supervision_mode == "online" and len(views) > 1,
                      "alignment_index": {
                          "case_sha256": digest(case),
                          "source_tensor_sha256": capture.get("source_tensor_sha256"),
                          "target_prefix_ids_sha256": digest(original_rendered["prefix_ids"]),
                          "target_geometry_sha256": digest(original_rendered["geometry"]),
                          "plan_sha256": _plan_sha256(plan),
                      },
                      "loss": loss_value, "ce": ce_mean,
                      "kl": kl_mean, "mse": mse_value, "grad_norm": float(grad_norm)}
            if runtime.device.type == "mps":
                record["mps_query_allocated_bytes_observed_max"] = max(
                    item["mps_allocated_bytes_observed"] for item in query_records
                )
                record["mps_query_driver_bytes_observed_max"] = max(
                    item["mps_driver_bytes_observed"] for item in query_records
                )
            if runtime.device.type == "mps":
                record["mps_allocated_bytes_before_cleanup"] = (
                    torch.mps.current_allocated_memory()
                )
                record["mps_driver_bytes_before_cleanup"] = (
                    torch.mps.driver_allocated_memory()
                )
            del (
                source,
                captured_target,
                capture,
                plan,
                grad_norm,
                rendered_views,
                original_rendered,
                views,
            )
            cleanup_performed = cleanup_mps_allocator(
                runtime.device, step, getattr(args, "mps_empty_cache_every", 10)
            )
            if runtime.device.type == "mps":
                record["mps_cleanup_performed"] = cleanup_performed
                record["mps_allocated_bytes_after_cleanup"] = (
                    torch.mps.current_allocated_memory()
                )
                record["mps_driver_bytes_after_cleanup"] = (
                    torch.mps.driver_allocated_memory()
                )
            record["step_seconds"] = time.perf_counter() - step_started
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            emit("train", **record)
            if step % args.eval_every == 0 or step == args.steps:
                checkpoint(adapter, args.output / f"step-{step:05d}.pt", step=step, provenance=provenance)
                summary = evaluate_adapter(runtime, None, adapter, dev_cases,
                                           args.output / f"dev-step-{step:05d}.jsonl",
                                           captures=dev_captures, max_new_tokens=args.max_new_tokens,
                                           alignment_backend=alignment_backend)
                write_json(args.output / f"dev-step-{step:05d}-summary.json", summary)
                score = selection_score(summary)
                if score > best:
                    best = score
                    checkpoint(adapter, args.output / "best.pt", step=step, provenance=provenance)
                    write_json(args.output / "selection.json", {"step": step, "score": best,
                               "rule": selection_rule})
                write_json(args.output / "training-coverage.json", visits)
                emit("development_summary", step=step, summary=summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "capture", "train", "dev"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--source")
    parser.add_argument("--target")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--per-category", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--records", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--mps-memory-fraction", type=float)
    parser.add_argument("--mps-empty-cache-every", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--source-capture", type=Path)
    parser.add_argument("--target-capture", type=Path)
    parser.add_argument("--dev-source-capture", type=Path)
    parser.add_argument("--dev-target-capture", type=Path)
    parser.add_argument(
        "--target-supervision", choices=("capture", "online"), default="capture"
    )
    parser.add_argument("--switch-target-supervision", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--adapter-kind", choices=("linear", "position", "causal"), default="linear")
    parser.add_argument(
        "--alignment-backend", choices=ALIGNMENT_BACKENDS, default="reference"
    )
    parser.add_argument("--upgrade-v1", action="store_true")
    parser.add_argument("--upgrade-v2", action="store_true")
    parser.add_argument("--mixer-only-steps", type=int, default=0)
    parser.add_argument("--mixer-lr", type=float, default=0.0001)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--residual-rank", type=int, default=64)
    parser.add_argument("--initialize-documents", type=int, default=64)
    parser.add_argument("--initialize-tokens", type=int, default=8192)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--eval-every", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.00003)
    parser.add_argument("--mse-weight", type=float, default=0.02)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--queries-per-prefix", type=int, default=1)
    args = parser.parse_args()
    if min(args.per_category, args.max_new_tokens, args.eval_every, args.initialize_documents,
           args.initialize_tokens, args.rank, args.residual_rank) <= 0 or args.steps < 0:
        raise ValueError("invalid experiment counts")
    if args.upgrade_v1 and args.upgrade_v2:
        raise ValueError("perform one explicit checkpoint upgrade per experiment")
    if not 0 <= args.mixer_only_steps <= args.steps or (args.mixer_only_steps and args.adapter_kind != "causal"):
        raise ValueError("invalid mixer-only training schedule")
    if args.lr <= 0 or args.mixer_lr <= 0:
        raise ValueError("learning rates must be positive")
    if args.mps_empty_cache_every <= 0:
        raise ValueError("MPS empty-cache cadence must be positive")
    if args.queries_per_prefix <= 0:
        raise ValueError("queries per prefix must be positive")
    if args.mode in {"baseline", "capture"} and not args.model:
        parser.error("baseline/capture require --model")
    if args.mode in {"train", "dev"} and (not args.source or not args.target or args.source == args.target):
        parser.error("training/development require distinct --source and --target")
    if args.mode == "train":
        validate_training_capture_args(args)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text())
    if len(manifest["models"]) != 4 or len({m["model_type"] for m in manifest["models"].values()}) != 4:
        raise ValueError("manifest must contain four distinct architectures")
    initialize_runtime(args.device, args.memory_fraction, args.mps_memory_fraction)
    sources = {}
    for source in sorted(Path(__file__).parent.glob("mesh_*.py")):
        sources[source.name] = file_digest(source)
        shutil.copyfile(source, args.output / ("execution-" + source.name))
    config = {"arguments": json.loads(json.dumps(vars(args), default=str)), "models": manifest["models"],
              "manifest_sha256": file_digest(args.manifest), "execution_sources": sources,
              "torch": str(torch.__version__), "transformers": __import__("transformers").__version__,
              "pid": os.getpid(), "quality_certified": False}
    write_json(args.output / "config.json", config)
    cases = make_split(args)
    write_json(args.output / "cases.json", cases)
    try:
        if args.mode == "baseline":
            baseline(args, manifest, cases)
        elif args.mode == "capture":
            capture_cases(args, manifest, cases)
        elif args.mode == "train":
            train_adapter(args, manifest, cases)
        else:
            if not args.checkpoint:
                raise ValueError("development requires a checkpoint")
            source = ModelRuntime(manifest, args.source, args.device, args.dtype, args.attention)
            target = ModelRuntime(manifest, args.target, args.device, args.dtype, args.attention)
            adapter, _ = load_adapter(args.checkpoint, args.device,
                                      source_identity=source.identity, target_identity=target.identity)
            report = evaluate_adapter(target, source, adapter, cases, args.output / "dev-rows.jsonl",
                                      max_new_tokens=args.max_new_tokens,
                                      alignment_backend=args.alignment_backend)
            write_json(args.output / "summary.json", report)
        write_json(args.output / "DONE.json", {"finished": time.time(), "quality_certified": False})
    except Exception as exc:
        write_json(args.output / "FAILED.json", {"error": repr(exc), "time": time.time()})
        raise


if __name__ == "__main__":
    main()
