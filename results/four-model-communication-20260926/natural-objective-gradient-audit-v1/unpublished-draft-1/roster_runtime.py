"""One-model-at-a-time native roster measurement on the reviewed CUDA runtime."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence


SCHEMA = "four-model-native-roster-runtime/v1"
RESULT_SCHEMA = "four-model-native-roster-model-result/v1"
ROSTER = ("granite", "olmo2", "phi3", "qwen3")
VARIANTS = ("original", "counterfactual")
CODE_KEYS = {
    "roster_runtime", "native_eval", "mesh_rendering", "prepare", "driver", "launch"
}
TOP_LEVEL_KEYS = {
    "schema", "seed", "models", "checkpoint_load_dtype", "execution_dtype",
    "attention", "maximum_prefix_tokens", "maximum_total_tokens", "code",
    "manifest", "data", "cuda", "phases", "quality_certified",
    "training_authorized", "promotion_allowed",
}
PHASES = {
    "parity": {
        "aliases": ["phi3"], "cases": 4, "directions": 8, "maximum_forwards": 72,
    },
    "evaluation": {
        "aliases": list(ROSTER), "cases": 64, "directions": 128,
        "maximum_forwards": 1152,
    },
}
Monitor = Callable[[Mapping[str, Any]], None]
_WEIGHT = re.compile(r"(?:model(?:-\d{5}-of-\d{5})?|pytorch_model(?:-\d{5}-of-\d{5})?)\.(?:safetensors|bin)")
_INDEX_NAMES = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
_TOKENIZER_NAMES = {
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt",
}


class RosterRuntimeError(RuntimeError):
    """The native runtime or its frozen evidence differs from the protocol."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def check_binding(record: Any) -> Path:
    if not isinstance(record, Mapping) or set(record) != {"path", "bytes", "sha256"}:
        raise RosterRuntimeError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or isinstance(record["bytes"], bool)
        or not isinstance(record["bytes"], int)
        or path.stat().st_size != record["bytes"]
        or file_sha256(path) != record["sha256"]
    ):
        raise RosterRuntimeError(f"file binding changed: {path}")
    return path


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def _write_new(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return _binding(path)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RosterRuntimeError(f"cannot import bound module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _validate_protocol(protocol: Mapping[str, Any], alias: str, phase: str) -> None:
    if (
        not TOP_LEVEL_KEYS.issubset(protocol)
        or protocol.get("schema") != SCHEMA
        or protocol.get("models") != list(ROSTER)
        or protocol.get("checkpoint_load_dtype") != "float16"
        or protocol.get("execution_dtype") != "float32"
        or protocol.get("attention") != "eager"
        or protocol.get("maximum_prefix_tokens") != 1536
        or protocol.get("maximum_total_tokens") != 2048
        or protocol.get("phases") != PHASES
        or protocol.get("quality_certified") is not False
        or protocol.get("training_authorized") is not False
        or protocol.get("promotion_allowed") is not False
        or isinstance(protocol.get("seed"), bool)
        or not isinstance(protocol.get("seed"), int)
    ):
        raise RosterRuntimeError("native roster protocol changed")
    code = protocol.get("code")
    cuda = protocol.get("cuda")
    if (
        not isinstance(code, Mapping)
        or set(code) != CODE_KEYS
        or not isinstance(cuda, Mapping)
        or cuda.get("device") != "cuda:0"
        or not isinstance(cuda.get("gpu_uuid"), str)
        or not str(cuda["gpu_uuid"]).startswith("GPU-")
        or phase not in PHASES
        or alias not in PHASES[phase]["aliases"]
    ):
        raise RosterRuntimeError("native roster code, CUDA, phase, or alias changed")
    for record in code.values():
        check_binding(record)
    if check_binding(code["roster_runtime"]).resolve() != Path(__file__).resolve():
        raise RosterRuntimeError("active native roster runtime is not bound")
    check_binding(protocol.get("manifest"))
    check_binding(protocol.get("data"))


def _payload_cases(payload: Mapping[str, Any], phase: str) -> list[Mapping[str, Any]]:
    field = "parity_cases" if phase == "parity" else "cases"
    values = payload.get(field)
    expected = PHASES[phase]["cases"]
    if not isinstance(values, list) or len(values) != expected:
        raise RosterRuntimeError(f"{phase} case inventory changed")
    result: list[Mapping[str, Any]] = []
    identities: set[str] = set()
    for value in values:
        if not isinstance(value, Mapping) or not isinstance(value.get("case"), Mapping):
            raise RosterRuntimeError("native roster case wrapper changed")
        case_id = value.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in identities:
            raise RosterRuntimeError("native roster case identity changed")
        if value["case"].get("id") != case_id:
            raise RosterRuntimeError("native roster wrapper and case identity differ")
        identities.add(case_id)
        result.append(value)
    return result


def _validate_bound_payload(protocol: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    bound = json.loads(check_binding(protocol["data"]).read_text())
    if bound != payload:
        raise RosterRuntimeError("in-memory data differs from the bound payload")


def _verify_model_spec(spec: Mapping[str, Any]) -> None:
    root = Path(str(spec.get("path", "")))
    artifact = spec.get("artifact_manifest")
    if (
        not root.is_absolute()
        or not root.is_dir()
        or root.is_symlink()
        or not isinstance(artifact, Mapping)
        or set(artifact) != {
            "schema_version", "identity", "model_type", "files", "total_bytes",
            "manifest_sha256",
        }
        or artifact.get("schema_version") != "mesh-model-artifacts/v1"
        or artifact.get("identity") != spec.get("identity")
        or artifact.get("model_type") != spec.get("model_type")
        or not isinstance(artifact.get("files"), list)
    ):
        raise RosterRuntimeError("frozen model specification changed")
    body = dict(artifact)
    claimed_manifest_sha256 = body.pop("manifest_sha256")
    if canonical_sha256(body) != claimed_manifest_sha256:
        raise RosterRuntimeError("model artifact manifest hash changed")
    expected_files = {str(record.get("path")) for record in artifact["files"] if isinstance(record, Mapping)}
    relevant_files = {
        candidate.relative_to(root).as_posix()
        for candidate in root.rglob("*")
        if candidate.is_file() and _is_relevant(candidate.relative_to(root))
    }
    if relevant_files != expected_files:
        raise RosterRuntimeError("model artifact file inventory changed")
    total = 0
    observed: set[str] = set()
    resolved_root = root.resolve()
    revision = spec.get("revision")
    repository = root.parent.parent
    blobs = repository / "blobs"
    hf_blob_layout = (
        isinstance(revision, str)
        and bool(revision)
        and root.parent.name == "snapshots"
        and root.name == revision
        and repository.is_dir()
        and not repository.is_symlink()
        and blobs.is_dir()
        and not blobs.is_symlink()
    )
    resolved_blobs = blobs.resolve() if hf_blob_layout else None
    for record in artifact["files"]:
        if not isinstance(record, Mapping) or set(record) != {"path", "bytes", "sha256"}:
            raise RosterRuntimeError("model artifact binding changed")
        relative = str(record["path"])
        relative_path = Path(relative)
        path = root / relative_path
        resolved_path = path.resolve()
        allowed_target = resolved_path.is_relative_to(resolved_root) or (
            resolved_blobs is not None and resolved_path.is_relative_to(resolved_blobs)
        )
        if (
            relative in observed
            or relative_path.is_absolute()
            or ".." in relative_path.parts
            or not allowed_target
        ):
            raise RosterRuntimeError("model artifact path inventory changed")
        observed.add(relative)
        if (
            not path.is_file()
            or path.stat().st_size != record["bytes"]
            or file_sha256(path) != record["sha256"]
        ):
            raise RosterRuntimeError(f"model artifact changed: {path}")
        total += int(record["bytes"])
    if total != artifact.get("total_bytes"):
        raise RosterRuntimeError("model artifact byte inventory changed")
    try:
        config = json.loads((root / "config.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RosterRuntimeError("model config is unreadable") from error
    if config.get("model_type") != spec.get("model_type"):
        raise RosterRuntimeError("model config type differs from frozen manifest")


def _is_relevant(relative: Path) -> bool:
    name = relative.name
    lowered = name.lower()
    return bool(
        relative == Path("config.json")
        or relative == Path("generation_config.json")
        or name in _INDEX_NAMES
        or _WEIGHT.fullmatch(name)
        or name in _TOKENIZER_NAMES
        or lowered.endswith("_config.json")
        or "tokenizer" in lowered
        or "tokenization" in lowered
        or "chat_template" in lowered
        or relative.suffix.lower() == ".jinja"
    )


class NativeRuntime:
    """Minimal native-only subset of the frozen campaign ModelRuntime semantics."""

    def __init__(
        self,
        torch: Any,
        transformers: Any,
        rendering: Any,
        manifest: Mapping[str, Any],
        alias: str,
        device: str,
    ) -> None:
        self.torch = torch
        self.rendering = rendering
        self.spec = manifest["models"][alias]
        _verify_model_spec(self.spec)
        self.alias = alias
        self.identity = self.spec["identity"]
        self.model_artifacts_sha256 = self.spec["artifact_manifest"]["manifest_sha256"]
        self.device = torch.device("cpu")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.spec["path"], use_fast=True, trust_remote_code=False, local_files_only=True
        )
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.spec["path"], dtype=torch.float16, attn_implementation="eager",
            trust_remote_code=False, use_safetensors=True, local_files_only=True,
        )
        if self.model.config.model_type != self.spec["model_type"]:
            raise RosterRuntimeError("loaded architecture differs from frozen manifest")
        self.model.to(device=torch.device(device), dtype=torch.float32).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.maximum_prefix = 1536
        self.maximum_total = 2048
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {int(eos)} if isinstance(eos, int) else {int(value) for value in (eos or [])}
        if not self.eos_ids:
            raise RosterRuntimeError("native model has no accepted EOS token")
        self.primary_eos_id = int(eos) if isinstance(eos, int) else int(eos[0])
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None
        self.last_answer_evidence: dict[str, Any] | None = None

        def hook(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            ids = kwargs.get("input_ids")
            if ids is None:
                raise RosterRuntimeError("native measurement requires explicit input IDs")
            cache = kwargs.get("past_key_values")
            cache_length = int(cache.get_seq_length()) if cache is not None else 0
            row = {
                "model_id": alias,
                "process_id": os.getpid(),
                "model_artifacts_sha256": self.model_artifacts_sha256,
                "input_tokens": int(ids.shape[-1]),
                "input_ids_sha256": canonical_sha256(ids.detach().cpu().tolist()),
                "cache_present": cache is not None,
                "cache_seq_length": cache_length,
                "prefix_tokens_forwarded": self._native_prefix_length,
                "used_native_prefix": bool(self._native_prefix_length),
                "generated_native_prefix": bool(self._native_prefix_length),
            }
            if self._forward_purpose is not None:
                row["purpose"] = self._forward_purpose
            self.trace.append(row)

        self.model.register_forward_pre_hook(hook, with_kwargs=True)

    def ids(self, values: Sequence[int]) -> Any:
        return self.torch.tensor([list(values)], dtype=self.torch.long, device=self.device)

    def render(self, case: Mapping[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        rendered = self.rendering.render_case(
            self.tokenizer, case, counterfactual=counterfactual
        )
        if len(rendered["prefix_ids"]) > self.maximum_prefix:
            raise RosterRuntimeError(f"{self.alias}: prefix exceeds frozen context limit")
        if len(rendered["prefix_ids"]) + len(rendered["suffix_ids"]) + 32 > self.maximum_total:
            raise RosterRuntimeError(f"{self.alias}: total context exceeds frozen limit")
        return rendered

    def sync(self) -> None:
        self.torch.cuda.synchronize(self.device)

    def answer(
        self,
        rendered: Mapping[str, Any],
        *,
        mode: str = "native",
        max_new_tokens: int = 8,
    ) -> dict[str, Any]:
        if mode != "native":
            raise RosterRuntimeError("native-only runtime rejected a non-native arm")
        self.trace.clear()
        self.last_answer_evidence = None
        self.sync()
        started = time.perf_counter()
        self._native_prefix_length = len(rendered["prefix_ids"])
        try:
            output = self.model(
                input_ids=self.ids(list(rendered["prefix_ids"]) + list(rendered["suffix_ids"])),
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            self._native_prefix_length = 0
        self.sync()
        first_seconds = time.perf_counter() - started
        first_logits = output.logits[:, -1:].detach().float().cpu()
        tokens: list[int] = []
        stop_token_id = None
        for index in range(max_new_tokens):
            token = output.logits[:, -1].argmax(-1)
            value = int(token.item())
            if value in self.eos_ids:
                stop_token_id = value
                break
            tokens.append(value)
            if index + 1 == max_new_tokens:
                break
            output = self.model(
                input_ids=token[:, None], past_key_values=output.past_key_values,
                use_cache=True, logits_to_keep=1,
            )
        self.sync()
        including_stop = [*tokens] + ([] if stop_token_id is None else [stop_token_id])
        self.last_answer_evidence = {
            "accepted_eos_ids": sorted(self.eos_ids),
            "primary_eos_id": self.primary_eos_id,
            "stop_token_id": stop_token_id,
            "primary_eos_match": stop_token_id == self.primary_eos_id,
            "generated_token_ids_including_stop": including_stop,
        }
        return {
            "response": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "tokens": tokens,
            "terminated": stop_token_id is not None,
            "ttft_ms": first_seconds * 1000,
            "total_ms": (time.perf_counter() - started) * 1000,
            "forward_trace": self.trace.copy(),
            "first_logits": first_logits,
            "stop_token_id": stop_token_id,
        }


def _exact_answer_ids(runtime: NativeRuntime, rendered: Mapping[str, Any], answer: str) -> list[int]:
    prompt_ids = list(rendered["prefix_ids"]) + list(rendered["suffix_ids"])
    completed = runtime.tokenizer.encode(
        str(rendered["prefix"]) + str(rendered["suffix"]) + answer,
        add_special_tokens=False,
    )
    if completed[:len(prompt_ids)] != prompt_ids or len(completed) <= len(prompt_ids):
        raise RosterRuntimeError("answer boundary changes native prompt tokens")
    return [int(value) for value in completed[len(prompt_ids):]] + [runtime.primary_eos_id]


class _Campaign:
    digest = staticmethod(canonical_sha256)
    exact_answer_ids = staticmethod(_exact_answer_ids)


def _runtime_modules(protocol: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    import torch
    import transformers  # pyright: ignore[reportMissingImports]

    rendering = _load("native_roster_mesh_rendering", check_binding(protocol["code"]["mesh_rendering"]))
    evaluation = _load("native_roster_evaluation", check_binding(protocol["code"]["native_eval"]))
    return torch, transformers, (rendering, evaluation)


def _build_runtime(
    torch: Any,
    transformers: Any,
    rendering: Any,
    manifest: Mapping[str, Any],
    alias: str,
    device: str,
) -> NativeRuntime:
    return NativeRuntime(torch, transformers, rendering, manifest, alias, device)


def _tensor_digest(torch: Any, tensor: Any, *, chunk_elements: int = 4 << 20) -> tuple[str, bool]:
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    digest = hashlib.sha256(header + b"\0")
    flat = tensor.detach().reshape(-1)
    finite = True
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start:start + chunk_elements]
        finite = finite and bool(torch.isfinite(chunk).all())
        cpu = chunk.contiguous().cpu()
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
        del cpu, chunk
    return digest.hexdigest(), finite


def parameter_manifest(torch: Any, model: Any) -> dict[str, Any]:
    tensors = []
    all_finite = True
    for name, tensor in sorted(model.state_dict().items()):
        if not tensor.is_floating_point():
            continue
        digest, finite = _tensor_digest(torch, tensor)
        all_finite = all_finite and finite
        tensors.append({
            "name": name, "shape": list(tensor.shape), "count": tensor.numel(),
            "dtype": str(tensor.dtype), "device": tensor.device.type,
            "native_sha256": digest, "finite": finite,
        })
    record = {"tensor_count": len(tensors), "finite": all_finite, "tensors": tensors}
    record["manifest_sha256"] = canonical_sha256(record)
    return record


def _validate_execution_domain(torch: Any, model: Any) -> None:
    values = [value for value in model.state_dict().values() if value.is_floating_point()]
    if (
        not values
        or any(value.dtype != torch.float32 or value.device.type != "cuda" for value in values)
    ):
        raise RosterRuntimeError("native model is not entirely FP32 on CUDA")


def _geometry(
    runtime: Any,
    wrappers: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    result = {}
    for wrapper in wrappers:
        case = wrapper["case"]
        variants = {}
        rendered_by_variant = {}
        for variant in VARIANTS:
            counterfactual = variant == "counterfactual"
            rendered = runtime.render(case, counterfactual=counterfactual)
            answer = case["counterfactual_answer"] if counterfactual else case["answer"]
            gold = _exact_answer_ids(runtime, rendered, answer)
            rendered_by_variant[variant] = rendered
            variants[variant] = {
                "prefix_tokens": len(rendered["prefix_ids"]),
                "prefix_ids_sha256": canonical_sha256(rendered["prefix_ids"]),
                "suffix_tokens": len(rendered["suffix_ids"]),
                "suffix_ids_sha256": canonical_sha256(rendered["suffix_ids"]),
                "gold_tokens_including_eos": len(gold),
                "gold_ids_sha256": canonical_sha256(gold),
                "primary_eos_id": runtime.primary_eos_id,
                "accepted_eos_ids": sorted(runtime.eos_ids),
            }
        prefix_length_equal = (
            len(rendered_by_variant["original"]["prefix_ids"])
            == len(rendered_by_variant["counterfactual"]["prefix_ids"])
        )
        suffix_ids_equal = (
            rendered_by_variant["original"]["suffix_ids"]
            == rendered_by_variant["counterfactual"]["suffix_ids"]
        )
        empty_ids_equal = (
            rendered_by_variant["original"]["empty_ids"]
            == rendered_by_variant["counterfactual"]["empty_ids"]
        )
        result[wrapper["case_id"]] = {
            **variants,
            "paired_geometry": {
                "prefix_length_equal": prefix_length_equal,
                "suffix_ids_equal": suffix_ids_equal,
                "empty_ids_equal": empty_ids_equal,
                "cache_control_compatible": (
                    prefix_length_equal and suffix_ids_equal and empty_ids_equal
                ),
            },
        }
    return result


def _direction_cleanup(torch: Any, runtime: Any) -> None:
    runtime.trace.clear()
    runtime.last_answer_evidence = None
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None
    gc.collect()
    torch.cuda.empty_cache()


def _final_cleanup(torch: Any, runtime: Any | None) -> dict[str, Any]:
    if runtime is not None:
        runtime.trace.clear()
        runtime.last_answer_evidence = None
        del runtime.model
    gc.collect()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(clear):
        clear()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    allocated = int(torch.cuda.memory_allocated())
    reserved = int(torch.cuda.memory_reserved())
    return {
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
        "strict_zero": allocated == 0 and reserved == 0,
    }


def evaluate_model(
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    alias: str,
    phase: str,
    output: Path,
    monitor: Monitor | None = None,
) -> dict[str, Any]:
    """Evaluate one frozen native model and release all owned CUDA allocations."""

    _validate_protocol(protocol, alias, phase)
    _validate_bound_payload(protocol, payload)
    wrappers = _payload_cases(payload, phase)
    if not output.is_dir():
        raise RosterRuntimeError("per-model output directory is missing")
    expected_paths = [
        output / name for name in (
            "render-preflight.json", "parameter-before.json", "measurements.jsonl",
            "parameter-after.json",
        )
    ]
    if any(path.exists() for path in expected_paths):
        raise RosterRuntimeError("per-model evidence path already exists")
    manifest = json.loads(check_binding(protocol["manifest"]).read_text())
    if not isinstance(manifest, Mapping) or set(manifest.get("models", {})) != set(ROSTER):
        raise RosterRuntimeError("frozen four-model manifest changed")
    torch = transformers = rendering = evaluation = None
    runtime = None
    result: dict[str, Any] | None = None
    primary: BaseException | None = None
    try:
        torch, transformers, modules = _runtime_modules(protocol)
        rendering, evaluation = modules
        torch.manual_seed(int(protocol["seed"]))
        runtime = _build_runtime(
            torch, transformers, rendering, manifest, alias, str(protocol["cuda"]["device"])
        )
        if any(parameter.requires_grad for parameter in runtime.model.parameters()):
            raise RosterRuntimeError("native model parameters are not frozen")
        if runtime.model.training:
            raise RosterRuntimeError("native model is not in evaluation mode")
        _validate_execution_domain(torch, runtime.model)
        geometry = _geometry(runtime, wrappers)
        preflight_binding = _write_new(output / "render-preflight.json", geometry)
        before = parameter_manifest(torch, runtime.model)
        if before["finite"] is not True:
            raise RosterRuntimeError("native model parameters are nonfinite")
        before_binding = _write_new(output / "parameter-before.json", before)
        directions = 0
        forwards = 0
        with (output / "measurements.jsonl").open("x") as stream:
            for wrapper in wrappers:
                for variant in VARIANTS:
                    measured = evaluation.evaluate_direction(
                        torch, runtime, _Campaign, dict(wrapper["case"]),
                        counterfactual=variant == "counterfactual",
                        execution_id=f"{phase}:{alias}:{wrapper['case_id']}:{variant}",
                    )
                    if measured.pop("variant", None) != variant:
                        raise RosterRuntimeError("measured variant differs from fixed identity")
                    stop = runtime.last_answer_evidence
                    if not isinstance(stop, Mapping):
                        raise RosterRuntimeError("raw native stop evidence is missing")
                    primary_match = stop.get("primary_eos_match") is True
                    measured["primary_eos_match"] = primary_match
                    measured["greedy_primary_eos"] = primary_match
                    measured["accepted_eos_ids"] = stop["accepted_eos_ids"]
                    measured["primary_eos_id"] = stop["primary_eos_id"]
                    measured["stop_token_id"] = stop["stop_token_id"]
                    measured["generated_token_ids_including_stop"] = stop[
                        "generated_token_ids_including_stop"
                    ]
                    measured["exact_eos"] = measured.get("exact_eos") is True and primary_match
                    identity = {
                        "model_id": alias,
                        "case_id": wrapper["case_id"],
                        "split": wrapper.get("split", wrapper["case"].get("split")),
                        "category": wrapper.get("category", wrapper["case"].get("category")),
                        "record_count": wrapper.get(
                            "record_count", wrapper["case"].get("record_count")
                        ),
                        "variant": variant,
                    }
                    if set(identity) & set(measured):
                        raise RosterRuntimeError("measurement overwrites fixed identity")
                    row = {**identity, **measured}
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    directions += 1
                    forwards += int(row["forward_count"])
                    _direction_cleanup(torch, runtime)
                    if monitor is not None:
                        monitor({
                            "schema": "four-model-native-roster-progress/v1",
                            "phase": phase, "alias": alias, "completed_directions": directions,
                            "expected_directions": PHASES[phase]["directions"],
                            "forward_count": forwards,
                        })
        if (
            directions != PHASES[phase]["directions"]
            or forwards > PHASES[phase]["maximum_forwards"]
        ):
            raise RosterRuntimeError("native direction or forward inventory changed")
        after = parameter_manifest(torch, runtime.model)
        after_binding = _write_new(output / "parameter-after.json", after)
        if after != before:
            raise RosterRuntimeError("frozen native model changed during evaluation")
        for binding in (preflight_binding, before_binding, after_binding):
            check_binding(binding)
        measurements_binding = _binding(output / "measurements.jsonl")
        check_binding(measurements_binding)
        result = {
            "schema": RESULT_SCHEMA,
            "phase": phase,
            "alias": alias,
            "model_identity": runtime.identity,
            "checkpoint_load_dtype": "float16",
            "execution_dtype": "float32",
            "attention": "eager",
            "cases": len(wrappers),
            "directions": directions,
            "forward_count": forwards,
            "render_preflight": preflight_binding,
            "parameter_before": before_binding,
            "parameter_after": after_binding,
            "parameter_manifest_sha256": before["manifest_sha256"],
            "measurements": measurements_binding,
            "recipient_unchanged": True,
            "adapter_loaded": False,
            "source_model_loaded": False,
            "training_performed": False,
            "quality_certified": False,
            "promotion_allowed": False,
        }
    except BaseException as error:
        primary = error
        traceback.clear_frames(error.__traceback__)
    cleanup = None
    cleanup_error = None
    if torch is not None:
        try:
            cleanup = _final_cleanup(torch, runtime)
            if cleanup["strict_zero"] is not True:
                raise RosterRuntimeError("native runtime retained CUDA memory")
        except BaseException as error:
            cleanup_error = error
    if primary is not None:
        if cleanup_error is not None:
            raise primary from cleanup_error
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
    if result is None or cleanup is None:
        raise RosterRuntimeError("native model result is missing")
    result["final_cleanup"] = cleanup
    return result


__all__ = [
    "NativeRuntime", "RosterRuntimeError", "evaluate_model", "parameter_manifest",
]
