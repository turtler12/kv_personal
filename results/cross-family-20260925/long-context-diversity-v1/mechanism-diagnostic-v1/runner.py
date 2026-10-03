"""Target-only numerical execution core for the frozen mechanism diagnostic."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

import torch

ARMS = ("native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone")
REPEATS = 2
MAX_NEW_TOKENS = 16
EXPECTED_CASES = 24
CHECKPOINT_SHA256 = "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae"
CHECKPOINT_BYTES = 331_969_187
CHECKPOINT_STEP = 256
SOURCE_PATH = ("/private/tmp/cross-family-kv-models/"
               "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/"
               "snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6")
TARGET_PATH = ("/Users/medha/.cache/huggingface/hub/"
               "models--Qwen--Qwen3-4B-Instruct-2507/"
               "snapshots/cdbee75f17c01a7cc42f958dc650907174af0554")
LOGITS_BYTES_BOUND = 146_800_640
TRACE_BYTES_BOUND = 67_108_864


@dataclass
class DiagnosticRuntime:
    target: Any
    target_tokenizer: Any
    mapper: Any
    captures: Any
    implementation: ModuleType | Any
    transplant_kv: Callable[..., tuple[tuple[torch.Tensor, torch.Tensor], ...]]
    checkpoint_binding: dict[str, Any]
    checkpoint_metadata: dict[str, Any]
    device: torch.device | str
    sync: Callable[[], None]


def ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def rotated_arms(case_index: int, repeat: int) -> tuple[str, ...]:
    if not 0 <= repeat < REPEATS or case_index < 0:
        raise ValueError("invalid arm rotation coordinate")
    offset = (case_index + repeat) % len(ARMS)
    return ARMS[offset:] + ARMS[:offset]


def _eos_ids(runtime: DiagnosticRuntime) -> set[int]:
    value = runtime.target.generation_config.eos_token_id
    if isinstance(value, bool):
        raise ValueError("target EOS token ID is invalid")
    values = [value] if isinstance(value, int) else list(value or [])
    if not values or any(isinstance(item, bool) or not isinstance(item, int) or item < 0
                         for item in values):
        raise ValueError("target EOS token IDs are invalid")
    result = set(values)
    if result != {151643, 151645}:
        raise ValueError("target EOS token IDs changed")
    return result


def _pairs(runtime: DiagnosticRuntime, cache: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    pairs = tuple(runtime.implementation.pairs(cache))
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("target cache does not expose K/V layer pairs")
    return pairs


def _cache_length(runtime: DiagnosticRuntime, cache: Any) -> int:
    pairs = _pairs(runtime, cache)
    lengths = {int(tensor.shape[-2]) for pair in pairs for tensor in pair}
    if len(lengths) != 1:
        raise ValueError("cache K/V lengths differ")
    return next(iter(lengths))


def cache_fingerprint(runtime: DiagnosticRuntime, cache: Any) -> str:
    digest = hashlib.sha256()
    for layer, pair in enumerate(_pairs(runtime, cache)):
        for kind, tensor in zip(("k", "v"), pair, strict=True):
            cpu = tensor.detach().contiguous().cpu()
            digest.update(json.dumps({
                "layer": layer, "kind": kind, "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
            }, sort_keys=True).encode())
            digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def parameter_digest(module: Any) -> tuple[str, list[dict[str, Any]], list[int]]:
    digest = hashlib.sha256()
    evidence: list[dict[str, Any]] = []
    versions: list[int] = []
    for name, parameter in module.named_parameters():
        if not bool(torch.isfinite(parameter).all().item()):
            raise ValueError(f"nonfinite parameter: {name}")
        cpu = parameter.detach().contiguous().cpu()
        record = {"name": name, "kind": "parameter", "shape": list(cpu.shape),
                  "dtype": str(cpu.dtype),
                  "device": str(parameter.device), "requires_grad": parameter.requires_grad}
        digest.update(json.dumps(record, sort_keys=True).encode())
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
        evidence.append(record)
        versions.append(int(parameter._version))
    for name, buffer in module.named_buffers():
        if buffer.is_floating_point() and not bool(torch.isfinite(buffer).all().item()):
            raise ValueError(f"nonfinite buffer: {name}")
        cpu = buffer.detach().contiguous().cpu()
        record = {"name": name, "kind": "buffer", "shape": list(cpu.shape),
                  "dtype": str(cpu.dtype), "device": str(buffer.device)}
        digest.update(json.dumps(record, sort_keys=True).encode())
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
        evidence.append(record)
        versions.append(int(buffer._version))
    if not evidence:
        raise ValueError("module has no parameters")
    return digest.hexdigest(), evidence, versions


def validate_runtime(runtime: DiagnosticRuntime, *, expected_device: str = "mps:0") -> dict[str, Any]:
    target_digest, target_parameters, target_versions = parameter_digest(runtime.target)
    mapper_digest, mapper_parameters, mapper_versions = parameter_digest(runtime.mapper)
    target_trainable = [row for row in target_parameters if row["kind"] == "parameter"]
    mapper_trainable = [row for row in mapper_parameters if row["kind"] == "parameter"]
    if ({row["dtype"] for row in target_trainable} != {"torch.float16"}
            or {row["dtype"] for row in mapper_trainable} != {"torch.float32"}
            or {row["device"] for row in target_parameters + mapper_parameters} != {expected_device}
            or runtime.target.training or runtime.mapper.training
            or any(row["requires_grad"] for row in target_trainable + mapper_trainable)):
        raise ValueError("target or mapper freeze/dtype/device contract changed")
    config = runtime.target.config
    if (getattr(config, "model_type", None) != "qwen3"
            or getattr(config, "_attn_implementation", None) != "eager"
            or int(config.num_hidden_layers) != 36
            or int(config.num_key_value_heads) != 8
            or int(config.head_dim) != 128
            or int(config.vocab_size) != 151936):
        raise ValueError("target Qwen runtime geometry changed")
    if getattr(runtime.mapper, "down", None) is None or int(runtime.mapper.down.shape[-1]) != 64:
        raise ValueError("mapper rank changed")
    binding = runtime.checkpoint_binding
    metadata = runtime.checkpoint_metadata
    if (binding.get("sha256") != CHECKPOINT_SHA256 or binding.get("bytes") != CHECKPOINT_BYTES
            or metadata.get("step") != CHECKPOINT_STEP
            or metadata.get("shape") != [22, 512, 36, 2048]
            or metadata.get("rank") != 64 or metadata.get("source") != SOURCE_PATH
            or metadata.get("target") != TARGET_PATH or metadata.get("alignment") != "overlap"):
        raise ValueError("selected step256 mapper binding or metadata changed")
    _eos_ids(runtime)
    return {
        "target": {"model_type": "qwen3", "dtype": "torch.float16", "device": expected_device,
                   "attention": "eager", "layers": 36, "kv_heads": 8, "head_dim": 128,
                   "vocab_size": 151936},
        "mapper": {"dtype": "torch.float32", "device": expected_device, "rank": 64,
                   "normalization": False, "alignment": "overlap"},
        "checkpoint": dict(binding), "checkpoint_step": CHECKPOINT_STEP,
        "source_model_loaded": False, "training_performed": False,
        "initial_digests": {"target": target_digest, "mapper": mapper_digest},
        "initial_versions": {"target": target_versions, "mapper": mapper_versions},
    }


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_logits(path: Path, logits: torch.Tensor) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        torch.save(logits.detach().cpu().float(), stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": _file_sha256(path), "dtype": "torch.float32",
            "shape": list(logits.shape)}


class ForwardAudit:
    def __init__(self, runtime: DiagnosticRuntime, path: Path) -> None:
        self.runtime, self.path = runtime, path
        self.context: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []

    def hook(self, _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if self.context is None:
            raise RuntimeError("target forward occurred outside an audited execution")
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("audited target input must be B1 token IDs")
        past = kwargs.get("past_key_values")
        event = {
            **self.context, "input_tokens": int(input_ids.shape[-1]),
            "input_ids_sha256": ids_sha256(input_ids[0].detach().cpu().tolist()),
            "input_device": str(input_ids.device), "input_dtype": str(input_ids.dtype),
            "has_cache": past is not None,
            "cache_length": None if past is None else _cache_length(self.runtime, past),
            "model_device": str(next(self.runtime.target.parameters()).device),
            "model_dtype": str(next(self.runtime.target.parameters()).dtype),
        }
        self.events.append(event)
        _append_jsonl(self.path, event)


def _validate_execution_events(
    events: Sequence[dict[str, Any]], *, execution_id: str, suffix_ids: Sequence[int],
    prefix_length: int, generated_ids: Sequence[int], terminated: bool,
) -> None:
    own = [event for event in events if event.get("execution_id") == execution_id]
    if not own or own[0]["input_tokens"] != len(suffix_ids):
        raise ValueError("recipient did not start with the exact suffix")
    if (own[0]["input_ids_sha256"] != ids_sha256(suffix_ids)
            or own[0]["has_cache"] is not True or own[0]["cache_length"] != prefix_length):
        raise ValueError("recipient suffix/cache provenance changed")
    fed_ids = list(generated_ids) if terminated else list(generated_ids[:-1])
    expected_forwards = 1 + len(fed_ids)
    if len(own) != expected_forwards:
        raise ValueError("recipient decode forward count changed")
    if any(event["input_dtype"] != "torch.int64" or event["model_dtype"] != "torch.float16"
           for event in own):
        raise ValueError("recipient runtime dtype changed")
    if any(event["input_device"] != event["model_device"] for event in own):
        raise ValueError("recipient input/model devices differ")
    for index, event in enumerate(own[1:]):
        if (event["input_tokens"] != 1 or event["has_cache"] is not True
                or event["cache_length"] != prefix_length + len(suffix_ids) + index
                or event["input_ids_sha256"] != ids_sha256([fed_ids[index]])):
            raise ValueError("recipient decode cache growth changed")


def _decode(
    runtime: DiagnosticRuntime, audit: ForwardAudit, base_pairs: Any, suffix_ids: Sequence[int],
    answer_id: int, eos_ids: set[int], execution_id: str, context: dict[str, Any],
) -> dict[str, Any]:
    cache = runtime.implementation.dynamic(base_pairs)
    cloned_pairs = _pairs(runtime, cache)
    for base_pair, cloned_pair in zip(base_pairs, cloned_pairs, strict=True):
        for base_tensor, cloned_tensor in zip(base_pair, cloned_pair, strict=True):
            if (base_tensor.data_ptr() == cloned_tensor.data_ptr()
                    or base_tensor.shape != cloned_tensor.shape
                    or base_tensor.dtype != cloned_tensor.dtype
                    or base_tensor.device != cloned_tensor.device
                    or not torch.equal(base_tensor, cloned_tensor)):
                raise ValueError("recipient DynamicCache is not an independent exact deep clone")
    ids = torch.tensor([list(suffix_ids)], dtype=torch.long, device=runtime.device)
    audit.context = {**context, "execution_id": execution_id, "phase": "generate"}
    result = runtime.target(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first = result.logits[:, -1].float()
    if not bool(torch.isfinite(first).all().item()):
        raise ValueError("nonfinite recipient logits")
    saved_logits = first[0].detach().cpu().float()
    nll = -torch.log_softmax(saved_logits, dim=-1)[answer_id].item()
    generated: list[int] = []
    terminated = False
    for token_index in range(MAX_NEW_TOKENS):
        token = int(result.logits[:, -1].argmax(-1).item())
        if token in eos_ids:
            terminated = True
            break
        generated.append(token)
        if token_index + 1 == MAX_NEW_TOKENS:
            break
        audit.context = {**context, "execution_id": execution_id, "phase": "generate"}
        token_tensor = torch.tensor([[token]], dtype=torch.long, device=runtime.device)
        result = runtime.target(input_ids=token_tensor, past_key_values=result.past_key_values,
                                use_cache=True, logits_to_keep=1)
    audit.context = None
    _validate_execution_events(audit.events, execution_id=execution_id, suffix_ids=suffix_ids,
                               prefix_length=int(base_pairs[0][0].shape[-2]),
                               generated_ids=generated, terminated=terminated)
    if not math.isfinite(nll):
        raise ValueError("nonfinite gold first-token NLL")
    return {"logits": saved_logits, "nll": nll,
            "generated_tokens": generated, "terminated": terminated}


def _verify_transplant(
    mapped: Sequence[tuple[torch.Tensor, torch.Tensor]],
    donor: Sequence[tuple[torch.Tensor, torch.Tensor]],
    result: Sequence[tuple[torch.Tensor, torch.Tensor]], rows: Sequence[int],
) -> None:
    length = int(mapped[0][0].shape[-2])
    selected = sorted(set(rows))
    selected_set = set(selected)
    unselected = [row for row in range(length) if row not in selected_set]
    for mapped_pair, donor_pair, result_pair in zip(mapped, donor, result, strict=True):
        for mapped_tensor, donor_tensor, result_tensor in zip(
            mapped_pair, donor_pair, result_pair, strict=True,
        ):
            if selected:
                index = torch.tensor(selected, dtype=torch.long, device=result_tensor.device)
                if not torch.equal(result_tensor.index_select(-2, index),
                                   donor_tensor.index_select(-2, index)):
                    raise ValueError("hybrid cache did not copy every declared physical row")
            if unselected:
                index = torch.tensor(unselected, dtype=torch.long, device=result_tensor.device)
                if not torch.equal(result_tensor.index_select(-2, index),
                                   mapped_tensor.index_select(-2, index)):
                    raise ValueError("hybrid cache changed an undeclared physical row")


def build_arm_pairs(
    runtime: DiagnosticRuntime, mapped: Sequence[tuple[torch.Tensor, torch.Tensor]],
    donor: Sequence[tuple[torch.Tensor, torch.Tensor]], prepared: dict[str, Any],
) -> dict[str, Sequence[tuple[torch.Tensor, torch.Tensor]]]:
    length = int(mapped[0][0].shape[-2])
    fact = runtime.transplant_kv(mapped, donor, prepared["queried_rows"])
    nonfact = runtime.transplant_kv(mapped, donor, prepared["nonfact_control_rows"])
    clone = runtime.transplant_kv(mapped, donor, list(range(length)))
    _verify_transplant(mapped, donor, fact, prepared["queried_rows"])
    _verify_transplant(mapped, donor, nonfact, prepared["nonfact_control_rows"])
    _verify_transplant(mapped, donor, clone, list(range(length)))
    return {"native": donor, "mapped": mapped, "fact_hybrid": fact,
            "nonfact_hybrid": nonfact, "native_clone": clone}


@torch.no_grad()
def execute_diagnostic(
    runtime: DiagnosticRuntime, cases: Sequence[dict[str, Any]], metadata: dict[str, Any],
    output: Path, *, expected_device: str = "mps:0",
    admission: Callable[[str], None] = lambda _label: None,
) -> dict[str, Any]:
    if len(cases) != EXPECTED_CASES or len(metadata.get("cases", [])) != EXPECTED_CASES:
        raise ValueError("mechanism diagnostic requires exactly 24 frozen cases")
    if metadata.get("schema") != "cross-family-mechanism-diagnostic-preparation/v1":
        raise ValueError("prepared metadata schema changed")
    if [case["id"] for case in cases] != [row["id"] for row in metadata["cases"]]:
        raise ValueError("case order differs from prepared metadata")
    for case, prepared in zip(cases, metadata["cases"], strict=True):
        if any(case.get(field) != prepared.get(field) for field in (
            "id", "base_id", "bucket", "placement", "query_record_index", "answer",
            "base_facts_sha256", "wrong_facts_sha256", "filler_count",
        )):
            raise ValueError("case identity differs from prepared metadata")
    contract = validate_runtime(runtime, expected_device=expected_device)
    output = Path(output)
    if not output.is_dir():
        raise FileNotFoundError(output)
    rows_path, forwards_path = output / "rows.jsonl", output / "target-forwards.jsonl"
    cache_audits_path = output / "cache-audits.jsonl"
    logits_dir = output / "last-suffix-logits"
    if (rows_path.exists() or forwards_path.exists() or cache_audits_path.exists()
            or logits_dir.exists()):
        raise FileExistsError("diagnostic outputs already exist")
    logits_dir.mkdir()
    audit = ForwardAudit(runtime, forwards_path)
    hook = runtime.target.register_forward_pre_hook(audit.hook, with_kwargs=True)
    total_logits_bytes = 0
    rows: list[dict[str, Any]] = []
    expected_execution_ids: list[str] = []
    try:
        for case_index, (case, prepared) in enumerate(zip(cases, metadata["cases"], strict=True)):
            for repeat in range(REPEATS):
                admission(f"before-repeat-{repeat}-case-{case_index:02d}")
                entry = runtime.captures.entries[prepared["capture_index"]]
                if (entry["case_id"] != case["id"] or entry["path"] != prepared["capture_path"]
                        or entry["target_tokens"] != prepared["target_prefix_tokens"]):
                    raise ValueError("prepared capture index/path/geometry changed")
                prefix_ids = runtime.target_tokenizer.encode(case["prefix"], add_special_tokens=False)
                suffix_ids = runtime.target_tokenizer.encode(case["suffix"], add_special_tokens=False)
                answer_ids = runtime.target_tokenizer.encode(case["answer"], add_special_tokens=False)
                if (len(prefix_ids) != prepared["target_prefix_tokens"] or not suffix_ids or not answer_ids
                        or len(prefix_ids) != case.get("target_prefix_tokens")
                        or len(suffix_ids) != case.get("target_suffix_tokens")
                        or ids_sha256(prefix_ids) != case.get("target_prefix_ids_sha256")
                        or ids_sha256(suffix_ids) != case.get("target_suffix_ids_sha256")):
                    raise ValueError("runtime target token geometry changed")
                if case.get("gold_first_token_id") != answer_ids[0]:
                    raise ValueError("augmented case gold first-token ID changed")
                base_context = {"repeat": repeat, "case_index": case_index,
                                "case_id": case["id"]}
                donor_execution_id = f"r{repeat}:{case['id']}:donor"
                expected_execution_ids.append(donor_execution_id)
                audit.context = {**base_context, "arm": "donor", "execution_id": donor_execution_id,
                                 "phase": "donor_prefill"}
                prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=runtime.device)
                donor_result = runtime.target(input_ids=prefix_tensor, use_cache=True, logits_to_keep=1)
                audit.context = None
                donor_events = [event for event in audit.events
                                if event["execution_id"] == donor_execution_id]
                if (len(donor_events) != 1 or donor_events[0]["has_cache"] is not False
                        or donor_events[0]["input_ids_sha256"] != ids_sha256(prefix_ids)
                        or donor_events[0]["input_tokens"] != len(prefix_ids)
                        or donor_events[0]["input_dtype"] != "torch.int64"
                        or donor_events[0]["model_dtype"] != "torch.float16"
                        or donor_events[0]["input_device"] != donor_events[0]["model_device"]):
                    raise ValueError("native donor prefill provenance changed")
                donor_pairs = _pairs(runtime, donor_result.past_key_values)
                with runtime.captures.open_verified(prepared["capture_index"]) as capture:
                    source = capture["source"]
                    if (str(source.dtype) != "torch.bfloat16" or source.device.type != "cpu"
                            or list(source.shape) != [22, len(prefix_ids), 512]):
                        raise ValueError("verified source capture geometry changed")
                    content = runtime.mapper(source.to(runtime.device).float())
                    runtime.sync()
                if (list(content.shape) != [36, len(prefix_ids), 2048]
                        or content.dtype != torch.float32 or not bool(torch.isfinite(content).all().item())):
                    raise ValueError("mapped target content geometry changed")
                mapped_cache = runtime.implementation.cache_from_content(
                    content, runtime.target, normalize_keys=False,
                )
                mapped_pairs = _pairs(runtime, mapped_cache)
                donor_before = cache_fingerprint(runtime, donor_pairs)
                mapped_before = cache_fingerprint(runtime, mapped_pairs)
                arm_pairs = build_arm_pairs(runtime, mapped_pairs, donor_pairs, prepared)
                arm_before = {arm: cache_fingerprint(runtime, pairs)
                              for arm, pairs in arm_pairs.items()}
                arm_after: dict[str, str] = {}
                parity: dict[str, dict[str, Any]] = {}
                eos_ids = _eos_ids(runtime)
                for arm in rotated_arms(case_index, repeat):
                    measurement_id = f"r{repeat:01d}-c{case_index:02d}-{arm}"
                    expected_execution_ids.append(measurement_id)
                    execution_context = {**base_context, "arm": arm}
                    execution = _decode(runtime, audit, arm_pairs[arm], suffix_ids, answer_ids[0],
                                        eos_ids, measurement_id, execution_context)
                    arm_after[arm] = cache_fingerprint(runtime, arm_pairs[arm])
                    if arm_after[arm] != arm_before[arm]:
                        raise RuntimeError(f"{arm} base cache mutated during recipient execution")
                    if (list(execution["logits"].shape) != [int(runtime.target.config.vocab_size)]
                            or execution["logits"].dtype != torch.float32):
                        raise ValueError("saved last-suffix logits geometry changed")
                    logits_path = logits_dir / f"{measurement_id}.pt"
                    logits_binding = _save_logits(logits_path, execution["logits"])
                    total_logits_bytes += logits_binding["bytes"]
                    if total_logits_bytes > LOGITS_BYTES_BOUND:
                        raise RuntimeError("serialized logits exceeded frozen bound")
                    row = {
                        "measurement_id": measurement_id, "execution_id": measurement_id,
                        "repeat": repeat, "case_index": case_index, "case_id": case["id"],
                        "base_id": case["base_id"], "bucket": case["bucket"],
                        "placement": case["placement"], "arm": arm,
                        "arm_position": rotated_arms(case_index, repeat).index(arm),
                        "first_gold_token_id": answer_ids[0],
                        "gold_first_token_nll": execution["nll"],
                        "generated_ids": execution["generated_tokens"],
                        "generated_text": runtime.target_tokenizer.decode(
                            execution["generated_tokens"], skip_special_tokens=True,
                        ),
                        "terminated": execution["terminated"], "logits": logits_binding,
                        "prefix_tokens": len(prefix_ids), "suffix_tokens": len(suffix_ids),
                        "physical_transplant": {
                            "verified": True,
                            "rows": ({"fact_hybrid": prepared["queried_rows"],
                                      "nonfact_hybrid": prepared["nonfact_control_rows"],
                                      "native_clone": list(range(len(prefix_ids)))}.get(arm, [])),
                        },
                        "arm_cache_fingerprint_before": arm_before[arm],
                        "arm_cache_fingerprint_after": arm_after[arm],
                        "source_model_loaded": False, "training_performed": False,
                    }
                    _append_jsonl(rows_path, row)
                    rows.append(row)
                    if arm in {"native", "native_clone"}:
                        parity[arm] = {**row, "logits": execution["logits"]}
                if set(parity) != {"native", "native_clone"}:
                    raise AssertionError("native clone parity arms missing")
                max_logit = float((parity["native"]["logits"]
                                   - parity["native_clone"]["logits"]).abs().max().item())
                nll_delta = abs(parity["native"]["gold_first_token_nll"]
                                - parity["native_clone"]["gold_first_token_nll"])
                if (parity["native"]["generated_ids"] != parity["native_clone"]["generated_ids"]
                        or parity["native"]["terminated"] != parity["native_clone"]["terminated"]
                        or max_logit > 1e-5 or nll_delta > 1e-5):
                    raise RuntimeError("native/full-clone parity failed; diagnostic invalid")
                donor_after = cache_fingerprint(runtime, donor_pairs)
                mapped_after = cache_fingerprint(runtime, mapped_pairs)
                cache_audit = {
                    "case_id": case["id"], "case_index": case_index, "repeat": repeat,
                    "donor_before": donor_before, "donor_after": donor_after,
                    "mapped_before": mapped_before, "mapped_after": mapped_after,
                    "arm_before": arm_before, "arm_after": arm_after,
                    "immutable": (donor_after == donor_before and mapped_after == mapped_before
                                  and arm_after == arm_before),
                    "physical_transplants_verified": True,
                    "fact_rows": prepared["queried_rows"],
                    "nonfact_rows": prepared["nonfact_control_rows"],
                    "native_clone_rows": len(prefix_ids),
                }
                _append_jsonl(cache_audits_path, cache_audit)
                if not cache_audit["immutable"]:
                    raise RuntimeError("original donor or mapped cache mutated")
                del content, mapped_cache, donor_result, arm_pairs, donor_pairs, mapped_pairs
                runtime.sync()
    finally:
        audit.context = None
        hook.remove()
    final_target, _, final_target_versions = parameter_digest(runtime.target)
    final_mapper, _, final_mapper_versions = parameter_digest(runtime.mapper)
    if ({"target": final_target, "mapper": final_mapper} != contract["initial_digests"]
            or {"target": final_target_versions, "mapper": final_mapper_versions}
            != contract["initial_versions"]):
        raise RuntimeError("frozen target or mapper parameters changed")
    if len(rows) != EXPECTED_CASES * REPEATS * len(ARMS):
        raise RuntimeError("diagnostic row coverage incomplete")
    first_seen: list[str] = []
    for event in audit.events:
        if not first_seen or first_seen[-1] != event["execution_id"]:
            first_seen.append(event["execution_id"])
    if first_seen != expected_execution_ids or any(
        event["execution_id"] not in set(expected_execution_ids) for event in audit.events
    ):
        raise RuntimeError("target forward journal has missing, reordered, or foreign executions")
    expected_rows = [execution for execution in expected_execution_ids if ":donor" not in execution]
    if [row["execution_id"] for row in rows] != expected_rows:
        raise RuntimeError("diagnostic rows differ from the frozen execution schedule")
    if sum(path.stat().st_size for path in (rows_path, forwards_path, cache_audits_path)) > TRACE_BYTES_BOUND:
        raise RuntimeError("diagnostic traces exceeded frozen bound")
    return {
        "schema": "cross-family-mechanism-diagnostic-execution/v1",
        "rows": len(rows), "logits_files": len(list(logits_dir.glob("*.pt"))),
        "logits_bytes": total_logits_bytes, "runtime_contract": contract,
        "final_digests": {"target": final_target, "mapper": final_mapper},
        "native_clone_parity_passed": True, "quality_certified": False,
        "source_model_loaded": False, "training_performed": False,
    }


__all__ = [
    "ARMS", "DiagnosticRuntime", "build_arm_pairs", "cache_fingerprint", "execute_diagnostic",
    "ids_sha256", "parameter_digest", "rotated_arms", "validate_runtime",
]
