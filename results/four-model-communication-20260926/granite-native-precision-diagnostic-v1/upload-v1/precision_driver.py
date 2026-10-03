"""Bounded H100 driver for matched Granite checkpoint-load precision evidence."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
import traceback
from typing import Any


FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
DOMAINS = ("historical_fp16_load_fp32_execution", "bf16_load_fp32_execution")
REPEAT_ORDERS = (DOMAINS, tuple(reversed(DOMAINS)))
CONSTANT_LAYERS = [20, 23, 24, 26, 27, 29]
HISTORICAL_NORMALIZED_MANIFEST = (
    "cb28c70e5259b1d90172527e2f045e90134722fe21a8b112b34fd3fcb6fd7954"
)
FIT_CASE_IDS_SHA256 = "529f219f386191a3e9e0a0fa035b6e873b622da354349069f4cb27aa98efea83"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def check_binding(record: Any) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("file binding fields changed")
    path = Path(record["path"])
    if (
        not path.is_absolute()
        or path.is_symlink()
        or not path.is_file()
        or type(record["bytes"]) is not int
        or path.stat().st_size != record["bytes"]
        or digest(path) != record["sha256"]
    ):
        raise ValueError(f"bound file changed: {path}")
    return path


def validate_protocol(
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    required = {
        "schema",
        "seed",
        "worker",
        "output",
        "gpu_uuid",
        "protected_pid",
        "lock",
        "minimum_free_bytes",
        "allocator_limit_bytes",
        "process_ceiling_bytes",
        "queue_timeout_seconds",
        "runtime_timeout_seconds",
        "code",
        "data",
        "plan",
        "model",
        *FLAGS,
    }
    if (
        set(protocol) != required
        or protocol["schema"] != "granite-native-precision-diagnostic-protocol/v1"
        or protocol["seed"] != 2026100118
        or protocol["worker"] != "h100"
        or any(protocol[name] is not False for name in FLAGS)
    ):
        raise ValueError("protocol fields, seed, worker, or scope changed")
    if not isinstance(protocol["code"], dict) or set(protocol["code"]) != {
        "precision_driver.py",
        "precision_metrics.py",
        "roster_runtime.py",
        "mesh_rendering.py",
        "mesh_architectures.py",
        "transfer_runtime.py",
        "continuation_scoring.py",
    }:
        raise ValueError("code inventory changed")
    if (
        not isinstance(protocol["output"], str)
        or not Path(protocol["output"]).is_absolute()
        or not isinstance(protocol["gpu_uuid"], str)
        or not protocol["gpu_uuid"]
        or isinstance(protocol["protected_pid"], bool)
        or not isinstance(protocol["protected_pid"], int)
        or protocol["protected_pid"] <= 0
        or not isinstance(protocol["lock"], dict)
        or set(protocol["lock"]) != {"path", "device", "inode"}
        or any(
            isinstance(protocol[name], bool)
            or not isinstance(protocol[name], int)
            or protocol[name] <= 0
            for name in (
                "minimum_free_bytes",
                "allocator_limit_bytes",
                "process_ceiling_bytes",
                "queue_timeout_seconds",
                "runtime_timeout_seconds",
            )
        )
        or protocol["allocator_limit_bytes"] > protocol["process_ceiling_bytes"]
    ):
        raise ValueError("runtime bounds changed")
    for binding in protocol["code"].values():
        check_binding(binding)
    if protocol["code"]["precision_driver.py"]["sha256"] != digest(Path(__file__)):
        raise ValueError("active driver differs from bound code")
    check_binding(protocol["plan"])
    payload = json.loads(check_binding(protocol["data"]).read_text())
    edge = payload["edges"]["phi3_to_granite"]
    if edge["target_model_spec"] != protocol["model"]:
        raise ValueError("target model binding changed")
    cases = [case for case in edge["cases"] if case["audit_split"] == "fit"]
    if (
        len(cases) != 32
        or len({case["case_id"] for case in cases}) != 32
        or canonical([case["case_id"] for case in cases]) != FIT_CASE_IDS_SHA256
        or any(
            case["raw_case"].get("study_split") != "training"
            or case["raw_case"].get("split") != "train"
            for case in cases
        )
        or {
            bucket: sum(c["prefix_bucket"] == bucket for c in cases)
            for bucket in ("approximately-256", "approximately-512")
        }
        != {"approximately-256": 16, "approximately-512": 16}
        or Counter(case["quartile"] for case in cases)
        != Counter({"q1": 8, "q2": 8, "q3": 8, "q4": 8})
    ):
        raise ValueError("frozen FIT case cohort changed")
    return edge, cases


def _verify_module_paths(protocol: dict[str, Any], modules: dict[str, Any]) -> None:
    for name, module in modules.items():
        filename = name + ".py"
        loaded = getattr(module, "__file__", None)
        if (
            loaded is None
            or Path(loaded).resolve()
            != check_binding(protocol["code"][filename]).resolve()
        ):
            raise ValueError(f"loaded module is not bound: {name}")


def validate_import_closure(protocol: dict[str, Any]) -> dict[str, Any]:
    names = (
        "mesh_architectures",
        "mesh_rendering",
        "roster_runtime",
        "transfer_runtime",
        "continuation_scoring",
        "precision_metrics",
        "transformers",
    )
    modules = {name: importlib.import_module(name) for name in names}
    _verify_module_paths(protocol, {name: modules[name] for name in names[:-1]})
    torch = importlib.import_module("torch")
    cuda_initialized = bool(torch.cuda.is_initialized())
    if cuda_initialized:
        raise RuntimeError("validate-only import closure initialized CUDA")
    return {"modules": list(modules), "cuda_initialized": cuda_initialized}


def normalized_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("finite") is not True:
        raise ValueError("model manifest is nonfinite")
    rows = [
        {key: value for key, value in row.items() if key != "device"}
        for row in manifest["tensors"]
    ]
    result = {
        "tensor_count": manifest["tensor_count"],
        "finite": manifest["finite"],
        "tensors": rows,
    }
    result["manifest_sha256"] = canonical(result)
    return result


def resources(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    uuid = protocol["gpu_uuid"]
    row = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(", ")
    )
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    owners = []
    for line in apps:
        gpu, pid, memory = [value.strip() for value in line.split(",")]
        if gpu == uuid:
            owners.append({"pid": int(pid), "mib": int(memory)})
    protected = protocol["protected_pid"]
    if any(row_["pid"] not in {protected, os.getpid()} for row_ in owners):
        raise RuntimeError("unrecognized GPU process")
    os.kill(protected, 0)
    own = sum(row_["mib"] * 1024**2 for row_ in owners if row_["pid"] == os.getpid())
    if (
        own > protocol["process_ceiling_bytes"]
        or shutil.disk_usage(output).free < 30 * 1024**3
    ):
        raise RuntimeError("resource bound exceeded")
    return {
        "gpu_uuid": uuid,
        "free_bytes": int(row[1]) * 1024**2,
        "own_bytes": own,
        "owners": owners,
        "disk_free_bytes": shutil.disk_usage(output).free,
    }


def _owned_gpu_bytes(gpu_uuid: str) -> int:
    lines = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).splitlines()
    own = 0
    for line in lines:
        gpu, pid, memory = [value.strip() for value in line.split(",")]
        if gpu == gpu_uuid and int(pid) == os.getpid():
            own += int(memory) * 1024**2
    return own


class ProcessMemoryMonitor:
    def __init__(
        self, protocol: dict[str, Any], output: Path, repeat: int, domain: str
    ):
        self.protocol, self.repeat, self.domain = protocol, repeat, domain
        self.path = output / f"repeat-{repeat}-{domain}-memory.jsonl"
        self.stop_event, self.violation = threading.Event(), threading.Event()
        self.error: str | None = None
        self.peak = 0
        self.samples = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            with self.path.open("x", buffering=1) as stream:
                while not self.stop_event.is_set():
                    value = _owned_gpu_bytes(self.protocol["gpu_uuid"])
                    self.peak = max(self.peak, value)
                    self.samples += 1
                    stream.write(
                        json.dumps(
                            {
                                "unix": time.time(),
                                "own_bytes": value,
                                "process_ceiling_bytes": self.protocol[
                                    "process_ceiling_bytes"
                                ],
                                **FLAGS,
                            },
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    stream.flush()
                    if value > self.protocol["process_ceiling_bytes"]:
                        self.violation.set()
                        os.kill(os.getpid(), signal.SIGUSR1)
                        break
                    self.stop_event.wait(0.5)
                os.fsync(stream.fileno())
        except BaseException as exc:
            self.error = repr(exc)
            self.violation.set()
            os.kill(os.getpid(), signal.SIGUSR1)

    def start(self) -> None:
        self.thread.start()

    def finish(self) -> dict[str, Any]:
        self.stop_event.set()
        self.thread.join(timeout=7)
        if self.thread.is_alive():
            self.error = "memory monitor did not stop"
            self.violation.set()
        return {
            "repeat": self.repeat,
            "domain": self.domain,
            "samples": self.samples,
            "peak_own_bytes": self.peak,
            "process_ceiling_bytes": self.protocol["process_ceiling_bytes"],
            "within_process_ceiling": not self.violation.is_set(),
            "error": self.error,
            **FLAGS,
        }


def acquire(protocol: dict[str, Any]) -> Any:
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
        raise ValueError("persistent lock identity changed")
    deadline = time.monotonic() + protocol["queue_timeout_seconds"]
    while True:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("GPU lock wait expired")
            time.sleep(30)


def _tensor_digest(value: Any, torch: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + tensor.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _loaded_precision_evidence(
    model: Any, load_dtype: Any, torch: Any
) -> dict[str, Any]:
    parameters = [value for value in model.parameters() if value.is_floating_point()]
    if not parameters or any(
        value.dtype != load_dtype or value.device.type != "cpu" for value in parameters
    ):
        raise ValueError(
            "checkpoint did not load wholly in the requested parameter dtype on CPU"
        )
    rows = []
    for layer_index in CONSTANT_LAYERS:
        layer = model.model.layers[layer_index]
        for channel in ("q", "k"):
            value = getattr(layer.self_attn, channel + "_proj").weight
            rows.append(
                {
                    "layer": layer_index,
                    "channel": channel,
                    "loaded_dtype": str(value.dtype),
                    "loaded_sha256": _tensor_digest(value, torch),
                    "loaded_nonzero": int(torch.count_nonzero(value).item()),
                }
            )
    return {
        "requested_load_dtype": str(load_dtype),
        "parameters": len(parameters),
        "implicated_coefficients": rows,
    }


def _complete_precision_evidence(
    model: Any, evidence: dict[str, Any], load_dtype: Any, torch: Any
) -> dict[str, Any]:
    completed = []
    for row in evidence["implicated_coefficients"]:
        layer = model.model.layers[row["layer"]]
        value = getattr(layer.self_attn, row["channel"] + "_proj").weight
        roundtrip = value.detach().to(dtype=load_dtype)
        digest_value = _tensor_digest(roundtrip, torch)
        completed.append(
            {
                **row,
                "fp32_execution_dtype": str(value.dtype),
                "fp32_nonzero": int(torch.count_nonzero(value).item()),
                "roundtrip_sha256": digest_value,
                "exact_load_value_preservation": digest_value == row["loaded_sha256"],
            }
        )
    if any(row["exact_load_value_preservation"] is not True for row in completed):
        raise ValueError("loaded coefficients changed during FP32 execution conversion")
    return {
        **evidence,
        "implicated_coefficients": completed,
        "all_implicated_values_preserved_exactly": True,
    }


def build_runtime(
    domain: str,
    model_spec: dict[str, Any],
    torch: Any,
    transformers: Any,
    rendering: Any,
    roster: Any,
) -> Any:
    if domain not in DOMAINS:
        raise ValueError("unknown precision domain")
    roster._verify_model_spec(model_spec)
    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    runtime.torch, runtime.rendering, runtime.spec = torch, rendering, model_spec
    runtime.alias, runtime.identity = "granite", model_spec["identity"]
    runtime.model_artifacts_sha256 = model_spec["artifact_manifest"]["manifest_sha256"]
    runtime.device = torch.device("cpu")
    runtime.tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_spec["path"],
        use_fast=True,
        trust_remote_code=False,
        local_files_only=True,
    )
    load_dtype = torch.float16 if domain == DOMAINS[0] else torch.bfloat16
    try:
        runtime.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_spec["path"],
            dtype=load_dtype,
            attn_implementation="eager",
            trust_remote_code=False,
            use_safetensors=True,
            local_files_only=True,
        )
        if runtime.model.config.model_type != "granite":
            raise ValueError("loaded architecture changed")
        runtime.load_precision_evidence = _loaded_precision_evidence(
            runtime.model, load_dtype, torch
        )
        runtime.model.to(
            device=torch.device("cuda:0"), dtype=torch.float32
        ).eval().requires_grad_(False)
        roster._validate_execution_domain(torch, runtime.model)
        runtime.load_precision_evidence = _complete_precision_evidence(
            runtime.model, runtime.load_precision_evidence, load_dtype, torch
        )
    except BaseException as exc:
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        roster._final_cleanup(torch, runtime if hasattr(runtime, "model") else None)
        raise exc.with_traceback(None)
    runtime.device = torch.device("cuda:0")
    runtime.maximum_prefix, runtime.maximum_total = 1536, 2048
    eos = runtime.model.generation_config.eos_token_id
    runtime.eos_ids = (
        {int(eos)} if isinstance(eos, int) else {int(value) for value in eos}
    )
    runtime.primary_eos_id = int(eos) if isinstance(eos, int) else int(eos[0])
    runtime.trace, runtime._native_prefix_length, runtime._forward_purpose = [], 0, None
    runtime.last_answer_evidence = None

    def trace_hook(
        _module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        ids = kwargs["input_ids"]
        cache = kwargs.get("past_key_values")
        runtime.trace.append(
            {
                "model_id": "granite",
                "process_id": os.getpid(),
                "model_artifacts_sha256": runtime.model_artifacts_sha256,
                "input_tokens": int(ids.shape[-1]),
                "input_ids_sha256": canonical(ids.detach().cpu().tolist()),
                "cache_present": cache is not None,
                "cache_seq_length": int(cache.get_seq_length())
                if cache is not None
                else 0,
                "prefix_tokens_forwarded": runtime._native_prefix_length,
                "used_native_prefix": bool(runtime._native_prefix_length),
                "generated_native_prefix": bool(runtime._native_prefix_length),
                **(
                    {"purpose": runtime._forward_purpose}
                    if runtime._forward_purpose
                    else {}
                ),
            }
        )

    runtime.model.register_forward_pre_hook(trace_hook, with_kwargs=True)
    return runtime


def projection_statistics(runtime: Any, metrics: Any) -> dict[str, Any]:
    result = {"q": [], "k": []}
    for index, layer in enumerate(runtime.model.model.layers):
        for name in ("q", "k"):
            row = metrics.tensor_energy(
                getattr(layer.self_attn, name + "_proj").weight, runtime.torch
            )
            result[name].append({"layer": index, **row})
    return result


def cache_statistics(
    cache: Any, runtime: Any, architectures: Any, metrics: Any
) -> dict[str, Any]:
    pairs = architectures.cache_pairs(cache)
    content = architectures.cache_to_content(cache, runtime.model)
    keys, values = content.chunk(2, dim=-1)
    raw = []
    for key, _value in pairs:
        raw.append(key[0].transpose(0, 1).reshape(key.shape[2], -1).float())
    return {
        "rotated_key": [
            metrics.tensor_energy(row, runtime.torch, gram=True) for row in raw
        ],
        "derotated_key": [
            metrics.tensor_energy(row, runtime.torch, gram=True) for row in keys
        ],
        "value": [
            metrics.tensor_energy(row, runtime.torch, gram=True) for row in values
        ],
    }


def prefix_with_activation_statistics(
    runtime: Any, rendered: dict[str, Any], transfer: Any, metrics: Any
) -> tuple[Any, dict[str, Any]]:
    rows: dict[str, list[dict[str, Any] | None]] = {
        "q": [None] * len(runtime.model.model.layers),
        "k": [None] * len(runtime.model.model.layers),
    }
    handles = []
    for index, layer in enumerate(runtime.model.model.layers):
        for name in ("q", "k"):

            def hook(
                _module: Any,
                _inputs: tuple[Any, ...],
                output: Any,
                *,
                layer_index: int = index,
                channel: str = name,
            ) -> None:
                tensor = output[0] if isinstance(output, tuple) else output
                rows[channel][layer_index] = {
                    "layer": layer_index,
                    **metrics.tensor_energy(tensor, runtime.torch),
                }

            handles.append(
                getattr(layer.self_attn, name + "_proj").register_forward_hook(hook)
            )
    try:
        cache = transfer.prefix_cache(runtime, rendered, "precision-native-prefix")
    finally:
        for handle in handles:
            handle.remove()
    if any(row is None for channel in rows.values() for row in channel):
        raise ValueError("prefix activation hook inventory incomplete")
    return cache, {
        name: [row for row in channel if row is not None]
        for name, channel in rows.items()
    }


def greedy_natural(
    runtime: Any, rendered: dict[str, Any], torch: Any, metrics: Any
) -> dict[str, Any]:
    initial = list(rendered["prefix_ids"]) + [rendered["continuation_ids"][0]]
    runtime.trace.clear()
    runtime._native_prefix_length = len(rendered["prefix_ids"])
    runtime._forward_purpose = "precision-native-greedy"
    tokens: list[int] = []
    terminated = False
    try:
        with torch.no_grad():
            output = runtime.model(
                input_ids=runtime.ids(initial), use_cache=True, logits_to_keep=1
            )
            first = output.logits[:, -1:].detach().float()
            top_scores, top_ids = torch.topk(first[:, -1], k=5, dim=-1)
            runtime._native_prefix_length = 0
            for index in range(8):
                token = output.logits[:, -1].argmax(-1)
                value = int(token.item())
                if value in runtime.eos_ids:
                    terminated = True
                    break
                tokens.append(value)
                if index == 7:
                    break
                output = runtime.model(
                    input_ids=token[:, None],
                    past_key_values=output.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
    finally:
        runtime._native_prefix_length, runtime._forward_purpose = 0, None
    expected_forwards = len(tokens) + 1 if terminated else len(tokens)
    if len(runtime.trace) != expected_forwards or (not terminated and len(tokens) != 8):
        raise ValueError("greedy forward inventory changed")
    first_trace = runtime.trace[0]
    if (
        first_trace.get("purpose") != "precision-native-greedy"
        or first_trace.get("input_tokens") != len(initial)
        or first_trace.get("input_ids_sha256") != canonical([initial])
        or first_trace.get("cache_present") is not False
        or first_trace.get("prefix_tokens_forwarded") != len(rendered["prefix_ids"])
    ):
        raise ValueError("greedy initial trace changed")
    for index, row in enumerate(runtime.trace[1:]):
        if (
            row.get("purpose") != "precision-native-greedy"
            or row.get("input_tokens") != 1
            or row.get("input_ids_sha256") != canonical([[tokens[index]]])
            or row.get("cache_present") is not True
            or row.get("cache_seq_length", 0) <= 0
            or row.get("prefix_tokens_forwarded") != 0
        ):
            raise ValueError("greedy cached trace changed")
    return {
        "tokens": tokens,
        "terminated": terminated,
        "decoded_response": runtime.tokenizer.decode(tokens, skip_special_tokens=True),
        "first_logits_sha256": metrics.tensor_sha256(first, torch),
        "first_top5_ids": [int(value) for value in top_ids[0].cpu().tolist()],
        "first_top5_scores": [float(value) for value in top_scores[0].cpu().tolist()],
        "trace": runtime.trace.copy(),
        "accepted_eos_ids": sorted(runtime.eos_ids),
        "stop_token_limitation": (
            "The accepted stop token is omitted from tokens; termination is recorded separately."
        ),
    }


def _measure_loaded(
    domain: str,
    repeat: int,
    cases: list[dict[str, Any]],
    runtime: Any,
    torch: Any,
    roster: Any,
    transfer: Any,
    scoring: Any,
    architectures: Any,
    rendering: Any,
    metrics: Any,
) -> tuple[dict[str, Any], list[Any]]:
    before = roster.parameter_manifest(torch, runtime.model)
    normalized = normalized_manifest(before)
    if (
        domain == DOMAINS[0]
        and normalized["manifest_sha256"] != HISTORICAL_NORMALIZED_MANIFEST
    ):
        raise ValueError("historical loaded-state manifest changed")
    coefficients = projection_statistics(runtime, metrics)
    zero_q = [row["layer"] for row in coefficients["q"] if row["nonzero"] == 0]
    zero_k = [row["layer"] for row in coefficients["k"] if row["nonzero"] == 0]
    if domain == DOMAINS[0] and (
        zero_q != CONSTANT_LAYERS or zero_k != CONSTANT_LAYERS
    ):
        raise ValueError("historical exact-zero projection inventory changed")
    if domain == DOMAINS[1] and (
        any(layer in zero_q for layer in CONSTANT_LAYERS)
        or any(layer in zero_k for layer in CONSTANT_LAYERS)
    ):
        raise ValueError(
            "BF16-loaded tiny coefficients did not survive FP32 execution conversion"
        )
    rows, logits_cpu = [], []
    for case in cases:
        rendered = rendering.render_natural(runtime.tokenizer, case["raw_case"])
        for field in ("prefix_ids", "continuation_ids", "prefix_sha256", "geometry"):
            if rendered[field] != case["target_render"][field]:
                raise ValueError("frozen render changed")
        cache, activations = prefix_with_activation_statistics(
            runtime, rendered, transfer, metrics
        )
        prefix_proof = scoring.validate_prefill(
            runtime.trace,
            rendered["prefix_ids"],
            model_id="granite",
            purpose="precision-native-prefix",
        )
        cache_stats = cache_statistics(cache, runtime, architectures, metrics)
        del cache
        logits = transfer.continuation_logits(
            runtime, rendered, purpose="precision-native-full"
        )
        execution = scoring.validate_execution(
            runtime.trace,
            len(rendered["prefix_ids"]),
            rendered["continuation_ids"],
            execution_kind="native_full",
            prefix_ids=rendered["prefix_ids"],
            model_id="granite",
            purpose="precision-native-full",
        )
        summary = metrics.summarize_logits(logits, execution["target_ids"], torch)
        logits_cpu.append(logits.detach().cpu())
        greedy = greedy_natural(runtime, rendered, torch, metrics)
        rows.append(
            {
                "case_id": case["case_id"],
                "article_sha256": case["article_sha256"],
                "prefix_bucket": case["prefix_bucket"],
                "prefix_proof": prefix_proof,
                "execution_proof": execution,
                "logits": summary,
                "greedy": greedy,
                "activation_statistics": activations,
                "cache_statistics": cache_stats,
                **FLAGS,
            }
        )
        del logits
    after = roster.parameter_manifest(torch, runtime.model)
    if before != after:
        raise ValueError("frozen model changed")
    zero_inventory = {
        "q_coefficient_layers": zero_q,
        "k_coefficient_layers": zero_k,
        "q_activation_layers_by_case": {
            row["case_id"]: [
                value["layer"]
                for value in row["activation_statistics"]["q"]
                if value["nonzero"] == 0
            ]
            for row in rows
        },
        "raw_key_layers_by_case": {
            row["case_id"]: [
                index
                for index, value in enumerate(row["cache_statistics"]["rotated_key"])
                if value["centered_energy"] == 0
            ]
            for row in rows
        },
        "derotated_key_layers_by_case": {
            row["case_id"]: [
                index
                for index, value in enumerate(row["cache_statistics"]["derotated_key"])
                if value["centered_energy"] == 0
            ]
            for row in rows
        },
    }
    return (
        {
            "domain": domain,
            "repeat": repeat,
            "model_manifest": before,
            "normalized_model_manifest_sha256": normalized["manifest_sha256"],
            "projection_statistics": coefficients,
            "load_precision_evidence": runtime.load_precision_evidence,
            "zero_inventory": zero_inventory,
            "rows": rows,
            **FLAGS,
        },
        logits_cpu,
    )


def measure_domain(
    domain: str,
    repeat: int,
    protocol: dict[str, Any],
    cases: list[dict[str, Any]],
    output: Path,
    torch: Any,
    transformers: Any,
    rendering: Any,
    roster: Any,
    transfer: Any,
    scoring: Any,
    architectures: Any,
    metrics: Any,
) -> tuple[dict[str, Any], list[Any]]:
    runtime = None
    monitor = ProcessMemoryMonitor(protocol, output, repeat, domain)
    monitor.start()
    primary: BaseException | None = None
    result: tuple[dict[str, Any], list[Any]] | None = None

    def remember(exc: BaseException) -> None:
        nonlocal primary
        if primary is None:
            primary = exc
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)

    memory: dict[str, Any] = {
        "repeat": repeat,
        "domain": domain,
        "samples": 0,
        "peak_own_bytes": 0,
        "process_ceiling_bytes": protocol["process_ceiling_bytes"],
        "within_process_ceiling": False,
        "error": "monitor finish did not complete",
        **FLAGS,
    }
    cleanup_error: BaseException | None = None
    cleanup: dict[str, Any] = {
        "allocated_bytes": -1,
        "reserved_bytes": -1,
        "strict_zero": False,
    }
    try:
        runtime = build_runtime(
            domain, protocol["model"], torch, transformers, rendering, roster
        )
        result = _measure_loaded(
            domain,
            repeat,
            cases,
            runtime,
            torch,
            roster,
            transfer,
            scoring,
            architectures,
            rendering,
            metrics,
        )
    except BaseException as exc:
        remember(exc)
    finally:
        old_mask: Any = None
        try:
            old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
        except BaseException as exc:
            remember(exc)
        try:
            try:
                memory = monitor.finish()
            except BaseException as exc:
                remember(exc)
                memory["error"] = repr(exc)
            try:
                cleanup = roster._final_cleanup(torch, runtime)
            except BaseException as exc:
                cleanup_error = exc
                remember(exc)
            finally:
                try:
                    write_new(
                        output / f"repeat-{repeat}-{domain}-cleanup.json",
                        {
                            "repeat": repeat,
                            "domain": domain,
                            **cleanup,
                            "cleanup_error": repr(cleanup_error)
                            if cleanup_error
                            else None,
                            **FLAGS,
                        },
                    )
                except BaseException as exc:
                    remember(exc)
        finally:
            if old_mask is not None:
                try:
                    if signal.SIGUSR1 in signal.sigpending():
                        signal.sigwait({signal.SIGUSR1})
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                except BaseException as exc:
                    remember(exc)
    try:
        write_new(output / f"repeat-{repeat}-{domain}-memory-summary.json", memory)
    except BaseException as exc:
        remember(exc)
    if primary is not None:
        raise primary.with_traceback(None)
    if not cleanup["strict_zero"]:
        raise RuntimeError("domain cleanup was not strict-zero")
    if memory["within_process_ceiling"] is not True:
        raise RuntimeError("domain process memory ceiling monitoring failed")
    if result is None:
        raise RuntimeError("domain result was not produced")
    result[0]["cleanup"] = cleanup
    return result


def execute(
    protocol: dict[str, Any],
    cases: list[dict[str, Any]],
    output: Path,
    protocol_sha256: str,
) -> None:
    import torch
    import transformers  # pyright: ignore[reportMissingImports]
    import continuation_scoring as scoring  # pyright: ignore[reportMissingImports]
    import mesh_architectures as architectures  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import precision_metrics as metrics
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import transfer_runtime as transfer  # pyright: ignore[reportMissingImports]

    _verify_module_paths(
        protocol,
        {
            "continuation_scoring": scoring,
            "mesh_architectures": architectures,
            "mesh_rendering": rendering,
            "precision_metrics": metrics,
            "roster_runtime": roster,
            "transfer_runtime": transfer,
        },
    )

    torch.set_num_threads(8)
    torch.manual_seed(protocol["seed"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["allocator_limit_bytes"] / total
    )
    write_new(
        output / "runtime-controls.json",
        {
            "torch_threads": 8,
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "fp16_reduced_precision_reduction": bool(
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            ),
            "fp16_accumulation": bool(
                torch.backends.cuda.matmul.allow_fp16_accumulation
            ),
            "execution_dtype": "torch.float32",
            "attention": "eager",
            "seed": protocol["seed"],
            "protocol_sha256": protocol_sha256,
            **FLAGS,
        },
    )
    repeat_results = []
    reference: dict[str, dict[str, Any]] = {}
    all_deltas = []
    for repeat, order in enumerate(REPEAT_ORDERS, start=1):
        measured: dict[str, tuple[dict[str, Any], list[Any]]] = {}
        for domain in order:
            measured[domain] = measure_domain(
                domain,
                repeat,
                protocol,
                cases,
                output,
                torch,
                transformers,
                rendering,
                roster,
                transfer,
                scoring,
                architectures,
                metrics,
            )
        historical, historical_logits = measured[DOMAINS[0]]
        bf16, bf16_logits = measured[DOMAINS[1]]
        comparisons = []
        for index, case in enumerate(cases):
            row = metrics.compare_logits(
                historical_logits[index],
                bf16_logits[index],
                historical["rows"][index]["execution_proof"]["target_ids"],
                torch,
            )
            comparisons.append({"case_id": case["case_id"], **row})
        del historical_logits, bf16_logits
        for domain, result in ((DOMAINS[0], historical), (DOMAINS[1], bf16)):
            repeat_identity = {
                "manifest": result["normalized_model_manifest_sha256"],
                "logits": [row["logits"]["logits_sha256"] for row in result["rows"]],
                "greedy": [
                    (
                        row["greedy"]["tokens"],
                        row["greedy"]["terminated"],
                        row["greedy"]["first_logits_sha256"],
                    )
                    for row in result["rows"]
                ],
                "projections": result["projection_statistics"],
                "load_precision_evidence": result["load_precision_evidence"],
                "numerical_evidence": [
                    canonical(
                        {
                            "activation": row["activation_statistics"],
                            "cache": row["cache_statistics"],
                        }
                    )
                    for row in result["rows"]
                ],
            }
            if domain in reference and reference[domain] != repeat_identity:
                raise ValueError("within-domain repeat changed")
            reference[domain] = repeat_identity
        write_new(
            output / f"repeat-{repeat}.json",
            {
                "repeat": repeat,
                "order": list(order),
                "protocol_sha256": protocol_sha256,
                "domains": {DOMAINS[0]: historical, DOMAINS[1]: bf16},
                "comparisons": comparisons,
                **FLAGS,
            },
        )
        repeat_results.append(
            {
                "repeat": repeat,
                "comparison_sha256": digest(output / f"repeat-{repeat}.json"),
            }
        )
        if repeat == 1:
            all_deltas = [row["bf16_minus_historical_nll"] for row in comparisons]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    bootstrap = metrics.paired_bootstrap(all_deltas, seed=protocol["seed"])
    first = json.loads((output / "repeat-1.json").read_text())
    by_bucket = {}
    for offset, bucket in enumerate(
        ("approximately-256", "approximately-512"), start=1
    ):
        deltas = [
            row["bf16_minus_historical_nll"]
            for row, case in zip(first["comparisons"], cases, strict=True)
            if case["prefix_bucket"] == bucket
        ]
        by_bucket[bucket] = {
            **metrics.paired_bootstrap(deltas, seed=protocol["seed"] + offset),
            "case_values": deltas,
        }
    token_changed = any(
        not all(row["argmax_agreement"]) for row in first["comparisons"]
    )
    teacher_disagreement_cases = sum(
        not all(row["argmax_agreement"]) for row in first["comparisons"]
    )
    greedy_disagreement_cases = 0
    for case_index in range(32):
        left = first["domains"][DOMAINS[0]]["rows"][case_index]["greedy"]
        right = first["domains"][DOMAINS[1]]["rows"][case_index]["greedy"]
        differs = (left["tokens"], left["terminated"]) != (
            right["tokens"],
            right["terminated"],
        )
        greedy_disagreement_cases += int(differs)
        token_changed = token_changed or differs
    target_matches = {
        domain: sum(
            row["logits"]["target_match_count"]
            for row in first["domains"][domain]["rows"]
        )
        for domain in DOMAINS
    }
    nll_tolerance_cases = sum(abs(value) <= 1e-4 for value in all_deltas)
    result = {
        "schema": "granite-native-precision-diagnostic-result/v1",
        "protocol_sha256": protocol_sha256,
        "cases": 32,
        "domains": list(DOMAINS),
        "repeats": repeat_results,
        "paired_nll": {
            **bootstrap,
            "case_values": all_deltas,
            "by_prefix_bucket": by_bucket,
        },
        "behavior_counts": {
            "teacher_target_matches": target_matches,
            "teacher_argmax_disagreement_cases": teacher_disagreement_cases,
            "greedy_disagreement_cases": greedy_disagreement_cases,
            "nll_delta_within_1e-4_cases": nll_tolerance_cases,
        },
        "token_behavior_classification": (
            "NATIVE_TOKEN_BEHAVIOR_CHANGED_ON_FROZEN_TRAIN_DIAGNOSTIC"
            if token_changed
            else "NO_NATIVE_TOKEN_BEHAVIOR_CHANGE_OBSERVED_ON_FROZEN_TRAIN_DIAGNOSTIC"
        ),
        "nll_classification": (
            "PAIRED_NLL_SHIFT_DETECTED_ON_FROZEN_TRAIN_DIAGNOSTIC"
            if bootstrap["excludes_zero"]
            else "PAIRED_NLL_SHIFT_NOT_RESOLVED_ON_FROZEN_TRAIN_DIAGNOSTIC"
        ),
        "adapter_used": False,
        "training_performed": False,
        "checkpoint_written": False,
        "execution_domains_separate": True,
        **FLAGS,
    }
    write_new(output / "result.json", result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if digest(args.protocol) != args.sha256:
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(args.protocol.read_text())
    _edge, cases = validate_protocol(protocol)
    if args.validate_only:
        closure = validate_import_closure(protocol)
        print(
            json.dumps(
                {
                    "validated": True,
                    "cases": len(cases),
                    "domains": list(DOMAINS),
                    "import_closure": closure,
                }
            )
        )
        return
    output = Path(protocol["output"])
    output.mkdir(parents=True, exist_ok=False)
    write_new(
        output / "RUN.json",
        {
            "pid": os.getpid(),
            "unix": time.time(),
            "protocol_sha256": args.sha256,
            **FLAGS,
        },
    )
    lock = None
    previous_alarm = signal.getsignal(signal.SIGALRM)
    previous_usr1 = signal.getsignal(signal.SIGUSR1)
    try:
        lock = acquire(protocol)
        admission = resources(protocol, output)
        if admission["free_bytes"] < protocol["minimum_free_bytes"]:
            raise RuntimeError("insufficient GPU memory")
        write_new(output / "admission.json", {**admission, **FLAGS})
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": protocol["gpu_uuid"],
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "USE_TF": "0",
                "USE_FLAX": "0",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        signal.signal(
            signal.SIGALRM,
            lambda _s, _f: (_ for _ in ()).throw(TimeoutError("runtime exhausted")),
        )
        signal.signal(
            signal.SIGUSR1,
            lambda _s, _f: (_ for _ in ()).throw(
                RuntimeError("owned GPU process memory monitoring failed")
            ),
        )
        signal.alarm(protocol["runtime_timeout_seconds"])
        execute(protocol, cases, output, args.sha256)
        signal.alarm(0)
        write_new(
            output / "DONE.json",
            {
                "unix": time.time(),
                "result_sha256": digest(output / "result.json"),
                "protocol_sha256": args.sha256,
                **FLAGS,
            },
        )
    except BaseException as exc:
        write_new(
            output / "FAILED.json",
            {
                "unix": time.time(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                **FLAGS,
            },
        )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_alarm)
        signal.signal(signal.SIGUSR1, previous_usr1)
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
