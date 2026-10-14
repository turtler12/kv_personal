#!/usr/bin/env python3
"""Lease-gated tiny random GPU integration check; never a 72B/64K capacity proof.

The CLI is original-A100-host only.  Its pure comparison helpers are also used
by local CPU tests.  No checkpoint, tokenizer download, or campaign data is read.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import sys
import time
from typing import Any, Iterator, Mapping
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = Path("/home/ubuntu/cross-family-long-context-training-20261009")
for candidate in (HERE.parents[1] / "research", ROOT / "research"):
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from accelerate import dispatch_model  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from router.research.real_kv_transfer import (  # noqa: E402 # pyright: ignore[reportMissingImports]
    cross_family_alignment_fast as alignment_module,
    cross_family_multigpu as cache_module,
    cross_family_prefill as mapper_module,
    cross_family_training as packer_module,
)
import long_context_runtime as runtime  # noqa: E402
import streamed_mapper  # noqa: E402

SCHEMA = "long-context-tiny-gpu-parity/v1"
MACHINE_SHA256 = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
SEED = 202610091
CONTEXT_TOKENS = (7, 9, 6, 8)
CHUNK_TOKENS = 3
OPTIMIZER = {"lr": 3.75e-6, "eps": 1e-6, "weight_decay": 0.001, "foreach": False}
RECEIVER_MAP = {
    "model.embed_tokens": 1, "model.rotary_emb": 1,
    "model.layers.0": 1, "model.layers.1": 7,
    "model.norm": 7, "lm_head": 7,
}
# Declared before any GPU outcome.  Relative L2 prevents elementwise absolute
# tolerance from hiding a missing or globally incorrect small gradient/update.
TOLERANCES = {
    "capture": {"rtol": 0.01, "atol": 0.0001, "relative_l2": 0.003},
    "cache": {"rtol": 0.01, "atol": 0.0005, "relative_l2": 0.005},
    "logits": {"rtol": 0.02, "atol": 0.002, "relative_l2": 0.005},
    "metrics": {"rtol": 0.003, "atol": 0.0002, "relative_l2": 0.003},
    "gradient": {"rtol": 0.03, "atol": 0.000002, "relative_l2": 0.02},
    "update": {"rtol": 0.03, "atol": 0.0000002, "relative_l2": 0.03},
}
LIMITATIONS = [
    "Random tiny models and short prefixes only; no 72B weights or private data.",
    "This checks CUDA sharding/autograd integration, not 64K capacity or model quality.",
    "BF16 numerical tolerance is explicit; bitwise equality is not claimed.",
    "Only GPUs 0, 1 and 7 compute; all eight root-held GPU leases remain required.",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    path.chmod(0o444)


def verify_lock(fd: int, path: Path) -> dict[str, int | str]:
    """Verify the inherited descriptor owns an exclusive lease on this inode."""
    if type(fd) is not int or fd < 0 or path.is_symlink():
        raise ValueError("invalid inherited lock descriptor/path")
    expected, actual = path.stat(), os.fstat(fd)
    if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError("inherited lock inode differs")
    # A fresh open must be blocked.  Merely flocking an unlocked inherited FD
    # would incorrectly turn an absent parent lease into a successful check.
    probe = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if (os.fstat(probe).st_dev, os.fstat(probe).st_ino) != (actual.st_dev, actual.st_ino):
            raise ValueError("lock path changed during verification")
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe, fcntl.LOCK_UN)
            raise ValueError("inherited lock was not held")
        # This fails if the lease belongs only to some other open descriptor.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(probe)
    return {"path": str(path), "fd": fd, "device": actual.st_dev, "inode": actual.st_ino}


def verify_leases(
    environment: Mapping[str, str], *, root: Path = ROOT, lock_directory: Path = Path("/tmp")
) -> dict[str, Any]:
    try:
        campaign_fd = int(environment["LONG_CONTEXT_CAMPAIGN_LOCK_FD"])
        gpu_fds = json.loads(environment["LONG_CONTEXT_GPU_LOCK_FDS_JSON"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("root-held inherited campaign and GPU leases are required") from exc
    if (not isinstance(gpu_fds, dict) or set(gpu_fds) != {str(i) for i in range(8)}
            or any(type(fd) is not int or fd < 0 for fd in gpu_fds.values())
            or len(set(gpu_fds.values()) | {campaign_fd}) != 9):
        raise ValueError("exactly eight distinct inherited GPU descriptors are required")
    return {
        "campaign": verify_lock(campaign_fd, root / "campaign.lock"),
        "gpus": {str(i): verify_lock(gpu_fds[str(i)], lock_directory / f"onetriangle-gpu-{i}.lock")
                 for i in range(8)},
    }


def validate_output(output: Path, *, root: Path = ROOT) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be a new directory with an existing parent")
    resolved = output.resolve()
    if resolved == root.resolve() or not resolved.is_relative_to(root.resolve()) or resolved != output:
        raise ValueError("output must be a canonical descendant of the campaign root")
    return output


def package_versions() -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate")}


def verify_versions(versions: Mapping[str, str]) -> None:
    if (not versions.get("torch", "").startswith("2.7.")
            or versions.get("transformers") != "4.57.3"
            or versions.get("accelerate") != "1.14.0"):
        raise ValueError("requires Torch 2.7.x, Transformers 4.57.3 and Accelerate 1.14.0")


def source_index() -> dict[str, dict[str, str]]:
    modules = (runtime, streamed_mapper, alignment_module, cache_module, mapper_module, packer_module)
    paths = [Path(__file__).resolve()]
    for module in modules:
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            raise ValueError("helper module must have a source-file origin")
        paths.append(Path(filename).resolve())
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("source basenames must be unique")
    return {path.name: {"path": str(path), "sha256": sha(path)} for path in paths}


def tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    header = json.dumps([str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
    return hashlib.sha256(header + value.view(torch.uint8).numpy().tobytes()).hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    index = {name: tensor_hash(tensor) for name, tensor in model.state_dict().items()}
    return hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()


def compare(left: torch.Tensor, right: torch.Tensor, kind: str) -> dict[str, Any]:
    """Fail on numerical drift and return compact, tensor-free error metrics."""
    if left.shape != right.shape:
        raise AssertionError(f"{kind} shape differs")
    a, b = left.detach().cpu().double(), right.detach().cpu().double()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise AssertionError(f"{kind} contains nonfinite values")
    tolerance = TOLERANCES[kind]
    error = a - b
    relative = float(torch.linalg.vector_norm(error) / torch.linalg.vector_norm(b).clamp_min(1e-30))
    torch.testing.assert_close(a, b, rtol=tolerance["rtol"], atol=tolerance["atol"])
    if relative > tolerance["relative_l2"]:
        raise AssertionError(f"{kind} relative L2 error {relative} exceeds {tolerance['relative_l2']}")
    return {"max_abs_error": float(error.abs().max()), "relative_l2_error": relative,
            "shape": list(a.shape), "tolerance": tolerance}


class SmokeTokenizer:
    """Deterministic tiny vocabulary for the actual production packer."""
    pad_token_id = 0

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("smoke packing requires no special tokens")
        vocabulary = {**{f"q{i}": 32 + i for i in range(8)},
                      **{f"ctx{i}": 48 + i for i in range(4)},
                      **{f"answer{i}": 16 + i for i in range(8)}}
        return [vocabulary[word] for word in text.split()]


def question_groups() -> list[list[runtime.QuestionBatch]]:
    groups = []
    for context in range(4):
        questions = []
        for index in range(8):
            answer = (index + context) % 8
            batch = packer_module.pack_teacher_forcing(
                SmokeTokenizer(), [{"suffix": f"q{index} ctx{context} ", "answer": f"answer{answer}"}],
                "cpu", 1,
            )
            gold = 16 + answer
            questions.append(runtime.QuestionBatch(**batch, gold_token=gold,
                negative_tokens=tuple(token for token in range(16, 24) if token != gold)))
        groups.append(questions)
    return groups


def tiny_models(*, cuda: bool) -> tuple[Any, Any]:
    torch.manual_seed(SEED)
    common: dict[str, Any] = dict(vocab_size=257, hidden_size=256, intermediate_size=512,
                  num_attention_heads=2, num_key_value_heads=1,
                  eos_token_id=1, pad_token_id=0, bos_token_id=2, tie_word_embeddings=False)
    source_config = LlamaConfig(**common, num_hidden_layers=3,
                               max_position_embeddings=131072, rope_theta=500000.0)
    target_config = Qwen2Config(**common, num_hidden_layers=2, max_position_embeddings=65536,
        rope_theta=1000000.0, use_sliding_window=False,
        rope_scaling={"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768})
    source_config._attn_implementation = target_config._attn_implementation = "sdpa"
    source: Any = LlamaForCausalLM(source_config)
    target: Any = Qwen2ForCausalLM(target_config)
    for model in (source, target):
        # Cast weights only: preserve the FP32 rotary buffers created by the
        # model, matching low-precision checkpoint loading rather than .half().
        for parameter in model.parameters():
            parameter.data = parameter.data.to(torch.bfloat16 if cuda else torch.float32)
        model.eval().requires_grad_(False)
    if cuda:
        source.to("cuda:0")
        device_map: dict[str, str | int | torch.device] = {key: value for key, value in RECEIVER_MAP.items()}
        target = dispatch_model(target, device_map=device_map,
                                skip_keys=["past_key_values"], force_hooks=True)
    return source, target


def fresh_mapper(device: torch.device) -> Any:
    torch.manual_seed(SEED + 1)
    mapper = mapper_module.CacheTranslator(3, 256, 2, 256, rank=64)
    with torch.no_grad():
        mapper.x_mean.normal_(std=0.01)
        mapper.x_scale.uniform_(0.8, 1.2)
        mapper.y_mean.normal_(std=0.01)
        mapper.y_scale.uniform_(0.8, 1.2)
        mapper.weight.normal_(std=0.015)
        mapper.bias.normal_(std=0.01)
        mapper.down.normal_(std=0.02)
        mapper.up.normal_(std=0.02)
    streamed_mapper.configure_residual_only(mapper)
    return mapper.to(device)


@contextmanager
def forbid_dense_alignment() -> Iterator[None]:
    with patch.object(alignment_module.SparseTokenAlignment, "to_dense",
                      side_effect=AssertionError("streamed source path densified alignment")):
        yield


@torch.no_grad()
def compare_captures(source: Any, target: Any) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, Any]]]:
    captures, reports = [], []
    for context, tokens in enumerate(CONTEXT_TOKENS):
        size = 3 * tokens
        source_offsets = [(i, min(i + 2, size)) for i in range(0, size, 2)]
        target_offsets = [(i, i + 3) for i in range(0, size, 3)]
        plan = alignment_module.token_overlap_plan(source_offsets, target_offsets, text_length=size)
        source_ids = torch.tensor([[3 + (i * 7 + context * 11) % 250 for i in range(len(source_offsets))]],
                                  device=cache_module._model_input_device(source))
        target_ids = torch.tensor([[3 + (i * 9 + context * 13) % 250 for i in range(tokens)]],
                                  device=cache_module._model_input_device(target))
        source_output = source(input_ids=source_ids, use_cache=True, logits_to_keep=1)
        native_source = cache_module._capture_content_to_device(
            source_output.past_key_values, source, source_ids.device)
        reference_source = torch.matmul(plan.to_dense().to(native_source.device), native_source).cpu().bfloat16()
        del source_output, native_source
        target_output = target(input_ids=target_ids, use_cache=True, logits_to_keep=1)
        reference_target = cache_module._capture_content_to_device(
            target_output.past_key_values, target, torch.device("cpu")).bfloat16()
        del target_output
        with forbid_dense_alignment():
            capture = runtime.capture_training_pair_cpu(source, target, source_ids, target_ids, plan,
                                                       token_chunk_size=CHUNK_TOKENS)
        for value in capture.values():
            if value.device.type != "cpu" or value.dtype != torch.bfloat16 or value.requires_grad:
                raise AssertionError("capture storage/detachment differs")
        reports.append({"context": context, "source_tokens": len(source_offsets), "target_tokens": tokens,
            "sparse_edges": plan.weight.numel(), "source": compare(capture["source"], reference_source, "capture"),
            "target": compare(capture["target"], reference_target, "capture"),
            "capture_sha256": {key: tensor_hash(value) for key, value in capture.items()},
            "source_sparse_no_dense_verified": True})
        captures.append(capture)
    return captures, reports


class RecordingAdamW(torch.optim.AdamW):
    """Record the clipped gradients that the actual AdamW step consumes."""
    recorded_gradients: list[torch.Tensor]

    def step(self, closure: Any = None) -> Any:
        parameters = [p for group in self.param_groups for p in group["params"]]
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all())
               or not bool((p.grad != 0).any()) for p in parameters):
            raise AssertionError("optimizer requires finite nonzero gradients for every residual parameter")
        self.recorded_gradients = [p.grad.detach().cpu().clone() for p in parameters]
        return super().step(closure)


def reference_update(mapper: Any, target: Any, captures: Any, groups: Any,
                     optimizer: RecordingAdamW) -> dict[str, float]:
    """Independent original full mapper/cache objective, including graph reuse."""
    optimizer.zero_grad(set_to_none=True)
    totals = {"ce": 0.0, "mse": 0.0, "hinge": 0.0}
    device = mapper.weight.device
    input_device = cache_module._model_input_device(target)
    for capture, questions in zip(captures, groups, strict=True):
        prediction = mapper(capture["source"].to(device=device, dtype=torch.float32))
        mse = ((prediction - capture["target"].to(device=device, dtype=torch.float32)) / mapper.y_scale).square().mean()
        totals["mse"] += 0.25 * float(mse.detach())
        for index, question in enumerate(questions):
            batch = {key: getattr(question, key).to(input_device) for key in ("input_ids", "attention_mask", "labels")}
            first = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
            cache = cache_module.build_cache_from_content(prediction, target, normalize_keys=False)
            mask = torch.cat((batch["attention_mask"].new_ones((1, prediction.shape[1])), batch["attention_mask"]), dim=-1)
            output = target(input_ids=batch["input_ids"], attention_mask=mask, past_key_values=cache,
                            use_cache=True, logits_to_keep=batch["input_ids"].shape[1] - first)
            logits = output.logits.float()
            labels = batch["labels"][:, first:].to(logits.device)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum") / 16
            signed = logits[0, 0, question.gold_token] - logits[0, 0, list(question.negative_tokens)].max()
            hinge = torch.relu(1.0 - signed) / 8
            loss = ce.to(device) + 0.1 * hinge.to(device)
            if index == 0:
                loss = loss + 0.05 * mse
            loss = 0.25 * loss
            if not bool(torch.isfinite(loss)):
                raise AssertionError("nonfinite reference objective")
            totals["ce"] += 0.25 * float(ce.detach())
            totals["hinge"] += 0.25 * float(hinge.detach())
            loss.backward(retain_graph=index + 1 < len(questions))
            del output, cache, logits, loss, ce, hinge, signed, labels, mask
        del prediction, mse
    norm = torch.nn.utils.clip_grad_norm_([mapper.down, mapper.up], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {**totals, "gradient_norm": float(norm), "loss": totals["ce"] + 0.05 * totals["mse"] + 0.1 * totals["hinge"]}


def placement(target: Any, *, require_cuda: bool) -> dict[str, Any]:
    modules = dict(target.named_modules())
    result = {}
    for name, expected in RECEIVER_MAP.items():
        module = modules[name]
        tensors = list(module.parameters()) + list(module.buffers())
        devices = sorted({str(tensor.device) for tensor in tensors})
        hook = getattr(module, "_hf_hook", None)
        hook_device = str(getattr(hook, "execution_device", None))
        if require_cuda:
            if devices != [f"cuda:{expected}"] or hook is None or hook_device not in (str(expected), f"cuda:{expected}"):
                raise AssertionError(f"sharded receiver module/hook placement differs: {name}")
            if bool(getattr(hook, "offload", False)):
                raise AssertionError("receiver offload is forbidden")
        result[name] = {"tensor_devices": devices, "hook": type(hook).__name__ if hook else None,
                        "hook_execution_device": hook_device, "hook_io_same_device": getattr(hook, "io_same_device", None)}
    return result


def run_checks(source: Any, target: Any, *, require_cuda: bool) -> dict[str, Any]:
    """Perform comparisons; tests pass CPU models, the admitted CLI passes GPUs."""
    device = torch.device("cuda:0" if require_cuda else "cpu")
    if any(p.requires_grad or p.grad is not None for model in (source, target) for p in model.parameters()):
        raise AssertionError("source/receiver must be frozen and gradient-free")
    for model, layers in ((source, 3), (target, 2)):
        if (model.config.num_hidden_layers, model.config.hidden_size,
                model.config.num_attention_heads, model.config.num_key_value_heads,
                model.config.vocab_size) != (layers, 256, 2, 1, 257):
            raise AssertionError("tiny model geometry differs")
        expected_dtype = torch.bfloat16 if require_cuda else torch.float32
        if any(p.dtype != expected_dtype for p in model.parameters()):
            raise AssertionError("tiny model weight precision differs")
    source_devices = sorted({str(t.device) for t in (*source.parameters(), *source.buffers())})
    if source_devices != ["cuda:0" if require_cuda else "cpu"]:
        raise AssertionError("tiny source must reside entirely on its declared device")
    before = {"source": state_hash(source), "target": state_hash(target)}
    devices_before = placement(target, require_cuda=require_cuda)
    head_devices: set[str] = set()
    returned_logits_devices: set[str] = set()

    def head_hook(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        head_devices.add(str(output.device))

    def output_hook(_module: Any, _inputs: Any, output: Any) -> None:
        returned_logits_devices.add(str(output.logits.device))

    handles = [target.lm_head.register_forward_hook(head_hook), target.register_forward_hook(output_hook)]
    try:
        captures, capture_reports = compare_captures(source, target)
        groups = question_groups()
        reference, streamed = fresh_mapper(device), fresh_mapper(device)
        initial = {name: value.detach().cpu().clone() for name, value in reference.state_dict().items()}
        if state_hash(reference) != state_hash(streamed):
            raise AssertionError("mapper initial states differ")
        with torch.no_grad():
            full_cache = cache_module.build_cache_from_content(reference(captures[0]["source"].to(device)), target)
            chunk_cache = runtime.build_mapped_cache_chunked(streamed, captures[0]["source"], target,
                                                           token_chunk_size=CHUNK_TOKENS)
            cache_checks = []
            for layer, ((fk, fv), (ck, cv)) in enumerate(zip(mapper_module.pairs(full_cache), mapper_module.pairs(chunk_cache), strict=True)):
                if require_cuda and (str(ck.device), str(cv.device)) != (f"cuda:{(1, 7)[layer]}",) * 2:
                    raise AssertionError("mapped cache layer is on the wrong device")
                cache_checks.append({"layer": layer, "device": str(ck.device),
                    "key": compare(ck, fk, "cache"), "value": compare(cv, fv, "cache")})
            inputs = groups[0][0].input_ids.to(cache_module._model_input_device(target))
            full_logits = target(input_ids=inputs, past_key_values=full_cache, use_cache=True, logits_to_keep=2).logits
            chunk_logits = target(input_ids=inputs, past_key_values=chunk_cache, use_cache=True, logits_to_keep=2).logits
            logit_check = compare(chunk_logits, full_logits, "logits")
            del full_cache, chunk_cache, full_logits, chunk_logits
        reference_optimizer = RecordingAdamW([reference.down, reference.up], **OPTIMIZER)
        streamed_optimizer = RecordingAdamW([streamed.down, streamed.up], **OPTIMIZER)
        reference_metrics = reference_update(reference, target, captures, groups, reference_optimizer)
        streamed_result = runtime.streamed_four_context_update(streamed, target, captures, groups,
            streamed_optimizer, token_chunk_size=CHUNK_TOKENS, use_checkpoint=True)
        actual_metrics = asdict(streamed_result)
        metric_checks = {key: compare(torch.tensor(actual_metrics[key], dtype=torch.float64),
                                      torch.tensor(value, dtype=torch.float64), "metrics")
                         for key, value in reference_metrics.items()}
        gradient_checks, update_checks = {}, {}
        for index, name in enumerate(("down", "up")):
            gradient_checks[name] = compare(streamed_optimizer.recorded_gradients[index], reference_optimizer.recorded_gradients[index], "gradient")
            delta = getattr(streamed, name).detach().cpu() - initial[name]
            reference_delta = getattr(reference, name).detach().cpu() - initial[name]
            if not bool((reference_delta != 0).any()) or not bool((delta != 0).any()):
                raise AssertionError("residual optimizer update was empty")
            update_checks[name] = compare(delta, reference_delta, "update")
        for mapper in (reference, streamed):
            for name, tensor in mapper.state_dict().items():
                if name not in {"down", "up"} and not torch.equal(tensor.cpu(), initial[name]):
                    raise AssertionError("frozen mapper state changed")
            if any(p.grad is not None for p in mapper.parameters() if not p.requires_grad):
                raise AssertionError("frozen mapper parameter accumulated gradient")
        if (streamed_result.contexts, streamed_result.questions, streamed_result.supervised_tokens) != (4, 32, 64):
            raise AssertionError("four-context supervision geometry differs")
        after = {"source": state_hash(source), "target": state_hash(target)}
        if after != before or any(p.grad is not None for model in (source, target) for p in model.parameters()):
            raise AssertionError("frozen model state or gradients changed")
        if placement(target, require_cuda=require_cuda) != devices_before:
            raise AssertionError("receiver placement/hooks changed")
        if require_cuda and (head_devices != {"cuda:7"} or returned_logits_devices != {"cuda:1"}):
            raise AssertionError("actual Accelerate head/returned-logits devices differ")
        return {"validation_passed": True, "tiny_integration_only": True,
            "cuda_sharding_verified": require_cuda, "capacity_64k_verified": False,
            "contexts": 4, "questions": 32, "supervised_tokens": 64,
            "prefix_tokens": list(CONTEXT_TOKENS), "source_layers": 3, "target_layers": 2,
            "head_dim": 128, "vocab_size": 257, "model_weight_dtype": str(next(target.parameters()).dtype),
            "source_tensor_devices": source_devices,
            "rotary_buffer_dtype": str(target.model.rotary_emb.inv_freq.dtype),
            "receiver_config": {"rope_scaling": target.config.rope_scaling,
                                "max_position_embeddings": target.config.max_position_embeddings},
            "receiver_modules": devices_before, "lm_head_output_devices": sorted(head_devices),
            "returned_logits_devices": sorted(returned_logits_devices), "capture_checks": capture_reports,
            "cache_checks": cache_checks, "suffix_logits_check": logit_check,
            "reference_metrics": reference_metrics, "streamed_metrics": actual_metrics,
            "metric_checks": metric_checks, "clipped_gradient_checks": gradient_checks,
            "adamw_delta_checks": update_checks, "optimizer": OPTIMIZER, "gradient_clip": 1.0,
            "frozen_models_sha256_before": before, "frozen_models_sha256_after": after,
            "frozen_model_gradients_absent": True, "frozen_mapper_state_unchanged": True,
            "mapper_initial_sha256": hashlib.sha256(json.dumps({k: tensor_hash(v) for k, v in initial.items()}, sort_keys=True).encode()).hexdigest(),
            "mapper_after_sha256": {"reference": state_hash(reference), "streamed": state_hash(streamed)},
            "limitations": LIMITATIONS}
    finally:
        for handle in handles:
            handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha(Path("/etc/machine-id")) != MACHINE_SHA256:
        raise ValueError("original A100 host machine identity differs")
    leases = verify_leases(os.environ)
    output = validate_output(args.output)
    versions = package_versions()
    verify_versions(versions)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("CUDA device numbering must preserve physical GPUs 0..7")
    sources = source_index()
    if any(not Path(item["path"]).is_relative_to(ROOT) for item in sources.values()):
        raise ValueError("smoke/helper source must originate inside the campaign root")
    if torch.cuda.is_initialized():
        raise ValueError("CUDA was initialized before GPU admission")
    output.mkdir(exist_ok=False)
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "pid": os.getpid(), "seed": SEED, "machine_sha256": MACHINE_SHA256,
        "leases": leases, "source_sha256": sources, "runtime": versions, "limitations": LIMITATIONS}
    write_new(output / "RESERVED.json", reservation)
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
            raise ValueError("exactly eight visible CUDA GPUs are required")
        for index in range(8):
            if "A100" not in torch.cuda.get_device_name(index):
                raise ValueError("expected the admitted A100 hardware")
            torch.cuda.reset_peak_memory_stats(index)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        source, target = tiny_models(cuda=True)
        result = run_checks(source, target, require_cuda=True)
        for index in range(8):
            torch.cuda.synchronize(index)
        peaks = {str(i): {"allocated_bytes": torch.cuda.max_memory_allocated(i),
                          "reserved_bytes": torch.cuda.max_memory_reserved(i)} for i in range(8)}
        if source_index() != sources or verify_leases(os.environ) != leases:
            raise ValueError("source bytes or inherited leases changed during smoke")
        result.update(schema_version=SCHEMA, status="passed", seed=SEED, source_sha256=sources,
            runtime=versions, cuda_peak_memory=peaks, reservation_sha256=sha(output / "RESERVED.json"),
            no_public_checkpoint_loaded=True, no_private_input_read=True, tolerance_policy=TOLERANCES,
            finished=time.time())
        write_new(output / "RESULT.json", result)
        write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": "complete",
            "validation_passed": True, "result_sha256": sha(output / "RESULT.json"),
            "reservation_sha256": sha(output / "RESERVED.json"), "source_sha256": sources,
            "finished": time.time(), "tiny_integration_only": True, "capacity_64k_verified": False})
    except BaseException as exc:
        write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed",
            "error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "reservation_sha256": sha(output / "RESERVED.json"), "finished": time.time()})
        raise


if __name__ == "__main__":
    main()
