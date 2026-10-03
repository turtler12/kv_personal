#!/usr/bin/env python3
"""Dependency-light CPU smoke test for the reviewed cache-gradient audit."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any


RUNTIME_SHA256 = "e50481ddd0702995a0bf83d17c7152ba2c8d89ddd443e1f097a2112c7ac3761d"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_runtime(path: Path) -> ModuleType:
    if not path.is_file() or _sha256(path) != RUNTIME_SHA256:
        raise RuntimeError("pilot_runtime_v2.py differs from the reviewed binding")
    spec = importlib.util.spec_from_file_location("remote_gradient_pilot_runtime_v2", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load pilot_runtime_v2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _audit() -> dict[str, Any]:
    return {
        "forward_calls": 0,
        "cached_gradient_calls": 0,
        "cache_connected_tensors": 0,
        "cache_total_tensors": 0,
        "cached_evaluation_calls": 0,
        "uncached_calls": 0,
        "teacher_training_calls": 0,
        "mapped_training_calls": 0,
        "mapped_evaluation_calls": 0,
        "native_evaluation_calls": 0,
        "maximum_cache_tokens": 0,
        "samples": [],
    }


def _exercise(runtime: ModuleType, torch: Any) -> dict[str, Any]:
    class Cache:
        def __init__(self, pairs: tuple[tuple[Any, Any], ...]) -> None:
            self.pairs = pairs

        def to_legacy_cache(self) -> tuple[tuple[Any, Any], ...]:
            return self.pairs

    class Receiver(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, input_ids: Any, past_key_values: Cache | None = None) -> Any:
            value = self.weight.sum()
            if past_key_values is not None:
                value = value + sum(
                    tensor.mean() for pair in past_key_values.pairs for tensor in pair
                )
            logits = value.expand(input_ids.shape[0], input_ids.shape[1], 4)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    def connected_pairs() -> tuple[tuple[Any, Any], ...]:
        return tuple(
            (torch.ones(1, 1, 2, 2, requires_grad=True),
             torch.ones(1, 1, 2, 2, requires_grad=True))
            for _ in range(3)
        )

    model = Receiver()
    holder = SimpleNamespace(model=model, _forward_purpose=None)
    audit = _audit()
    handles = runtime._install_forward_audit(torch, holder, audit, device_type="cpu")
    pairs = connected_pairs()
    output = model(input_ids=torch.tensor([[1, 2]]), past_key_values=Cache(pairs))
    output.logits.sum().backward()
    for handle in handles:
        handle.remove()
    if (audit["cache_connected_tensors"] != 6 or audit["cache_total_tensors"] != 6
            or audit["cached_gradient_calls"] != 1
            or any(tensor.grad is None or not bool((tensor.grad != 0).any())
                   for pair in pairs for tensor in pair)
            or any(parameter.grad is not None for parameter in model.parameters())):
        raise AssertionError("fully connected cache/frozen receiver backward failed")
    connectivity = audit["samples"][0]["cache_gradient_connectivity"]
    if connectivity != [
        {"layer": layer, "key_requires_grad": True, "value_requires_grad": True}
        for layer in range(3)
    ]:
        raise AssertionError("per-layer K/V connectivity evidence changed")

    detach_rejections: list[dict[str, Any]] = []
    for layer in range(3):
        for component, name in ((0, "K"), (1, "V")):
            changed = [list(pair) for pair in connected_pairs()]
            changed[layer][component] = changed[layer][component].detach()
            handles = runtime._install_forward_audit(
                torch, holder, _audit(), device_type="cpu"
            )
            try:
                model(
                    input_ids=torch.tensor([[1]]),
                    past_key_values=Cache(tuple((pair[0], pair[1]) for pair in changed)),
                )
            except runtime.PilotRuntimeError as error:
                if "detached K/V" not in str(error):
                    raise
                detach_rejections.append({"layer": layer, "component": name})
            else:
                raise AssertionError(f"detached layer {layer} {name} passed")
            finally:
                for handle in handles:
                    handle.remove()

    blind_spot = connected_pairs()[0]
    mixed = Cache(((blind_spot[0], blind_spot[1].detach()),))
    if not any(tensor.requires_grad for pair in mixed.pairs for tensor in pair):
        raise AssertionError("old blind-spot fixture is invalid")
    handles = runtime._install_forward_audit(torch, holder, _audit(), device_type="cpu")
    try:
        model(input_ids=torch.tensor([[1]]), past_key_values=mixed)
    except runtime.PilotRuntimeError as error:
        if "detached K/V" not in str(error):
            raise
    else:
        raise AssertionError("old any-connected blind spot passed")
    finally:
        for handle in handles:
            handle.remove()

    class Adapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self) -> Cache:
            return Cache(tuple(
                (self.weight.expand(1, 1, 2, 2) * (layer + 1),
                 self.weight.expand(1, 1, 2, 2) * (layer + 2))
                for layer in range(3)
            ))

    adapter = Adapter()
    adapter_audit = _audit()
    handles = runtime._install_forward_audit(
        torch, holder, adapter_audit, device_type="cpu"
    )
    model(input_ids=torch.tensor([[1, 2]]), past_key_values=adapter()).logits.sum().backward()
    for handle in handles:
        handle.remove()
    if (adapter.weight.grad is None or float(adapter.weight.grad) <= 0
            or adapter_audit["cache_connected_tensors"] != 6):
        raise AssertionError("synthetic adapter backward failed")

    detached = Cache(tuple((key.detach(), value.detach()) for key, value in connected_pairs()))
    inference_audit = _audit()
    handles = runtime._install_forward_audit(
        torch, holder, inference_audit, device_type="cpu"
    )
    with torch.no_grad():
        model(input_ids=torch.tensor([[1]]), past_key_values=detached)
    for handle in handles:
        handle.remove()
    if (inference_audit["cached_evaluation_calls"] != 1
            or inference_audit["samples"][0]["cache_requires_grad"] is not False):
        raise AssertionError("detached inference control changed")

    return {
        "fully_connected_layers": 3,
        "fully_connected_tensors": 6,
        "detach_rejections": detach_rejections,
        "old_any_connected_blind_spot_rejected": True,
        "synthetic_adapter_backward": True,
        "detached_inference_allowed": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        raise FileExistsError("output must be a new file in an existing directory")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    runtime = _load_runtime(args.runtime)
    torch = importlib.import_module("torch")
    conditions = _exercise(runtime, torch)
    cuda_initialized = bool(torch.cuda.is_initialized())
    if cuda_initialized:
        raise RuntimeError("CPU smoke test initialized CUDA")
    receipt = {
        "schema": "cuda-training-pilot-gradient-smoke/v1",
        "runtime": {
            "path": str(args.runtime.resolve()),
            "sha256": RUNTIME_SHA256,
            "schema": runtime.SCHEMA,
        },
        "torch_version": str(torch.__version__),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cuda_initialized": cuda_initialized,
        "conditions": conditions,
        "execution_only": True,
        "training_performed": False,
        "quality_certified": False,
        "limits": [
            "requires_grad proves tensor-level autograd connectivity flags, not nonzero gradients in the real pilot",
            "a detached leaf with requires_grad reset can pass without reaching a particular adapter parameter",
            "the synthetic backward covers only this CPU fixture and does not execute model weights or CUDA",
        ],
    }
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
