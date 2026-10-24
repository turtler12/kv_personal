#!/usr/bin/env python3
"""GPU producer for ``q25-hidden-state-capture-v1`` NPZ files.

This module deliberately does not read benchmark results or labels. It selects cases,
layers, and token positions by stable SHA-256 ranks, then writes one atomic compact
CPU float16 NPZ per case/arm. The resource factory is the same frozen factory used by
``q25-full-benchmark/kvt_factory.py`` and must provide models, tokenizers, mapper,
source_rope, and target_rope.

Attention capture is opt-in because Transformers must materialize attention matrices.
Even though this producer immediately averages heads and retains only sampled queries,
the temporary device allocation is O(layers * heads * queries * context). Use eager
attention, few sampled layers/tokens, and short smoke cases first. Hidden states are
captured with selected-layer hooks rather than ``output_hidden_states=True``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "q25-hidden-state-capture-v1"
ARM_CONFIG = {"native_sink": 1, "native_window": 128, "transfer_split": "ctx"}


def stable_indices(size: int, limit: int | None, seed: int, namespace: str) -> list[int]:
    if size < 0 or (limit is not None and limit < 1):
        raise ValueError("size must be non-negative and limit positive")
    if limit is None or limit >= size:
        return list(range(size))
    ranked = sorted(range(size), key=lambda i: hashlib.sha256(f"{seed}:{namespace}:{i}".encode()).digest())
    return sorted(ranked[:limit])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def canonical_case(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    case_id = row.get("id") or row.get("exact_id") or row.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError(f"case {index}: non-empty id required")
    prefix = row.get("prefix", row.get("context", ""))
    probe = row.get("probe", row.get("tail", row.get("query", row.get("prompt", ""))))
    if not isinstance(prefix, str) or not isinstance(probe, str):
        raise ValueError(f"{case_id}: prefix and probe must be strings")
    # Intentionally excludes expected answers, choices, labels, and result records.
    return {"id": case_id, "task": str(row.get("task", row.get("benchmark", "generic"))),
            "prefix": prefix, "probe": probe, "source": dict(row)}


def select_cases(rows: Sequence[Mapping[str, Any]], *, seed: int, max_cases: int | None) -> list[dict[str, Any]]:
    cases = [canonical_case(row, i + 1) for i, row in enumerate(rows)]
    indices = stable_indices(len(cases), max_cases, seed, "capture-cases")
    return [cases[i] for i in indices]


def atomic_save_npz(path: Path, metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.npz")
    payload = {name: np.asarray(value) for name, value in arrays.items() if value is not None}
    payload["metadata_json"] = np.asarray(json.dumps(dict(metadata), sort_keys=True, separators=(",", ":")))
    np.savez_compressed(temp, **payload)
    os.replace(temp, path)


def existing_matches(path: Path, expected: Mapping[str, Any]) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
        return all(metadata.get(key) == value for key, value in expected.items())
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _factory(spec: str) -> Any:
    module, sep, attr = spec.partition(":")
    if not sep:
        raise ValueError("resource factory must be module:function")
    return getattr(importlib.import_module(module), attr)


def _legacy(cache: Any) -> tuple[Any, ...]:
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    return tuple(cache)


def _device_for(model: Any) -> Any:
    return next(model.parameters()).device


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _cpu16(tensor: Any) -> np.ndarray:
    return tensor.detach().to(device="cpu", dtype=__import__("torch").float16).numpy()


@dataclass(frozen=True)
class CaptureConfig:
    seed: int = 25
    max_cases: int | None = None
    max_layers: int = 12
    max_tokens: int = 32
    sink: int = 1
    anchor: int = 128
    attention: bool = False


class LayerCollector:
    def __init__(self, model: Any, layer_ids: Sequence[int], local_positions: Sequence[int], attention: bool):
        self.model, self.layer_ids = model, list(layer_ids)
        self.positions, self.want_attention = list(local_positions), attention
        self.hidden: dict[int, Any] = {}
        self.attention: dict[int, Any] = {}
        self.handles: list[Any] = []

    def __enter__(self) -> "LayerCollector":
        torch = __import__("torch")
        for layer_id in self.layer_ids:
            def hook(_module: Any, _inputs: Any, output: Any, lid: int = layer_id) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                pos = torch.tensor(self.positions, device=hidden.device, dtype=torch.long)
                self.hidden[lid] = hidden[0].index_select(0, pos).detach().to("cpu", dtype=torch.float16)
                if self.want_attention and isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                    attn = output[1][0].float().mean(dim=0).index_select(0, pos)
                    self.attention[lid] = attn.detach().to("cpu", dtype=torch.float16)
            self.handles.append(self.model.model.layers[layer_id].register_forward_hook(hook))
        return self

    def __exit__(self, *_args: Any) -> None:
        for handle in self.handles:
            handle.remove()


def _forward_capture(model: Any, input_ids: Sequence[int], *, cache: Any | None,
                     layer_ids: Sequence[int], local_positions: Sequence[int], attention: bool) -> dict[str, np.ndarray]:
    torch = __import__("torch")
    from kvt.cache_adapter import create_dynamic_cache

    device = _device_for(model)
    ids = torch.tensor([list(input_ids)], device=device, dtype=torch.long)
    if cache is not None and not hasattr(cache, "get_seq_length"):
        cache = create_dynamic_cache(_legacy(cache))
    kwargs: dict[str, Any] = {"input_ids": ids, "past_key_values": cache, "use_cache": True,
                              "return_dict": True, "output_attentions": attention}
    # The capture window is at most 128 tokens, so retaining its logits is small.
    # Passing tensor indices is unsafe for accelerate-sharded Qwen because final
    # hidden states and the caller-visible model device may differ.
    kwargs["logits_to_keep"] = 0
    with torch.inference_mode(), LayerCollector(model, layer_ids, local_positions, attention) as collector:
        try:
            output = model(**kwargs)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            kwargs.pop("logits_to_keep")
            output = model(**kwargs)
            output.logits = output.logits.index_select(1, torch.tensor(local_positions, device=output.logits.device))
    legacy = _legacy(output.past_key_values)
    past = int(legacy[0][0].shape[-2]) - len(input_ids)
    absolute = [past + pos for pos in local_positions]
    key, value = [], []
    for layer_id in layer_ids:
        k, v = legacy[layer_id]
        pos = torch.tensor(absolute, device=k.device, dtype=torch.long)
        key.append(_cpu16(k[0].index_select(-2, pos).movedim(-2, 0)))
        value.append(_cpu16(v[0].index_select(-2, pos).movedim(-2, 0)))
    logit_positions = torch.tensor(local_positions, device=output.logits.device, dtype=torch.long)
    arrays = {"hidden": np.stack([collector.hidden[i].numpy() for i in layer_ids]),
              "key": np.stack(key), "value": np.stack(value),
              "logits": _cpu16(output.logits[0].index_select(0, logit_positions))}
    if attention and len(collector.attention) == len(layer_ids):
        arrays["attention"] = np.stack([collector.attention[i].numpy() for i in layer_ids])
    return arrays


def capture_case(resources: Mapping[str, Any], case: Mapping[str, Any], cfg: CaptureConfig) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    from kvt import arm as arm_mod
    from kvt.evaluate_benchmark import split_ctx_window
    source, target = resources["models"]["q25-3B"], resources["models"]["q25-72B"]
    stok, ttok = resources["tokenizers"]["q25-3B"], resources["tokenizers"]["q25-72B"]
    source_ids, target_ids = _encode(stok, case["prefix"]), _encode(ttok, case["prefix"])
    if source_ids != target_ids:
        raise ValueError(f"{case['id']}: source and target prefix tokenization differ")
    window, mapped_ids, anchor_ids = split_ctx_window(target_ids, [], window=cfg.anchor, sink=cfg.sink)
    if not anchor_ids:
        raise ValueError(f"{case['id']}: prefix too short for anchor capture")
    layer_ids = stable_indices(len(target.model.layers), cfg.max_layers, cfg.seed, f"{case['id']}:layers")
    local_positions = stable_indices(len(anchor_ids), cfg.max_tokens, cfg.seed, f"{case['id']}:tokens")
    absolute_positions = [len(mapped_ids) + p for p in local_positions]
    torch = __import__("torch")
    with torch.inference_mode():
        source_tensor = torch.tensor([mapped_ids], device=_device_for(source), dtype=torch.long)
        source_cache = source(input_ids=source_tensor, use_cache=True, return_dict=True).past_key_values
        bridged = arm_mod.bridge_cache(source, target, resources["mapper"], source_cache, bridge="mapped",
                                       source_rope=resources["source_rope"], target_rope=resources["target_rope"])
        if cfg.sink:
            sink_tensor = torch.tensor([target_ids[:cfg.sink]], device=_device_for(target), dtype=torch.long)
            native_sink = target(input_ids=sink_tensor, use_cache=True, return_dict=True).past_key_values
            bridged = arm_mod.splice_native_sink(native_sink, bridged, cfg.sink)
    mapped = _forward_capture(target, anchor_ids, cache=bridged, layer_ids=layer_ids,
                              local_positions=local_positions, attention=cfg.attention)
    # Compare the same native anchor tokens rather than forwarding the entire
    # sequence with full hidden/logit outputs. This is mathematically identical
    # under causal attention and keeps capture memory bounded at long contexts.
    native_prefix = arm_mod.native_prefix_cache(target, torch.tensor(
        [target_ids[:-len(anchor_ids)]], device=_device_for(target), dtype=torch.long,
    ))
    native = _forward_capture(target, anchor_ids, cache=native_prefix, layer_ids=layer_ids,
                              local_positions=local_positions, attention=cfg.attention)
    shared = {"context_length": len(target_ids), "effective_anchor": window, "layer_ids": layer_ids,
              "sampled_token_positions": absolute_positions,
              "sampled_token_ids": [target_ids[p] for p in absolute_positions]}
    return mapped, native, shared


def resource_pins(resources: Mapping[str, Any]) -> dict[str, Any]:
    pins: dict[str, Any] = {}
    for name in ("q25-3B", "q25-72B"):
        model = resources["models"][name]
        config = getattr(model, "config", None)
        pins[name] = {"name_or_path": getattr(config, "_name_or_path", None),
                      "commit_hash": getattr(config, "_commit_hash", None),
                      "architectures": getattr(config, "architectures", None)}
    mapper = resources["mapper"]
    pins["mapper"] = {"type": f"{type(mapper).__module__}.{type(mapper).__qualname__}",
                      "metadata": getattr(mapper, "metadata", None) or getattr(mapper, "to_metadata", lambda: None)()}
    return pins


def run_capture(cases_path: Path, output_dir: Path, resources: Mapping[str, Any], cfg: CaptureConfig,
                *, sweep_path: Path, factory_spec: str, overwrite: bool = False) -> dict[str, int]:
    rows = read_jsonl(cases_path)
    cases = select_cases(rows, seed=cfg.seed, max_cases=cfg.max_cases)
    repo = Path(__file__).resolve().parents[3]
    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True,
                                stdout=subprocess.PIPE).stdout.strip()
    pins = resource_pins(resources)
    run_fingerprint = stable_json_sha256({
        "cases_sha256": sha256_file(cases_path), "sweep_sha256": sha256_file(sweep_path),
        "git_commit": git_commit, "resource_factory": factory_spec, "resource_pins": pins,
        "capture_config": asdict(cfg), "arm_config": ARM_CONFIG,
    })
    base = {"schema_version": SCHEMA, "seed": cfg.seed, "cases_path": str(cases_path),
            "cases_sha256": sha256_file(cases_path), "sweep_path": str(sweep_path),
            "sweep_sha256": sha256_file(sweep_path), "git_commit": git_commit,
            "resource_factory": factory_spec, "resource_pins": pins, "run_fingerprint": run_fingerprint,
            "tokenizer_pins": {k: getattr(v, "name_or_path", None) for k, v in resources["tokenizers"].items()},
            "capture_config": asdict(cfg), "arm_config": dict(ARM_CONFIG), "no_labels_used": True}
    written = skipped = 0
    for case in cases:
        case_hash = stable_json_sha256({"id": case["id"], "task": case["task"],
                                        "prefix": case["prefix"], "probe": case["probe"]})
        expected = {"schema_version": SCHEMA, "case_id": case["id"], "case_sha256": case_hash,
                    "run_fingerprint": run_fingerprint}
        paths = {arm: output_dir / f"{case['id']}.{arm}.npz" for arm in ("mapped", "native")}
        complete = {arm: existing_matches(path, {**expected, "capture_arm": arm})
                    for arm, path in paths.items()}
        if not overwrite and all(complete.values()):
            skipped += 2
            continue
        mapped, native, shared = capture_case(resources, case, cfg)
        for arm, arrays in (("mapped", mapped), ("native", native)):
            if complete[arm] and not overwrite:
                skipped += 1
                continue
            metadata = {**base, **shared, **expected, "capture_arm": arm,
                        "prompt_sha256": hashlib.sha256((case["prefix"] + case["probe"]).encode()).hexdigest()}
            atomic_save_npz(paths[arm], metadata, arrays)
            written += 1
    return {"written": written, "skipped": skipped, "cases": len(cases)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resource-factory", required=True, help="frozen module:function resource provider")
    parser.add_argument("--sweep", type=Path, default=Path("sweeps/1018_g2n8_3b.json"))
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--max-layers", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--attention", action="store_true", help="high temporary GPU memory: eager attention matrices")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = CaptureConfig(args.seed, args.max_cases, args.max_layers, args.max_tokens, attention=args.attention)
    transfer_arm = SimpleNamespace(
        name="transfer-3b-72b", kind="transfer", source_model="q25-3B", model="q25-72B",
        native_sink=1, native_window=128,
    )
    resources = _factory(args.resource_factory)(
        arms=[transfer_arm], sweep_path=str(args.sweep),
        provenance={"purpose": "hidden-state-capture", "no_labels_used": True},
    )
    summary = run_capture(args.cases, args.output_dir, resources, cfg, sweep_path=args.sweep,
                          factory_spec=args.resource_factory, overwrite=args.overwrite)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
