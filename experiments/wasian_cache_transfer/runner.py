from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    source_model: str
    config_root: Path
    target_model: Path
    target_revision: str
    slot_map: Path
    expected_digest: str
    source_model_path: Path | None = None
    source_revision: str | None = None
    target_config: str = "qwen3.8-27b"
    source_device: str = "cuda:0"
    receiver_device: str = "cuda:1"
    prompts: tuple[str | dict[str, Any], ...] = ("The capital of France is",)
    max_prompt_tokens: int = 64
    max_new_tokens: int = 8
    map_dtype: str = "bf16"
    output: Path | None = None
    source_native: bool = False
    receiver_arm_order: str = "native-first"
    chat_template: bool = False
    thinking_mode: str = "default"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_slot_map_digest(path: Path) -> str:
    """Read the recorded SlotMap digest without importing torch or loading a GPU."""
    if not path.is_file():
        raise ValueError(f"SlotMap not found: {path}")
    try:
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise ValueError("truncated safetensors header length")
            size = struct.unpack("<Q", raw)[0]
            if size > 64 * 1024 * 1024:
                raise ValueError(f"unreasonable safetensors header length: {size}")
            header = json.loads(handle.read(size))
        metadata = header.get("__metadata__", {})
        if metadata.get("format") != "kvt-slotmap-v1":
            raise ValueError(f"unexpected SlotMap format: {metadata.get('format')!r}")
        digest = metadata.get("digest")
        if not isinstance(digest, str) or not digest:
            raise ValueError("SlotMap metadata has no digest")
        if "artifact_json" not in metadata:
            raise ValueError("SlotMap metadata has no artifact_json")
        return digest
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cannot inspect SlotMap {path}: {exc}") from exc


def validate_inputs(config: ExperimentConfig) -> dict[str, str]:
    """Fail closed on all local inputs before generic KVT or torch is imported."""
    if len(config.target_revision) < 12:
        raise ValueError("--target-revision must be an immutable revision label of at least 12 characters")
    if (config.source_model_path is None) != (config.source_revision is None):
        raise ValueError("--source-model-path and --source-revision must be provided together")
    if config.source_revision is not None and len(config.source_revision) < 12:
        raise ValueError("--source-revision must be an immutable revision label of at least 12 characters")
    if config.max_prompt_tokens < 1 or config.max_new_tokens < 1:
        raise ValueError("token limits must be positive")
    if config.thinking_mode not in {"default", "on", "off"}:
        raise ValueError(f"unknown thinking mode: {config.thinking_mode!r}")
    if not config.prompts:
        raise ValueError("at least one non-empty prompt is required")
    for prompt in config.prompts:
        _prompt_text(prompt)
    receiver_arm_sequence(config.receiver_arm_order, 0)
    for model_name, label in ((config.source_model, "source"), (config.target_config, "target")):
        if not (config.config_root / "models" / f"{model_name}.toml").is_file():
            raise ValueError(f"{label} model config not found under {config.config_root}")
    if config.source_model_path is not None:
        if not config.source_model_path.is_dir():
            raise ValueError(f"source model directory not found: {config.source_model_path}")
        if not (config.source_model_path / "config.json").is_file():
            raise ValueError(f"source config.json not found: {config.source_model_path}")
        source_weights = list(config.source_model_path.glob("*.safetensors")) + list(
            config.source_model_path.glob("pytorch_model*.bin")
        )
        if not source_weights:
            raise ValueError(f"source model weights not found: {config.source_model_path}")
    if not config.target_model.is_dir():
        raise ValueError(f"target model directory not found: {config.target_model}")
    if not (config.target_model / "config.json").is_file():
        raise ValueError(f"target config.json not found: {config.target_model}")
    weights = list(config.target_model.glob("*.safetensors")) + list(config.target_model.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError(f"target model weights not found: {config.target_model}")
    actual = read_slot_map_digest(config.slot_map)
    if actual != config.expected_digest:
        raise ValueError(f"SlotMap digest {actual!r} != expected {config.expected_digest!r}")
    return {"slot_map_digest": actual, "slot_map_sha256": _sha256(config.slot_map)}


def _install_generic_kvt(config_root: Path) -> None:
    root = config_root.resolve().parent
    if not (root / "kvt").is_dir():
        raise ValueError(f"generic KVT package not found beside config root: {root / 'kvt'}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _greedy_generate(adapter: Any, prompt_ids: Any, prefix_cache: Any, max_new_tokens: int) -> list[int]:
    import torch

    with torch.inference_mode():
        ids = prompt_ids.to(adapter.input_device)
        if prefix_cache is None:
            out = adapter.prefill(ids, logits_to_keep=1)
        else:
            position = torch.tensor([[ids.shape[1] - 1]], dtype=torch.long, device=adapter.input_device)
            out = adapter.forward(ids[:, -1:], prefix_cache, position_ids=position, logits_to_keep=1)
        generated: list[int] = []
        cache = out.cache
        logits = out.logits[:, -1]
        for offset in range(max_new_tokens):
            token = int(torch.argmax(logits, dim=-1).item())
            generated.append(token)
            if offset + 1 == max_new_tokens:
                break
            token_tensor = torch.tensor([[token]], dtype=torch.long, device=adapter.input_device)
            position = torch.tensor([[ids.shape[1] + offset]], dtype=torch.long, device=adapter.input_device)
            out = adapter.forward(token_tensor, cache, position_ids=position, logits_to_keep=1)
            cache, logits = out.cache, out.logits[:, -1]
        return generated


def local_target_spec(base: Any, path: Path, revision: str) -> Any:
    """Keep the receiver architecture card while pinning it to a local checkpoint."""
    return replace(
        base,
        hf_id=str(path.resolve()),
        revision=revision,
        tokenizer_id=str(path.resolve()),
        tokenizer_revision=revision,
    )


def receiver_arm_sequence(order: str, prompt_index: int) -> tuple[str, str]:
    """Return receiver arm execution order for a zero-based prompt index."""
    if order == "native-first":
        return ("native", "mapped")
    if order == "mapped-first":
        return ("mapped", "native")
    if order == "alternate":
        return ("native", "mapped") if prompt_index % 2 == 0 else ("mapped", "native")
    raise ValueError(f"unknown receiver arm order: {order!r}")


def _prompt_text(prompt: str | dict[str, Any]) -> str:
    if isinstance(prompt, str):
        if not prompt:
            raise ValueError("at least one non-empty prompt is required")
        return prompt
    if not isinstance(prompt, dict):
        raise ValueError(  # noqa: TRY004 - malformed user data is a value error at this API boundary
            "prompts must be strings or objects containing 'id' and 'prompt'"
        )
    if "id" not in prompt or not isinstance(prompt.get("prompt"), str) or not prompt["prompt"]:
        raise ValueError("prompt objects must contain 'id' and a non-empty string 'prompt'")
    return prompt["prompt"]


def load_prompts_json(path: Path) -> tuple[str | dict[str, Any], ...]:
    """Load prompt strings or prompt records from a JSON list."""
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load prompts JSON {path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(  # noqa: TRY004 - the JSON document has the wrong value shape
            "prompts JSON must contain a list"
        )
    prompts = tuple(data)
    if not prompts:
        raise ValueError("prompts JSON must contain at least one prompt")
    for prompt in prompts:
        _prompt_text(prompt)
    return prompts


def tokenize_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    chat_template: bool,
    max_prompt_tokens: int,
    thinking_mode: str = "default",
) -> Any:
    """Tokenize one prompt without depending on model or GPU state."""
    if chat_template:
        kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_tensors": "pt",
        }
        if thinking_mode != "default":
            kwargs["enable_thinking"] = thinking_mode == "on"
        try:
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)
        except TypeError:
            if "enable_thinking" not in kwargs:
                raise
            kwargs.pop("enable_thinking")
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)
        prompt_ids = getattr(rendered, "input_ids", rendered)
    else:
        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
    return prompt_ids[:, :max_prompt_tokens]


def run_experiment(config: ExperimentConfig, *, clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    preflight = validate_inputs(config)
    _install_generic_kvt(config.config_root)

    import torch
    from kvt.config.load import load_model
    from kvt.config.schema import SpeedConfig
    from kvt.maps.artifact import SlotMap
    from kvt.maps.bridge import mapped_prefix
    from kvt.models import registry
    from kvt.models.base import Placement

    source_spec = load_model(config.source_model, root=config.config_root)
    if config.source_model_path is not None and config.source_revision is not None:
        source_spec = local_target_spec(source_spec, config.source_model_path, config.source_revision)
    target_base = load_model(config.target_config, root=config.config_root)
    target_spec = local_target_spec(target_base, config.target_model, config.target_revision)

    timings: dict[str, float] = {}
    started = clock()
    slot_map = SlotMap.load(config.slot_map, device="cpu")
    if slot_map.digest() != config.expected_digest:
        raise ValueError("loaded SlotMap digest differs from the preflight digest")
    timings["slot_map_load_s"] = clock() - started

    speed = SpeedConfig(prefill_chunk=min(64, config.max_prompt_tokens))
    started = clock()
    source = registry.load(source_spec, Placement((config.source_device,)), speed=speed)
    timings["source_load_s"] = clock() - started
    started = clock()
    receiver = registry.load(target_spec, Placement((config.receiver_device,)), speed=speed)
    timings["receiver_load_s"] = clock() - started

    tokenizer = receiver.tok
    map_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[config.map_dtype]
    started = clock()
    slot_map = slot_map.to(source.input_device, dtype=map_dtype)
    timings["slot_map_device_s"] = clock() - started
    rows = []
    for prompt_index, prompt_entry in enumerate(config.prompts):
        prompt = _prompt_text(prompt_entry)
        prompt_ids = tokenize_prompt(
            tokenizer,
            prompt,
            chat_template=config.chat_template,
            max_prompt_tokens=config.max_prompt_tokens,
            thinking_mode=config.thinking_mode,
        )
        ids_list = [int(value) for value in prompt_ids[0].tolist()]

        receiver_results: dict[str, dict[str, Any]] = {}
        for arm in receiver_arm_sequence(config.receiver_arm_order, prompt_index):
            if arm == "native":
                started = clock()
                native_tokens = _greedy_generate(receiver, prompt_ids, None, config.max_new_tokens)
                native_s = clock() - started
                receiver_results[arm] = {
                    "generated_token_ids": native_tokens,
                    "text": tokenizer.decode(native_tokens, skip_special_tokens=True),
                    "generation_s": native_s,
                }
            else:
                prefix_ids = prompt_ids[:, :-1]
                started = clock()
                with torch.inference_mode():
                    cache = mapped_prefix(source, receiver, slot_map, prefix_ids, map_dtype=map_dtype)
                build_s = clock() - started
                started = clock()
                mapped_tokens = _greedy_generate(receiver, prompt_ids, cache, config.max_new_tokens)
                mapped_s = clock() - started
                receiver_results[arm] = {
                    "generated_token_ids": mapped_tokens,
                    "text": tokenizer.decode(mapped_tokens, skip_special_tokens=True),
                    "build_s": build_s,
                    "generation_s": mapped_s,
                }
        row = dict(prompt_entry) if isinstance(prompt_entry, dict) else {}
        row.update(
            {
                "prompt": prompt,
                "prompt_token_ids": ids_list,
                "prompt_tokens": len(ids_list),
                "receiver_native": receiver_results["native"],
                "mapped_prefix": receiver_results["mapped"],
            }
        )
        if config.source_native:
            if config.chat_template:
                source_prompt_ids = prompt_ids
            else:
                source_prompt_ids = tokenize_prompt(
                    source.tok,
                    prompt,
                    chat_template=False,
                    max_prompt_tokens=config.max_prompt_tokens,
                )
            started = clock()
            source_tokens = _greedy_generate(source, source_prompt_ids, None, config.max_new_tokens)
            source_s = clock() - started
            row["source_native"] = {
                "generated_token_ids": source_tokens,
                "text": source.tok.decode(source_tokens, skip_special_tokens=True),
                "generation_s": source_s,
            }
        rows.append(row)

    settings: dict[str, Any] = {
        "max_prompt_tokens": config.max_prompt_tokens,
        "max_new_tokens": config.max_new_tokens,
        "map_dtype": config.map_dtype,
        "greedy": True,
    }
    if config.source_native:
        settings["source_native"] = True
    if config.receiver_arm_order != "native-first":
        settings["receiver_arm_order"] = config.receiver_arm_order
    if config.chat_template:
        settings["chat_template"] = True
    if config.thinking_mode != "default":
        settings["thinking_mode"] = config.thinking_mode
    result = {
        "source": {"name": source_spec.name, "hf_id": source_spec.hf_id, "device": config.source_device},
        "receiver": {"hf_id": target_spec.hf_id, "revision": target_spec.revision, "device": config.receiver_device},
        "slot_map": {"path": str(config.slot_map.resolve()), **preflight},
        "settings": settings,
        "timings": timings,
        "results": rows,
    }
    if config.output is not None:
        config.output.parent.mkdir(parents=True, exist_ok=True)
        config.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", default="qwen3.5-4b")
    parser.add_argument("--source-model-path", type=Path)
    parser.add_argument("--source-revision")
    parser.add_argument("--target-config", default="qwen3.8-27b")
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--target-model", type=Path, required=True)
    parser.add_argument("--target-revision", required=True)
    parser.add_argument("--slot-map", type=Path, required=True)
    parser.add_argument("--expected-digest", required=True)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--receiver-device", default="cuda:1")
    parser.add_argument("--prompt", action="append", dest="prompts")
    parser.add_argument("--prompts-json", type=Path)
    parser.add_argument("--max-prompt-tokens", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--map-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--source-native", action="store_true")
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument("--thinking-mode", choices=("default", "on", "off"), default="default")
    parser.add_argument(
        "--receiver-arm-order",
        choices=("native-first", "mapped-first", "alternate"),
        default="native-first",
    )
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prompts = list(load_prompts_json(args.prompts_json)) if args.prompts_json is not None else []
        prompts.extend(args.prompts or ())
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2
    if not prompts:
        prompts = list(ExperimentConfig.__dataclass_fields__["prompts"].default)
    config = ExperimentConfig(
        source_model=args.source_model,
        config_root=args.config_root,
        target_model=args.target_model,
        target_revision=args.target_revision,
        slot_map=args.slot_map,
        expected_digest=args.expected_digest,
        source_model_path=args.source_model_path,
        source_revision=args.source_revision,
        target_config=args.target_config,
        source_device=args.source_device,
        receiver_device=args.receiver_device,
        prompts=tuple(prompts),
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        map_dtype=args.map_dtype,
        output=args.output,
        source_native=args.source_native,
        receiver_arm_order=args.receiver_arm_order,
        chat_template=args.chat_template,
        thinking_mode=args.thinking_mode,
    )
    try:
        result = run_experiment(config)
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
