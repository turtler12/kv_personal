"""Fresh-process receiver for a translated, target-native KV cache.

The request deliberately contains only target identity and suffix token IDs.  The
prefix stays exclusively in the fixed-schema cache message produced by
``mesh_transport``.  This executable is research-only and never emits a route
certification claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

try:
    from .mesh_campaign import ModelRuntime, digest, initialize_runtime, write_json
    from .mesh_transport import cache_digest, cache_from_message, load_message
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_campaign import ModelRuntime, digest, initialize_runtime, write_json
    from mesh_transport import cache_digest, cache_from_message, load_message


REQUEST_SCHEMA = "four-model-receiver-request/v1"
_REQUEST_KEYS = {
    "schema_version",
    "target_alias",
    "target_identity",
    "suffix_token_ids",
    "max_new_tokens",
}
_PROHIBITED_REQUEST_FIELDS = {
    "prefix",
    "prefix_id",
    "prefix_ids",
    "prefix_identifier",
    "prefix_token_ids",
    "raw_prefix",
    "raw_text",
    "text",
    "document",
    "question",
    "answer",
    "gold",
    "context_sha256",
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_prohibited_fields(value: Any) -> None:
    if isinstance(value, dict):
        prohibited = {str(key).lower() for key in value} & _PROHIBITED_REQUEST_FIELDS
        if prohibited:
            raise ValueError(
                f"receiver request contains prohibited prefix/content fields: {sorted(prohibited)}"
            )
        for nested in value.values():
            _reject_prohibited_fields(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_prohibited_fields(nested)


def validate_request(request: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate the content-free suffix request against the frozen roster."""

    if not isinstance(request, dict):
        raise ValueError("receiver request must be an object")
    _reject_prohibited_fields(request)
    if set(request) != _REQUEST_KEYS:
        raise ValueError("receiver request does not match the fixed schema")
    if request.get("schema_version") != REQUEST_SCHEMA:
        raise ValueError("unsupported receiver request schema")
    models = manifest.get("models")
    alias = request.get("target_alias")
    if not isinstance(models, dict) or not isinstance(alias, str) or alias not in models:
        raise ValueError("receiver target is not in the frozen roster")
    model = models[alias]
    if not isinstance(model, dict) or request.get("target_identity") != model.get("identity"):
        raise ValueError("receiver target identity differs from the manifest")

    suffix = request.get("suffix_token_ids")
    if (
        not isinstance(suffix, list)
        or not suffix
        or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in suffix)
    ):
        raise ValueError("suffix_token_ids must be a non-empty list of non-negative integers")
    maximum_new = request.get("max_new_tokens")
    if isinstance(maximum_new, bool) or not isinstance(maximum_new, int) or maximum_new <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    return request


@torch.no_grad()
def answer_from_cache(
    runtime: ModelRuntime,
    cache: Any,
    suffix_ids: list[int],
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Answer from a native cache without forwarding or reconstructing its prefix."""

    runtime.trace.clear()
    runtime._native_prefix_length = 0
    if not suffix_ids:
        raise ValueError("receiver suffix IDs must be non-empty")
    get_length = getattr(cache, "get_seq_length", None)
    if not callable(get_length):
        raise ValueError("receiver requires a DynamicCache with sequence length")
    initial_cache_length: Any = get_length()
    if (
        isinstance(initial_cache_length, bool)
        or not isinstance(initial_cache_length, int)
        or initial_cache_length <= 0
    ):
        raise ValueError("receiver cache must contain a non-empty translated prefix")
    runtime.sync()
    started = time.perf_counter()
    output = runtime.model(
        input_ids=runtime.ids(suffix_ids),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    runtime.sync()
    first_seconds = time.perf_counter() - started
    first_logits = output.logits[:, -1:].detach().float().cpu().contiguous()
    tokens: list[int] = []
    terminated = False
    for index in range(max_new_tokens):
        token = output.logits[:, -1].argmax(-1)
        value = int(token.item())
        if value in runtime.eos_ids:
            terminated = True
            break
        tokens.append(value)
        if index + 1 == max_new_tokens:
            break
        output = runtime.model(
            input_ids=token[:, None],
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
    runtime.sync()
    trace = runtime.trace.copy()
    if not trace:
        raise RuntimeError("receiver trace is empty")
    for index, call in enumerate(trace):
        expected_tokens = len(suffix_ids) if index == 0 else 1
        expected_cache_length = (
            initial_cache_length
            if index == 0
            else initial_cache_length + len(suffix_ids) + index - 1
        )
        expected_ids_hash = digest([suffix_ids]) if index == 0 else None
        if (
            call.get("prefix_tokens_forwarded") != 0
            or call.get("used_native_prefix") is not False
            or call.get("generated_native_prefix") is not False
            or call.get("cache_present") is not True
            or call.get("cache_seq_length") != expected_cache_length
            or call.get("input_tokens") != expected_tokens
            or (index == 0 and call.get("input_ids_sha256") != expected_ids_hash)
        ):
            raise RuntimeError("receiver trace differs from the cache/suffix decode contract")
    return {
        "response": runtime.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "tokens": tokens,
        "terminated": terminated,
        "ttft_ms": first_seconds * 1000,
        "total_ms": (time.perf_counter() - started) * 1000,
        "forward_trace": trace,
        "first_logits": first_logits,
    }


def receive(
    manifest: dict[str, Any],
    message_path: Path,
    request: dict[str, Any],
    output: Path,
    *,
    device: str,
    dtype: str,
    attention: str,
    research: bool,
) -> dict[str, Any]:
    """Load the final target only, restore its native cache, and decode."""

    if research is not True:
        raise PermissionError("receiver is research-only; pass the explicit research flag")
    validated = validate_request(request, manifest)
    alias = validated["target_alias"]
    message = load_message(message_path, manifest)
    loaded_cache_sha256 = cache_digest(message)
    metadata = message["metadata"]
    if metadata.get("research_only") is not True or metadata.get("certification") is not None:
        raise PermissionError("receiver accepts only uncertified research cache messages")
    if metadata.get("current_alias") != alias:
        raise ValueError("cache message is not native to the requested final target")
    if metadata.get("identities", {}).get(alias) != validated["target_identity"]:
        raise ValueError("cache message target identity differs from the request")

    prefix_tokens = message.get("prefix_tokens")
    maximum_prefix = manifest.get("maximum_prefix_tokens")
    maximum_total = manifest.get("maximum_total_tokens")
    if (
        isinstance(prefix_tokens, bool)
        or not isinstance(prefix_tokens, int)
        or isinstance(maximum_prefix, bool)
        or not isinstance(maximum_prefix, int)
        or prefix_tokens > maximum_prefix
    ):
        raise ValueError("transported prefix exceeds the manifest limit")
    total = prefix_tokens + len(validated["suffix_token_ids"]) + validated["max_new_tokens"]
    if isinstance(maximum_total, bool) or not isinstance(maximum_total, int) or total > maximum_total:
        raise ValueError("receiver suffix and decode exceed the manifest context limit")

    runtime = ModelRuntime(manifest, alias, device, dtype, attention)
    if runtime.identity != validated["target_identity"]:
        raise ValueError("loaded target identity differs from the receiver request")
    vocabulary = getattr(runtime.model.config, "vocab_size", None)
    if not isinstance(vocabulary, int) or any(
        token >= vocabulary for token in validated["suffix_token_ids"]
    ):
        raise ValueError("suffix_token_ids contain a token outside the target vocabulary")
    cache = cache_from_message(message, runtime.model, runtime.device)
    result = answer_from_cache(
        runtime,
        cache,
        validated["suffix_token_ids"],
        validated["max_new_tokens"],
    )

    output.mkdir(parents=True, exist_ok=False)
    logits = result.pop("first_logits")
    logits_bytes = logits.view(torch.uint8).numpy().tobytes()
    logits_path = output / "first-logits-float32.bin"
    logits_path.write_bytes(logits_bytes)
    tokens = result.pop("tokens")
    report = {
        "schema_version": "four-model-receiver-result/v1",
        "research_only": True,
        "quality_certified": False,
        "target_alias": alias,
        "target_identity": runtime.identity,
        "source_alias": metadata["source_alias"],
        "path": metadata["path"],
        "process_id": os.getpid(),
        "prefix_tokens": prefix_tokens,
        "suffix_tokens": len(validated["suffix_token_ids"]),
        "message_sha256": _file_sha256(message_path),
        "loaded_cache_sha256": loaded_cache_sha256,
        "first_logits_artifact": logits_path.name,
        "first_logits_sha256": _sha256_bytes(logits_bytes),
        "first_logits_dtype": str(logits.dtype),
        "first_logits_shape": list(logits.shape),
        "token_ids": tokens,
        **result,
    }
    write_json(output / "result.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--message", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--research", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    request = json.loads(args.request.read_text())
    initialize_runtime(args.device, args.memory_fraction)
    receive(
        manifest,
        args.message,
        request,
        args.output,
        device=args.device,
        dtype=args.dtype,
        attention=args.attention,
        research=args.research,
    )


if __name__ == "__main__":
    main()
