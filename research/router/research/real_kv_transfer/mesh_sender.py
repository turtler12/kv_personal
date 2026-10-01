"""Source-only producer for an independently executed mesh cache receiver."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from transformers import AutoConfig, AutoTokenizer

try:
    from .mesh_campaign import ModelRuntime, file_digest, initialize_runtime, load_adapter, write_json
    from .mesh_manifest import verify_model_spec
    from .mesh_receiver import REQUEST_SCHEMA
    from .mesh_rendering import render_case
    from .mesh_transport import (ALIGNMENT_BACKENDS, cache_digest, make_codec,
                                 make_message, save_message, transfer_message)
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_campaign import ModelRuntime, file_digest, initialize_runtime, load_adapter, write_json
    from mesh_manifest import verify_model_spec
    from mesh_receiver import REQUEST_SCHEMA
    from mesh_rendering import render_case
    from mesh_transport import (ALIGNMENT_BACKENDS, cache_digest, make_codec,
                                make_message, save_message, transfer_message)


def _json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _validate_case(case: Any) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise ValueError("sender case must be an object")
    required = {"instruction", "document", "question"}
    if any(not isinstance(case.get(key), str) or not case[key] for key in required):
        raise ValueError("sender case requires non-empty instruction, document, and question")
    # Production inference is intentionally independent of benchmark labels.
    prohibited = {"answer", "gold", "counterfactual_answer"} & set(case)
    if prohibited:
        raise ValueError(f"sender production case contains benchmark labels: {sorted(prohibited)}")
    return case


class MeshSender:
    """Load one source LM and translate its native cache through one route."""

    def __init__(
        self,
        manifest: dict[str, Any],
        path: Sequence[str],
        checkpoints: Sequence[Path],
        *,
        device: str,
        dtype: str,
        attention: str,
        max_new_tokens: int = 32,
        alignment_backend: str = "reference",
    ) -> None:
        if len(path) not in {2, 3} or len(checkpoints) != len(path) - 1:
            raise ValueError("sender requires a two/three-alias path and one checkpoint per edge")
        if any(left == right for left, right in zip(path, path[1:])):
            raise ValueError("adjacent sender route aliases must differ")
        if alignment_backend not in ALIGNMENT_BACKENDS:
            raise ValueError(f"alignment_backend must be one of {ALIGNMENT_BACKENDS}")
        models = manifest.get("models")
        if not isinstance(models, dict) or len(models) != 4 or any(alias not in models for alias in path):
            raise ValueError("sender route must use a four-model frozen manifest")
        self.manifest = manifest
        self.path = list(path)
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.alignment_backend = alignment_backend
        self.source = ModelRuntime(manifest, self.path[0], device, dtype, attention)
        if self.source.identity != models[self.path[0]]["identity"]:
            raise ValueError("loaded source identity differs from the manifest")

        self.tokenizers: dict[str, Any] = {}
        self.codecs: dict[str, Any] = {self.path[0]: self.source.model}
        for alias, spec in models.items():
            if alias == self.path[0]:
                continue
            if "artifact_manifest" in spec:
                verify_model_spec(spec)
            elif manifest.get("require_model_integrity"):
                raise ValueError(f"non-LM model {alias} requires a frozen artifact_manifest")
        for alias, spec in models.items():
            self.tokenizers[alias] = (
                self.source.tokenizer
                if alias == self.path[0]
                else AutoTokenizer.from_pretrained(
                    spec["path"], use_fast=True, trust_remote_code=False
                )
            )
            if alias != self.path[0]:
                config = AutoConfig.from_pretrained(spec["path"], trust_remote_code=False)
                self.codecs[alias] = make_codec(config, getattr(torch, dtype), device)

        self.adapters: list[Any] = []
        self.checkpoint_hashes: list[str] = []
        for checkpoint, (source_alias, target_alias) in zip(
            checkpoints, zip(self.path, self.path[1:]), strict=True
        ):
            adapter, saved = load_adapter(
                checkpoint,
                device,
                source_identity=models[source_alias]["identity"],
                target_identity=models[target_alias]["identity"],
            )
            if saved.get("quality_certified") is not False:
                raise ValueError("source producer accepts only research adapter checkpoints")
            self.adapters.append(adapter.eval())
            self.checkpoint_hashes.append(file_digest(checkpoint))

    def render(self, case: Mapping[str, Any]) -> dict[str, Any]:
        rendered = {
            alias: render_case(tokenizer, case)
            for alias, tokenizer in self.tokenizers.items()
        }
        for alias, value in rendered.items():
            prefix = len(value["prefix_ids"])
            total = prefix + len(value["suffix_ids"]) + self.max_new_tokens
            if prefix > int(self.manifest["maximum_prefix_tokens"]):
                raise ValueError(f"{alias}: sender prefix exceeds the manifest limit")
            if total > int(self.manifest["maximum_total_tokens"]):
                raise ValueError(f"{alias}: sender request exceeds the manifest context limit")
        return rendered

    def produce(self, case: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        case = _validate_case(case)
        rendered = self.render(case)
        source_rendered = rendered[self.path[0]]
        self.source.trace.clear()
        self.source._native_prefix_length = len(source_rendered["prefix_ids"])
        try:
            with torch.no_grad():
                output = self.source.model(
                    input_ids=self.source.ids(source_rendered["prefix_ids"]),
                    use_cache=True,
                    logits_to_keep=1,
                )
        finally:
            self.source._native_prefix_length = 0
        geometries = {alias: value["geometry"] for alias, value in rendered.items()}
        message = make_message(
            output.past_key_values,
            self.path[0],
            geometries,
            self.manifest,
            _json_digest({
                "instruction": case["instruction"],
                "document": case["document"],
                "question": case["question"],
            }),
        )
        for target_alias, adapter, checkpoint_sha in zip(
            self.path[1:], self.adapters, self.checkpoint_hashes, strict=True
        ):
            source_alias = message["metadata"]["current_alias"]
            transfer_options: dict[str, Any] = {"research": True}
            if self.alignment_backend != "reference":
                transfer_options["alignment_backend"] = self.alignment_backend
            message = transfer_message(
                message,
                target_alias,
                adapter,
                self.codecs[source_alias],
                self.codecs[target_alias],
                checkpoint_sha,
                self.manifest,
                **transfer_options,
            )
        target_alias = self.path[-1]
        request = {
            "schema_version": REQUEST_SCHEMA,
            "target_alias": target_alias,
            "target_identity": self.manifest["models"][target_alias]["identity"],
            "suffix_token_ids": rendered[target_alias]["suffix_ids"],
            "max_new_tokens": self.max_new_tokens,
        }
        return message, request


def send(
    manifest: dict[str, Any],
    path: Sequence[str],
    checkpoints: Sequence[Path],
    case: Mapping[str, Any],
    output: Path,
    *,
    device: str,
    dtype: str,
    attention: str,
    max_new_tokens: int,
    alignment_backend: str = "reference",
) -> dict[str, Any]:
    """Produce a native cache with text-free structural metadata and suffix IDs."""

    sender = MeshSender(
        manifest,
        path,
        checkpoints,
        device=device,
        dtype=dtype,
        attention=attention,
        max_new_tokens=max_new_tokens,
        alignment_backend=alignment_backend,
    )
    message, request = sender.produce(case)
    message_path = save_message(message, output / "cache-message.pt")
    write_json(output / "receiver-request.json", request)
    result = {
        "schema_version": "four-model-sender-result/v1",
        "research_only": True,
        "quality_certified": False,
        "source_alias": path[0],
        "target_alias": path[-1],
        "path": list(path),
        "alignment_backend": sender.alignment_backend,
        "producer_process_id": os.getpid(),
        "prefix_tokens": message["prefix_tokens"],
        "suffix_tokens": len(request["suffix_token_ids"]),
        "edge_checkpoint_sha256s": sender.checkpoint_hashes,
        "final_cache_sha256": cache_digest(message),
        "serialized_message_sha256": file_digest(message_path),
        "message_file": message_path.name,
        "request_file": "receiver-request.json",
    }
    write_json(output / "sender-result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--path", nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--alignment-backend", choices=ALIGNMENT_BACKENDS, default="reference")
    parser.add_argument("--research", action="store_true")
    args = parser.parse_args()
    if not args.research:
        parser.error("sender is research-only; pass --research explicitly")
    if args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        manifest = json.loads(args.manifest.read_text())
        case = json.loads(args.case.read_text())
        write_json(
            args.output / "config.json",
            {
                "arguments": json.loads(json.dumps(vars(args), default=str)),
                "manifest_sha256": file_digest(args.manifest),
                "case_sha256": file_digest(args.case),
                "checkpoint_sha256": [file_digest(path) for path in args.checkpoint],
                "execution_source_sha256": file_digest(Path(__file__)),
                "quality_certified": False,
            },
        )
        initialize_runtime(args.device, args.memory_fraction)
        result = send(
            manifest,
            args.path,
            args.checkpoint,
            case,
            args.output,
            device=args.device,
            dtype=args.dtype,
            attention=args.attention,
            max_new_tokens=args.max_new_tokens,
            alignment_backend=args.alignment_backend,
        )
        write_json(args.output / "DONE.json", result)
    except Exception as exc:
        write_json(args.output / "FAILED.json", {"error": repr(exc), "quality_certified": False})
        raise


if __name__ == "__main__":
    main()
