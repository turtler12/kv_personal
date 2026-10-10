"""Source-only mapped prefill: no target language-model weights are loaded."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

DEMO = Path(__file__).resolve().parents[1]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from cache_exchange import (  # noqa: E402
    MAPPER_SHA256,
    SOURCE_MODEL,
    SOURCE_REVISION,
    TARGET_MODEL,
    TARGET_REVISION,
    digest_file,
    publish_cache,
    validate_target_config,
)
from engine import (  # noqa: E402
    ModelSpec,
    _Runtime,
    _canonical_context_ids,
    _decode_suffix_ids,
    _tokenizer_fingerprint,
)
from kv_transfer import prefill_prefix  # noqa: E402
from learned_mapper import LoadedMapper  # noqa: E402


class PrefillWorker:
    def __init__(
        self,
        checkpoint: Path,
        *,
        device: str = "cuda:0",
        local_files_only: bool = True,
        transport: str = "filesystem",
    ):
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        if transport not in {"filesystem", "cuda-ipc"}:
            raise ValueError("unsupported cache transport")
        self.transport = transport
        self.ipc_owners: dict[str, torch.Tensor] = {}
        if transport == "cuda-ipc":
            # CUDA IPC needs ordinary cudaMalloc allocations, not expandable VMM.
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            os.environ.pop("PYTORCH_ALLOC_CONF", None)
        if digest_file(checkpoint) != MAPPER_SHA256:
            raise ValueError("expected the validated V4 mapper checkpoint")
        self.device = torch.device(device)
        source_path = snapshot_download(
            SOURCE_MODEL,
            revision=SOURCE_REVISION,
            local_files_only=local_files_only,
        )
        target_path = snapshot_download(
            TARGET_MODEL,
            revision=TARGET_REVISION,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer*",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "added_tokens.json",
            ],
        )
        # Resolve snapshots before loading: Transformers 4.57's optional
        # Mistral tokenizer check otherwise calls model_info even in offline mode.
        source_tokenizer = AutoTokenizer.from_pretrained(
            source_path,
            local_files_only=True,
            trust_remote_code=False,
            fix_mistral_regex=False,
        )
        source_model = (
            AutoModelForCausalLM.from_pretrained(
                source_path,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.source = _Runtime(
            ModelSpec(
                alias="qwen3-8b",
                model_id=SOURCE_MODEL,
                revision=SOURCE_REVISION,
                device=device,
                label="Qwen3-8B source-only",
            ),
            source_tokenizer,
            source_model,
            self.device,
            torch.bfloat16,
        )
        config = AutoConfig.from_pretrained(
            target_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        validate_target_config(config)
        self.tokenizer = AutoTokenizer.from_pretrained(
            target_path,
            local_files_only=True,
            trust_remote_code=False,
            fix_mistral_regex=False,
        )
        if _tokenizer_fingerprint(self.source.tokenizer) != _tokenizer_fingerprint(
            self.tokenizer
        ):
            raise ValueError("source and target token vocabularies differ")
        # The mapper requires target geometry and actual target RoPE. Its V4
        # normalize_keys=False path never consumes target attention/MLP weights.
        target_geometry = SimpleNamespace(
            config=config,
            dtype=torch.bfloat16,
            hf_device_map={"": device},
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(self_attn=SimpleNamespace(sliding_window=None))
                    for _ in range(config.num_hidden_layers)
                ],
                rotary_emb=Qwen3RotaryEmbedding(config, device=self.device),
            ),
        )
        self.mapper = LoadedMapper(
            checkpoint,
            self.source.model,
            target_geometry,
            self.device,
            source_identity=(SOURCE_MODEL, SOURCE_REVISION),
            target_identity=(TARGET_MODEL, TARGET_REVISION),
            layer_chunk_size=8,
        )
        if self.mapper.metadata.get("normalize_keys", False):
            raise ValueError(
                "source-only export does not support target k_norm weights"
            )

    def encode(
        self, context: str, query: str, max_tokens: int
    ) -> tuple[list[int], list[int]]:
        if (
            not isinstance(context, str)
            or not context.strip()
            or not isinstance(query, str)
            or not query.strip()
        ):
            raise ValueError("context and query must be nonempty strings")
        context_ids = _canonical_context_ids(self.tokenizer, context)
        suffix, _ = _decode_suffix_ids(
            self.tokenizer, query, thinking=False, close_thinking=True
        )
        prompt = context_ids + suffix
        if len(prompt) + max_tokens > 16384:
            raise ValueError("request exceeds the 16384-token budget")
        return context_ids, prompt

    @torch.inference_mode()
    def export(
        self,
        context: str,
        query: str,
        root: Path,
        *,
        block_size: int = 16,
        max_tokens: int = 64,
    ) -> dict[str, Any]:
        context_ids, prompt = self.encode(context, query, max_tokens)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        source_pairs = prefill_prefix(self.source, context_ids)
        torch.cuda.synchronize(self.device)
        prefilled = time.perf_counter()
        mapped = self.mapper.map(source_pairs)
        del source_pairs
        torch.cuda.synchronize(self.device)
        translated = time.perf_counter()
        manifest = publish_cache(
            root,
            context_ids,
            mapped,
            block_size=block_size,
            ipc_owners=self.ipc_owners if self.transport == "cuda-ipc" else None,
        )
        del mapped
        finished = time.perf_counter()
        return {
            "cache_id": manifest["cache_id"],
            "prompt_token_ids": prompt,
            "context_tokens": len(context_ids),
            "imported_prefix_tokens": manifest["prefix_length"],
            "target_prompt_tokens": len(prompt) - manifest["prefix_length"],
            "context_tail_tokens": len(context_ids) - manifest["prefix_length"],
            "source_prefill_ms": (prefilled - start) * 1000,
            "map_ms": (translated - prefilled) * 1000,
            "publish_ms": (finished - translated) * 1000,
            "target_weights_loaded": False,
            "mapper_sha256": self.mapper.digest,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    worker = PrefillWorker(args.checkpoint, device=args.device)
    result = worker.export(
        request["context"],
        request["messages"][0]["content"],
        args.exchange,
        max_tokens=request.get("max_tokens", 64),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "prompt_token_ids"}))


if __name__ == "__main__":
    main()
