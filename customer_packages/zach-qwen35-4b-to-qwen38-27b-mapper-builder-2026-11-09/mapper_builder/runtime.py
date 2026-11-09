from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .core import (
    SOURCE_GEOMETRY, SOURCE_MODEL_ID, SOURCE_NAME, SOURCE_REVISION,
    TARGET_GEOMETRY, TARGET_NAME,
)


def register(repo_root: Path, target: Path, target_revision: str, adapter: Path | None = None) -> None:
    """Patch the canonical in-process registry without altering repository files."""
    repo_root = repo_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from kvt.modeling import LoadedCheckpoint, PinnedCheckpoint
    from kvt import qwen35_loader, registry

    source_spec = PinnedCheckpoint(
        SOURCE_MODEL_ID, SOURCE_REVISION,
        expected_layers=SOURCE_GEOMETRY.layers,
        expected_kv_heads=SOURCE_GEOMETRY.kv_heads,
        expected_head_dim=SOURCE_GEOMETRY.head_dim,
        expected_rope_theta=SOURCE_GEOMETRY.rope_theta,
        expected_max_position_embeddings=SOURCE_GEOMETRY.max_position_embeddings,
    )
    target_spec = PinnedCheckpoint(
        str(target.resolve()), target_revision,
        expected_layers=TARGET_GEOMETRY.layers,
        expected_kv_heads=TARGET_GEOMETRY.kv_heads,
        expected_head_dim=TARGET_GEOMETRY.head_dim,
        expected_rope_theta=TARGET_GEOMETRY.rope_theta,
        expected_max_position_embeddings=TARGET_GEOMETRY.max_position_embeddings,
    )
    registry.REGISTRY[SOURCE_NAME] = source_spec
    registry.REGISTRY[TARGET_NAME] = target_spec
    registry.CUSTOM_LOADERS[SOURCE_NAME] = "qwen35_text"
    registry.CUSTOM_LOADERS[TARGET_NAME] = "qwen35_text"

    def geometry(value: Any) -> Any:
        return qwen35_loader.Qwen35Geometry(**asdict(value))

    qwen35_loader.EXPECTED_GEOMETRIES[(source_spec.model_id, source_spec.revision)] = geometry(SOURCE_GEOMETRY)
    qwen35_loader.EXPECTED_GEOMETRIES[(target_spec.model_id, target_spec.revision)] = geometry(TARGET_GEOMETRY)

    canonical_load_model = registry.load_model

    def load_model(name: str, *, device: str = "cuda:0", dtype: str = "bfloat16", local_files_only: bool = False):
        if name != TARGET_NAME:
            return canonical_load_model(name, device=device, dtype=dtype, local_files_only=local_files_only)
        qwen35_loader.require_transformers()
        from transformers import AutoConfig, Qwen3_5ForCausalLM

        parent = AutoConfig.from_pretrained(str(target), local_files_only=True, trust_remote_code=False)
        text = qwen35_loader._text_config(parent)
        qwen35_loader.validate_geometry(text, target_spec)
        model = Qwen3_5ForCausalLM.from_pretrained(
            str(target), config=text, local_files_only=True, trust_remote_code=False,
            dtype=qwen35_loader._resolved_dtype(dtype), device_map={"": device},
        )
        if adapter is not None:
            try:
                from peft import PeftModel
            except ImportError:
                raise RuntimeError("PEFT adapter supplied but peft is not installed") from None
            model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True).merge_and_unload()
        tokenizer = qwen35_loader.load_tokenizer(local_files_only=local_files_only)
        return LoadedCheckpoint(
            spec=target_spec, tokenizer=tokenizer, model=model, config=text,
            model_kwargs={"local_checkpoint": True, "adapter": adapter is not None},
        )

    registry.load_model = load_model
