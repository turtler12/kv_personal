"""Qualified-v3 operations with a prospective fixed-block Qwen MLP wrapper.

Only the receiver MLP execution changes. Source prefill, attention, cache,
mapper arithmetic, loss, placement, and optimizer operations remain v3. This
module alone grants no numerical, capacity, training, or evaluation admission.
"""
from __future__ import annotations

from typing import Any

import long_context_runtime_v3 as predecessor
from long_context_runtime_v3 import (  # noqa: F401
    ATTENTION_ALIAS,
    QuestionBatch,
    StreamedObjectiveResult,
    build_mapped_cache_chunked,
    capture_cache_content_cpu,
    capture_training_pair_cpu,
    contiguous_balanced_qwen_device_map,
    hardest_color_hinge,
    prefill_content_cpu,
    qwen_yarn_config,
    streamed_four_context_update,
)
import qwen_mlp_chunk_v1 as mlp_chunk


class LongContextRuntime(predecessor.LongContextRuntime):
    """Install the receiver-only MLP wrapper after the unchanged model loader."""

    def __init__(self, source: Any, target: Any, mapper: Any) -> None:
        super().__init__(source, target, mapper)
        self.mlp_chunk_provenance = mlp_chunk.install_qwen_mlp_chunking(
            self.target, chunk_tokens=1024
        )
        if mlp_chunk.verify_qwen_mlp_chunking(self.target) != self.mlp_chunk_provenance:
            raise ValueError('installed Qwen MLP policy differs from verified policy')
