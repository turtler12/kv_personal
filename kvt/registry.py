"""Model registry: short names -> pinned Qwen3 checkpoints, plus a loader.

All same-family Qwen3 dense models share num_key_value_heads=8 and head_dim=128
(only layer/attention-head counts differ), which is what makes the ridge transfer
geometry valid across every pair here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .modeling import LoadedCheckpoint, PinnedCheckpoint, load_pinned_checkpoint


@dataclass(frozen=True, slots=True)
class DatasetPin:
    dataset_id: str
    name: str | None
    split: str
    revision: str
    text_key: str = "text"
    id_key: str | None = None


# short name -> pinned checkpoint. Revisions are immutable 40-hex commit SHAs.
REGISTRY: dict[str, PinnedCheckpoint] = {
    "0.6B": PinnedCheckpoint(
        "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
        expected_layers=28, expected_kv_heads=8, expected_head_dim=128,
    ),
    "1.7B": PinnedCheckpoint(
        "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        expected_layers=28, expected_kv_heads=8, expected_head_dim=128,
    ),
    "4B": PinnedCheckpoint(
        "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c",
        expected_layers=36, expected_kv_heads=8, expected_head_dim=128,
    ),
    "8B": PinnedCheckpoint(
        "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
        expected_layers=36, expected_kv_heads=8, expected_head_dim=128,
    ),
    "14B": PinnedCheckpoint(
        "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18",
        expected_layers=40, expected_kv_heads=8, expected_head_dim=128,
    ),
    "32B": PinnedCheckpoint(
        "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137",
        expected_layers=64, expected_kv_heads=8, expected_head_dim=128,
    ),
    # Qwen2.5 ladder for the 72B-target source sweep (docs/1015-72b-source-sweep-plan.md).
    # Same head_dim=128 everywhere; KV-head counts differ (2/4/8) and are stored per mapper
    # (TransferMapArtifact.source_kv_heads), so the transfer geometry stays explicit.
    # Qwen2 architecture: no q_norm/k_norm (QKV bias instead) -- the content space of a
    # Qwen2.5 source is RoPE-stripped k_proj(h)+b_k, NOT k_norm(k_proj(h)). Any capture or
    # mapping code path that assumes Qwen3 k_norm must branch on the architecture.
    "q25-1.5B": PinnedCheckpoint(
        "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        expected_layers=28, expected_kv_heads=2, expected_head_dim=128,
    ),
    "q25-3B": PinnedCheckpoint(
        "Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        expected_layers=36, expected_kv_heads=2, expected_head_dim=128,
    ),
    "q25-7B": PinnedCheckpoint(
        "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
        expected_layers=28, expected_kv_heads=4, expected_head_dim=128,
    ),
    "q25-14B": PinnedCheckpoint(
        "Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        expected_layers=48, expected_kv_heads=8, expected_head_dim=128,
    ),
    "q25-32B": PinnedCheckpoint(
        "Qwen/Qwen2.5-32B-Instruct", "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
        expected_layers=64, expected_kv_heads=8, expected_head_dim=128,
    ),
    "q25-72B": PinnedCheckpoint(
        "Qwen/Qwen2.5-72B-Instruct", "495f39366efef23836d0cfae4fbe635880d2be31",
        expected_layers=80, expected_kv_heads=8, expected_head_dim=128,
    ),
}

# Calibration corpus the ridge mapper is always trained on.
# id_key matches the original config (configs/kv-transfer/*.yaml data.calibration.id_key).
FINEWEB = DatasetPin(
    dataset_id="HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    text_key="text",
    id_key="id",
)

# FineWeb rows [start, end) reserved for needle2's haystacks (kvt/benchmarks/needle2.py streams from
# SKIP_ROWS = 200,000; measured with the Qwen3 tokenizer, build_rows consumes rows 200,000..202,288).
# Calibration must never read these rows: primary scan windows stay below `start` (fineweb-16k scans
# [0, 160k)) and the long-doc extra pool (kvt/fineweb_long.py) starts at `end`.
NEEDLE_PROTECTED_ROWS = (200_000, 250_000)

# WikiText-2 for the LM-metric prompts.
WIKITEXT = DatasetPin(
    dataset_id="Salesforce/wikitext",
    name="wikitext-2-raw-v1",
    split="test",
    revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    text_key="text",
)


def available() -> list[str]:
    return list(REGISTRY)


def resolve(name: str) -> PinnedCheckpoint:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown model name {name!r}; available: {', '.join(REGISTRY)}"
        ) from None


def gpu_budget_gb(name: str) -> float | None:
    """Per-model GPU memory cap from ``KVT_MAX_GPU_GB`` (e.g. ``"8B=12,14B=18"``), or None.

    Lets a model that doesn't fit beside its partner (e.g. 4B->8B, or 14B on a 24 GB card)
    keep its first layers on the GPU and stream the rest from CPU RAM. Execution stays on
    the GPU (accelerate offload hooks), so results are the same as fully-resident -- only
    slower.
    """

    for item in os.environ.get("KVT_MAX_GPU_GB", "").split(","):
        model, _, gb = item.partition("=")
        if model.strip() == name and gb.strip():
            return float(gb)
    return None


def load_tokenizer(name: str) -> Any:
    """The pinned tokenizer alone (same files/revision as load_model's), without loading any weights."""
    from transformers import AutoTokenizer  # lazy

    spec = resolve(name)
    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision, trust_remote_code=False)


def load_model(
    name: str,
    *,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    local_files_only: bool = False,
) -> LoadedCheckpoint:
    """Load a registered model pinned to one GPU, sharded over several
    (``device="cuda:0,1"``: balanced split over the listed GPUs, needed for q25-72B
    on 80 GB cards), or GPU+CPU-offloaded if it has a ``KVT_MAX_GPU_GB`` budget.

    ``KVT_SHARD="q25-72B=cuda:0,1;other=cuda:2,3"`` overrides ``device`` per model, so a
    pipeline that threads one device string everywhere (captures, fits, evals) can still
    place one big model on several GPUs. Cache tensors follow each layer's own device
    (kvt.arm._per_layer_devices / kvt.decode.decode_boundary)."""

    # KVT_YARN="factor=4" enables static YaRN rope scaling on EVERY model loaded through
    # this function (both A and B must share the scaling for a transfer to be coherent).
    # The pinned revision is unchanged; only the rotary tables and max positions scale.
    yarn = os.environ.get("KVT_YARN", "").strip()
    extra = None
    if yarn:
        factor = float(yarn.split("=")[-1])
        extra = {
            "rope_scaling": {"rope_type": "yarn", "factor": factor,
                              "original_max_position_embeddings": 32768},
            "max_position_embeddings": int(32768 * factor),
        }
    for item in os.environ.get("KVT_SHARD", "").split(";"):
        model, _, spec_dev = item.partition("=")
        if model.strip() == name and spec_dev.strip():
            device = spec_dev.strip()
            break
    if "," in device:
        import torch  # lazy

        indices = [int(part.split(":")[-1]) for part in device.split(",")]
        per_gpu = torch.cuda.get_device_properties(indices[0]).total_memory
        frac = float(os.environ.get("KVT_SHARD_FRAC", "0.72"))  # leave activation headroom: a 32k
        # prefill on 80 GB cards OOMs at 0.92 (observed on H100: weights balanced to ~74 GB/GPU)
        max_memory = {i: int(per_gpu * frac) for i in indices}
        max_memory["cpu"] = 0  # refuse silent CPU offload: fail loudly if the split does not fit
        return load_pinned_checkpoint(
            resolve(name),
            torch_dtype=dtype,
            device_map="balanced",
            local_files_only=local_files_only,
            extra_model_kwargs={"max_memory": max_memory, **(extra or {})},
        )
    budget = gpu_budget_gb(name)
    if budget is None:
        return load_pinned_checkpoint(
            resolve(name),
            torch_dtype=dtype,
            device_map={"": device},
            local_files_only=local_files_only,
            extra_model_kwargs=extra,
        )
    return load_pinned_checkpoint(
        resolve(name),
        torch_dtype=dtype,
        device_map=_offload_device_map(name, device, budget),
        local_files_only=local_files_only,
    )


def _offload_device_map(name: str, device: str, budget_gb: float) -> dict[str, str]:
    """Explicit GPU/CPU split: embeddings, final norm, rotary and lm_head always on `device`,
    then as many leading decoder layers as fit in `budget_gb`; trailing layers on "cpu"
    (accelerate streams them to `device` per forward)."""

    from transformers import AutoConfig  # lazy

    spec = resolve(name)
    cfg = AutoConfig.from_pretrained(spec.model_id, revision=spec.revision)
    h, m, layers = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    q, kv = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
    bytes_per = 2  # bf16
    layer_gb = (2 * h * q + 2 * h * kv + 3 * h * m) * bytes_per / 2**30
    embed_gb = cfg.vocab_size * h * bytes_per / 2**30 * (1 if cfg.tie_word_embeddings else 2)
    headroom_gb = 1.5  # activations / KV / allocator slack
    on_gpu = max(0, min(layers, int((budget_gb - embed_gb - headroom_gb) / layer_gb)))
    dmap = {"model.embed_tokens": device, "model.norm": device, "model.rotary_emb": device,
            "lm_head": device}
    dmap.update({f"model.layers.{i}": device if i < on_gpu else "cpu" for i in range(layers)})
    print(f"[offload] {name}: {on_gpu}/{layers} layers on {device} (~{layer_gb:.2f} GB each), "
          f"{layers - on_gpu} streamed from CPU")
    return dmap
