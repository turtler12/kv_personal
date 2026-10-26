"""Model registry: short names -> pinned checkpoints, plus a loader.

All same-family Qwen3 dense models share num_key_value_heads=8 and head_dim=128
(only layer/attention-head counts differ). The ERNIE 4.5 pair ("ernie-0.3B" -> "ernie-21B") has 2 -> 4 KV heads
(head_dim 128 both); kvt maps between any KV head counts at equal head_dim (kvt/arch.py: per-family geometry and
RoPE convention). Short names are not always "<size>B": parse pairs with :func:`split_pair`, sizes with
:func:`model_size_b`.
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
    # Qwen3.5/Qwen3.8 hybrid text backbones (3 Gated DeltaNet layers then 1 full-attention layer). The public
    # checkpoints are multimodal, but kvt/qwen35_loader.py loads Qwen3_5ForCausalLM only and validates the complete
    # text geometry. Both arms intentionally use the receiver's tokenizer and chat template.
    "qwen35-9B": PinnedCheckpoint(
        "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        expected_layers=32, expected_kv_heads=4, expected_head_dim=256,
        expected_rope_theta=10_000_000.0, expected_max_position_embeddings=262_144,
    ),
    "qwen38-27B": PinnedCheckpoint(
        "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        expected_layers=64, expected_kv_heads=4, expected_head_dim=256,
        expected_rope_theta=10_000_000.0, expected_max_position_embeddings=262_144,
    ),
    # 1025 specdec drafts (campaign/SPECDEC_QWEN38_27B_TO_QWEN35_0P8B_SWEEP.md): small Qwen3.5 hybrids with the
    # same 3 DeltaNet + 1 full-attention pattern, head_dim 256, partial rotary 64. 2 KV heads, 16 DeltaNet value
    # heads (vs 48 on the 27B source). Both arms use the Qwen3.8-27B verifier tokenizer (qwen35_loader).
    "qwen35-0.8B": PinnedCheckpoint(
        "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17",
        expected_layers=24, expected_kv_heads=2, expected_head_dim=256,
        expected_rope_theta=10_000_000.0, expected_max_position_embeddings=262_144,
    ),
    "qwen35-2B": PinnedCheckpoint(
        "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc",
        expected_layers=24, expected_kv_heads=2, expected_head_dim=256,
        expected_rope_theta=10_000_000.0, expected_max_position_embeddings=262_144,
    ),
    # 1018 non-Qwen pair (ERNIE 4.5, both native in transformers >= 4.54): interleaved RoPE (kvt/arch.py),
    # rope_theta 5e5, full attention, vocab 103,424. Source 2 KV heads -> receiver 4 KV heads (head_dim 128 both;
    # the 21B config has no head_dim: 2560 / 20 heads). The receiver is MoE (64 experts top-6, 3B active).
    "ernie-0.3B": PinnedCheckpoint(
        "baidu/ERNIE-4.5-0.3B-PT", "b565cf6caebdb7a1eadf00100857b1ed5e044f12",
        expected_layers=18, expected_kv_heads=2, expected_head_dim=128, expected_rope_theta=500_000.0,
    ),
    "ernie-21B": PinnedCheckpoint(
        "baidu/ERNIE-4.5-21B-A3B-PT", "87db95487941cb39592ee0abca3b9155a6d19c5c",
        expected_layers=28, expected_kv_heads=4, expected_head_dim=128, expected_rope_theta=500_000.0,
    ),
    # 1018 Mistral pair (Mistral3ForConditionalGeneration checkpoints; kvt/mistral3.py loads the TEXT model on
    # transformers 4.57 as "ministral3" = Mistral + Llama-4 query scaling, half-split RoPE with yarn). Source 26 layers
    # x 8 KV heads; receiver 88 layers x 8 KV heads, FP8 weights dequantized to bf16, spread over the visible GPUs
    # (KVT_RECEIVER_GPUS). Both use the 128B's tokenizer.json (kvt.mistral3.load_tokenizer).
    "ministral-3B": PinnedCheckpoint(
        "mistralai/Ministral-3-3B-Instruct-2512-BF16", "b6d637bef2393152b3da2b2fde72eecdee30557e",
        expected_layers=26, expected_kv_heads=8, expected_head_dim=128, expected_rope_theta=1_000_000.0,
    ),
    "mistral-128B": PinnedCheckpoint(
        "mistralai/Mistral-Medium-3.5-128B", "22b2b868a15677cfa6061277ed2f653d1349a9ab",
        expected_layers=88, expected_kv_heads=8, expected_head_dim=128, expected_rope_theta=1_000_000.0,
    ),
    # 1018 GLM-5 pair (transformers >= 5.15 only: kvt/glm5.py, the /opt/kv-venv5 venv). Compressed MLA caches
    # (latent 512 + rope key 64 per layer, interleaved RoPE); "kv heads" / head_dim below are the configs' nominal
    # values (num_key_value_heads, qk_rope_head_dim / head_dim), not the cache geometry. Source GLM-4.7-Flash (bf16,
    # 31.2B MoE, 47 layers, rope theta 1e6) -> receiver GLM-5.3 (FP8 e4m3 blocks as stored, 753B MoE, 78 layers + MTP
    # layer not loaded, rope theta 8e6, DSA indexer). One tokenizer (byte-identical tokenizer.json, vocab 154,880).
    "glm4.7-flash": PinnedCheckpoint(
        "zai-org/GLM-4.7-Flash", "7dd20894a642a0aa287e9827cb1a1f7f91386b67",
        expected_layers=47, expected_kv_heads=20,
    ),
    "glm5.3": PinnedCheckpoint(
        "zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844",
        expected_layers=78, expected_kv_heads=64,
    ),
}
# short names loaded by a kvt loader instead of AutoModelForCausalLM (configs transformers 4.57 cannot build / GLM-5:
# transformers 5.x, FP8 receiver over several GPUs, shared tokenizer)
CUSTOM_LOADERS: dict[str, str] = {
    "qwen35-9B": "qwen35_text", "qwen38-27B": "qwen35_text",
    "qwen35-0.8B": "qwen35_text", "qwen35-2B": "qwen35_text",
    "ministral-3B": "mistral3", "mistral-128B": "mistral3",
    "glm4.7-flash": "glm5", "glm5.3": "glm5",
}

# Calibration corpus the ridge mapper is always trained on.
# id_key matches the original config (configs/kv-transfer/*.yaml data.calibration.id_key).
# 1017 big->small FUSION (kvt/fusion.py): "<big>&<small>" = a dual-prefill source (the big model's cache, then the small
# model's own cache of the same prefix). resolve() gives the big model's pin (tokenizer / revision / source model id).
DUAL: dict[str, tuple[str, str]] = {"8B&1.7B": ("8B", "1.7B")}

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


def model_size_b(name: str) -> float:
    """Parameter count in billions from a short name: the first "<number>B" in it ("1.7B" -> 1.7, "ernie-21B" -> 21,
    "8B&1.7B" -> 8); 0.0 when there is none."""
    import re

    match = re.search(r"([0-9]+(?:\.[0-9]+)?)[Bb]", name)
    return float(match.group(1)) if match else 0.0


def split_pair(pair: str) -> tuple[str, str]:
    """``"A-B"`` / ``"A->B"`` / ``"A-to-B"`` -> ``(A, B)``. A plain ``"1.7B-8B"`` splits on its single dash (as
    before); a name containing dashes (``"ernie-0.3B-ernie-21B"``) splits at the unique point where both halves are
    known model names."""
    for sep in ("->", "-to-"):
        if sep in pair:
            a, b = pair.split(sep, 1)
            return a, b
    parts = pair.split("-")
    if len(parts) == 2:
        return parts[0], parts[1]
    known = set(REGISTRY) | set(DUAL)

    def is_model(n: str) -> bool:
        return n in known or n.split("+lora:", 1)[0] in known

    hits = [("-".join(parts[:i]), "-".join(parts[i:])) for i in range(1, len(parts))]
    hits = [h for h in hits if is_model(h[0]) and is_model(h[1])]
    if len(hits) != 1:
        raise ValueError(f"cannot split model pair {pair!r} into two registered model names")
    return hits[0]


def resolve(name: str) -> PinnedCheckpoint:
    if "+lora:" in name:  # "<model>+lora:<name>" = that model with a reasoning-store LoRA merged (same pin)
        return resolve(name.split("+lora:", 1)[0])
    if name in DUAL:
        return REGISTRY[DUAL[name][0]]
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
    loader = CUSTOM_LOADERS.get(name.split("+lora:", 1)[0])
    if loader == "mistral3":
        from .mistral3 import load_tokenizer as mistral3_tokenizer

        return mistral3_tokenizer(local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1")
    if loader == "qwen35_text":
        from .qwen35_loader import load_tokenizer as qwen35_tokenizer

        return qwen35_tokenizer(local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1")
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
    """Load a registered model pinned to one GPU, or GPU+CPU-offloaded if it has a
    ``KVT_MAX_GPU_GB`` budget."""

    if "+lora:" in name:  # 1017 READER-LoRA: the base model with <name>.lora.safetensors merged (kvt.reason_sft)
        from .reason import reason_mapper_path
        from .reason_sft import merge_lora

        base_name, lora = name.split("+lora:", 1)
        b = load_model(base_name, device=device, dtype=dtype, local_files_only=local_files_only)
        merge_lora(b.model, reason_mapper_path(lora).with_suffix(".lora.safetensors"))
        return b
    if name in DUAL:  # dual-prefill source (kvt/fusion.py)
        from .fusion import DualPrefillModel

        big, small = (load_model(n, device=device, dtype=dtype, local_files_only=local_files_only) for n in DUAL[name])
        dual = DualPrefillModel(big.model, small.model).eval()
        dual.big_name, dual.small_name = DUAL[name]
        return LoadedCheckpoint(spec=big.spec, tokenizer=big.tokenizer, model=dual, config=big.config)
    if CUSTOM_LOADERS.get(name) == "mistral3":  # text model of a Mistral3 checkpoint (multi-GPU for the 128B)
        from .mistral3 import load_ministral3

        return load_ministral3(resolve(name), device=device, dtype=dtype, local_files_only=local_files_only)
    if CUSTOM_LOADERS.get(name) == "glm5":  # GLM-5 pair (transformers 5.x; FP8 receiver over KVT_RECEIVER_GPUS)
        from .glm5 import load_glm5

        return load_glm5(resolve(name), device=device, dtype=dtype, local_files_only=local_files_only)
    if CUSTOM_LOADERS.get(name) == "qwen35_text":  # text-only Qwen3.5/Qwen3.8, receiver tokenizer for both arms
        from .qwen35_loader import load_qwen35_text

        return load_qwen35_text(resolve(name), device=device, dtype=dtype, local_files_only=local_files_only)
    budget = gpu_budget_gb(name)
    if budget is None:
        return load_pinned_checkpoint(
            resolve(name),
            torch_dtype=dtype,
            device_map={"": device},
            local_files_only=local_files_only,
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
    head_dim = getattr(cfg, "head_dim", None) or h // cfg.num_attention_heads  # ERNIE-4.5-21B: no head_dim
    q, kv = cfg.num_attention_heads * head_dim, cfg.num_key_value_heads * head_dim
    if getattr(cfg, "moe_num_experts", None):  # ERNIE MoE: every expert + shared experts per layer (upper bound)
        m = cfg.moe_intermediate_size * (cfg.moe_num_experts + (getattr(cfg, "moe_num_shared_experts", 0) or 0))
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
