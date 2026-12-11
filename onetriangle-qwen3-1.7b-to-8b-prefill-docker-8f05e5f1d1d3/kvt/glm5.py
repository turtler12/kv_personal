"""GLM-5 pair (1018): GLM-4.7-Flash (``glm4_moe_lite``, 31B MoE, MLA) -> GLM-5.3 (``glm_moe_dsa``, 753B FP8 MoE, MLA +
DeepSeek sparse attention). Both need transformers >= 5.15 (``require_tf5``); this module is imported lazily, so every
other kvt path keeps running on transformers 4.57.

**Cache.** Both models cache the COMPRESSED MLA state per layer: ``keys`` = ``kv_a_layernorm(latent)`` [B, 1, T, 512]
(no RoPE) and ``values`` = the shared rope key [B, 1, T, 64] (interleaved RoPE applied); GLM-5.3 additionally keeps an
indexer key [B, T, 128] on its ``"full"`` indexer layers (``DynamicIndexedLayer.indexer_keys``; ``"shared"`` layers
reuse the previous full layer's top-k and keep none). :class:`RowCache` holds exactly that (a tuple of per-layer
(keys, values) pairs, so code reading ``cache[0][0].shape[2]`` sees the length, plus ``.indexer``); kvt.arm /
kvt.decode / kvt.reason dispatch to this module for these model types (:func:`is_glm5_model`), so the indexer keys are
never dropped by the legacy (k, v) conversions.

**Chunked prefill** (:func:`prefill`): the eager / SDPA DSA path materialises [B, S, 32, T] float32 indexer scores
(137 GB at S = T = 32k), so every prefill runs ``KVT_PREFILL_CHUNK`` (default 1024) queries at a time on the growing
cache -- causal attention and the per-query top-k over the keys before it are exactly what one full pass computes.

**Generation** (:func:`generate`, kvt.reason.generate's contract): continuous batching on a LEFT-PADDED DynamicCache.
Every row holds its live tokens at the right end; a 2-D attention mask hides the padding and each row has its own
position ids (the rope key carries its position, so where a key sits does not matter). When rows end, the batch cache
is rebuilt once: the live rows keep their windows, ended rows are refilled with the next jobs' prefix caches, and the
padded length shrinks to the longest live row. Eager decode (no CUDA graph). Sampling = kvt.reason's per-item streams
(a row's tokens do not depend on the batch, up to bf16 numerics).

**Loading** (:func:`load_glm5`): the receiver as stored (FP8 e4m3 128x128 blocks; transformers' fine-grained FP8)
over :func:`kvt.mistral3.receiver_devices` (``KVT_RECEIVER_GPUS``) with a layer-balanced device map
(:func:`balanced_device_map`); the source in bf16 on one GPU; one tokenizer (the GLM-5.3 pin; GLM-4.7-Flash's
tokenizer.json is byte-identical).
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

GLM5_MODEL_TYPES = frozenset({"glm_moe_dsa", "glm4_moe_lite"})
TOKENIZER_NAME = "glm5.3"  # registry name whose pinned tokenizer both GLM-5 pair models use
MIN_TRANSFORMERS = (5, 15)


def require_tf5() -> None:
    """Raise unless transformers >= 5.15 (GlmMoeDsa / Glm4MoeLite with the compressed MLA cache)."""
    import transformers

    parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if parts < MIN_TRANSFORMERS:
        raise RuntimeError(f"the GLM-5 pair needs transformers >= {'.'.join(map(str, MIN_TRANSFORMERS))} (found "
                           f"{transformers.__version__}); use the transformers-5 venv (/opt/kv-venv5)")


def is_glm5_model(model: Any) -> bool:
    config = getattr(model, "config", None)
    return str(getattr(config, "model_type", "") or "") in GLM5_MODEL_TYPES


# ---------------------------------------------------------------------------------------------- cache
class RowCache(tuple):
    """Per-layer ``(latent [B,1,T,512], rope key [B,1,T,64])`` pairs + ``indexer`` (per layer [B,T,128] or None)."""

    indexer: tuple

    def __new__(cls, pairs: Any, indexer: Any = None) -> "RowCache":
        obj = super().__new__(cls, tuple((k, v) for k, v in pairs))
        obj.indexer = tuple(indexer) if indexer is not None else (None,) * len(obj)
        if len(obj.indexer) != len(obj):
            raise ValueError(f"RowCache: {len(obj.indexer)} indexer entries for {len(obj)} layers")
        return obj

    @property
    def length(self) -> int:
        return int(self[0][0].shape[2])

    def detach(self) -> "RowCache":
        return RowCache([(k.detach(), v.detach()) for k, v in self],
                        [None if i is None else i.detach() for i in self.indexer])


def to_dynamic(model: Any, cache: RowCache | None) -> Any:
    """A DynamicCache of the model's layer types holding ``cache`` (the tensors are shared, not copied: the layers
    concatenate into new tensors, so ``cache`` is never modified)."""
    from transformers import DynamicCache

    dyn = DynamicCache(config=model.config)
    if cache is None:
        return dyn
    if len(dyn.layers) != len(cache):
        raise ValueError(f"cache has {len(cache)} layers, {type(model).__name__} has {len(dyn.layers)}")
    for layer, (k, v), idx in zip(dyn.layers, cache, cache.indexer):
        layer.lazy_initialization(k, v)
        layer.keys, layer.values = k, v
        if idx is not None:
            layer.lazy_initialization_indexer(idx)
            layer.indexer_keys = idx
    return dyn


def from_dynamic(dyn: Any) -> RowCache:
    return RowCache([(layer.keys, layer.values) for layer in dyn.layers],
                    [getattr(layer, "indexer_keys", None) for layer in dyn.layers])


def sync_all() -> None:
    """Synchronise every visible GPU. Called before ``torch.cuda.empty_cache()`` after freeing tensors that cross-device
    copies (receiver GPU -> stats GPU) may still be reading: the caching allocator ties a block's reuse only to its own
    stream, and with expandable segments empty_cache UNMAPS freed memory -- an in-flight peer copy then faults ("illegal
    memory access" at the next empty_cache, never reproducible under CUDA_LAUNCH_BLOCKING)."""
    import torch

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def input_device(model: Any) -> Any:
    return model.get_input_embeddings().weight.device


def prefill_chunk() -> int:
    return int(os.environ.get("KVT_PREFILL_CHUNK", "1024"))


def prefill(model: Any, ids: Any, cache: RowCache | None = None, *, chunk: int | None = None,
            ) -> tuple[Any, RowCache]:
    """(last-position logits [1, vocab], RowCache) of ``ids`` (list or [1, T] tensor) run on ``cache`` (None = from
    position 0), ``chunk`` queries at a time (default :func:`prefill_chunk`). ``cache`` is not modified."""
    import torch

    dev = input_device(model)
    ids_t = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1).to(dev)
    if ids_t.shape[1] < 1:
        raise ValueError("prefill needs at least one token")
    chunk = int(chunk or prefill_chunk())
    start = cache.length if cache is not None else 0
    dyn = to_dynamic(model, cache)
    out = None
    with torch.inference_mode():
        for s in range(0, ids_t.shape[1], chunk):
            piece = ids_t[:, s:s + chunk]
            pos = torch.arange(start + s, start + s + piece.shape[1], device=dev).unsqueeze(0)
            out = model(input_ids=piece, past_key_values=dyn, position_ids=pos, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1, :].detach(), from_dynamic(out.past_key_values)


class _Out:
    """The two fields kvt.decode / kvt.arm read off a forward output."""

    def __init__(self, logits: Any, past_key_values: Any) -> None:
        self.logits, self.past_key_values = logits, past_key_values


def forward_on_cache(model: Any, tail: Any, cache: RowCache) -> _Out:
    """kvt.decode.decode_boundary for a GLM-5 model: ``tail`` [1, T] on ``cache`` (chunked) -> logits [1, 1, V] and
    the extended RowCache (``cache`` itself unchanged)."""
    logits, rc = prefill(model, tail, cache)
    return _Out(logits.unsqueeze(1), rc)


# ---------------------------------------------------------------------------------------------- generation
def generate(model: Any, jobs: Any, *, slots: int, stop_ids: set[int], on_done: Callable[..., None],
             greedy: bool = False, sampling: dict | None = None, label: str = "", stop_loops: bool = True,
             **_ignored: Any) -> dict[str, float]:
    """kvt.reason.generate for GLM-5 models (see the module docstring); ``cache_len`` / ``compiled`` are ignored."""
    import gc

    import torch

    from .reason import _pick, _Row, _uniforms

    gc.collect()
    if getattr(model.config, "model_type", "") == "glm_moe_dsa":  # absorbed-MLA decode steps (kvt/glm5_absorb.py)
        from .glm5_absorb import install_absorbed_decode

        install_absorbed_decode(model)
    jobs = iter(jobs)
    dev = input_device(model)
    rows: list[Any] = [None] * slots
    lens = [0] * slots  # live cache positions per row (its window = the last lens[b] positions)
    feed, pos = [0] * slots, [0] * slots
    batch: RowCache | None = None
    stats = {"steps": 0, "live_row_steps": 0, "prefill_s": 0.0, "jobs": 0}

    def place(b: int) -> RowCache | None:
        """Next job for row ``b`` (refilled while a job ends on its first token); its prefix cache, or None (idle)."""
        rows[b], feed[b], pos[b], lens[b] = None, 0, 0, 0
        while (job := next(jobs, None)) is not None:
            t0 = time.time()
            lg, c = job.start()
            if not isinstance(c, RowCache):
                raise TypeError(f"job {job.key}: GLM-5 generation needs a RowCache prefix (got {type(c).__name__})")
            if c.length != job.length:
                raise ValueError(f"job {job.key}: prefix cache has {c.length} positions, expected {job.length}")
            row = _Row(job, None if greedy else _uniforms(job.seed, job.budget), stop_loops=stop_loops)
            u = None if greedy else torch.tensor(row.u[:1], device=lg.device)
            t = int(_pick(lg.reshape(1, -1), u, sampling)[0, 0])
            stats["prefill_s"] += time.time() - t0
            stats["jobs"] += 1
            if row.push(t, stop_ids):
                on_done(job, row.out, row.finished)
                continue
            rows[b], feed[b], pos[b], lens[b] = row, t, c.length, c.length
            return c
        return None

    def rebuild(old: RowCache | None, new: dict[int, RowCache]) -> RowCache | None:
        """The batch cache with every live row's window right-aligned (old rows from ``old``, placed rows from
        ``new``), padded on the left to the longest live row; idle rows keep one zero position (no empty softmax)."""
        live = [b for b in range(slots) if rows[b] is not None]
        if not live:
            return None
        width = max(lens[b] for b in live)
        ref = new[next(iter(new))] if new else old
        old_t = old.length if old is not None else 0
        pairs, index = [], []
        for li, (k_ref, v_ref) in enumerate(ref):
            k = k_ref.new_zeros((slots, 1, width, k_ref.shape[-1]))
            v = v_ref.new_zeros((slots, 1, width, v_ref.shape[-1]))
            i_ref = ref.indexer[li]
            ix = None if i_ref is None else i_ref.new_zeros((slots, width, i_ref.shape[-1]))
            for b in live:
                n = lens[b]
                if b in new:
                    src, lo, hi, row = new[b], 0, n, 0
                else:
                    src, lo, hi, row = old, old_t - n, old_t, b
                k[b, :, width - n:] = src[li][0][row, :, lo:hi].to(k.device)
                v[b, :, width - n:] = src[li][1][row, :, lo:hi].to(v.device)
                if ix is not None:
                    ix[b, width - n:] = src.indexer[li][row, lo:hi].to(ix.device)
            pairs.append((k, v))
            index.append(ix)
        return RowCache(pairs, index)

    def mask_for(width: int) -> Any:
        m = torch.zeros(slots, width + 1, dtype=torch.long, device=dev)
        for b in range(slots):
            m[b, width + 1 - (lens[b] + 1 if rows[b] is not None else 1):] = 1
        return m

    t_start, step = time.time(), 0
    try:
        placed = {b: c for b in range(slots) if (c := place(b)) is not None}
        batch = rebuild(None, placed)
        while batch is not None:
            width = batch.length
            dyn = to_dynamic(model, batch)
            with torch.inference_mode():
                o = model(input_ids=torch.tensor(feed, device=dev)[:, None], attention_mask=mask_for(width),
                          position_ids=torch.tensor(pos, device=dev)[:, None], past_key_values=dyn, use_cache=True,
                          logits_to_keep=1)
            logits = o.logits[:, -1, :]
            u = None if greedy else torch.tensor([r.u[len(r.out)] if r else 0.5 for r in rows], device=logits.device)
            nxt = _pick(logits, u, sampling)[:, 0].tolist()
            batch = from_dynamic(o.past_key_values)
            del o, dyn
            step += 1
            live = sum(r is not None for r in rows)
            stats["steps"], stats["live_row_steps"] = step, stats["live_row_steps"] + live
            for b in range(slots):
                if rows[b] is not None:
                    lens[b] += 1
            ended = []
            for b, r in enumerate(rows):
                if r is None:
                    continue
                if r.push(nxt[b], stop_ids):
                    on_done(r.job, r.out, r.finished)
                    ended.append(b)
                else:
                    feed[b], pos[b] = nxt[b], pos[b] + 1
            if ended:
                placed = {b: c for b in ended if (c := place(b)) is not None}
                batch = rebuild(batch, placed)
            if step % 1024 == 0:
                el = time.time() - t_start
                print(f"[glm5] {label} step {step}: {live}/{slots} rows live, {stats['jobs']} started, "
                      f"{1000 * (el - stats['prefill_s']) / step:.1f} ms/step, width {width}", flush=True)
    finally:
        batch = None
    stats["wall_s"] = time.time() - t_start
    stats["slots"], stats["cache_len"] = slots, 0
    return stats


# ---------------------------------------------------------------------------------------------- loading
def layer_bytes(cfg: Any, *, bytes_per: float = 2.0) -> list[float]:
    """Estimated weight bytes per decoder layer (MLA attention [+ DSA indexer] + dense MLP or routed + shared experts)."""
    h, nh = int(cfg.hidden_size), int(cfg.num_attention_heads)
    nope, rope, vd = int(cfg.qk_nope_head_dim), int(cfg.qk_rope_head_dim), int(cfg.v_head_dim)
    kvl, ql = int(cfg.kv_lora_rank), int(getattr(cfg, "q_lora_rank", 0) or 0)
    q = (h * ql + ql * nh * (nope + rope)) if ql else h * nh * (nope + rope)
    attn = q + h * (kvl + rope) + kvl * nh * (nope + vd) + nh * vd * h
    types = list(getattr(cfg, "indexer_types", None) or [])
    idx = h * int(getattr(cfg, "index_head_dim", 0) or 0) + ql * int(getattr(cfg, "index_n_heads", 0) or 0) * int(
        getattr(cfg, "index_head_dim", 0) or 0)
    dense = 3 * h * int(cfg.intermediate_size)
    moe = 3 * h * int(cfg.moe_intermediate_size) * (int(cfg.n_routed_experts) + int(cfg.n_shared_experts or 0))
    mlp_types = list(getattr(cfg, "mlp_layer_types", None) or [])
    first_dense = int(getattr(cfg, "first_k_dense_replace", 0) or 0)
    out = []
    for i in range(int(cfg.num_hidden_layers)):
        is_dense = mlp_types[i] == "dense" if mlp_types else i < first_dense
        full = bool(types) and types[i] == "full"
        out.append(bytes_per * (attn + (idx if full else 0) + (dense if is_dense else moe)))
    return out


def balanced_device_map(sizes: list[float], devices: list[str], *, embed_bytes: float = 0.0, head_bytes: float = 0.0,
                        first_share: float | None = None) -> dict[str, str]:
    """Module -> device: decoder layers in contiguous blocks so each device's bytes (embeddings on the first, final
    norm + lm_head on the last) approach its share; the first device holds a ``first_share`` fraction of a full share
    (``KVT_RECEIVER_GPU0_SHARE``, default 0.6: it also holds the source model and the map) when there are several. A
    layer goes to the device whose cumulative share contains the layer's byte midpoint (monotone -> contiguous)."""
    if not devices:
        raise ValueError("no devices")
    if first_share is None:
        first_share = float(os.environ.get("KVT_RECEIVER_GPU0_SHARE", "0.6"))
    n_dev = len(devices)
    weights = [first_share if (i == 0 and n_dev > 1) else 1.0 for i in range(n_dev)]
    total = embed_bytes + sum(sizes) + head_bytes
    bounds, acc = [], 0.0
    for w in weights:
        acc += w / sum(weights)
        bounds.append(acc * total)
    dmap = {"model.embed_tokens": devices[0], "model.rotary_emb": devices[0]}
    at, dev = embed_bytes, 0
    for j, b in enumerate(sizes):
        while dev < n_dev - 1 and at + b / 2 > bounds[dev]:
            dev += 1
        dmap[f"model.layers.{j}"] = devices[dev]
        at += b
    dmap.update({"model.norm": devices[-1], "lm_head": devices[-1]})
    return dmap


def device_map_for(cfg: Any, devices: list[str], *, fp8: bool, first_share: float | None = None) -> dict[str, str]:
    vocab = 2.0 * int(cfg.vocab_size) * int(cfg.hidden_size)  # embeddings / lm_head stay bf16
    return balanced_device_map(layer_bytes(cfg, bytes_per=1.0 if fp8 else 2.0), devices, embed_bytes=vocab,
                               head_bytes=0.0 if getattr(cfg, "tie_word_embeddings", False) else vocab,
                               first_share=first_share)


# The fine-grained FP8 Triton linear (transformers' fp8_linear -> kernels-community/finegrained-fp8 matmul) indexes
# its output with 32-bit offsets: rows x out_features >= 2^31 writes out of bounds ("CUDA error: an illegal memory
# access", reproduced on an H200 at M = 74,898+ rows for N = 28,672; 2026-10-18). GLM-5.3's kv_b_proj (N = 64 x
# (192 + 256)) runs over EVERY cached latent in expand_kv, so a decode batch of B rows over T cached tokens crosses it
# at B x T >= 74,898 (e.g. 25 x 3k). install_fp8_row_chunking() splits such calls into row blocks below the limit:
# exact (the kernel quantises activations per row and the rows are independent).
FP8_MAX_OUT_ELEMS = 2**31 - 1


def install_fp8_row_chunking() -> None:
    """Wrap transformers' module-level ``fp8_linear`` (used by FP8Linear and the eager FP8Experts loop) so that no
    single kernel call writes >= FP8_MAX_OUT_ELEMS output elements (idempotent)."""
    import torch
    from transformers.integrations import finegrained_fp8 as f8

    orig = f8.fp8_linear
    if getattr(orig, "_kvt_row_chunked", False):
        return

    def fp8_linear(input: Any, weight: Any, weight_scale_inv: Any, block_size: Any = None, bias: Any = None,
                   activation_scale: Any = None, allow_deepgemm: bool = True) -> Any:
        n, k = int(weight.shape[0]), int(input.shape[-1])
        rows = input.numel() // max(k, 1)
        if rows * n <= FP8_MAX_OUT_ELEMS:
            return orig(input, weight, weight_scale_inv, block_size, bias, activation_scale, allow_deepgemm)
        step = max(1, FP8_MAX_OUT_ELEMS // n)
        x = input.reshape(rows, k)
        out = torch.cat([orig(x[i:i + step], weight, weight_scale_inv, block_size, bias, activation_scale,
                              allow_deepgemm) for i in range(0, rows, step)])
        return out.reshape(*input.shape[:-1], out.shape[-1])

    fp8_linear._kvt_row_chunked = True
    fp8_linear._kvt_orig = orig
    f8.fp8_linear = fp8_linear


# module-name suffixes stored in BF16 (no weight_scale_inv) in GLM-5.3's FP8 checkpoint that its config does not
# exclude under transformers' names (see load_glm5)
BF16_IN_CHECKPOINT = ("indexer.weights_proj",)


def check_bf16_modules(model: Any) -> None:
    """Raise unless every BF16_IN_CHECKPOINT module of a loaded FP8 model kept a >1-byte weight (not an FP8Linear)."""
    bad = [n for n, m in model.named_modules() if n.endswith(BF16_IN_CHECKPOINT)
           and getattr(getattr(m, "weight", None), "element_size", lambda: 2)() < 2]
    if bad:
        raise RuntimeError(f"{len(bad)} modules stored in BF16 were loaded as FP8 (e.g. {bad[:3]}): "
                           "modules_to_not_convert did not reach the quantizer")


def load_tokenizer(*, local_files_only: bool = False) -> Any:
    from transformers import AutoTokenizer

    from .registry import resolve

    require_tf5()
    spec = resolve(TOKENIZER_NAME)
    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision, local_files_only=local_files_only)


def load_glm5(spec: Any, *, device: str = "cuda:0", dtype: str = "bfloat16", local_files_only: bool = False,
              devices: list[str] | None = None) -> Any:
    """A pinned GLM-5-pair checkpoint as a :class:`kvt.modeling.LoadedCheckpoint`: GLM-5.3 as stored (FP8) over the
    receiver GPUs, GLM-4.7-Flash in ``dtype`` on ``device``; SDPA attention; the shared tokenizer."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from .mistral3 import receiver_devices
    from .modeling import LoadedCheckpoint, assert_expected_shape, infer_model_shape

    require_tf5()
    rt = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float32": torch.float32}.get(dtype, dtype)
    cfg = AutoConfig.from_pretrained(spec.model_id, revision=spec.revision, local_files_only=local_files_only)
    assert_expected_shape(spec, infer_model_shape(cfg))
    fp8 = getattr(cfg, "quantization_config", None) is not None
    if fp8:
        # GLM-5.3's checkpoint stores the DSA indexer's weights_proj in BF16 (no weight_scale_inv), but its
        # modules_to_not_convert names it "self_attn.indexers_proj" -- not a module of transformers' tree
        # ("self_attn.indexer.weights_proj"), so the quantizer would build an FP8Linear with an uninitialised scale.
        # Keep every module whose checkpoint has no scale in bf16 (checked after loading, below).
        q = cfg.quantization_config
        skip = list((q.get("modules_to_not_convert") if isinstance(q, dict) else q.modules_to_not_convert) or [])
        for name in BF16_IN_CHECKPOINT:
            if name not in skip:
                skip.append(name)
        if isinstance(q, dict):
            q["modules_to_not_convert"] = skip
        else:
            q.modules_to_not_convert = skip
    receiver = cfg.model_type == "glm_moe_dsa"
    devs = devices if devices is not None else (receiver_devices(device) if receiver else [device])
    # the first receiver GPU takes a reduced share (KVT_RECEIVER_GPU0_SHARE) only when it also holds the source
    # (``device``); receiver GPUs 1-7 with the source on GPU 0 -> equal shares
    share = None if devs[0] == device else 1.0
    dmap = device_map_for(cfg, devs, fp8=fp8, first_share=share) if len(devs) > 1 else {"": devs[0]}
    model = AutoModelForCausalLM.from_pretrained(spec.model_id, revision=spec.revision, local_files_only=local_files_only,
                                                 config=cfg, device_map=dmap, dtype=rt,
                                                 attn_implementation="sdpa").eval()
    if fp8:
        check_bf16_modules(model)
        install_fp8_row_chunking()
    ix = next((m for m in model.modules() if type(m).__name__.endswith("Indexer")), None)
    if ix is not None:  # the DSA indexer's projections as loaded (weights_proj must stay bf16, wk is FP8)
        print(f"[glm5] indexer: weights_proj {type(ix.weights_proj).__name__} {ix.weights_proj.weight.dtype}, "
              f"wk {type(ix.wk).__name__} {ix.wk.weight.dtype}, wq_b {type(ix.wq_b).__name__} "
              f"{ix.wq_b.weight.dtype}", flush=True)
    print(f"[glm5] {spec.model_id}: {cfg.model_type}{' FP8' if fp8 else ''} over {sorted(set(dmap.values()))}",
          flush=True)
    return LoadedCheckpoint(spec=spec, tokenizer=load_tokenizer(local_files_only=local_files_only), model=model,
                            config=cfg, model_kwargs={"device_map": dmap, "dtype": rt})
