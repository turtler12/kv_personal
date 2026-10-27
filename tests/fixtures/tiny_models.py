"""Tiny random-weight transformers 5.20.1 checkpoints, one per model family kvt supports, each with a matching tiny
:class:`~kvt.config.schema.ModelSpec` and the :class:`~kvt.models.base.CacheSpec` its adapter must report.

Families (``RECIPES``; the real model each one mirrors is in its ``note``):

* ``qwen3``         Qwen3ForCausalLM: GQA, ``q_norm`` / ``k_norm``, half-split RoPE.
* ``mistral3``      Mistral3ForConditionalGeneration with a tiny Pixtral tower (the real Mistral-Medium-3.5 /
                    Ministral-3 layout): the text model is ``ministral3`` with yarn RoPE (attention_scaling 1.416) and
                    the Llama-4 query scaling ``beta = 0.1`` with ``original_max_position_embeddings = 16``, so the
                    position-dependent query scale is active inside a 40-token test sequence. Weight keys use the
                    128B checkpoint layout (``model.language_model.*``, ``model.vision_tower.*``, ``lm_head.*``),
                    so the spec carries ``skip_modules`` and ``weight_key_remap`` like
                    ``configs/models/mistral-128b.toml``.
* ``glm4_moe_lite`` Glm4MoeLiteForCausalLM (GLM-4.7-Flash): MLA (latent + rope key), MoE (every expert active).
* ``glm_moe_dsa``   GlmMoeDsaForCausalLM (GLM-5.3): MLA + DSA indexer, indexer keys on the "full" layers only;
                    ``index_topk`` larger than any contract sequence, so the indexer runs and caches its keys but
                    selects every key.
* ``glm_moe_dsa_sparse`` the same with ``index_topk = 4`` and top-2-of-4 experts: sparse selection ACTIVE (16 indexer
                    heads, so a chunked and a full pass see no exact score ties, as in the old ``test_glm5.py``).
* ``hy_v3``         HYV3ForCausalLM (Hy3): GQA + MoE (router bias on the block, 1 shared expert, layer 0 dense; every
                    expert active); ``hy_v3_sparse`` top-2 of 4 (the bias picks experts).
* ``hunyuan_v1_dense`` HunYuanDenseV1ForCausalLM (Hunyuan-1.8B): GQA, q / k norm AFTER RoPE, NTK-alpha RoPE ("dynamic"
                    + alpha), tied embeddings. Both Hy families get random q / k norm weights (an all-ones key norm
                    would hide a missing norm-weight step of the RoPE strip).

ROUTING. Discrete top-k choices (MoE experts, DSA keys) turn bf16 rounding noise into logit jumps: a bf16 RoPE
strip / re-apply of the cache flips a near-tied choice and moves later logits by 30-60% of their range (measured on
these models with top-2-of-8 experts or ``index_topk = 4``), far above the <= 4% of a continuous model. A correct
adapter cannot avoid that, so the default fixtures keep every choice continuous (every expert active, dense DSA
selection) and the contract compares logits at bf16 tolerance; ``glm_moe_dsa_sparse`` (``TinyRecipe.discrete``) is
for checks that never compare logits across numeric paths (slot geometry, slot round trips, gradients) and for fp32
tests of the sparse path (agent B).

What a fixture is:

* A directory with ``config.json``, bf16 ``model.safetensors`` and a word-level tokenizer (``tokenizer.json``) over
  ``VOCAB`` ids: the family's special tokens first (pad / start / stop strings of its chat format), then fillers up to
  ``N_SPECIAL``, then plain tokens ``t<i>``. Tests feed token ids directly (:meth:`TinyModel.ids` draws from
  ``[N_SPECIAL, VOCAB)``); the tokenizer exists so ``ModelAdapter.load`` can load one.
* ``spec.hf_id`` / ``spec.tokenizer_id`` = that LOCAL directory and ``spec.revision`` a fixed 40-hex string:
  ``from_pretrained`` reads a local directory directly (the revision is ignored), so adapters must load through
  ``from_pretrained``-style calls that accept a path, never through hub-only APIs.
* Weights are drawn with a fixed seed per family (HF init with ``initializer_range`` = ``INIT_RANGE`` /
  ``MLA_INIT_RANGE``, larger than the HF default so attention is sharp and a RoPE / position bug
  moves the logits far beyond bf16 noise), rounded to bf16 and
  saved in bf16 (``dtype = bfloat16`` in config.json, as the real checkpoints). :meth:`TinyModel.reference` reloads
  them in bf16 or fp32 (lossless) as a plain HF causal LM: the reference for native logits and greedy ``generate``.
* Build time: 0.02-0.2 s per family once torch / transformers are imported (``build`` writes < 1 MB per family and
  reuses a directory it already wrote).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

from kvt.config.schema import ModelSpec
from kvt.models.base import AdapterKind, CacheSpec, Slot
from kvt.models.rope import rope_spec
from tests.fakes.fake_adapter import QWEN3_SAMPLING

__all__ = ["CONTEXT_MAX", "CONTINUOUS", "DSA_DENSE_TOPK", "DSA_SPARSE_TOPK", "INIT_RANGE", "MLA_INIT_RANGE",
           "N_SPECIAL", "RECIPES", "REL_TOL", "TINY", "VOCAB", "TinyModel", "TinyRecipe", "build",
           "build_all", "random_ids", "rel_err"]

VOCAB = 97
N_SPECIAL = 16           # ids < N_SPECIAL are special / filler tokens; random test ids avoid them
INIT_RANGE = 0.1         # GQA families
MLA_INIT_RANGE = 0.2     # MLA families: their 8-dim rope key needs sharper attention to show a position error
CONTEXT_MAX = 256

REL_TOL: dict[torch.dtype, float] = {torch.float32: 1e-4, torch.bfloat16: 0.08}
"""Logit tolerance of two numeric paths through one model, as ``rel_err`` (max abs diff / max abs reference). bf16:
a straightforward HF-backed adapter moves these models' logits by <= 4% (bf16 RoPE strip / re-apply of the cache, left
padding, chunking), while an off-by-one position moves them by >= 2 x REL_TOL (``tests/contract/test_tiny_fixtures``
pins that)."""


def rel_err(got: Tensor, ref: Tensor) -> float:
    """max |got - ref| / max |ref| in float32."""
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


def random_ids(n: int, seed: int, *, batch: int | None = None) -> Tensor:
    """``[n]`` (or ``[batch, n]``) int64 non-special token ids, deterministic in ``seed``."""
    g = torch.Generator().manual_seed(int(seed))
    shape = (n,) if batch is None else (batch, n)
    return torch.randint(N_SPECIAL, VOCAB, shape, generator=g, dtype=torch.long)


# ------------------------------------------------------------------------------------------------- HF configs
def _qwen3() -> nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=CONTEXT_MAX,
                      rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0}, tie_word_embeddings=False,
                      initializer_range=INIT_RANGE, pad_token_id=0, bos_token_id=None, eos_token_id=2)
    return Qwen3ForCausalLM(cfg)


_MISTRAL_ROPE = {"rope_type": "yarn", "type": "yarn", "rope_theta": 1_000_000.0, "factor": 64.0,
                 "original_max_position_embeddings": 16, "beta_fast": 4.0, "beta_slow": 1.0, "mscale": 1.0,
                 "mscale_all_dim": 0.0, "llama_4_scaling_beta": 0.1}


def _mistral3() -> nn.Module:
    from transformers import Ministral3Config, Mistral3Config, Mistral3ForConditionalGeneration, PixtralVisionConfig

    text = Ministral3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                            rope_parameters=dict(_MISTRAL_ROPE), tie_word_embeddings=False, sliding_window=None,
                            initializer_range=INIT_RANGE, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    vision = PixtralVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                 head_dim=8, image_size=28, patch_size=14, initializer_range=INIT_RANGE)
    cfg = Mistral3Config(text_config=text, vision_config=vision, image_token_index=10, tie_word_embeddings=False)
    return Mistral3ForConditionalGeneration(cfg)


def _random_qk_norms(model: nn.Module) -> nn.Module:
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name.endswith(("q_norm", "k_norm", "query_layernorm", "key_layernorm")):
                mod.weight.uniform_(0.5, 1.5)
    return model


def _hy_v3(experts_per_tok: int = 4) -> nn.Module:
    from transformers import HYV3Config, HYV3ForCausalLM

    cfg = HYV3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                     num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=4,
                     num_experts_per_tok=experts_per_tok, num_shared_experts=1, enable_moe_fp32_combine=False,
                     max_position_embeddings=CONTEXT_MAX, rope_parameters={"rope_type": "default", "rope_theta": 1e6},
                     tie_word_embeddings=False, initializer_range=INIT_RANGE, pad_token_id=0, bos_token_id=1,
                     eos_token_id=2)
    model = _random_qk_norms(HYV3ForCausalLM(cfg))
    with torch.no_grad():
        for layer in model.model.layers:
            if hasattr(layer.mlp, "e_score_correction_bias"):
                layer.mlp.e_score_correction_bias.uniform_(-0.1, 0.1)
    return model


def _hy_v3_sparse() -> nn.Module:
    return _hy_v3(2)


def _hunyuan_v1_dense() -> nn.Module:
    from transformers import HunYuanDenseV1Config, HunYuanDenseV1ForCausalLM

    rope = {"rope_type": "dynamic", "type": "dynamic", "rope_theta": 10_000.0, "alpha": 1000.0, "factor": 1.0,
            "beta_fast": 32, "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0}
    cfg = HunYuanDenseV1Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=CONTEXT_MAX, rope_parameters=rope, tie_word_embeddings=True,
                               initializer_range=INIT_RANGE, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return _random_qk_norms(HunYuanDenseV1ForCausalLM(cfg))


def _mla(experts_per_tok: int) -> dict[str, object]:
    return dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=24, qk_rope_head_dim=8,
                qk_nope_head_dim=8, v_head_dim=8, n_routed_experts=4, num_experts_per_tok=experts_per_tok,
                n_shared_experts=1, first_k_dense_replace=1, max_position_embeddings=CONTEXT_MAX,
                tie_word_embeddings=False, initializer_range=MLA_INIT_RANGE, pad_token_id=0, eos_token_id=[0, 3],
                rope_parameters={"rope_type": "default", "rope_theta": 10_000.0})


def _glm4_moe_lite() -> nn.Module:
    from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

    return Glm4MoeLiteForCausalLM(Glm4MoeLiteConfig(num_hidden_layers=3, **_mla(4)))


DSA_INDEXER_TYPES = ("full", "shared", "full", "shared")
DSA_DENSE_TOPK = 2 * 64          # > every contract sequence: the indexer runs but selects every key
DSA_SPARSE_TOPK = 4


def _dsa(index_topk: int, experts_per_tok: int) -> nn.Module:
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    # 16 indexer heads: no exact relu-zero ties in the top-k scores (old tests/kvt/test_glm5.py)
    cfg = GlmMoeDsaConfig(num_hidden_layers=len(DSA_INDEXER_TYPES), index_n_heads=16, index_head_dim=16,
                          index_topk=index_topk, indexer_types=list(DSA_INDEXER_TYPES), **_mla(experts_per_tok))
    return GlmMoeDsaForCausalLM(cfg)


def _glm_moe_dsa() -> nn.Module:
    return _dsa(DSA_DENSE_TOPK, 4)


def _glm_moe_dsa_sparse() -> nn.Module:
    return _dsa(DSA_SPARSE_TOPK, 2)


# ------------------------------------------------------------------------------------------------- recipes
@dataclass(frozen=True)
class TinyRecipe:
    """One tiny family: how to build it and the ModelSpec fields that mirror the real model."""

    name: str
    note: str
    adapter: AdapterKind
    make: Callable[[], nn.Module]
    seed: int
    specials: tuple[str, ...]           # special token strings at ids 0..len-1
    pad: int
    bos: int | None
    eos: tuple[int, ...]
    chat: str
    chat_options: dict[str, str]
    thinking: str
    seq_prefix: tuple[str, ...]
    rope: dict[str, str]
    text_prefix: str = ""               # VLM checkpoints: state-dict prefix of the text model ("" = plain causal LM)
    skip_modules: tuple[str, ...] = ()
    weight_key_remap: dict[str, str] = field(default_factory=dict)
    discrete: bool = False              # sparse top-k selection active (see ROUTING): bf16 noise can flip logits


_GQA_ROPE = {"k": "half", "v": "none"}
_DSA_ROPE = {"rope_k": "half", "latent": "none", "index": "half"}
_GLM_SPECIALS = ("<|endoftext|>", "[gMASK]", "<sop>", "<|user|>", "<|assistant|>", "<|system|>", "<|observation|>",
                 "<think>", "</think>")
_HY_SPECIALS = ("<｜hy_pad:opensource｜>", "<｜hy_begin_of_sentence:opensource｜>", "<｜hy_eos:opensource｜>",
                "<｜hy_User:opensource｜>", "<｜hy_Assistant:opensource｜>", "<think:opensource>", "</think:opensource>",
                "<｜reasoning_mode:opensource｜>", "<｜hy_place▁holder▁no▁2｜>")

RECIPES: dict[str, TinyRecipe] = {r.name: r for r in (
    TinyRecipe("qwen3", "Qwen3 (k_norm, half RoPE)", "gqa", _qwen3, 1,
               ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"), pad=0, bos=None, eos=(2,),
               chat="qwen3", chat_options={}, thinking="toggle", seq_prefix=(), rope=_GQA_ROPE),
    TinyRecipe("mistral3", "Mistral-Medium-3.5 / Ministral-3 (ministral3 text: yarn + llama-4 beta)", "gqa",
               _mistral3, 2, ("<unk>", "<s>", "</s>", "[INST]", "[/INST]"), pad=0, bos=1, eos=(2,),
               chat="mistral3", chat_options={}, thinking="never", seq_prefix=("<s>",), rope=_GQA_ROPE,
               text_prefix="model.language_model.", skip_modules=("vision_tower", "multi_modal_projector"),
               weight_key_remap={"model.language_model.": "model.", "lm_head.": "lm_head."}),
    TinyRecipe("glm4_moe_lite", "GLM-4.7-Flash (MLA)", "mla_dsa", _glm4_moe_lite, 5, _GLM_SPECIALS, pad=0,
               bos=None, eos=(0, 3), chat="glm4_flash", chat_options={}, thinking="always",
               seq_prefix=("[gMASK]", "<sop>"), rope={"rope_k": "half", "latent": "none"}),
    TinyRecipe("glm_moe_dsa", "GLM-5.3 (MLA + DSA indexer; dense selection, every expert active)", "mla_dsa",
               _glm_moe_dsa, 6, _GLM_SPECIALS, pad=0, bos=None, eos=(0, 3), chat="glm5",
               chat_options={"effort": "high"}, thinking="always", seq_prefix=("[gMASK]", "<sop>"), rope=_DSA_ROPE),
    TinyRecipe("glm_moe_dsa_sparse", "GLM-5.3 with SPARSE selection (index_topk 4, top-2 of 4 experts)", "mla_dsa",
               _glm_moe_dsa_sparse, 6, _GLM_SPECIALS, pad=0, bos=None, eos=(0, 3), chat="glm5",
               chat_options={"effort": "high"}, thinking="always", seq_prefix=("[gMASK]", "<sop>"), rope=_DSA_ROPE,
               discrete=True),
    TinyRecipe("hy_v3", "Hy3 (GQA + MoE, every expert active)", "gqa", _hy_v3, 7, _HY_SPECIALS, pad=0, bos=1,
               eos=(2,), chat="hy3", chat_options={"reasoning_effort": "high"}, thinking="toggle",
               seq_prefix=("<｜hy_begin_of_sentence:opensource｜>",), rope=_GQA_ROPE),
    TinyRecipe("hy_v3_sparse", "Hy3 with top-2 of 4 experts", "gqa", _hy_v3_sparse, 7, _HY_SPECIALS, pad=0, bos=1,
               eos=(2,), chat="hy3", chat_options={"reasoning_effort": "high"}, thinking="toggle",
               seq_prefix=("<｜hy_begin_of_sentence:opensource｜>",), rope=_GQA_ROPE, discrete=True),
    TinyRecipe("hunyuan_v1_dense", "Hunyuan-1.8B (norm after NTK-alpha RoPE, tied embeddings)", "gqa",
               _hunyuan_v1_dense, 8, _HY_SPECIALS, pad=0, bos=1, eos=(2,), chat="hy1", chat_options={},
               thinking="toggle", seq_prefix=("<｜hy_begin_of_sentence:opensource｜>",), rope=_GQA_ROPE),
)}

TINY: tuple[str, ...] = tuple(RECIPES)
CONTINUOUS: tuple[str, ...] = tuple(n for n, r in RECIPES.items() if not r.discrete)


# ------------------------------------------------------------------------------------------------- built fixture
@dataclass(frozen=True)
class TinyModel:
    """A built tiny checkpoint: ``path`` (local HF directory), ``spec`` (its ModelSpec), ``expected`` (the CacheSpec
    its adapter must report), ``rotary`` (the model's own float32 ``inv_freq`` and ``attention_scaling``)."""

    recipe: TinyRecipe
    path: Path
    spec: ModelSpec
    expected: CacheSpec
    inv_freq: Tensor
    attention_scaling: float

    @property
    def name(self) -> str:
        return self.recipe.name

    @property
    def pad_id(self) -> int:
        return self.recipe.pad

    @property
    def start_ids(self) -> tuple[int, ...]:
        """Token ids of ``spec.seq_prefix``."""
        return tuple(self.recipe.specials.index(t) for t in self.spec.seq_prefix)

    def ids(self, n: int, seed: int, *, batch: int | None = None) -> Tensor:
        return random_ids(n, seed + 1000 * self.recipe.seed, batch=batch)

    def hf_config(self):  # noqa: ANN201 - a transformers PretrainedConfig
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(str(self.path))

    def text_config(self):  # noqa: ANN201
        cfg = self.hf_config()
        return cfg.text_config if self.recipe.text_prefix else cfg

    def reference(self, dtype: torch.dtype = torch.float32) -> nn.Module:
        """The saved weights as a plain HF causal LM in ``dtype`` (eval mode, no grads). VLM checkpoints: the text
        model (``Ministral3ForCausalLM``) with the text weights remapped exactly as ``spec.weight_key_remap`` says."""
        from transformers import AutoModelForCausalLM

        if not self.recipe.text_prefix:
            model = AutoModelForCausalLM.from_pretrained(str(self.path), dtype=dtype)
        else:
            from safetensors.torch import load_file

            model = AutoModelForCausalLM.from_config(self.text_config(), dtype=dtype)
            sd = {}
            for k, v in load_file(str(self.path / "model.safetensors")).items():
                if any(f".{m}." in f".{k}" for m in self.spec.skip_modules):
                    continue
                for old, new in self.spec.weight_key_remap.items():
                    if k.startswith(old):
                        k = new + k[len(old):]
                        break
                sd[k] = v.to(dtype)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if unexpected or missing:
                raise RuntimeError(f"{self.name}: reference load mismatch: missing {missing}, unexpected {unexpected}")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def tokenizer(self):  # noqa: ANN201 - a transformers tokenizer
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(self.path))


def _revision(name: str, seed: int) -> str:
    """A fixed commit-like pin (ModelSpec requires >= 12 chars; local directories ignore it)."""
    return hashlib.sha1(f"kvt-tiny/{name}/{seed}".encode()).hexdigest()


def _seeded(make: Callable[[], nn.Module], seed: int) -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = make()
    model.eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())   # bf16-representable: bf16 and fp32 loads hold equal weights
    return model


def _write_tokenizer(r: TinyRecipe, path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    names = list(r.specials) + [f"<extra_{i}>" for i in range(len(r.specials), N_SPECIAL)]
    names += [f"t{i}" for i in range(N_SPECIAL, VOCAB)]
    tok = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(names)}, unk_token=names[0]))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token=names[r.pad], eos_token=names[r.eos[0]], unk_token=names[0],
        bos_token=None if r.bos is None else names[r.bos],
        additional_special_tokens=[t for t in names[:N_SPECIAL] if t not in {names[r.pad], names[r.eos[0]]}])
    fast.save_pretrained(str(path))


def _save(r: TinyRecipe, model: nn.Module, path: Path) -> None:
    if not r.text_prefix:
        model.save_pretrained(str(path))
        return
    # VLM: the real 128B checkpoint layout (in-memory tf5 names), not save_pretrained's legacy key conversion
    from safetensors.torch import save_file

    model.config.save_pretrained(str(path))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path / "model.safetensors"),
              metadata={"format": "pt"})


def _rotary(model: nn.Module, r: TinyRecipe) -> nn.Module:
    inner = model.model.language_model if r.text_prefix else model.model
    return inner.rotary_emb


def _expected(r: TinyRecipe, text_cfg: object) -> CacheSpec:
    """The slot geometry the adapter must report, from the HF config (convention from the recipe)."""
    n = int(text_cfg.num_hidden_layers)
    layers = tuple(range(n))
    if r.adapter == "gqa":
        hd = int(getattr(text_cfg, "head_dim", None) or text_cfg.hidden_size // text_cfg.num_attention_heads)
        kv = int(text_cfg.num_key_value_heads)
        rope = rope_spec(r.rope["k"], text_cfg, rotary_dim=hd)
        return CacheSpec(n_layers=n, slots=(Slot("k", kv * hd, kv, rope, layers), Slot("v", kv * hd, kv, None, layers)))
    dr = int(text_cfg.qk_rope_head_dim)
    il = text_cfg.model_type == "glm_moe_dsa" or bool(text_cfg.rope_interleave)   # R5: GLM-5.3 always interleaves
    slots = [Slot("rope_k", dr, 1, rope_spec(r.rope["rope_k"], text_cfg, rotary_dim=dr, rope_interleave=il), layers),
             Slot("latent", int(text_cfg.kv_lora_rank), 1, None, layers)]
    if "index" in r.rope:
        full = tuple(i for i, t in enumerate(text_cfg.indexer_types) if t == "full")
        slots.append(Slot("index", int(text_cfg.index_head_dim), 1, rope_spec(r.rope["index"], text_cfg,
                                                                               rotary_dim=dr, rope_interleave=il),
                          full, trainable=False))
    return CacheSpec(n_layers=n, slots=tuple(slots))


def _geometry(r: TinyRecipe, cache: CacheSpec) -> dict[str, int]:
    if r.adapter == "gqa":
        k = cache.slot("k")
        return {"layers": cache.n_layers, "kv_heads": k.heads, "head_dim": k.head_dim}
    g = {"layers": cache.n_layers, "latent": cache.slot("latent").width, "rope_k": cache.slot("rope_k").width}
    if "index" in cache.slot_names:
        g.update(index=cache.slot("index").width, index_layers=len(cache.slot("index").layers))
    return g


def build(name: str, root: Path) -> TinyModel:
    """Build (or reuse) the tiny ``name`` checkpoint under ``root/name`` and return its fixture."""
    r = RECIPES[name]
    path = Path(root) / name
    model = _seeded(r.make, r.seed)
    rotary = _rotary(model, r)
    inv_freq, scaling = rotary.inv_freq.detach().clone(), float(rotary.attention_scaling)   # fp32, as HF loads keep it
    model = model.to(torch.bfloat16)
    marker = path / "kvt_tiny.json"
    stamp = {"name": name, "seed": r.seed, "revision": _revision(name, r.seed)}
    if not (marker.exists() and json.loads(marker.read_text()) == stamp):
        path.mkdir(parents=True, exist_ok=True)
        _save(r, model, path)
        _write_tokenizer(r, path)
        marker.write_text(json.dumps(stamp))
    text_cfg = model.config.text_config if r.text_prefix else model.config
    expected = _expected(r, text_cfg)
    spec = ModelSpec(
        name=f"tiny-{name}", hf_id=str(path), revision=stamp["revision"], adapter=r.adapter, adapter_options={},
        tokenizer_id=str(path),
        tokenizer_revision=stamp["revision"], chat=r.chat, chat_options=dict(r.chat_options), thinking=r.thinking,
        seq_prefix=r.seq_prefix, weights="bf16", fp8_bwd_dtype=None, rope=dict(r.rope),
        geometry=_geometry(r, expected), context_max=CONTEXT_MAX, hf_cache="disk", sampling=QWEN3_SAMPLING,
        weight_gb=0.01, prefill_chunk=None, skip_modules=r.skip_modules, weight_key_remap=dict(r.weight_key_remap))
    return TinyModel(recipe=r, path=path, spec=spec, expected=expected, inv_freq=inv_freq, attention_scaling=scaling)


def build_all(root: Path, names: tuple[str, ...] = TINY) -> dict[str, TinyModel]:
    return {n: build(n, root) for n in names}
