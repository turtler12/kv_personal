"""FakeAdapter: a pure-torch toy causal LM behind the :class:`~kvt.models.base.ModelAdapter` ABC, so method, train,
eval and pipeline tests run without transformers models.

Two families, mirroring the real slot layouts (``kvt/models/base.py``):

* :class:`FakeAdapter` (kind ``gqa``): GQA attention; slots ``k`` (RoPE, ``half``) and ``v``, width
  ``kv_heads * head_dim``, ``heads = kv_heads``. Capabilities ATTENTION_OUTPUT, ATTENTION_SCORES, ATTENTION_PROBS.
* :class:`FakeMlaAdapter` (kind ``mla_dsa``): MLA attention over a shared ``latent`` (RMS-normed, no RoPE) and a
  one-head ``rope_k``; with ``index > 0`` an ``index`` slot (partial RoPE on the first ``rope_k`` dims,
  ``trainable=False``) on layers ``0, index_every, ...``. The toy indexer is a dense, differentiable score bias
  (``q_idx . k_idx / sqrt(index)`` added to every head's attention logits), not a top-k selection, so mapped index
  keys change the logits continuously. Capability ATTENTION_SCORES only (the others raise CapabilityError), as on
  the real MlaDsaAdapter.

The toy model: embedding -> per layer [RMSNorm -> attention -> ``o_proj`` -> residual -> RMSNorm -> SiLU MLP ->
residual] -> RMSNorm -> ``lm_head``. Weights ~ N(0, ``init_permille / 1000``) from a generator seeded by
``FakeConfig.seed``; no biases. The native cache (:class:`ToyCache`) stores slot tensors ``[B, T, width]`` with RoPE
applied (the model's "rotated keys") plus each column's absolute position, so ``to_slots`` strips RoPE at the stored
positions (exactly :class:`~kvt.models.rope.RotaryCodec`, the same codec the forward rotates with) and ``from_slots``
re-applies it at the given positions.

Specs: :func:`fake_spec` returns a ``ModelSpec`` whose ``hf_id`` is ``fake/<name>`` and whose ``geometry`` holds EVERY
FakeConfig field as an int (``FakeConfig.from_spec`` inverts it), so a spec alone rebuilds the identical model in any
process (pipeline subprocess steps). ``spec.weights`` stays ``"bf16"`` (the only dense Literal); the compute dtype is
``geometry["dtype_bits"]`` (32 = fp32 default, 16 = bf16). ``spec.rope`` names the RoPE convention.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass, fields
from typing import ClassVar, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from kvt.config.schema import ModelSpec, Sampling, SamplingProfiles
from kvt.models.base import (
    AdapterKind,
    AttnProbe,
    CacheSpec,
    Capability,
    ForwardOut,
    ModelAdapter,
    PerLayerTrace,
    Placement,
    RopeSpec,
    Slot,
    Slots,
)
from kvt.models.rope import RotaryCodec

__all__ = ["QWEN3_SAMPLING", "FakeAdapter", "FakeConfig", "FakeDecodeState", "FakeMlaAdapter", "FakeTokenizer",
           "ToyCache", "ToyLM", "fake_pair", "fake_spec"]

FAKE_PREFIX = "fake/"
N_FAKE_SPECIAL = 4          # ids 0..3: <pad>, <s>, </s>, <unk>
QWEN3_SAMPLING = SamplingProfiles(   # the Qwen3 card profiles (configs/models/qwen3-*.toml)
    think=Sampling(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
    nothink=Sampling(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0))


# ------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class FakeConfig:
    """Toy geometry. GQA uses ``heads``, ``kv_heads``, ``head_dim``; MLA uses ``heads``, ``head_dim`` (nope / value
    dim per head), ``latent``, ``rope_k`` and ``index`` / ``index_every`` (``index = 0``: no index slot)."""

    family: Literal["gqa", "mla_dsa"] = "gqa"
    layers: int = 3
    hidden: int = 32
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 8
    latent: int = 12
    rope_k: int = 4
    index: int = 8
    index_every: int = 2
    vocab: int = 61
    convention: Literal["half"] = "half"
    theta: int = 10_000
    seed: int = 0
    dtype_bits: int = 32
    init_permille: int = 300

    def __post_init__(self) -> None:
        if self.family not in ("gqa", "mla_dsa"):
            raise ValueError(f"unknown fake family {self.family!r}")
        if self.dtype_bits not in (16, 32):
            raise ValueError("dtype_bits is 16 (bf16) or 32 (fp32)")
        if self.family == "gqa" and self.heads % self.kv_heads:
            raise ValueError("heads must be a multiple of kv_heads")
        if self.family == "mla_dsa" and self.index and self.index < self.rope_k:
            raise ValueError("index width must cover the rope_k rotary dims")
        if self.vocab <= N_FAKE_SPECIAL:
            raise ValueError(f"vocab must exceed {N_FAKE_SPECIAL} special ids")

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32 if self.dtype_bits == 32 else torch.bfloat16

    @property
    def index_layers(self) -> tuple[int, ...]:
        if self.family != "mla_dsa" or not self.index:
            return ()
        return tuple(range(0, self.layers, self.index_every))

    def rope(self, rotary_dim: int) -> RopeSpec:
        return RopeSpec(convention=self.convention, rotary_dim=rotary_dim, theta=float(self.theta), scaling=None,
                        attention_scaling=1.0)

    def cache_spec(self) -> CacheSpec:
        layers = tuple(range(self.layers))
        if self.family == "gqa":
            w = self.kv_heads * self.head_dim
            return CacheSpec(n_layers=self.layers, slots=(
                Slot("k", w, self.kv_heads, self.rope(self.head_dim), layers),
                Slot("v", w, self.kv_heads, None, layers)))
        slots = [Slot("rope_k", self.rope_k, 1, self.rope(self.rope_k), layers),
                 Slot("latent", self.latent, 1, None, layers)]
        if self.index:
            slots.append(Slot("index", self.index, 1, self.rope(self.rope_k), self.index_layers, trainable=False))
        return CacheSpec(n_layers=self.layers, slots=tuple(slots))

    def geometry(self) -> dict[str, int]:
        """Every field as an int (``family`` / ``convention`` live in ``spec.adapter`` / ``spec.rope``)."""
        return {f.name: int(getattr(self, f.name)) for f in fields(self) if f.name not in ("family", "convention")}

    @classmethod
    def from_spec(cls, spec: ModelSpec) -> FakeConfig:
        if not spec.hf_id.startswith(FAKE_PREFIX):
            raise ValueError(f"{spec.name}: not a fake spec (hf_id {spec.hf_id!r})")
        rope_slot = "k" if spec.adapter == "gqa" else "rope_k"
        return cls(family=spec.adapter, convention=spec.rope[rope_slot], **dict(spec.geometry))


def fake_spec(cfg: FakeConfig, name: str | None = None, *, prefill_chunk: int | None = None) -> ModelSpec:
    """A ModelSpec that rebuilds ``cfg`` (``FakeAdapter.load``). The revision is a hash of the config, so two fakes
    with different weights never share an identity."""
    name = name or f"fake-{cfg.family}-{cfg.seed}"
    rev = hashlib.sha1(repr(sorted(asdict(cfg).items())).encode()).hexdigest()
    if cfg.family == "gqa":
        rope = {"k": cfg.convention, "v": "none"}
    else:
        rope = {"rope_k": cfg.convention, "latent": "none"} | ({"index": cfg.convention} if cfg.index else {})
    return ModelSpec(
        name=name, hf_id=FAKE_PREFIX + name, revision=rev, adapter=cfg.family, adapter_options={},
        tokenizer_id=FAKE_PREFIX + "tokenizer",
        tokenizer_revision="0" * 40, chat="qwen3", chat_options={}, thinking="toggle", seq_prefix=(), weights="bf16",
        fp8_bwd_dtype=None, rope=rope, geometry=cfg.geometry(), context_max=4096, hf_cache="disk",
        sampling=QWEN3_SAMPLING, weight_gb=0.01, prefill_chunk=prefill_chunk)


def fake_pair(family: Literal["gqa", "mla_dsa"] = "gqa", *, dtype_bits: int = 32) -> tuple[FakeConfig, FakeConfig]:
    """(source, receiver) configs of a toy pair with different depth and widths and a shared vocabulary. MLA mirrors
    GLM-4.7-Flash -> GLM-5.3: the source has no index slot, the receiver has one."""
    if family == "gqa":
        return (FakeConfig(family="gqa", layers=2, hidden=24, heads=2, kv_heads=1, head_dim=8, seed=10,
                           dtype_bits=dtype_bits),
                FakeConfig(family="gqa", layers=3, hidden=32, heads=4, kv_heads=2, head_dim=8, seed=11,
                           dtype_bits=dtype_bits))
    return (FakeConfig(family="mla_dsa", layers=2, hidden=24, heads=2, head_dim=6, latent=8, rope_k=4, index=0,
                       seed=12, dtype_bits=dtype_bits),
            FakeConfig(family="mla_dsa", layers=4, hidden=32, heads=4, head_dim=8, latent=12, rope_k=4, index=8,
                       index_every=2, seed=13, dtype_bits=dtype_bits))


class FakeTokenizer:
    """Character-level stand-in: ids ``N_FAKE_SPECIAL + ord(c) % (vocab - N_FAKE_SPECIAL)``; decode is lossy."""

    special = ("<pad>", "<s>", "</s>", "<unk>")

    def __init__(self, vocab: int) -> None:
        self.vocab_size = vocab
        self.pad_token_id, self.bos_token_id, self.eos_token_id, self.unk_token_id = 0, 1, 2, 3

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("kvt encodes with add_special_tokens=False")
        return [N_FAKE_SPECIAL + ord(c) % (self.vocab_size - N_FAKE_SPECIAL) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i < N_FAKE_SPECIAL:
                if not skip_special_tokens:
                    out.append(self.special[i])
            else:
                out.append(chr(32 + (i - N_FAKE_SPECIAL) % 95))
        return "".join(out)

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self.special.index(tokens) if tokens in self.special else self.unk_token_id
        return [self.convert_tokens_to_ids(t) for t in tokens]


# ------------------------------------------------------------------------------------------------- model
class _Rms(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: Tensor) -> Tensor:
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.weight


def _lin(i: int, o: int) -> nn.Linear:
    return nn.Linear(i, o, bias=False)


class ToyLayer(nn.Module):
    def __init__(self, cfg: FakeConfig, layer: int) -> None:
        super().__init__()
        h, H, hd = cfg.hidden, cfg.heads, cfg.head_dim
        self.ln1, self.ln2 = _Rms(h), _Rms(h)
        if cfg.family == "gqa":
            kv = cfg.kv_heads * hd
            self.q_proj, self.k_proj, self.v_proj = _lin(h, H * hd), _lin(h, kv), _lin(h, kv)
        else:
            self.q_nope, self.q_rope = _lin(h, H * hd), _lin(h, H * cfg.rope_k)
            self.kv_a, self.kv_norm, self.k_rope = _lin(h, cfg.latent), _Rms(cfg.latent), _lin(h, cfg.rope_k)
            self.uk, self.uv = _lin(cfg.latent, H * hd), _lin(cfg.latent, H * hd)
            if layer in cfg.index_layers:
                self.iq, self.ik = _lin(h, cfg.index), _lin(h, cfg.index)
        self.o_proj = _lin(H * hd, h)
        self.up, self.down = _lin(h, 2 * h), _lin(2 * h, h)


class ToyLM(nn.Module):
    def __init__(self, cfg: FakeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.hidden)
        self.layers = nn.ModuleList(ToyLayer(cfg, i) for i in range(cfg.layers))
        self.norm = _Rms(cfg.hidden)
        self.lm_head = _lin(cfg.hidden, cfg.vocab)
        g = torch.Generator().manual_seed(cfg.seed)
        std = cfg.init_permille / 1000
        with torch.no_grad():
            for name, p in self.named_parameters():
                if not name.endswith("weight") or p.ndim != 2:
                    continue
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 if name == "embed.weight" else std))
        self.to(cfg.dtype)
        self.requires_grad_(False)


# ------------------------------------------------------------------------------------------------- caches
class ToyCache:
    """Growable native cache: per layer, slot -> list of chunks [B, t, width] (RoPE applied), plus the absolute
    position of every column. Chunks are never modified, so a frozen (grad-carrying) prefix is extended without a
    copy of its tensors."""

    def __init__(self, n_layers: int) -> None:
        self.chunks: list[dict[str, list[Tensor]]] = [{} for _ in range(n_layers)]
        self.pos_chunks: list[Tensor] = []

    def get_seq_length(self, layer: int = 0) -> int:
        return sum(int(p.shape[1]) for p in self.pos_chunks)

    def positions(self) -> Tensor:
        """[B, S] int64 absolute positions of the columns."""
        return torch.cat(self.pos_chunks, dim=1)

    def tensor(self, layer: int, slot: str) -> Tensor | None:
        parts = self.chunks[layer].get(slot)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def batch_repeat_interleave(self, n: int) -> None:
        """Repeat every batch row ``n`` times (row-major), as a transformers ``Cache`` does (``clone_cache``)."""
        self.chunks = [{s: [t.repeat_interleave(n, 0) for t in parts] for s, parts in layer.items()}
                       for layer in self.chunks]
        self.pos_chunks = [p.repeat_interleave(n, 0) for p in self.pos_chunks]

    def append(self, layer: int, new: dict[str, Tensor]) -> dict[str, Tensor]:
        out = {}
        for slot, t in new.items():
            self.chunks[layer].setdefault(slot, []).append(t)
            out[slot] = self.tensor(layer, slot)
        return out


@dataclass
class _Record:
    """What one forward records per layer (only the requested kinds)."""

    layers: frozenset[int]
    o_in_last: bool = False
    probe: bool = False
    probs: bool = False
    attn_out: bool = False
    hidden: bool = False
    out: dict[str, dict[int, Tensor]] | None = None

    def put(self, kind: str, layer: int, t: Tensor) -> None:
        if self.out is None:
            self.out = {}
        self.out.setdefault(kind, {})[layer] = t


# ------------------------------------------------------------------------------------------------- adapter
class FakeAdapter(ModelAdapter):
    """GQA toy adapter (see the module docstring). Build with :meth:`build` or ``load(fake_spec(cfg), placement)``."""

    capabilities: ClassVar[Capability] = (Capability.ATTENTION_OUTPUT | Capability.ATTENTION_SCORES
                                          | Capability.ATTENTION_PROBS)
    engine: ClassVar[Literal["ring", "padded"]] = "ring"
    kind: ClassVar[AdapterKind] = "gqa"

    cfg: FakeConfig
    train: bool

    # ---------------------------------------------------------------- construction
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: object) -> CacheSpec:
        cfg = FakeConfig.from_spec(spec)
        if isinstance(hf_config, FakeConfig) and hf_config != cfg:
            raise ValueError(f"{spec.name}: hf_config {hf_config} does not match the spec geometry")
        if cfg.family != cls.kind:
            raise ValueError(f"{cls.__name__} serves {cls.kind}, spec is {cfg.family}")
        return cfg.cache_spec()

    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> FakeAdapter:
        self = cls.__new__(cls)
        self.cfg = FakeConfig.from_spec(spec)
        self.spec = spec
        self.cache = cls.cache_spec_for(spec, self.cfg)
        self.placement = placement
        device = torch.device(placement.devices[0])
        self.model = ToyLM(self.cfg).to(device).eval()
        self.layer_devices = tuple(device for _ in range(self.cfg.layers))
        self.tok = FakeTokenizer(self.cfg.vocab)
        self.prefill_chunk = prefill_chunk
        self.train = train
        self._capture: tuple[PerLayerTrace, frozenset[int], bool, bool, bool] | None = None
        self._codecs = {s.name: RotaryCodec(s.rope, s.head_dim if s.name != "index" else s.width)
                        for s in self.cache.slots if s.rope is not None}
        self._q_codec = RotaryCodec(self.cfg.rope(self.cfg.head_dim if cls.kind == "gqa" else self.cfg.rope_k),
                                    self.cfg.head_dim if cls.kind == "gqa" else self.cfg.rope_k)
        return self

    @classmethod
    def layout_only(cls, spec: ModelSpec, device: str = "cpu") -> FakeAdapter:
        """``load`` without the toy weights (``model`` None): packs prefixes, never runs a forward."""
        self = cls.load(spec, Placement((device,)))
        self.model = None   # type: ignore[assignment]
        self.weightless = True   # type: ignore[misc]
        return self

    def cache_rows(self, cache: ToyCache, length: int) -> Slots:
        out: Slots = {s.name: [None] * self.cfg.layers for s in self.cache.slots}
        for s in self.cache.slots:
            for layer in s.layers:
                t = cache.tensor(layer, s.name)
                assert t is not None
                out[s.name][layer] = t[0, :length].detach().cpu()
        return out

    @classmethod
    def build(cls, cfg: FakeConfig | None = None, *, name: str | None = None, train: bool = False,
              prefill_chunk: int | None = None) -> FakeAdapter:
        """Shortcut: ``load(fake_spec(cfg), Placement(("cpu",)))`` (default config of this class's family)."""
        cfg = cfg or FakeConfig(family=cls.kind)
        return cls.load(fake_spec(cfg, name), Placement(("cpu",)), train=train, prefill_chunk=prefill_chunk)

    @property
    def dtype(self) -> torch.dtype:
        return self.cfg.dtype

    def new_cache(self, batch: int = 1) -> ToyCache:
        return ToyCache(self.cfg.layers)

    def decoder_layers(self) -> list[nn.Module]:
        return list(self.model.layers)

    # ---------------------------------------------------------------- the toy forward
    def _rope(self, slot: str, x: Tensor, pos: Tensor, inverse: bool) -> Tensor:
        codec = self._codecs[slot]
        if slot == "index":   # partial: one head of width `index`, rotary on the first rope_k dims
            return codec.strip(x, pos) if inverse else codec.apply(x, pos)
        return codec.strip_slot(x, pos) if inverse else codec.apply_slot(x, pos)

    def _new_kv(self, layer: int, x: Tensor, pos: Tensor) -> dict[str, Tensor]:
        """This chunk's native slot tensors [B, T, width] (RoPE applied at ``pos`` [B, T])."""
        m = self.model.layers[layer]
        if self.kind == "gqa":
            return {"k": self._rope("k", m.k_proj(x), pos, False), "v": m.v_proj(x)}
        out = {"rope_k": self._rope("rope_k", m.k_rope(x), pos, False), "latent": m.kv_norm(m.kv_a(x))}
        if layer in self.cfg.index_layers:
            out["index"] = self._rope("index", m.ik(x), pos, False)
        return out

    def _attend(self, layer: int, x: Tensor, pos: Tensor, kv: dict[str, Tensor], allowed: Tensor
                ) -> tuple[Tensor, Tensor, Tensor]:
        """(o_proj input [B, T, H*hd], probs [B, H, T, S], RoPE'd queries [B, H, T, d]) over keys ``kv``."""
        cfg, m = self.cfg, self.model.layers[layer]
        B, T, _ = x.shape
        H, hd, dt = cfg.heads, cfg.head_dim, self.dtype
        if self.kind == "gqa":
            q = m.q_proj(x).view(B, T, H, hd).transpose(1, 2)
            q = self._q_codec.apply(q, pos)
            S = kv["k"].shape[1]
            k = kv["k"].to(dt).view(B, S, cfg.kv_heads, hd).transpose(1, 2).repeat_interleave(H // cfg.kv_heads, 1)
            v = kv["v"].to(dt).view(B, S, cfg.kv_heads, hd).transpose(1, 2).repeat_interleave(H // cfg.kv_heads, 1)
            scores = (q @ k.transpose(-1, -2)) * hd ** -0.5
        else:
            dr = cfg.rope_k
            lat = kv["latent"].to(dt)
            S = lat.shape[1]
            qn = m.q_nope(x).view(B, T, H, hd).transpose(1, 2)
            q = self._q_codec.apply(m.q_rope(x).view(B, T, H, dr).transpose(1, 2), pos)
            kn = m.uk(lat).view(B, S, H, hd).transpose(1, 2)
            v = m.uv(lat).view(B, S, H, hd).transpose(1, 2)
            kr = kv["rope_k"].to(dt)[:, None]                                    # [B, 1, S, dr]
            scores = (qn @ kn.transpose(-1, -2) + q @ kr.transpose(-1, -2)) * (hd + dr) ** -0.5
            if layer in cfg.index_layers:
                iq = self._rope("index", m.iq(x), pos, False)
                scores = scores + ((iq @ kv["index"].to(dt).transpose(-1, -2)) * cfg.index ** -0.5)[:, None]
        scores = scores.masked_fill(~allowed[:, None], torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores.float(), dim=-1).to(dt)
        o_in = (probs @ v).transpose(1, 2).reshape(B, T, H * hd)
        return o_in, probs, q

    def _run(self, ids: Tensor, pos: Tensor, kv_of: Callable[[int, dict[str, Tensor]], dict[str, Tensor]],
             allowed: Tensor, rec: _Record | None) -> Tensor:
        """Hidden states after the final norm [B, T, d]; ``kv_of(layer, new)`` stores the chunk, returns every key."""
        h = self.model.embed(ids)
        for i, m in enumerate(self.model.layers):
            x = m.ln1(h)
            kv = kv_of(i, self._new_kv(i, x, pos))
            o_in, probs, q = self._attend(i, x, pos, kv, allowed)
            a = m.o_proj(o_in)
            h = h + a
            h = h + m.down(F.silu(m.up(m.ln2(h))))
            if rec is not None and i in rec.layers:
                if rec.o_in_last:
                    rec.put("o_in", i, o_in[:, -1])
                if rec.probe:
                    rec.put("q", i, q)
                    rec.put("kv", i, kv)
                    rec.put("o", i, a)
                if rec.probs:
                    rec.put("attn_probs", i, probs)
                if rec.attn_out:
                    rec.put("attn_out", i, a)
                if rec.hidden:
                    rec.put("hidden", i, h)
        return self.model.norm(h)

    @staticmethod
    def _keep(logits_to_keep: int | slice) -> slice:
        if isinstance(logits_to_keep, slice):
            return logits_to_keep
        return slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)

    def _forward(self, ids: Tensor, cache: ToyCache, *, position_ids: Tensor, attention_mask: Tensor | None,
                 logits_to_keep: int | slice, hidden_layers: Sequence[int], rec: _Record | None) -> ForwardOut:
        dev = self.input_device
        ids = ids.to(dev)
        B, T = ids.shape
        past = cache.get_seq_length()
        pos = torch.as_tensor(position_ids, device=dev).long().expand(B, T)
        S = past + T
        q_col = torch.arange(past, S, device=dev)
        allowed = (torch.arange(S, device=dev)[None, :] <= q_col[:, None])[None].expand(B, T, S)
        if attention_mask is not None:
            if attention_mask.shape != (B, S):
                raise ValueError(f"attention_mask {tuple(attention_mask.shape)} is not [B, past + T] = {(B, S)}")
            allowed = allowed & attention_mask.to(dev).bool()[:, None, :]
        rec = rec or _Record(layers=frozenset())
        cap = self._capture
        if hidden_layers:
            rec.layers, rec.hidden = rec.layers | frozenset(hidden_layers), True
        if cap is not None:
            trace, layers, want_out, want_probs, want_hidden = cap
            rec.layers = rec.layers | layers
            rec.attn_out, rec.probs, rec.hidden = rec.attn_out or want_out, rec.probs or want_probs, \
                rec.hidden or want_hidden
        cache.pos_chunks.append(pos)
        h = self._run(ids, pos, cache.append, allowed, rec)
        logits = self.model.lm_head(h[:, self._keep(logits_to_keep)])
        out = rec.out or {}
        if cap is not None:   # the latest forward inside the context wins
            for kind, want, dst in (("attn_out", want_out, trace.attn_out), ("attn_probs", want_probs,
                                    trace.attn_probs), ("hidden", want_hidden, trace.hidden)):
                if want:
                    dst.update({i: t for i, t in out.get(kind, {}).items() if i in layers})
        hidden = tuple(out["hidden"][i] for i in hidden_layers)
        return ForwardOut(logits=logits, cache=cache, hidden=hidden)

    def forward(self, ids: Tensor, cache: ToyCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        return self._forward(ids, cache, position_ids=position_ids, attention_mask=attention_mask,
                             logits_to_keep=logits_to_keep, hidden_layers=hidden_layers, rec=None)

    # ---------------------------------------------------------------- slots
    def to_slots(self, cache: ToyCache, *, stride: int = 1) -> Slots:
        pos = cache.positions()[:, ::stride]
        out: Slots = {}
        for s in self.cache.slots:
            per: list[Tensor | None] = [None] * self.cfg.layers
            for layer in s.layers:
                t = cache.tensor(layer, s.name)
                if t is None:
                    raise ValueError(f"cache has no {s.name} on layer {layer}")
                t = t[:, ::stride]
                per[layer] = t if s.rope is None else self._rope(s.name, t, pos, True)
            out[s.name] = per
        return out

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> ToyCache:
        cache = ToyCache(self.cfg.layers)
        first = next(t for per in slots.values() for t in per if t is not None)
        B, T = int(first.shape[0]), int(first.shape[1])
        pos = torch.as_tensor(positions, device=self.input_device).long()
        pos = pos.expand(B, T) if pos.ndim == 1 or pos.shape[0] == 1 else pos
        for s in self.cache.slots:
            per = slots.get(s.name)
            if per is None:
                raise KeyError(f"slots lack {s.name!r}")
            for layer in s.layers:
                t = per[layer]
                if t is None:
                    raise KeyError(f"slots lack {s.name!r} on layer {layer}")
                t = t.to(self.layer_devices[layer], dtype)
                if not frozen:
                    t = t.detach()
                cache.chunks[layer][s.name] = [t if s.rope is None else self._rope(s.name, t, pos, False)]
        cache.pos_chunks.append(pos)
        return cache

    def new_decode_state(self, n_slots: int, capacity: int) -> FakeDecodeState:
        return FakeDecodeState(self, n_slots, capacity)

    # ---------------------------------------------------------------- probes
    def o_proj_inputs(self, ids: Tensor, cache: ToyCache, layers: Sequence[int]) -> list[Tensor]:
        past = cache.get_seq_length()
        pos = torch.arange(past, past + ids.shape[1])[None]
        rec = _Record(layers=frozenset(layers), o_in_last=True)
        with torch.no_grad():
            self._forward(ids, cache, position_ids=pos, attention_mask=None, logits_to_keep=1, hidden_layers=(),
                          rec=rec)
        assert rec.out is not None
        return [rec.out["o_in"][i] for i in layers]

    def attention_probe(self, ids: Tensor, layers: Sequence[int], q_positions: Tensor) -> AttnProbe:
        T = ids.shape[1]
        rec = _Record(layers=frozenset(layers), probe=True)
        with torch.no_grad():
            self._forward(ids, self.new_cache(1), position_ids=torch.arange(T)[None], attention_mask=None,
                          logits_to_keep=1, hidden_layers=(), rec=rec)
        assert rec.out is not None
        qp = torch.as_tensor(q_positions).long()
        cfg = self.cfg
        q, k, v, o, w_o = [], [], [], [], []
        for i in layers:
            q.append(rec.out["q"][i][0][:, qp].float().cpu())
            kv = rec.out["kv"][i]
            k.append(kv["k"][0].view(T, cfg.kv_heads, cfg.head_dim).transpose(0, 1).float().cpu())
            v.append(kv["v"][0].view(T, cfg.kv_heads, cfg.head_dim).transpose(0, 1).float().cpu())
            o.append(rec.out["o"][i][0, qp].float().cpu())
            w_o.append(self.model.layers[i].o_proj.weight.detach().float().cpu())
        return AttnProbe(layers=tuple(layers), q_positions=qp, q=q, k=k, v=v, o=o, w_o=w_o,
                         scaling=cfg.head_dim ** -0.5)

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        if min(query_every, min_gap, stride, query_block) < 1:
            raise ValueError("query_every, min_gap, stride and query_block must be positive")
        T = ids.shape[1]
        n_samples = -(-T // stride)
        layers = range(self.cfg.layers)
        heads = self.cache.slot("k" if self.kind == "gqa" else "latent").heads
        mass = torch.zeros(len(layers), heads, n_samples * stride)
        qpos = torch.arange(min_gap, T, query_every)
        if len(qpos):
            rec = _Record(layers=frozenset(layers), probs=True)
            with torch.no_grad():
                self._forward(ids, self.new_cache(1), position_ids=torch.arange(T)[None], attention_mask=None,
                              logits_to_keep=1, hidden_layers=(), rec=rec)
            assert rec.out is not None
            keys = torch.arange(T)
            eligible = (keys[None, :] <= (qpos[:, None] - min_gap)).float()        # [nQ, T]
            for i in layers:
                p = rec.out["attn_probs"][i][0][:, qpos].float().cpu() * eligible   # [H, nQ, T]
                per_head = p.sum(1)                                                 # [H, T]
                mass[i, :, :T] = per_head.view(heads, -1, T).sum(1)
        mass[:, :, :sinks] = 0.0
        return mass.view(len(layers), heads, n_samples, stride).sum(-1)

    def per_layer_capture(self, layers: Sequence[int], *, attn_out: bool, attn_probs: bool,
                          hidden: bool) -> AbstractContextManager[PerLayerTrace]:
        return self._per_layer_capture(tuple(layers), attn_out, attn_probs, hidden)

    @contextmanager
    def _per_layer_capture(self, layers: tuple[int, ...], attn_out: bool, attn_probs: bool,
                           hidden: bool) -> Iterator[PerLayerTrace]:
        if self._capture is not None:
            raise RuntimeError("per_layer_capture is already active")
        trace = PerLayerTrace()
        self._capture = (trace, frozenset(layers), attn_out, attn_probs, hidden)
        try:
            yield trace
        finally:
            self._capture = None


class FakeMlaAdapter(FakeAdapter):
    """MLA(+index) toy adapter: slots ``rope_k`` / ``latent`` (/ ``index``); ATTENTION_SCORES only."""

    capabilities: ClassVar[Capability] = Capability.ATTENTION_SCORES
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "mla_dsa"

    attention_probe = ModelAdapter.attention_probe            # raise CapabilityError, like MlaDsaAdapter
    per_layer_capture = ModelAdapter.per_layer_capture


# ------------------------------------------------------------------------------------------------- decode state
class FakeDecodeState:
    """Static per-slot storage (``n_slots`` x ``capacity`` columns per layer and slot, RoPE applied); slot s's next
    token sits at position ``lengths()[s]``. Implements :class:`kvt.models.base.DecodeState`."""

    graphable = False

    def __init__(self, adapter: FakeAdapter, n_slots: int, capacity: int) -> None:
        self.adapter, self.n_slots, self.capacity = adapter, int(n_slots), int(capacity)
        self._len = torch.zeros(self.n_slots, dtype=torch.long)
        dev, dt = adapter.input_device, adapter.dtype
        self._buf = [{s.name: torch.zeros(self.n_slots, self.capacity, s.width, device=dev, dtype=dt)
                      for s in adapter.cache.slots if layer in s.layers} for layer in range(adapter.cfg.layers)]

    def lengths(self) -> Tensor:
        return self._len.clone()

    def insert(self, slot: int, prefix: ToyCache, length: int, *, row: int = 0) -> None:
        if length > self.capacity:
            raise ValueError(f"prefix of {length} tokens exceeds capacity {self.capacity}")
        pos = prefix.positions()[row, :length]
        if not torch.equal(pos.cpu(), torch.arange(length)):
            raise ValueError("decode-state prefixes must sit at positions 0..length-1")
        for layer, bufs in enumerate(self._buf):
            for name, buf in bufs.items():
                t = prefix.tensor(layer, name)
                buf[slot].zero_()
                buf[slot, :length] = t[row, :length].detach().to(buf)
        self._len[slot] = length

    def _advance(self, slots: Tensor, ids: Tensor) -> Tensor:
        """Run ``ids`` [n, T] on ``slots`` [n]; returns logits [n, T, V] fp32."""
        n, T = ids.shape
        start = self._len[slots]
        if int((start + T).max()) > self.capacity:
            raise ValueError("decode state capacity exceeded")
        pos = start[:, None] + torch.arange(T)[None]                                     # [n, T]
        allowed = torch.arange(self.capacity)[None, None, :] <= pos[:, :, None]           # [n, T, cap]

        def kv_of(layer: int, new: dict[str, Tensor]) -> dict[str, Tensor]:
            out = {}
            for name, t in new.items():
                buf = self._buf[layer][name]
                buf[slots[:, None], pos] = t.detach().to(buf)
                out[name] = buf[slots]
            return out

        a = self.adapter
        with torch.no_grad():
            h = a._run(ids.to(a.input_device), pos.to(a.input_device), kv_of, allowed.to(a.input_device), None)
            logits = a.model.lm_head(h).float()
        self._len[slots] = start + T
        return logits

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        return self._advance(torch.tensor([slot]), torch.as_tensor(ids).long().view(1, -1))[0, -1]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Each prompt written into its slot from column ``start``, one row at a time (a fake: same contract)."""
        self._len[list(slots)] = start
        return torch.stack([self.extend(s, p) for s, p in zip(slots, prompts, strict=True)])

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        logits = torch.zeros(self.n_slots, self.adapter.cfg.vocab)
        idx = torch.nonzero(torch.as_tensor(active).bool()).flatten()
        if len(idx):
            logits[idx] = self._advance(idx, torch.as_tensor(ids).long()[idx].view(-1, 1))[:, -1].cpu()
        return logits

    def evict(self, slot: int) -> None:
        self._len[slot] = 0
        for bufs in self._buf:
            for buf in bufs.values():
                buf[slot].zero_()
