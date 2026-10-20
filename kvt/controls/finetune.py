"""Control arms (METHODS.md "Controls"): the SOURCE model tuned on the task, then evaluated alone (``control:<name>``).

* **A+LoRA** (``LoraKLControl``, port of the old ``reason_sft --task``): a LoRA on the source's ``targets`` linears,
  ``y = W x + (alpha / rank) * ((x.float() @ A) @ B).to(x.dtype)`` with ``A ~ N(0, init_std)`` (global RNG seeded by
  ``seed``, drawn on each linear's device in module order) and ``B = 0``, trained by the exact forward KL(receiver
  native || source + LoRA) over the supervised rows of the trace examples (``kvt.train.batching.supervised_rows``;
  the student reads the whole example natively), per-example mean then mean over the step's examples, on
  ``kvt.train.loop`` (schedule, held-out checks from step 0 = the source itself, patience, best snapshot, resume, stop
  signal). Held-out metric = the same KL over the held-out examples with the unmerged LoRA. Selecting step 0 stores
  no tensors (the arm equals the source native).
* **A+FT** (``SftControl``, port of the old ``sft_small train``): completion-only SFT of the source. ``full``: fp32
  master weights with autocast to the model's dtype (when it is not fp32), fused AdamW on CUDA; ``lora``: LoRA as above
  but ``A`` kaiming-uniform (``U(-1/sqrt(in), 1/sqrt(in))`` from a CPU generator seeded by ``seed``; PEFT's default),
  dropout on the LoRA input. Loss per optimizer step = (sum of token CE over the targets [+ ``kd_weight`` x the
  forward KL(receiver || student) summed over the same rows, teacher logits rounded to bf16 as before]) / the step's
  target tokens. Order: a seeded permutation
  per epoch (``random.Random(f"sft1015|{seed}|{epoch}")``, the old salt); ``ceil(n / eff_batch)`` steps per epoch;
  linear warmup over ``max(1, round(warmup_frac x total))`` steps of the ``epochs``-epoch schedule, then cosine to 0 or
  constant; training stops after ``checkpoint_epoch`` epochs and that state is the control. Supervised tokens:
  ``targets`` data = the whole ``cont`` (the answer after the prompt ``prefix``); ``traces`` data = the tokens the
  supervised rows predict. One example per forward (the old micro-batch 1).

The data builder (phase 3 / ``kvt/data/examples.py``) resolves ``ControlContext.data``: it drops looped targets (and,
with ``finished_only``, out-of-budget ones) and keeps the first ``n_train`` task-train items.

Checkpoint (SCHEMAS.md section 8): ``<out_dir>/weights.safetensors`` + ``record.json``. LoRA tensors
``lora.<module path>.A`` [in, r] / ``.B`` [r, out] fp32 unmerged; full tensors = the trained parameters under their HF
names in the model's dtype (tied parameters once). ``__metadata__`` = format, kind, digest and the canonical structure
JSON; the digest is sha256 (16 hex) of ``kvt-control-v1`` + the structure JSON + the tensor bytes in sorted name order.
:func:`apply_control` loads it into the source adapter of an eval arm (LoRA merged as ``W + scale (A B)^T`` in fp32,
rounded once to W's dtype).

Speed (exact): ``SpeedConfig.recompute`` (``auto`` = on when the longest sequence's estimated activations exceed a
quarter of the free memory) re-runs each decoder layer in backward on an empty frozen prefix cache (a forward that
never mutates its cache); teachers come from ``ControlContext.teacher`` through ``PairObjective`` (lora_kl: keyed by
the example, so it shares the held-out teachers of the task map on the same traces; sft KD: keyed by the window).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import socket
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from kvt.config.keys import canonical_json, plain
from kvt.config.schema import (
    LoraKLControl,
    LossConfig,
    ModelSpec,
    PairConfig,
    PhaseLayout,
    SftControl,
    SpeedConfig,
)
from kvt.data.base import Example
from kvt.models.base import ModelAdapter, Placement
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint, hexf, unhexf
from kvt.train.base import Stage2Data, StopSignal, TeacherMemo
from kvt.train.batching import PairObjective, Stage2Speed, recompute_layers, supervised_rows
from kvt.train.loop import TrainingPaused, train_loop
from kvt.train.losses import forward_kl_rows
from kvt.train.teacher import device_free_bytes, host_free_bytes

FORMAT = "kvt-control-v1"
RECORD_FORMAT = "kvt-control-record-v1"
WEIGHTS = "weights.safetensors"
RECORD = "record.json"
LORA_PREFIX = "lora."
SHUFFLE_SALT = "sft1015"            # the old per-epoch permutation salt (changing it changes the order)
ACT_BYTES_PER_TOKEN_LAYER_DMODEL = 74   # estimate: the old measured 152 kB per token and layer at d_model 2048 (1.7B)
ACT_SHARE = 0.25                    # recompute "auto": on when the activations exceed this share of the free memory
KD_TEACHER_DTYPE = torch.bfloat16  # the old sft KD rounds the teacher logits to bf16 (a no-op on bf16 receivers)
CKPT_LORA_KL = "control"
CKPT_SFT = "sft"
_NO_SPEED = Stage2Speed(train_batch=1, heldout_batch=1, train_tokens=2 ** 62, heldout_tokens=2 ** 62,
                        recompute=False, src_cache_bytes=0)
_KL = LossConfig(kl=1.0, divergence="forward", teacher_topk=None, attn_out=0.0, attn_map=0.0, hidden=0.0,
                 layer_every=1)

Loader = Callable[[ModelSpec, Placement, bool], ModelAdapter]


@dataclass
class ControlContext:
    """Everything a control fit uses. ``layout`` = the pair's fit layout (source = the trained model, receiver = the
    teacher); ``data`` = the resolved examples (``prefix`` = the prompt the source reads natively, ``cont`` = the
    supervised answer / trace; ``kind`` "traces" for lora_kl and traces targets, "targets" for gold / eval-row targets)
    whose ``inputs_key`` is the control_key's ``data_key``; ``teacher`` = the receiver-logit memo (lora_kl, sft with
    ``kd``). ``loader(spec, placement, train)`` loads a model (default: ``kvt.models.registry.load`` with ``speed``);
    the source is loaded with ``train=True`` and is modified in place by the fit (do not reuse it)."""

    pair: PairConfig
    source: ModelSpec
    receiver: ModelSpec
    layout: PhaseLayout
    data: Stage2Data
    teacher: TeacherMemo
    control_key: str
    out_dir: Path
    ckpt: Checkpoint
    speed: SpeedConfig
    stop: StopSignal
    log: Callable[[str], None]
    loader: Loader | None = None


# ------------------------------------------------------------------------------------------------- LoRA
class LoraSet(nn.Module):
    """LoRA adapters on every ``nn.Linear`` of ``model`` whose leaf name is in ``targets`` (module order): ``A``
    [in, r] and ``B`` [r, out] fp32 on the linear's device. :meth:`attached` adds ``scale * ((dropout(x.float()) @ A)
    @ B).to(x.dtype)`` to each linear's output through forward hooks (dropout only while the linear is training)."""

    def __init__(self, model: nn.Module, targets: Sequence[str], rank: int, alpha: float,
                 init: Callable[[nn.Linear, int], Tensor], *, dropout: float = 0.0) -> None:
        super().__init__()
        self.model_ref = [model]          # not a submodule: the base weights are never LoRA parameters
        self.rank, self.alpha, self.scale, self.dropout = int(rank), float(alpha), float(alpha) / int(rank), dropout
        self.targets = tuple(targets)
        self.paths = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in targets]
        if not self.paths:
            raise ValueError(f"no linear named {list(targets)} in the model")
        self.A = nn.ParameterList()
        self.B = nn.ParameterList()
        for path in self.paths:
            lin = model.get_submodule(path)
            self.A.append(nn.Parameter(init(lin, self.rank).to(lin.weight.device, torch.float32)))
            self.B.append(nn.Parameter(torch.zeros(rank, lin.out_features, device=lin.weight.device)))

    @contextmanager
    def attached(self) -> Iterator[None]:
        model = self.model_ref[0]
        handles = [model.get_submodule(p).register_forward_hook(self._hook(i)) for i, p in enumerate(self.paths)]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def _hook(self, i: int) -> Callable[..., Tensor]:
        def hook(lin: nn.Module, args: tuple, out: Tensor) -> Tensor:
            h = F.dropout(args[0].float(), self.dropout, lin.training)
            return out + (self.scale * ((h @ self.A[i]) @ self.B[i])).to(out.dtype)
        return hook

    def tensors(self) -> dict[str, Tensor]:
        """``lora.<path>.A`` / ``.B`` (fp32, detached, CPU)."""
        out = {}
        for path, a, b in zip(self.paths, self.A, self.B, strict=True):
            out[f"{LORA_PREFIX}{path}.A"] = a.detach().to("cpu", torch.float32).contiguous()
            out[f"{LORA_PREFIX}{path}.B"] = b.detach().to("cpu", torch.float32).contiguous()
        return out


def normal_init(std: float) -> Callable[[nn.Linear, int], Tensor]:
    """lora_kl: ``A ~ N(0, std)`` from the global RNG, on the linear's device."""
    return lambda lin, rank: torch.randn(lin.in_features, rank, device=lin.weight.device) * std


def kaiming_init(gen: torch.Generator) -> Callable[[nn.Linear, int], Tensor]:
    """sft lora: ``A ~ U(-1/sqrt(in), 1/sqrt(in))`` from a CPU generator (PEFT's default kaiming-uniform)."""
    def init(lin: nn.Linear, rank: int) -> Tensor:
        bound = 1.0 / math.sqrt(lin.in_features)
        return (torch.rand(lin.in_features, rank, generator=gen) * 2 - 1) * bound
    return init


# ------------------------------------------------------------------------------------------------- forwards
def compute_dtype(adapter: ModelAdapter) -> torch.dtype:
    """The model's own dtype (its input embedding's)."""
    return adapter.model.get_input_embeddings().weight.dtype


def empty_prefix(adapter: ModelAdapter, dtype: torch.dtype):  # noqa: ANN201 - a NativeCache
    """A zero-length FROZEN prefix cache: a forward on it never mutates it (activation recompute replays exactly)."""
    n = adapter.cache.n_layers
    slots = {s.name: [torch.zeros(1, 0, s.width, dtype=dtype, device=adapter.layer_devices[i]) if i in s.layers
                      else None for i in range(n)] for s in adapter.cache.slots}
    return adapter.from_slots(slots, positions=torch.zeros(0, dtype=torch.long), dtype=dtype, frozen=True)


def logits_window(adapter: ModelAdapter, seq: Sequence[int], lo: int, hi: int, *, recompute: bool,
                  autocast: torch.dtype | None) -> Tensor:
    """Logits [hi - lo, V] at positions ``[lo, hi)`` of one native forward of ``seq`` (grad if the adapter is in
    train mode)."""
    dev = adapter.input_device
    ids = torch.tensor([list(seq)], dtype=torch.long, device=dev)
    pos = torch.arange(len(seq), device=dev)[None]
    amp = torch.autocast(dev.type, dtype=autocast) if autocast is not None else nullcontext()
    kv_dtype = autocast or compute_dtype(adapter)
    with recompute_layers(adapter.decoder_layers(), recompute), amp:
        cache = empty_prefix(adapter, kv_dtype) if recompute else adapter.new_cache(1)
        out = adapter.forward(ids, cache, position_ids=pos, logits_to_keep=len(seq) - lo)
    return out.logits[0, :hi - lo]


@dataclass(frozen=True)
class Window:
    """One example's supervised window: ``seq`` = prefix + cont, logits at ``[lo, hi)`` predict ``seq[lo+1:hi+1]``;
    ``rows`` = the same rows as continuation rows of the example (``PairObjective`` teacher layout)."""

    ex: Example
    seq: tuple[int, ...]
    lo: int
    hi: int

    @property
    def targets(self) -> list[int]:
        return list(self.seq[self.lo + 1:self.hi + 1])

    def teacher_example(self) -> Example:
        """The example whose continuation rows are exactly this window (teacher memo key + rows)."""
        return replace(self.ex, prefix=self.seq[:self.lo], cont=self.seq[self.lo:self.hi])


def kl_window(ex: Example) -> Window:
    """lora_kl: the supervised continuation rows (row r = the distribution after cont[r])."""
    r0, r1 = supervised_rows(ex)
    p = len(ex.prefix)
    if p < 1:
        raise ValueError(f"{ex.id}: empty prefix")
    return Window(ex, tuple(ex.prefix) + tuple(ex.cont), p + r0, p + r1)


def target_window(ex: Example, kind: str) -> Window:
    """sft: ``targets`` data = every cont token is a target; ``traces`` data = the tokens the supervised rows
    predict (``cont[r0 + 1 : r1 + 1]``)."""
    p, seq = len(ex.prefix), tuple(ex.prefix) + tuple(ex.cont)
    if p < 1 or not ex.cont:
        raise ValueError(f"{ex.id}: empty prompt or target")
    if kind == "targets":
        return Window(ex, seq, p - 1, len(seq) - 1)
    r0, r1 = supervised_rows(ex)
    if p + r1 >= len(seq):
        raise ValueError(f"{ex.id}: the last supervised row predicts past the sequence (no target token)")
    return Window(ex, seq, p + r0, p + r1)


def resolve_recompute(speed: SpeedConfig, adapter: ModelAdapter, longest: int) -> bool:
    """``SpeedConfig.recompute``; ``auto`` = estimated activations of the longest sequence > ACT_SHARE x free memory
    (CUDA free memory of the input device, else MemAvailable). Exact either way."""
    if speed.recompute != "auto":
        return bool(speed.recompute)
    d_model = int(adapter.model.get_input_embeddings().weight.shape[1])
    need = longest * adapter.cache.n_layers * ACT_BYTES_PER_TOKEN_LAYER_DMODEL * d_model
    dev = adapter.input_device
    free = device_free_bytes(dev) if dev.type == "cuda" else host_free_bytes()
    return need > ACT_SHARE * max(free, 1)


def _placement(ids: Sequence[int], first_share: float = 1.0) -> Placement:
    if not torch.cuda.is_available():
        return Placement(("cpu",))
    return Placement(tuple(f"cuda:{i}" for i in ids), first_share=first_share)


def _load(ctx: ControlContext, *, receiver: bool) -> tuple[ModelAdapter, ModelAdapter | None]:
    if ctx.loader is not None:
        load = ctx.loader
    else:
        from kvt.models import registry

        def load(spec: ModelSpec, placement: Placement, train: bool) -> ModelAdapter:
            return registry.load(spec, placement, train=train, speed=ctx.speed)

    src = load(ctx.source, _placement(ctx.layout.source), True)
    tgt = load(ctx.receiver, _placement(ctx.layout.receiver, ctx.layout.first_share), False) if receiver else None
    return src, tgt


# ------------------------------------------------------------------------------------------------- checkpoint format
def control_digest(structure: Mapping[str, object], tensors: Mapping[str, Tensor]) -> str:
    """sha256 (16 hex) of FORMAT + canonical structure JSON + the tensors' bytes in sorted name order."""
    if sys.byteorder != "little":  # pragma: no cover - x86 / arm hosts only
        raise RuntimeError("control digests need a little-endian host")
    h = hashlib.sha256(FORMAT.encode())
    h.update(canonical_json(structure).encode())
    for name in sorted(tensors):
        t = tensors[name].detach().to("cpu").contiguous().reshape(-1)
        h.update(memoryview(t.view(torch.uint8).numpy()))
    return h.hexdigest()[:16]


def _structure(kind: str, rank: int, alpha: float, targets: Sequence[str],
               tensors: Mapping[str, Tensor]) -> dict[str, object]:
    return {"kind": kind, "rank": int(rank), "alpha": float(alpha), "targets": list(targets), "names": sorted(tensors),
            "dtypes": {k: str(v.dtype).removeprefix("torch.") for k, v in sorted(tensors.items())}}


def save_control(out_dir: Path, kind: str, *, rank: int, alpha: float, targets: Sequence[str],
                 tensors: Mapping[str, Tensor]) -> str:
    """Write ``weights.safetensors`` atomically; return the digest."""
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}
    structure = _structure(kind, rank, alpha, targets, tensors)
    digest = control_digest(structure, tensors)
    atomic.save_safetensors_atomic(Path(out_dir) / WEIGHTS, tensors, {
        "format": FORMAT, "kind": kind, "digest": digest, "structure": canonical_json(structure)})
    return digest


def load_control(ckpt_dir: Path) -> tuple[dict[str, object], dict[str, Tensor], str]:
    """(structure, tensors, digest) of a control checkpoint; the digest is verified."""
    tensors, meta = atomic.load_safetensors(Path(ckpt_dir) / WEIGHTS)
    if meta.get("format") != FORMAT:
        raise ValueError(f"{ckpt_dir}: format {meta.get('format')!r} is not {FORMAT!r}")
    structure = json.loads(meta["structure"])
    if structure["names"] != sorted(tensors):
        raise ValueError(f"{ckpt_dir}: tensors do not match the recorded structure")
    got = control_digest(structure, tensors)
    if got != meta["digest"]:
        raise ValueError(f"{ckpt_dir}: digest {got} != recorded {meta['digest']}")
    return structure, tensors, got


def apply_control(base: ModelAdapter, ckpt_dir: Path) -> ModelAdapter:
    """The source adapter with the control's weights, in place (LoRA merged for decoding / full weights loaded)."""
    structure, tensors, _ = load_control(ckpt_dir)
    model = base.model
    with torch.no_grad():
        if structure["kind"] == "lora":
            scale = float(structure["alpha"]) / int(structure["rank"])  # type: ignore[arg-type]
            paths = sorted({k[len(LORA_PREFIX):-2] for k in tensors})
            for path in paths:
                lin = model.get_submodule(path)
                a = tensors[f"{LORA_PREFIX}{path}.A"].to(lin.weight.device, torch.float32)
                b = tensors[f"{LORA_PREFIX}{path}.B"].to(lin.weight.device, torch.float32)
                lin.weight.copy_((lin.weight.float() + scale * (a @ b).T).to(lin.weight.dtype))
        elif structure["kind"] == "full":
            params = dict(model.named_parameters())
            if set(params) != set(tensors):
                raise ValueError(f"{ckpt_dir}: full weights do not cover the model's parameters "
                                 f"(missing {sorted(set(params) - set(tensors))[:3]}, extra "
                                 f"{sorted(set(tensors) - set(params))[:3]})")
            for name, p in params.items():
                p.copy_(tensors[name].to(p.device, p.dtype))
        else:
            raise ValueError(f"{ckpt_dir}: unknown control kind {structure['kind']!r}")
    return base


def _provenance(started: str) -> dict[str, object]:
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"gpu": gpu, "gpus": torch.cuda.device_count(), "tf": transformers.__version__,
            "torch": torch.__version__.split("+")[0], "host": socket.gethostname(), "started": started,
            "finished": _now()}


def _refuse_existing(ctx: ControlContext) -> None:
    """A fitted control is never overwritten (eval rows are keyed by its digest; a refit would differ on GPU)."""
    if (Path(ctx.out_dir) / WEIGHTS).exists():
        raise FileExistsError(f"{ctx.out_dir / WEIGHTS} exists: control {ctx.control_key} is already fitted")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_record(ctx: ControlContext, cfg: LoraKLControl | SftControl, digest: str, started: str,
                  **fields: object) -> None:
    names = [n for n, c in getattr(ctx.pair, "controls", {}).items() if c == cfg]
    rec = {"format": RECORD_FORMAT, "control_key": ctx.control_key, "digest": digest,
           "pair": getattr(ctx.pair, "name", None), "name": names[0] if names else None, "control": plain(cfg),
           "model": plain(ctx.source.identity()), "receiver": plain(ctx.receiver.identity()),
           "data_key": ctx.data.inputs_key, **fields, "provenance": _provenance(started), "migrated_from": None}
    atomic.write_json_atomic(Path(ctx.out_dir) / RECORD, rec)


# ------------------------------------------------------------------------------------------------- A+LoRA
def _teacher_rows(obj: PairObjective, w: Window, *, heldout: bool, shared: bool) -> Tensor:
    """Receiver logits [hi - lo, V] of the window. ``shared``: memoised under the example itself (every continuation
    row, the stage-2 layout: the task map on the same traces shares these teachers); else under
    :meth:`Window.teacher_example` (only the window's rows)."""
    if shared:
        p = len(w.ex.prefix)
        out = obj.teachers([w.ex], heldout=heldout)[0]
        rows = None if out.logits is None else out.logits[w.lo - p:w.hi - p]
    else:
        out = obj.teachers([w.teacher_example()], heldout=heldout)[0]
        rows = out.logits
    if rows is None or rows.shape[0] != w.hi - w.lo:
        raise RuntimeError(f"{w.ex.id}: teacher rows {None if rows is None else tuple(rows.shape)} != window "
                           f"{w.hi - w.lo}")
    return rows


def train_lora_kl(cfg: LoraKLControl, ctx: ControlContext) -> str:
    """Train and save; return the checkpoint digest."""
    started = _now()
    _refuse_existing(ctx)
    if ctx.data.kind != "traces":
        raise ValueError(f"lora_kl needs trace examples, got {ctx.data.kind}")
    train_w = [kl_window(e) for e in ctx.data.train]
    held_w = [kl_window(e) for e in ctx.data.heldout]
    if not train_w or not held_w:
        raise ValueError("lora_kl needs train and held-out examples")
    src, tgt = _load(ctx, receiver=True)
    assert tgt is not None
    src.model.requires_grad_(False)
    recompute = resolve_recompute(ctx.speed, src, max(len(w.seq) for w in (*train_w, *held_w)))
    torch.manual_seed(cfg.seed)
    lora = LoraSet(src.model, cfg.targets, cfg.rank, cfg.alpha, normal_init(cfg.init_std))
    memo_train = cfg.optim.steps * cfg.optim.eff_batch > len(train_w)
    obj = PairObjective(src, tgt, ctx.teacher, _KL, speed=_NO_SPEED, device=src.input_device, memo_train=memo_train)
    by_id = {id(w.ex): w for w in train_w}
    n_params = sum(p.numel() for p in lora.parameters())
    ctx.log(f"lora_kl: rank {cfg.rank} on {len(lora.paths)} linears ({n_params:,} params); {len(train_w)} train / "
            f"{len(held_w)} held-out examples; recompute {recompute}")

    def item_kl(w: Window, *, heldout: bool) -> Tensor:
        teacher = _teacher_rows(obj, w, heldout=heldout, shared=True)
        student = logits_window(src, w.seq, w.lo, w.hi, recompute=recompute and not heldout, autocast=None)
        return forward_kl_rows(teacher.to(student.device), student).mean()

    def step_loss(examples: Sequence[Example]) -> Tensor:
        total = torch.zeros((), device=src.input_device)
        src.model.train()
        for e in examples:
            loss = item_kl(by_id[id(e)], heldout=False) / len(examples)
            loss.backward()
            total += loss.detach()
        return total

    def heldout_kl() -> float:
        src.model.eval()
        with torch.no_grad():
            vals = [float(item_kl(w, heldout=True)) for w in held_w]
        return sum(vals) / len(vals)

    with lora.attached(), src.grad_context():
        result = train_loop(lora, [w.ex for w in train_w], optim=cfg.optim, stop=cfg.stop, step_loss=step_loss,
                            heldout_kl=heldout_kl, ckpt=ctx.ckpt, ckpt_name=CKPT_LORA_KL, stop_signal=ctx.stop,
                            log=ctx.log)
    lora.load_state_dict(result.best_state)
    tensors = lora.tensors() if result.best_step > 0 else {}
    digest = save_control(ctx.out_dir, "lora", rank=cfg.rank, alpha=cfg.alpha, targets=cfg.targets, tensors=tensors)
    _write_record(ctx, cfg, digest, started, selected_step=result.best_step,
                  curve=[[s, kl] for s, kl in result.curve], best_kl=result.best_kl, stopped_at=result.stopped_at,
                  stop_reason=result.stop_reason, n_train=len(train_w), n_heldout=len(held_w), n_params=n_params,
                  train_ids=[w.ex.id for w in train_w], heldout_ids=[w.ex.id for w in held_w],
                  recompute=recompute)
    ctx.log(f"lora_kl: selected step {result.best_step} (held-out KL {result.best_kl:.5f}); digest {digest}"
            + (" (step 0 = the source: no tensors)" if result.best_step == 0 else ""))
    return digest


# ------------------------------------------------------------------------------------------------- A+FT
def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """The seeded permutation of epoch ``epoch`` (1-based; old ``sft_small.epoch_order``)."""
    order = list(range(n))
    random.Random(f"{SHUFFLE_SALT}|{seed}|{epoch}").shuffle(order)
    return order


def sft_schedule(cfg: SftControl, n: int) -> tuple[int, int, int]:
    """(steps per epoch, total steps of the ``epochs`` schedule, warmup steps)."""
    per = math.ceil(n / cfg.eff_batch)
    total = per * cfg.epochs
    return per, total, max(1, round(cfg.warmup_frac * total))


def sft_lr(step: int, cfg: SftControl, total: int, warmup: int) -> float:
    """lr of step ``step`` (0-based): linear warmup, then cosine to 0 at ``total`` or constant."""
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    if cfg.schedule == "constant":
        return cfg.lr
    p = (step - warmup) / max(1, total - warmup)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def _rng_state() -> dict[str, Tensor]:
    out = {"rng.cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out.update({f"rng.cuda{i}": s for i, s in enumerate(torch.cuda.get_rng_state_all())})
    return out


def _set_rng(tensors: Mapping[str, Tensor]) -> None:
    torch.set_rng_state(tensors["rng.cpu"])
    if torch.cuda.is_available():
        states = [tensors[f"rng.cuda{i}"] for i in range(torch.cuda.device_count()) if f"rng.cuda{i}" in tensors]
        if states:
            torch.cuda.set_rng_state_all(states)


def _save_sft(ctx: ControlContext, step: int, named: list[tuple[str, nn.Parameter]], opt: torch.optim.Optimizer,
              log: list[list[object]]) -> None:
    tensors: dict[str, Tensor] = {f"p.{n}": p.detach().to("cpu") for n, p in named}
    for i, (_n, p) in enumerate(named):
        for k, v in opt.state.get(p, {}).items():
            t = v if torch.is_tensor(v) else torch.tensor(float(v))
            tensors[f"o.{i}.{k}"] = (t.reshape(-1) if t.ndim == 0 else t).detach().to("cpu")
    tensors.update(_rng_state())
    ctx.ckpt.save(CKPT_SFT, tensors, {"step": step, "names": [n for n, _ in named],
                                      "log": [[s, hexf(ce), None if kl is None else hexf(kl)] for s, ce, kl in log]})


def _load_sft(ctx: ControlContext, named: list[tuple[str, nn.Parameter]],
              opt: torch.optim.Optimizer) -> tuple[int, list[list[object]]] | None:
    got = ctx.ckpt.load(CKPT_SFT)
    if got is None:
        return None
    tensors, state = got
    if list(state["names"]) != [n for n, _ in named]:  # type: ignore[call-overload]
        raise ValueError("sft checkpoint: parameter names differ from this run's")
    with torch.no_grad():
        for n, p in named:
            p.copy_(tensors[f"p.{n}"].to(p.device, p.dtype))
    opt_state = {}
    for i, (_n, p) in enumerate(named):
        st = {k.split(".", 2)[2]: v for k, v in tensors.items() if k.startswith(f"o.{i}.")}
        if st:
            opt_state[i] = {k: (v.reshape(()) if k == "step" else v.to(p.device)) for k, v in st.items()}
    opt.load_state_dict({"state": opt_state, "param_groups": opt.state_dict()["param_groups"]})
    _set_rng(tensors)
    log = [[s, unhexf(ce), None if kl is None else unhexf(kl)] for s, ce, kl in state["log"]]  # type: ignore[union-attr]
    return int(state["step"]), log  # type: ignore[arg-type]


def train_sft(cfg: SftControl, ctx: ControlContext) -> str:
    """Train to ``checkpoint_epoch`` epochs of the ``epochs`` schedule, save; return the checkpoint digest."""
    started = _now()
    _refuse_existing(ctx)
    if ctx.data.kind not in ("targets", "traces"):
        raise ValueError(f"sft needs target or trace examples, got {ctx.data.kind}")
    windows = [target_window(e, ctx.data.kind) for e in ctx.data.train]
    if not windows:
        raise ValueError("sft: no training examples")
    if len(windows) > cfg.n_train:
        raise ValueError(f"sft: {len(windows)} examples > n_train {cfg.n_train}")
    src, tgt = _load(ctx, receiver=cfg.kd)
    model = src.model
    dtype = compute_dtype(src)
    autocast = None if dtype == torch.float32 else dtype
    recompute = resolve_recompute(ctx.speed, src, max(len(w.seq) for w in windows))
    torch.manual_seed(cfg.seed)
    lora: LoraSet | None = None
    if cfg.mode == "full":
        model.float()
        model.requires_grad_(True)
        named = list(model.named_parameters())
        fused = src.input_device.type == "cuda"
        opt = torch.optim.AdamW([p for _, p in named], lr=cfg.lr, weight_decay=cfg.weight_decay, fused=fused or None)
    else:
        model.requires_grad_(False)
        lora = LoraSet(model, cfg.targets, cfg.rank, cfg.alpha, kaiming_init(torch.Generator().manual_seed(cfg.seed)),
                       dropout=cfg.dropout)
        named = list(lora.named_parameters())
        opt = torch.optim.AdamW([p for _, p in named], lr=cfg.lr, weight_decay=cfg.weight_decay)
    params = [p for _, p in named]
    obj = PairObjective(src, tgt, ctx.teacher, _KL, speed=_NO_SPEED, device=src.input_device,
                        memo_train=cfg.checkpoint_epoch > 1) if tgt is not None else None
    n = len(windows)
    per, total, warmup = sft_schedule(cfg, n)
    stop_at = per * cfg.checkpoint_epoch
    loaded = _load_sft(ctx, named, opt)
    step, log = loaded if loaded is not None else (0, [])
    if loaded is not None:
        ctx.log(f"sft: resumed after step {step}/{stop_at}")
    ctx.log(f"sft: {cfg.mode} on {n} examples ({ctx.data.kind}), eff batch {cfg.eff_batch}, {per} steps/epoch, "
            f"{cfg.checkpoint_epoch} of {cfg.epochs} epochs ({stop_at} of {total} steps), warmup {warmup}"
            + (f", KD x {cfg.kd_weight}" if cfg.kd else "") + f"; recompute {recompute}")
    reason = "epochs"
    model.train()
    with (lora.attached() if lora is not None else nullcontext()), src.grad_context():
        while step < stop_at:
            epoch, s = step // per + 1, step % per
            batch = epoch_order(n, cfg.seed, epoch)[s * cfg.eff_batch:(s + 1) * cfg.eff_batch]
            lr = sft_lr(step, cfg, total, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            n_tok = sum(windows[i].hi - windows[i].lo for i in batch)
            ce_sum, kl_sum = 0.0, 0.0
            for i in batch:
                w = windows[i]
                lf = logits_window(src, w.seq, w.lo, w.hi, recompute=recompute, autocast=autocast).float()
                ce = F.cross_entropy(lf, torch.tensor(w.targets, device=lf.device), reduction="sum")
                loss = ce
                if obj is not None:
                    tl = _teacher_rows(obj, w, heldout=False, shared=False).to(lf.device, KD_TEACHER_DTYPE)
                    kl = forward_kl_rows(tl, lf).sum()
                    loss = ce + cfg.kd_weight * kl
                    kl_sum += float(kl.detach())
                (loss / n_tok).backward()
                ce_sum += float(ce.detach())
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            step += 1
            log.append([step, ce_sum / n_tok, kl_sum / n_tok if obj is not None else None])
            if step % per == 0 and step < stop_at:
                _save_sft(ctx, step, named, opt, log)
            signal = ctx.stop.requested()
            if signal == "pause" and step < stop_at:
                _save_sft(ctx, step, named, opt, log)
                ctx.log(f"sft: paused at step {step} (state saved)")
                raise TrainingPaused(f"sft paused at step {step}")
            if signal == "finalize" and step < stop_at:
                reason = "finalize"
                ctx.log(f"sft: finalized at step {step} of {stop_at}: the current weights are kept")
                break
    model.eval()
    if lora is not None:
        digest = save_control(ctx.out_dir, "lora", rank=cfg.rank, alpha=cfg.alpha, targets=cfg.targets,
                              tensors=lora.tensors())
    else:
        tensors = {k: p.detach().to(dtype) for k, p in model.named_parameters()}
        digest = save_control(ctx.out_dir, "full", rank=0, alpha=0.0, targets=(), tensors=tensors)
    _write_record(ctx, cfg, digest, started, epochs=step / per, steps=step, stop_reason=reason,
                  curve=[[s, ce, kl] for s, ce, kl in log], n_train=n, train_ids=[w.ex.id for w in windows],
                  n_target_tokens=sum(w.hi - w.lo for w in windows), warmup_steps=warmup, steps_per_epoch=per,
                  total_steps=total, recompute=recompute)
    ctx.log(f"sft: saved after {step} steps ({reason}); digest {digest}")
    return digest
