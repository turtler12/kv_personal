"""Stage 2 ``attn_calib`` (HeteroFold attention-output calibration), a port of the old ``kvt/attn_calib.py`` (corpus
docs) and ``kvt/task_stage2.py`` (task traces). Math: METHODS.md "HeteroFold"; config: :class:`AttnCalibConfig`.

Per target layer the receiver's ``k`` and ``v`` slot maps get an output-side rank-r correction (``B`` [w, r],
``G`` [r, w])::

    y_hat = y0 + (y0 @ B) @ G            (y0 = the stage-1 map's output)

trained so that, at chosen query positions, the receiver's attention over the mapped cache matches its native
attention (teacher = the receiver's native Q*, K*, V*, attention output O* and W_O from ``ModelAdapter.
attention_probe``, the ATTENTION_OUTPUT capability)::

    key:   KL(P* || P_hat) + per-head ||(P_hat - P*) V* W_O^T||^2 / d_model     (weights key_kl / key_out)
    value: ||O_hat - O*||_F^2 / max(||O*||_F^2, value_eps)                         (P_hat stop-grad)

It folds exactly into the affine map: ``W <- W (I + B G)``, ``y_mean <- y_mean (I + B G)`` (and an MLP residual's
``down``), so the result is a plain SlotMap. Only one x_mean group is supported (a per-head-centered stage 1, rwridge,
does not fold).

Data (``ctx.data``; ``Example.prefix + cont`` = the sequence the receiver reads):

* ``corpus``: each example is one document, mapped WHOLE; queries = its last ``tail_window`` positions (refused when
  ``tail_window >= len(doc)``; the old code clamped silently). ``cont`` = the doc's last ``es_continuation`` tokens:
  the held-out e2e KL span. Per-layer steps = ``epochs`` x the train docs in order.
* ``traces``: the mapped span is the ``prefix`` (document); the rest (question + trace) carries the receiver's native
  K/V; queries = the positions of the supervised trace tokens (``kvt.train.batching.supervised_rows``: row r predicts
  the token at ``len(prefix) + r + 1``). Per-layer steps = ``item_views`` (train items cycled in order).

Loop (critic #2; NOT ``train/loop.py``): target layers are trained one at a time, in consecutive LAYER GROUPS whose
captures fit the host budget (one source + one receiver pass over the data per group; the grouping never changes the
result). Each layer: AdamW over (B_k, G_k, B_v, G_v), batch 1, linear lr warmup over ``max(1, int(warmup_frac x
steps))`` steps (none at 0) then constant, global grad clip. The B inits are drawn once for every layer (layer order,
key then value, ``N(0, init_std)`` on the train device, right after ``torch.manual_seed(MethodConfig.seed)``); G = 0.

Selection (``stop.rule``):

* ``early_stop``: (B, G) snapshots at per-layer step 0, every ``stop.eval_every`` steps and the last step; after every
  layer is trained, the WHOLE map at each snapshot step (every layer at the same step; step 0 = the stage-1 map) is
  scored in order by the shared held-out e2e KL evaluator (``PairObjective.heldout_kl`` through the eval path: the
  folded SlotMap applied in the receiver dtype on a plain cache) with the patience rule (``PatienceTracker``); the best
  step is returned. Same pick as stopping online; no training compute is saved.
* ``fixed_best`` (corpus only): per layer, the epoch (or the untrained base, "epoch -1") with the lowest held-out
  calibration loss over the held-out docs (the old historical rule; no e2e KL).

Resume (``ctx.ckpt``): every trained layer is checkpointed as ``layer<NNN>`` (its snapshots, or its fixed-best state),
every scored check in ``checks`` (KLs bit-exact); a re-run trains only the missing layers (re-capturing only them) and
re-scores only unrecorded checks. Stop signal: checked after every layer and every check; ``pause`` raises
``TrainingPaused`` (state saved), ``finalize`` stops training (unfinished layers keep the base: the map at step 0) or
stops scoring (best so far).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar

import torch
from torch import Tensor

from kvt.config.schema import AttnCalibConfig, LossConfig
from kvt.data.base import Example
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.trainable import slotmap_mapper
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability, CapabilityError, ModelAdapter
from kvt.models.rope import RotaryCodec
from kvt.store.checkpoint import hexf, unhexf
from kvt.train.batching import PairObjective, resolve_speed, supervised_rows
from kvt.train.loop import PatienceTracker, TrainingPaused
from kvt.train.teacher import device_free_bytes, host_free_bytes

KEY, VALUE = "k", "v"           # the slots attention_probe's k / v belong to
KL_EPS = 1e-9                   # log(p + eps) in the key KL (old calibration_loss)
HOST_SHARE = 0.5                # layer groups: captures within this share of MemAvailable ...
HOST_CAP_BYTES = 256 * 2 ** 30  # ... capped here (the old implicit host budget); memory only, never the result
DEVICE_SHARE = 0.5              # a layer's captures move to the train device once when they fit this share of its free
                                # memory (else each step moves them); memory only
CHECKS = "checks"
Params = tuple[Tensor, Tensor, Tensor, Tensor]          # (B_k, G_k, B_v, G_v)


# ------------------------------------------------------------------------------------------------- tensor math
def fold_low_rank(W: Tensor, y_mean: Tensor | None, B: Tensor, G: Tensor) -> tuple[Tensor, Tensor | None]:
    """``(W (I + B G), y_mean (I + B G))``: the correction folded into the affine map (fp32, W's device)."""
    eye = torch.eye(W.shape[-1], dtype=W.dtype, device=W.device)
    m = eye + B.to(W.device, W.dtype) @ G.to(W.device, W.dtype)
    return W @ m, (None if y_mean is None else y_mean.to(W.device) @ m)


def apply_correction(y0: Tensor, B: Tensor, G: Tensor) -> Tensor:
    """``y0 + (y0 @ B) @ G`` on the last axis."""
    return y0 + (y0 @ B) @ G


def repeat_kv(x: Tensor, repeat: int) -> Tensor:
    """[n_kv, S, d] -> [n_kv * repeat, S, d] (HF ``repeat_kv`` order)."""
    return x.repeat_interleave(repeat, dim=0) if repeat > 1 else x


def attention_weights(q: Tensor, k: Tensor, scaling: float, q_positions: Tensor) -> Tensor:
    """Causal softmax ``P`` [H, Q, S] in fp32 of queries ``q`` [H, Q, d] at absolute ``q_positions`` over keys ``k``
    [H, S, d] at positions 0..S-1."""
    scores = torch.einsum("htd,hsd->hts", q.float(), k.float()) * scaling
    s = k.shape[1]
    allowed = torch.arange(s, device=q.device).view(1, 1, s) <= q_positions.view(1, -1, 1)
    return torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)


def attention_output(p: Tensor, v: Tensor, w_o: Tensor) -> Tensor:
    """Attention output after o_proj [Q, d_model] of ``p`` [H, Q, S], ``v`` [H, S, d], ``w_o`` [d_model, H*d]."""
    context = torch.einsum("hts,hsd->thd", p, v.float())
    return context.reshape(context.shape[0], -1) @ w_o.float().t()


def per_head_output_error(delta_p: Tensor, v: Tensor, w_o: Tensor) -> Tensor:
    """``E_{h,t}[||dO_h||^2 / d_model]``: each head's post-W_O output error normed separately, mean over heads and
    queries (HeteroFold App. B.2)."""
    n_heads, head_dim = v.shape[0], v.shape[2]
    ctx = torch.einsum("hts,hsd->htd", delta_p, v.float())
    wo = w_o.float().reshape(w_o.shape[0], n_heads, head_dim)
    delta_o = torch.einsum("htd,mhd->htm", ctx, wo)
    return delta_o.pow(2).sum(-1).div(delta_o.shape[-1]).mean()


def calibration_loss(*, q: Tensor, k_native: Tensor, v_native: Tensor, k_mapped: Tensor, v_mapped: Tensor,
                     o_native: Tensor, w_o: Tensor, scaling: float, q_positions: Tensor,
                     cfg: AttnCalibConfig) -> Tensor:
    """Key + value calibration loss of one sequence and layer (module doc); keys / values GQA-expanded to H heads."""
    p_native = attention_weights(q, k_native, scaling, q_positions).detach()
    p_mapped = attention_weights(q, k_mapped, scaling, q_positions)
    kl = (p_native * (torch.log(p_native + KL_EPS) - torch.log(p_mapped + KL_EPS))).sum(-1).mean()
    key_out = per_head_output_error(p_mapped - p_native, v_native.detach(), w_o)
    o_hat = attention_output(p_mapped.detach(), v_mapped, w_o)
    denom = o_native.float().pow(2).sum().clamp_min(cfg.value_eps)
    value_loss = (o_hat - o_native.float()).pow(2).sum() / denom
    return cfg.key_kl_weight * kl + cfg.key_out_weight * key_out + value_loss


# ------------------------------------------------------------------------------------------------- folding
def fold_layer(m: SlotLayerMap, B: Tensor, G: Tensor) -> SlotLayerMap:
    """One slot map with its correction folded in (W, y_mean, and an MLP residual's ``down``; x_mean unchanged)."""
    if m.x_mean is not None and m.x_mean.shape[0] != 1:
        raise ValueError(f"L{m.target_layer}.{m.target_slot}: attn_calib cannot fold a per-head-centered map "
                         f"({m.x_mean.shape[0]} x_mean groups)")
    with torch.no_grad():
        dev = B.device
        W, ym = fold_low_rank(m.W.to(dev), None if m.y_mean is None else m.y_mean.to(dev), B, G)
        mlp = m.mlp
        if mlp is not None:
            down, _ = fold_low_rank(mlp.down.to(dev), None, B, G)
            mlp = replace(mlp, down=down.detach().cpu().contiguous())
    return replace(m, W=W.detach().cpu().contiguous(), y_mean=None if ym is None else ym.detach().cpu().contiguous(),
                   mlp=mlp)


def fold_map(base: SlotMap, params: Mapping[int, Params]) -> SlotMap:
    """``base`` with each target layer's (B_k, G_k, B_v, G_v) folded into its ``k`` / ``v`` maps; layers without
    params keep the base."""
    layers = []
    for m in base.layers:
        p = params.get(m.target_layer)
        if p is None or m.target_slot not in (KEY, VALUE):
            layers.append(m)
            continue
        B, G = (p[0], p[1]) if m.target_slot == KEY else (p[2], p[3])
        layers.append(fold_layer(m, B, G))
    return replace(base, layers=tuple(layers))


# ------------------------------------------------------------------------------------------------- items
@dataclass(frozen=True)
class CalibItem:
    """One training / held-out sequence: ``ids`` (what the receiver reads), ``doc`` = index of its mapped prefix
    ``ids[:split]`` in the doc list, ``q_positions`` = absolute query positions."""

    id: str
    ids: tuple[int, ...]
    doc: int
    split: int
    q_positions: tuple[int, ...]


@dataclass
class CalibData:
    docs: list[tuple[int, ...]]            # unique mapped prefixes (shared by the items of one document)
    train: list[CalibItem]
    heldout: list[CalibItem]               # fixed_best only (per-layer held-out loss)

    def all_items(self) -> list[CalibItem]:
        return [*self.train, *self.heldout]


def _item(ex: Example, kind: str, tail: int, docs: dict[tuple[int, ...], int]) -> CalibItem:
    ids = tuple(ex.prefix) + tuple(ex.cont)
    if kind == "corpus":
        split = len(ids)
        if tail >= len(ids):
            raise ValueError(f"{ex.id}: tail_window {tail} >= document length {len(ids)}")
        q = tuple(range(len(ids) - tail, len(ids)))
    else:
        split = len(ex.prefix)
        r0, r1 = supervised_rows(ex)
        if split + r1 >= len(ids):
            raise ValueError(f"{ex.id}: supervised rows [{r0}, {r1}) reach past the sequence (the last row has no "
                             "query token)")
        q = tuple(range(split + r0 + 1, split + r1 + 1))
    if split < 1 or not q:
        raise ValueError(f"{ex.id}: empty mapped prefix or no query positions")
    doc = docs.setdefault(ids[:split], len(docs))
    return CalibItem(id=ex.id, ids=ids, doc=doc, split=split, q_positions=q)


def calib_data(cfg: AttnCalibConfig, train: Sequence[Example], heldout: Sequence[Example]) -> CalibData:
    """The training items (and, for fixed_best, the held-out ones) of ``cfg.data.kind`` (module doc)."""
    kind = cfg.data.kind
    docs: dict[tuple[int, ...], int] = {}
    tr = [_item(e, kind, cfg.tail_window, docs) for e in train]
    ho = [_item(e, kind, cfg.tail_window, docs) for e in heldout] if cfg.stop.rule == "fixed_best" else []
    if not tr:
        raise ValueError("attn_calib: no training examples")
    return CalibData(docs=list(docs), train=tr, heldout=ho)


def item_order(cfg: AttnCalibConfig, n_train: int) -> list[int]:
    """Train item of each per-layer step: corpus = ``epochs`` passes in order; traces = ``item_views`` cycled."""
    if cfg.data.kind == "corpus":
        return [i for _ in range(cfg.epochs) for i in range(n_train)]
    return [s % n_train for s in range(cfg.item_views)]


def warmup_steps(cfg: AttnCalibConfig, n_steps: int) -> int:
    """Linear-warmup length (old ``max(1, int(warmup_frac * steps))``; 0 = constant lr from step 0)."""
    return max(1, int(cfg.warmup_frac * n_steps)) if cfg.warmup_frac > 0 else 0


def snapshot_steps(cfg: AttnCalibConfig, n_steps: int) -> list[int]:
    """Per-layer steps of the early-stopping snapshots: 0, every ``eval_every``, and the last."""
    every = cfg.stop.eval_every
    steps = list(range(0, n_steps + 1, every))
    return steps if steps[-1] == n_steps else [*steps, n_steps]


# ------------------------------------------------------------------------------------------------- captures
@dataclass
class LayerCaptures:
    """One target layer's captures (CPU, receiver dtype): per doc the mapped content ``y0k`` / ``y0v`` [split, w] and
    the native ``kdoc`` / ``vdoc`` [n_kv, split, hd]; per item (q [H, Q, hd], k_rest / v_rest [n_kv, R, hd] native K/V
    after the prefix, o [Q, d_model]); ``w_o`` [d_model, H*hd] fp32."""

    y0k: list[Tensor] = field(default_factory=list)
    y0v: list[Tensor] = field(default_factory=list)
    kdoc: list[Tensor | None] = field(default_factory=list)
    vdoc: list[Tensor | None] = field(default_factory=list)
    items: list[tuple[Tensor, Tensor, Tensor, Tensor]] = field(default_factory=list)
    w_o: Tensor | None = None

    def nbytes(self) -> int:
        ts = [*self.y0k, *self.y0v, *(t for t in (*self.kdoc, *self.vdoc) if t is not None),
              *(t for it in self.items for t in it)]
        return sum(t.numel() * t.element_size() for t in ts)

    def to(self, device: torch.device) -> LayerCaptures:
        def mv(t: Tensor | None) -> Tensor | None:
            return None if t is None else t.to(device)

        return LayerCaptures(y0k=[t.to(device) for t in self.y0k], y0v=[t.to(device) for t in self.y0v],
                             kdoc=[mv(t) for t in self.kdoc], vdoc=[mv(t) for t in self.vdoc],
                             items=[tuple(t.to(device) for t in it) for it in self.items],  # type: ignore[misc]
                             w_o=self.w_o)


def capture_bytes_per_layer(data: CalibData, *, width: int, n_heads: int, head_dim: int, d_model: int,
                            elem: int) -> int:
    """Host bytes of one layer's captures (the grouping estimate)."""
    per_doc = sum(4 * len(d) * width for d in data.docs)
    per_item = sum(2 * (len(it.ids) - it.split) * width + len(it.q_positions) * (n_heads * head_dim + d_model)
                   for it in data.all_items())
    return (per_doc + per_item) * elem


def layer_groups(layers: Sequence[int], bytes_per_layer: int, budget: int) -> list[list[int]]:
    """Consecutive groups of ``layers`` whose captures fit ``budget`` (one group when everything fits)."""
    n = len(layers)
    per = n if bytes_per_layer * n <= budget else max(1, int(budget // max(bytes_per_layer, 1)))
    return [list(layers[i:i + per]) for i in range(0, n, per)]


def host_budget() -> int:
    free = host_free_bytes()
    return HOST_CAP_BYTES if free <= 0 else min(HOST_CAP_BYTES, int(HOST_SHARE * free))


def capture_group(src: ModelAdapter, tgt: ModelAdapter, base: SlotMap, group: Sequence[int],
                  data: CalibData) -> dict[int, LayerCaptures]:
    """The captures of ``group``'s layers: one source pass per doc (prefill, ``to_slots``, the base map of these layers
    in the receiver dtype) and one receiver ``attention_probe`` per item at its query positions."""
    caps = {t: LayerCaptures() for t in group}
    sub = replace(base, layers=tuple(m for m in base.layers if m.target_layer in caps
                                     and m.target_slot in (KEY, VALUE)))
    dtype = tgt.dtype  # type: ignore[attr-defined]
    with torch.no_grad():
        for doc in data.docs:
            ids = torch.tensor([doc], dtype=torch.long, device=src.input_device)
            out = src.prefill(ids, logits_to_keep=1)
            mapped = sub.apply(src.to_slots(out.cache), dtype=dtype)
            del out
            for t, c in caps.items():
                c.y0k.append(mapped[KEY][t][0].detach().cpu().clone())
                c.y0v.append(mapped[VALUE][t][0].detach().cpu().clone())
                c.kdoc.append(None)
                c.vdoc.append(None)
            del mapped
        for it in data.all_items():
            probe = tgt.attention_probe(torch.tensor([it.ids], dtype=torch.long), list(group),
                                        torch.tensor(it.q_positions, dtype=torch.long))
            for j, t in enumerate(group):
                c = caps[t]
                k, v = probe.k[j], probe.v[j]
                if c.kdoc[it.doc] is None:
                    c.kdoc[it.doc] = k[:, :it.split].clone()
                    c.vdoc[it.doc] = v[:, :it.split].clone()
                c.items.append((probe.q[j], k[:, it.split:].clone(), v[:, it.split:].clone(), probe.o[j]))
                c.w_o = probe.w_o[j]
            del probe
    return caps


# ------------------------------------------------------------------------------------------------- per-layer training
@dataclass
class LayerResult:
    """``snaps`` = per-layer step -> (B_k, G_k, B_v, G_v) on CPU (early_stop); fixed_best: ``best`` params, the
    selected epoch (-1 = base) and its held-out loss; ``final_loss`` = the last training step's loss."""

    snaps: dict[int, Params]
    best: Params | None
    best_epoch: int | None
    best_loss: float | None
    final_loss: float


@dataclass
class LayerGeometry:
    n_kv: int
    head_dim: int
    n_heads: int
    scaling: float
    codec: RotaryCodec


def train_layer(caps: LayerCaptures, data: CalibData, cfg: AttnCalibConfig, init: tuple[Tensor, Tensor],
                geo: LayerGeometry, device: torch.device) -> LayerResult:
    """Train one target layer's correction on its captures (module doc)."""
    width = geo.n_kv * geo.head_dim
    bk, bv = init[0].to(device).clone(), init[1].to(device).clone()
    gk = torch.zeros(cfg.rank, width, device=device)
    gv = torch.zeros(cfg.rank, width, device=device)
    params = [bk, gk, bv, gv]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if device.type == "cuda" and caps.nbytes() < DEVICE_SHARE * device_free_bytes(device):
        caps = caps.to(device)
    w_o = caps.w_o.to(device)  # type: ignore[union-attr]
    repeat = geo.n_heads // geo.n_kv
    items = data.all_items()

    def item_loss(i: int) -> Tensor:
        it = items[i]
        s = it.split
        q, k_rest, v_rest, o = caps.items[i]
        y0k = caps.y0k[it.doc].to(device).float()
        y0v = caps.y0v[it.doc].to(device).float()
        k_content = apply_correction(y0k, bk, gk).view(s, geo.n_kv, geo.head_dim).permute(1, 0, 2)
        k_map = geo.codec.apply(k_content, torch.arange(s, device=device))
        v_map = apply_correction(y0v, bv, gv).view(s, geo.n_kv, geo.head_dim).permute(1, 0, 2)
        k_rest, v_rest = k_rest.to(device).float(), v_rest.to(device).float()
        k_nat = torch.cat([caps.kdoc[it.doc].to(device).float(), k_rest], dim=1)  # type: ignore[union-attr]
        v_nat = torch.cat([caps.vdoc[it.doc].to(device).float(), v_rest], dim=1)  # type: ignore[union-attr]
        return calibration_loss(
            q=q.to(device).float(), k_native=repeat_kv(k_nat, repeat), v_native=repeat_kv(v_nat, repeat),
            k_mapped=repeat_kv(torch.cat([k_map, k_rest], dim=1), repeat),
            v_mapped=repeat_kv(torch.cat([v_map, v_rest], dim=1), repeat), o_native=o.to(device).float(), w_o=w_o,
            scaling=geo.scaling, q_positions=torch.tensor(it.q_positions, device=device), cfg=cfg)

    def cpu_params() -> Params:
        return tuple(p.detach().to("cpu", copy=True) for p in params)  # type: ignore[return-value]

    n_train = len(data.train)
    held = range(n_train, len(items))

    def heldout_loss() -> float:
        if not held:
            return float("nan")
        with torch.no_grad():
            vals = [float(item_loss(i)) for i in held]
        return sum(vals) / len(vals)

    early = cfg.stop.rule == "early_stop"
    order = item_order(cfg, n_train)
    warm = warmup_steps(cfg, len(order))
    snaps: dict[int, Params] = {}
    best: dict[str, object] = {"loss": float("inf"), "params": None, "epoch": None}

    def maybe_best(epoch: int) -> None:
        hl = heldout_loss()
        if hl == hl and hl < best["loss"]:  # type: ignore[operator]
            best.update(loss=hl, params=cpu_params(), epoch=epoch)

    if early:
        snaps[0] = cpu_params()
    else:
        maybe_best(-1)
    loss = torch.full((), float("nan"))
    for step, i in enumerate(order):
        if warm:
            for g in opt.param_groups:
                g["lr"] = cfg.lr * min(1.0, (step + 1) / warm)
        loss = item_loss(i)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        done = step + 1
        if early and done % cfg.stop.eval_every == 0:
            snaps[done] = cpu_params()
        if not early and done % n_train == 0:
            maybe_best(done // n_train - 1)
    if early and len(order) % cfg.stop.eval_every:
        snaps[len(order)] = cpu_params()
    final = float(loss.detach())
    if early:
        return LayerResult(snaps=snaps, best=None, best_epoch=None, best_loss=None, final_loss=final)
    if best["params"] is None:  # no held-out docs: the last parameters
        return LayerResult(snaps={}, best=cpu_params(), best_epoch=cfg.epochs - 1, best_loss=None, final_loss=final)
    return LayerResult(snaps={}, best=best["params"], best_epoch=best["epoch"],  # type: ignore[arg-type]
                       best_loss=best["loss"], final_loss=final)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------- resume
def _layer_name(t: int) -> str:
    return f"layer{t:03d}"


def _save_layer(ctx: Stage2Context, t: int, res: LayerResult) -> None:
    tensors: dict[str, Tensor] = {}
    for s, p in res.snaps.items():
        tensors.update({f"s{s}.{j}": x for j, x in enumerate(p)})
    if res.best is not None:
        tensors.update({f"best.{j}": x for j, x in enumerate(res.best)})
    state = {"steps": sorted(res.snaps), "best_epoch": res.best_epoch,
             "best_loss": None if res.best_loss is None else hexf(res.best_loss), "final_loss": hexf(res.final_loss)}
    ctx.ckpt.save(_layer_name(t), tensors, state)


def _load_layer(ctx: Stage2Context, t: int) -> LayerResult | None:
    got = ctx.ckpt.load(_layer_name(t))
    if got is None:
        return None
    tensors, state = got
    snaps = {int(s): tuple(tensors[f"s{s}.{j}"] for j in range(4)) for s in state["steps"]}  # type: ignore[union-attr]
    best = tuple(tensors[f"best.{j}"] for j in range(4)) if "best.0" in tensors else None
    bl = state["best_loss"]
    return LayerResult(snaps=snaps, best=best, best_epoch=state["best_epoch"],  # type: ignore[arg-type]
                       best_loss=None if bl is None else unhexf(str(bl)), final_loss=unhexf(str(state["final_loss"])))


# ------------------------------------------------------------------------------------------------- the plug-in
def _check_base(base: SlotMap, tgt: ModelAdapter, layers: Sequence[int]) -> None:
    for t in layers:
        for slot in (KEY, VALUE):
            m = base.layer(t, slot)
            if m.d_out != tgt.cache.slot(slot).width:
                raise ValueError(f"base map L{t}.{slot}: width {m.d_out} != receiver slot width")
            if m.x_mean is not None and m.x_mean.shape[0] != 1:
                raise ValueError(f"base map L{t}.{slot}: attn_calib needs one x_mean group, got {m.x_mean.shape[0]}")


def _heldout_examples(cfg: AttnCalibConfig, ctx: Stage2Context) -> tuple[Example, ...]:
    held = tuple(ctx.data.heldout)
    if not held:
        raise ValueError("attn_calib early_stop needs held-out examples (step-0 check and selection)")
    if cfg.data.kind == "corpus":
        for e in held:
            if len(e.cont) != cfg.es_continuation or not e.prefix:
                raise ValueError(f"held-out doc {e.id}: cont must be the last es_continuation = {cfg.es_continuation} "
                                 f"tokens after a non-empty prefix (got {len(e.prefix)} + {len(e.cont)})")
    return held


@register_stage2
class AttnCalib:
    kind: ClassVar[str] = "attn_calib"
    Config: ClassVar[type] = AttnCalibConfig
    requires: ClassVar[Capability] = Capability.ATTENTION_OUTPUT

    def train(self, cfg: AttnCalibConfig, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, Record]:
        src, tgt = ctx.src, ctx.tgt
        if not tgt.has(Capability.ATTENTION_OUTPUT):
            raise CapabilityError(type(tgt), Capability.ATTENTION_OUTPUT, "stage2 attn_calib requires it")
        if ctx.data.kind != cfg.data.kind:
            raise ValueError(f"attn_calib on {cfg.data.kind} data got {ctx.data.kind} examples")
        k_slot = tgt.cache.slot(KEY)
        layers = list(k_slot.layers)
        _check_base(base, tgt, layers)
        data = calib_data(cfg, ctx.data.train, ctx.data.heldout)
        early = cfg.stop.rule == "early_stop"
        held_ex = _heldout_examples(cfg, ctx) if early else ()
        device = tgt.input_device
        n_steps = len(item_order(cfg, len(data.train)))
        torch.manual_seed(ctx.method.seed)
        inits = {t: (torch.randn(k_slot.width, cfg.rank, device=device) * cfg.init_std,
                     torch.randn(k_slot.width, cfg.rank, device=device) * cfg.init_std) for t in layers}
        results: dict[int, LayerResult] = {}
        for t in layers:
            got = _load_layer(ctx, t)
            if got is not None:
                results[t] = got
        todo = [t for t in layers if t not in results]
        if results:
            ctx.log(f"attn_calib: resumed with {len(results)}/{len(layers)} layers trained")
        groups: list[list[int]] = []
        stop_reason = "steps"
        geo = None
        if todo:
            if k_slot.rope is None:
                raise ValueError("attn_calib: the receiver's k slot has no RoPE spec")
            # geometry (query heads, softmax scale, d_model) from a 2-token probe
            probe = tgt.attention_probe(torch.tensor([data.train[0].ids[:2]], dtype=torch.long), [todo[0]],
                                        torch.tensor([1], dtype=torch.long))
            geo = LayerGeometry(n_kv=k_slot.heads, head_dim=k_slot.head_dim, n_heads=int(probe.q[0].shape[0]),
                                scaling=probe.scaling, codec=RotaryCodec(k_slot.rope, k_slot.head_dim))
            elem = torch.empty((), dtype=tgt.dtype).element_size()  # type: ignore[attr-defined]
            per = capture_bytes_per_layer(data, width=k_slot.width, n_heads=geo.n_heads, head_dim=geo.head_dim,
                                          d_model=int(probe.o[0].shape[-1]), elem=elem)
            del probe
            groups = layer_groups(todo, per, host_budget())
            ctx.log(f"attn_calib: {len(data.train)} train items on {len(data.docs)} docs, {n_steps} per-layer steps, "
                    f"{len(todo)} layers in {len(groups)} group(s) ({per * len(todo) / 2 ** 30:.2f} GiB captures)")
        for group in groups:
            caps = capture_group(src, tgt, base, group, data)
            for t in group:
                assert geo is not None
                res = train_layer(caps.pop(t), data, cfg, inits[t], geo, device)
                results[t] = res
                _save_layer(ctx, t, res)
                ctx.log(f"attn_calib: layer {t} trained {n_steps} steps (final loss {res.final_loss:.5f}"
                        + ("" if early else f", best epoch {res.best_epoch}") + ")")
                signal = ctx.stop.requested()
                if signal == "pause":
                    raise TrainingPaused(f"attn_calib paused after layer {t}")
                if signal == "finalize":
                    stop_reason = "finalize"
                    break
            del caps
            if stop_reason == "finalize":
                break
        record: dict[str, object] = {
            "rule": cfg.stop.rule, "data": cfg.data.kind, "n_train": len(data.train), "n_docs": len(data.docs),
            "n_heldout": len(held_ex) if early else len(data.heldout), "budget_steps": n_steps, "rank": cfg.rank,
            "layer_groups": len(groups), "final_loss": {str(t): r.final_loss for t, r in sorted(results.items())},
        }
        if stop_reason == "finalize" and len(results) < len(layers):
            ctx.log(f"attn_calib: finalized during training ({len(results)}/{len(layers)} layers): the stage-1 map")
            record.update(best_step=0, curve=[], stop_reason="finalize", trained_layers=sorted(results))
            return base, record
        if not early:
            folded = fold_map(base, {t: r.best for t, r in results.items() if r.best is not None})
            record.update(stop_reason=stop_reason, layer_best_epoch={str(t): r.best_epoch for t, r in
                                                                     sorted(results.items())},
                          layer_best_loss={str(t): r.best_loss for t, r in sorted(results.items())},
                          selection="per-layer held-out calibration loss (fixed_best)")
            return folded, record
        return self._select(cfg, base, ctx, results, held_ex, record)

    @staticmethod
    def _select(cfg: AttnCalibConfig, base: SlotMap, ctx: Stage2Context, results: Mapping[int, LayerResult],
                held_ex: Sequence[Example], record: dict[str, object]) -> tuple[SlotMap, Record]:
        """Whole-map e2e held-out KL at every common snapshot step, in order, with the patience rule."""
        src, tgt = ctx.src, ctx.tgt
        device = tgt.input_device
        steps = sorted(set.intersection(*(set(r.snaps) for r in results.values())))
        got = ctx.ckpt.load(CHECKS)
        stored = {int(k): unhexf(v) for k, v in (got[1].get("kl", {}) if got else {}).items()}  # type: ignore[union-attr]
        speed = resolve_speed(ctx.speed, src=src, tgt=tgt, train=(), heldout=held_ex, eff_batch=1, device=device)
        loss = LossConfig(kl=1.0, divergence="forward", teacher_topk=None, attn_out=0.0, attn_map=0.0, hidden=0.0,
                          layer_every=1)
        obj = PairObjective(src, tgt, ctx.teacher, loss, speed=speed, device=device, memo_train=False)
        dtype = tgt.dtype  # type: ignore[attr-defined]
        tracker = PatienceTracker(cfg.stop.patience, cfg.stop.min_delta)
        best: SlotMap | None = None
        reason = "steps"
        evaluate: Callable[[SlotMap], float] = lambda m: obj.heldout_kl(  # noqa: E731
            held_ex, slotmap_mapper(m.to(device), dtype), frozen=False)
        for s in steps:
            cand = base if s == 0 else fold_map(base, {t: r.snaps[s] for t, r in results.items()})
            if s in stored:
                kl = stored[s]
            else:
                kl = evaluate(cand)
                stored[s] = kl
                ctx.ckpt.save(CHECKS, {}, {"kl": {str(k): hexf(v) for k, v in sorted(stored.items())}})
            if tracker.update(s, kl):
                best = cand
            ctx.log(f"attn_calib: check at per-layer step {s}: held-out e2e KL {kl:.5f} (best {tracker.best:.5f} @ "
                    f"{tracker.best_step})")
            if tracker.should_stop:
                reason = "early_stop"
                break
            signal = ctx.stop.requested()
            if signal == "pause":
                raise TrainingPaused(f"attn_calib paused at check {s}")
            if signal == "finalize":
                reason = "finalize"
                break
        if best is None:
            raise RuntimeError(f"attn_calib: no finite held-out KL among checks {tracker.curve}")
        record.update(curve=[[s, v] for s, v in sorted(tracker.curve.items())], best_step=int(tracker.best_step or 0),
                      best_kl=tracker.best, stopped_at=max(tracker.curve), stop_reason=reason,
                      improved=bool(tracker.best_step), snapshot_steps=steps,
                      selection="whole-map held-out e2e KL (eval path, receiver dtype), patience rule")
        return best, record
