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

Data (``ctx.data``; ``Example.prefix + cont`` = the sequence the receiver reads; the mapped span is the ``prefix``):

* ``corpus``: each example is one document, mapped WHOLE; queries = its last ``tail_window`` positions (refused when
  ``tail_window >= len(doc)``, never clamped). ``cont`` = the doc's last ``cont.length`` tokens: the held-out e2e KL
  span. Per-layer steps = ``epochs`` x the train docs in order.
* ``selfstudy`` / ``traces``: queries (``queries``) = ``native``: every position after the prefix (the receiver's own
  tokens); ``supervised``: the positions of the tokens the supervised rows predict (``Example.mask`` row r ->
  position ``len(prefix) + r + 1``; the old trace rule). Per-layer steps = ``n_train x epochs`` (selfstudy) or
  ``item_views`` (traces: train items cycled in order).

Loop (critic #2; NOT ``train/loop.py``): target layers are trained one at a time, in consecutive LAYER GROUPS whose
captures fit the host budget (``SpeedConfig.calib_host_gb``; one source + one receiver pass over the data per group;
the grouping never changes the result). Each layer: AdamW over (B_k, G_k, B_v, G_v), batch 1, linear lr warmup over
``warmup_steps`` (none at 0) then constant, global grad clip. The B inits are drawn once for every layer (layer
order, key then value, ``N(0, init_std)`` on the train device, right after ``torch.manual_seed(MethodConfig.seed)``);
G = 0. (B, G) snapshots at per-layer step 0, every ``snapshot_every`` steps and the last step.

Selection (``select_metric``; ``stop`` = the stop rule over the checks, ``kvt.train.stopping``):

* ``e2e_kl``: after every layer is trained, the WHOLE map at each snapshot step (every layer at the same step; step 0
  = the stage-1 map) is scored in order by the shared held-out KL evaluator (``PairObjective.heldout_kl`` through the
  eval path: the folded SlotMap applied in the receiver dtype on a plain cache). Same pick as stopping online.
* ``layer_attn``: per layer, its snapshots scored by the mean calibration loss over the held-out items (the old
  corpus ``fixed_best`` rule with ``snapshot_every = n_train``: the base, then every epoch).

Resume (``ctx.ckpt``): every trained layer is checkpointed as ``layer<NNN>`` (its snapshots and per-layer curve), every
scored e2e check in ``checks`` (KLs bit-exact); a re-run trains only the missing layers (re-capturing only them) and
re-scores only unrecorded checks. Stop signal: checked after every layer and every check; ``pause`` raises
``TrainingPaused`` (state saved), ``finalize`` stops training (unfinished layers keep the base: the map at step 0) or
stops scoring (best so far).

Tensor parallelism (``docs/TP.md``): ``attention_probe`` of a head-sharded receiver returns the WHOLE model's heads
and the base map stays whole, so every rank trains every layer as TP 1 does (on the whole receiver geometry,
``kvt.stats.gather.full_cache``) and then takes rank 0's result; the held-out checks run sharded (identical logits);
the host budget is split between the ranks and the stop signal is rank 0's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar

import torch
from torch import Tensor

from kvt.config.schema import AttnCalibConfig, SpeedConfig
from kvt.data.base import Example
from kvt.maps import bridge
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability, CapabilityError, ModelAdapter
from kvt.models.placement import free_bytes
from kvt.models.rope import RotaryCodec
from kvt.stats.gather import full_cache
from kvt.store.checkpoint import hexf, unhexf
from kvt.train.batching import PairObjective, resolve_speed
from kvt.train.loop import TrainingPaused
from kvt.train.parallel import agree, agreed_signal
from kvt.train.stopping import PatienceTracker, stopper

KEY, VALUE = "k", "v"           # the slots attention_probe's k / v belong to
KL_EPS = 1e-9                   # log(p + eps) in the key KL (old calibration_loss)
HOST_SHARE = 0.5                # layer groups: captures within this share of MemAvailable ...
HOST_CAP_BYTES = 256 * 2 ** 30  # ... capped here (calib_host_gb "auto"); memory only, never the result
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
    heldout: list[CalibItem]               # layer_attn only (per-layer held-out loss)

    def all_items(self) -> list[CalibItem]:
        return [*self.train, *self.heldout]


def query_positions(cfg: AttnCalibConfig, ex: Example) -> tuple[int, tuple[int, ...]]:
    """(mapped length, query positions) of one example (module doc)."""
    n = len(ex.prefix) + len(ex.cont)
    if cfg.data.kind == "corpus":
        if cfg.tail_window >= n:  # type: ignore[operator]
            raise ValueError(f"{ex.id}: tail_window {cfg.tail_window} >= document length {n}")
        return n, tuple(range(n - cfg.tail_window, n))  # type: ignore[operator]
    p = len(ex.prefix)
    if cfg.queries == "native":
        return p, tuple(range(p, n))
    return p, tuple(p + r + 1 for r, b in enumerate(ex.mask) if b and p + r + 1 < n)


def calib_data(cfg: AttnCalibConfig, train: Sequence[Example], heldout: Sequence[Example]) -> CalibData:
    """The training items (and, for ``layer_attn``, the held-out ones)."""
    docs: dict[tuple[int, ...], int] = {}

    def item(ex: Example) -> CalibItem:
        split, q = query_positions(cfg, ex)
        if split < 1 or not q:
            raise ValueError(f"{ex.id}: empty mapped prefix or no query positions")
        ids = tuple(ex.prefix) + tuple(ex.cont)
        return CalibItem(id=ex.id, ids=ids, doc=docs.setdefault(ids[:split], len(docs)), split=split, q_positions=q)

    tr = [item(e) for e in train]
    ho = [item(e) for e in heldout] if cfg.select_metric == "layer_attn" else []
    if not tr:
        raise ValueError("attn_calib: no training examples")
    return CalibData(docs=list(docs), train=tr, heldout=ho)


def item_order(cfg: AttnCalibConfig, n_train: int) -> list[int]:
    """Train item of each per-layer step: ``epochs`` passes in order; traces = ``item_views`` cycled."""
    if cfg.data.kind == "traces":
        return [s % n_train for s in range(cfg.item_views)]
    return [i for _ in range(cfg.epochs) for i in range(n_train)]


def snapshot_steps(cfg: AttnCalibConfig, n_steps: int) -> list[int]:
    """Per-layer snapshot steps: 0, every ``snapshot_every``, and the last."""
    steps = list(range(0, n_steps + 1, cfg.snapshot_every))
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


def host_budget(speed: SpeedConfig) -> int:
    """Capture bytes per layer group: ``calib_host_gb``, or ``auto`` = min(256 GiB, half of MemAvailable); tensor
    parallel: the ranks share the host (1 / world each, the minimum over ranks)."""
    from kvt.dist import tp

    if speed.calib_host_gb != "auto":
        return int(float(speed.calib_host_gb) * 2 ** 30) // tp.world
    free = free_bytes("cpu")
    budget = HOST_CAP_BYTES if free <= 0 else min(HOST_CAP_BYTES, int(HOST_SHARE * free))
    return tp.agree_min(budget // tp.world) if tp.active else budget


def capture_group(src: ModelAdapter, tgt: ModelAdapter, base: SlotMap, group: Sequence[int],
                  data: CalibData) -> dict[int, LayerCaptures]:
    """The captures of ``group``'s layers: one source pass per doc (``bridge``: prefill, strip, the base map of these
    layers in the receiver dtype) and one receiver ``attention_probe`` per item at its query positions."""
    caps = {t: LayerCaptures() for t in group}
    sub = replace(base, layers=tuple(m for m in base.layers if m.target_layer in caps
                                     and m.target_slot in (KEY, VALUE)))
    with torch.no_grad():
        for doc in data.docs:
            slots = bridge.source_slots(src, torch.tensor([doc], dtype=torch.long))
            mapped = bridge.map_slots(slots, sub, map_dtype=tgt.dtype)
            del slots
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
    """``snaps`` = per-layer step -> (B_k, G_k, B_v, G_v) on CPU; ``curve`` = per-layer step -> held-out calibration
    loss (``layer_attn`` only); ``final_loss`` = the last training step's loss."""

    snaps: dict[int, Params]
    curve: dict[int, float]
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
    params = [init[0].to(device).clone(), torch.zeros(cfg.rank, width, device=device),
              init[1].to(device).clone(), torch.zeros(cfg.rank, width, device=device)]
    bk, gk, bv, gv = params
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if device.type == "cuda" and caps.nbytes() < DEVICE_SHARE * free_bytes(device):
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

    held = range(len(data.train), len(items))
    order = item_order(cfg, len(data.train))
    steps = set(snapshot_steps(cfg, len(order)))
    snaps: dict[int, Params] = {}
    curve: dict[int, float] = {}

    def snapshot(step: int) -> None:
        snaps[step] = tuple(p.detach().to("cpu", copy=True) for p in params)  # type: ignore[assignment]
        if held:
            with torch.no_grad():
                curve[step] = sum(float(item_loss(i)) for i in held) / len(held)

    snapshot(0)
    loss = torch.full((), float("nan"))
    for step, i in enumerate(order):
        if cfg.warmup_steps:
            for g in opt.param_groups:
                g["lr"] = cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)
        loss = item_loss(i)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if step + 1 in steps:
            snapshot(step + 1)
    return LayerResult(snaps=snaps, curve=curve, final_loss=float(loss.detach()))


def select_checks(cfg: AttnCalibConfig, curve: Mapping[int, float]) -> PatienceTracker:
    """The stop rule run over ``curve`` in step order (stops scoring once ``should_stop``)."""
    tracker = stopper(cfg.stop)
    for s in sorted(curve):
        tracker.update(s, curve[s])
        if tracker.should_stop:
            break
    if tracker.best_step is None:
        raise RuntimeError(f"attn_calib: no finite held-out value among checks {dict(curve)}")
    return tracker


# ------------------------------------------------------------------------------------------------- resume
def _layer_name(t: int) -> str:
    return f"layer{t:03d}"


def _save_layer(ctx: Stage2Context, t: int, res: LayerResult) -> None:
    tensors = {f"s{s}.{j}": x for s, p in res.snaps.items() for j, x in enumerate(p)}
    ctx.ckpt.save(_layer_name(t), tensors, {"steps": sorted(res.snaps), "final_loss": hexf(res.final_loss),
                                            "curve": [[s, hexf(v)] for s, v in sorted(res.curve.items())]})


def _load_layer(ctx: Stage2Context, t: int) -> LayerResult | None:
    got = ctx.ckpt.load(_layer_name(t))
    if got is None:
        return None
    tensors, state = got
    snaps = {int(s): tuple(tensors[f"s{s}.{j}"] for j in range(4)) for s in state["steps"]}  # type: ignore[union-attr]
    return LayerResult(snaps=snaps, curve={int(s): unhexf(v) for s, v in state["curve"]},  # type: ignore[union-attr]
                       final_loss=unhexf(str(state["final_loss"])))


# ------------------------------------------------------------------------------------------------- the plug-in
def _check_base(base: SlotMap, tgt: ModelAdapter, layers: Sequence[int]) -> None:
    cache = full_cache(tgt)      # the whole receiver's widths (a head-sharded receiver's base map is whole)
    for t in layers:
        for slot in (KEY, VALUE):
            m = base.layer(t, slot)
            if m.d_out != cache.slot(slot).width:
                raise ValueError(f"base map L{t}.{slot}: width {m.d_out} != receiver slot width")
            if m.x_mean is not None and m.x_mean.shape[0] != 1:
                raise ValueError(f"base map L{t}.{slot}: attn_calib needs one x_mean group, got {m.x_mean.shape[0]}")


def _heldout_examples(cfg: AttnCalibConfig, ctx: Stage2Context) -> tuple[Example, ...]:
    held = tuple(ctx.data.heldout)
    if not held:
        raise ValueError("attn_calib needs held-out examples (step-0 check and selection)")
    if cfg.data.kind == "corpus":
        for e in held:
            if len(e.cont) != cfg.cont.length or not e.prefix:
                raise ValueError(f"held-out doc {e.id}: cont must be the last cont.length = {cfg.cont.length} tokens "
                                 f"after a non-empty prefix (got {len(e.prefix)} + {len(e.cont)})")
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
        k_slot = full_cache(tgt).slot(KEY)
        layers = list(k_slot.layers)
        _check_base(base, tgt, layers)
        held_ex = _heldout_examples(cfg, ctx)
        data = calib_data(cfg, ctx.data.train, held_ex)
        device = tgt.input_device
        n_steps = len(item_order(cfg, len(data.train)))
        torch.manual_seed(ctx.method.seed)
        inits = {t: (torch.randn(k_slot.width, cfg.rank, device=device) * cfg.init_std,
                     torch.randn(k_slot.width, cfg.rank, device=device) * cfg.init_std) for t in layers}
        results = {t: r for t in layers if (r := _load_layer(ctx, t)) is not None}   # ctx.ckpt agrees across ranks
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
            per = capture_bytes_per_layer(data, width=k_slot.width, n_heads=geo.n_heads, head_dim=geo.head_dim,
                                          d_model=int(probe.o[0].shape[-1]),
                                          elem=torch.empty((), dtype=tgt.dtype).element_size())
            del probe
            groups = layer_groups(todo, per, host_budget(ctx.speed))
            ctx.log(f"attn_calib: {len(data.train)} train items on {len(data.docs)} docs, {n_steps} per-layer steps, "
                    f"{len(todo)} layers in {len(groups)} group(s) ({per * len(todo) / 2 ** 30:.2f} GiB captures)")
        for group in groups:
            caps = capture_group(src, tgt, base, group, data)
            for t in group:
                assert geo is not None
                results[t] = res = agree(train_layer(caps.pop(t), data, cfg, inits[t], geo, device))   # TP: rank 0's
                _save_layer(ctx, t, res)
                ctx.log(f"attn_calib: layer {t} trained {n_steps} steps (final loss {res.final_loss:.5f})")
                signal = agreed_signal(ctx.stop)
                if signal == "pause":
                    raise TrainingPaused(f"attn_calib paused after layer {t}")
                if signal == "finalize":
                    stop_reason = "finalize"
                    break
            del caps
            if stop_reason == "finalize":
                break
        record: dict[str, object] = {
            "rule": cfg.stop.kind, "select_metric": cfg.select_metric, "data": cfg.data.kind, "queries": cfg.queries,
            "n_train": len(data.train), "n_docs": len(data.docs), "n_heldout": len(held_ex), "budget_steps": n_steps,
            "rank": cfg.rank, "layer_groups": len(groups),
            "final_loss": {str(t): r.final_loss for t, r in sorted(results.items())},
        }
        if stop_reason == "finalize" and len(results) < len(layers):
            ctx.log(f"attn_calib: finalized during training ({len(results)}/{len(layers)} layers): the stage-1 map")
            record.update(best_step=0, curve=[], stop_reason="finalize", trained_layers=sorted(results))
            return base, record
        if cfg.select_metric == "layer_attn":
            best = {t: select_checks(cfg, r.curve).best_step for t, r in results.items()}
            record.update(stop_reason=stop_reason, layer_best_step={str(t): s for t, s in sorted(best.items())},
                          layer_curve={str(t): sorted(r.curve.items()) for t, r in sorted(results.items())})
            return fold_map(base, {t: results[t].snaps[s] for t, s in best.items()}), record  # type: ignore[index]
        return self._select(cfg, base, ctx, results, held_ex, record)

    @staticmethod
    def _select(cfg: AttnCalibConfig, base: SlotMap, ctx: Stage2Context, results: Mapping[int, LayerResult],
                held_ex: Sequence[Example], record: dict[str, object]) -> tuple[SlotMap, Record]:
        """Whole-map e2e held-out KL at every common snapshot step, in order, under the stop rule."""
        src, tgt = ctx.src, ctx.tgt
        device = tgt.input_device
        steps = sorted(set.intersection(*(set(r.snaps) for r in results.values())))
        got = ctx.ckpt.load(CHECKS)
        stored = {int(k): unhexf(v) for k, v in (got[1].get("kl", {}) if got else {}).items()}  # type: ignore[union-attr]
        speed = resolve_speed(ctx.speed, src=src, tgt=tgt, train=(), heldout=held_ex, device=device)
        obj = PairObjective(src, tgt, ctx.teacher, teacher_topk=None, speed=speed, device=device, memo_train=False)
        tracker = stopper(cfg.stop)
        best: SlotMap | None = None
        reason = "steps"
        for s in steps:
            cand = base if s == 0 else fold_map(base, {t: r.snaps[s] for t, r in results.items()})
            if s not in stored:
                stored[s] = agree(obj.heldout_kl(held_ex, cand.to(device), map_dtype=tgt.dtype))
                ctx.ckpt.save(CHECKS, {}, {"kl": {str(k): hexf(v) for k, v in sorted(stored.items())}})
            if tracker.update(s, stored[s]):
                best = cand
            ctx.log(f"attn_calib: check at per-layer step {s}: held-out e2e KL {stored[s]:.5f} (best "
                    f"{tracker.best:.5f} @ {tracker.best_step})")
            if tracker.should_stop:
                reason = "early_stop"
                break
            signal = agreed_signal(ctx.stop)
            if signal == "pause":
                raise TrainingPaused(f"attn_calib paused at check {s}")
            if signal == "finalize":
                reason = "finalize"
                break
        ctx.teacher.flush()
        if best is None:
            raise RuntimeError(f"attn_calib: no finite held-out KL among checks {tracker.curve}")
        record.update(curve=[[s, v] for s, v in sorted(tracker.curve.items())], best_step=int(tracker.best_step or 0),
                      best_kl=tracker.best, stopped_at=max(tracker.curve), stop_reason=reason,
                      improved=bool(tracker.best_step), snapshot_steps=steps,
                      selection="whole-map held-out e2e KL (eval path, receiver dtype)")
        return best, record
