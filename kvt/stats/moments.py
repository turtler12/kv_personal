"""MomentAccumulator: nu-free float64 sufficient statistics of paired (source, receiver) slot features over routed
feature groups, checkpointable mid-pass; the stats safetensors format (SCHEMAS.md section 5); the moments-device
choice (``SpeedConfig.moments_device``).

Per feature group g (``kvt.stats.base`` layout: slot-major, then layer) and per target slot s it feeds (the group of
``route[s]``), over every accumulated sample x (group features) and y (s over its target layers, layer-major):
``G = sum x x^T``, ``xs = sum x``, ``C[s] = sum x y^T``, ``ys[s] = sum y``, ``yy_diag[s] = sum y^2`` and, with
``target_cov`` (Recolor), ``yy_block[s][l] = sum y_l y_l^T`` per target layer. Raw (uncentered) sums, as the GLM
moments (``~/kvt_ref/kvt/glm5_map.py`` ``Moments``) were, so migrated GLM moments extend and every fit (centered or
not) reads them off. Features are rounded to bf16 (the old captures stored bf16; ``glm5_map.cache_features`` rounded
the stripped keys). Each chunk of ``CHUNK_ROWS`` rows runs its products as bf16 tensor-core GEMMs with fp32
accumulation (``kvt.gemm.mm32``, on the features' GPU even when the sums live on the host) and adds them into the
float64 sums: bf16 x bf16 products are exact in fp32, so only the fp32 sum over one chunk rounds (~2e-6 relative to
the raw sums, averaging down over docs). A centered solve subtracts ``outer(sx, sx) / n`` from the raw G, which
amplifies that error by about (mean / std)^2 on channels whose mean dominates; it stays float-level over 200+ docs. The
vector sums are float64 reductions of the exact values.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from torch import Tensor

from kvt.config.keys import canonical_json, plain, stats_key
from kvt.config.schema import GlobalsConfig, ModelSpec, SpeedConfig
from kvt.gemm import mm32
from kvt.models.base import CacheSpec, Routing, Slots
from kvt.models.placement import free_bytes
from kvt.stats.base import MOMENTS_SCHEME, FeatureGroup, GroupMoments, Moments
from kvt.store.atomic import parse_safetensors, read_bytes, save_safetensors_atomic

STATS_FORMAT = "kvt-stats-v2"
CHUNK_ROWS = 4096          # samples per accumulation GEMM (bounds the fp32 rounding of one partial sum)
PRODUCT_BLOCK_BYTES = 2 << 30   # one fp32 product block when whole products do not fit (:func:`product_columns`)


def round_features(t: Tensor) -> Tensor:
    """The stage-1 feature rounding: slot features are bf16 numbers before any float64 sum (see module doc)."""
    return t.to(torch.bfloat16)


def features(slots: Slots, blocks: Iterable[tuple[str, int]], rows: slice, device: torch.device) -> Tensor:
    """[rows, sum of widths] bf16 (rounded) features of the (slot, layer) ``blocks`` in order, on ``device``
    (``[B, T, w]`` per layer flattened to B*T rows). A group's blocks are slot-major then layer (``FeatureGroup``
    layout); a target slot's are its layers."""
    parts = []
    for slot, layer in blocks:
        per = slots.get(slot)
        t = None if per is None else per[layer]
        if t is None:
            raise KeyError(f"slots lack {slot!r} on layer {layer}")
        parts.append(round_features(t.reshape(-1, t.shape[-1])[rows]).to(device))
    return torch.cat(parts, dim=-1)


def _first(slots: Slots) -> Tensor:
    for per in slots.values():
        for t in per:
            if t is not None:
                return t
    raise ValueError("empty slots")


def n_rows(slots: Slots) -> int:
    """Samples (B * T) of one doc's slots."""
    t = _first(slots)
    return int(t.shape[0] * t.shape[1])


def feeds(route: Routing, groups: tuple[FeatureGroup, ...]) -> dict[str, list[str]]:
    """Group name -> the target slots it feeds (route order); every route must lie inside one group."""
    out: dict[str, list[str]] = {g.name: [] for g in groups}
    for slot, sources in route.items():
        owner = [g for g in groups if all(s in g.slots for s in sources)]
        if len(owner) != 1:
            raise ValueError(f"route {slot} <- {sources} is not inside exactly one feature group")
        out[owner[0].name].append(slot)
    return out


def accumulator_bytes(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool) -> int:
    """float64 bytes of a :class:`MomentAccumulator` (``moments_device`` sizing)."""
    total = 0
    fed = feeds(route, groups)
    for g in groups:
        d = g.n_features
        total += d * d + d
        for s in fed[g.name]:
            sl = tgt.slot(s)
            q = len(sl.layers) * sl.width
            total += d * q + 2 * q + (len(sl.layers) * sl.width * sl.width if target_cov else 0)
    return 8 * total


def product_bytes(groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec) -> int:
    """fp32 bytes of the largest per-chunk product :meth:`MomentAccumulator.add` allocates whole (``G`` = d x d or one
    target slot's ``C`` = d x q; the per-layer ``yy_block`` products are small)."""
    fed = feeds(route, groups)
    out = 0
    for g in groups:
        d = g.n_features
        qs = [len(tgt.slot(s).layers) * tgt.slot(s).width for s in fed[g.name]]
        out = max(out, 4 * d * max([d, *qs]))
    return out


def product_columns(device: torch.device, need_bytes: int, peak_bytes: int, max_features: int, *,
                    headroom: float = 0.8) -> int | None:
    """Columns per product block of :meth:`MomentAccumulator.add` (``cols``): None (whole products, as always) unless
    the sums sit on a CUDA device where the sums (``need_bytes``) plus the largest whole fp32 product
    (``peak_bytes``, :func:`product_bytes`) exceed ``headroom`` of its free memory; then a multiple of 1024 columns
    with a ``PRODUCT_BLOCK_BYTES`` product of ``max_features`` rows. Ministral-3B -> Mistral-128B under TP 4 on a
    141 GB H200: 69 GiB of weights + ~50 GiB of sums left no room for the 8.9 GiB whole ``C`` product of a 64k doc
    beside the prefill's fragmented blocks (OOM without ``expandable_segments``). Exact: a block of >= 1024 columns
    is bitwise the same columns of the whole product on H200 (d 26624 x q 90112, 1000 / 4096 rows, blocks of 4096 /
    10240 columns: torch.equal), and the fp64 sums add the same fp32 values. Collective under tensor parallelism
    (blocked on every rank when on any: every rank holds the same sums)."""
    from kvt.dist import tp

    if device.type != "cuda":
        return None
    whole = need_bytes + peak_bytes <= headroom * free_bytes(device)
    if tp.active:
        whole = bool(tp.agree_min(int(whole)))
    return None if whole else max(1024, PRODUCT_BLOCK_BYTES // (4 * max(1, max_features)) // 1024 * 1024)


class MomentAccumulator:
    """float64 group moments on ``device`` (module doc). ``add`` takes one doc's strided slots of both models.
    ``cols``: the products ``G`` / ``C`` run in blocks of that many columns (:func:`product_columns`; None = whole)."""

    def __init__(self, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                 device: torch.device, cols: int | None = None) -> None:
        self.groups = tuple(groups)
        self.route = dict(route)
        self.tgt = tgt
        self.target_cov = target_cov
        self.device = torch.device(device)
        self.cols = cols
        self.fed = feeds(route, self.groups)
        f64 = {"dtype": torch.float64, "device": self.device}
        self.n = {g.name: 0 for g in self.groups}
        self.G = {g.name: torch.zeros(g.n_features, g.n_features, **f64) for g in self.groups}
        self.xs = {g.name: torch.zeros(g.n_features, **f64) for g in self.groups}
        self.C: dict[str, dict[str, Tensor]] = {}
        self.ys: dict[str, dict[str, Tensor]] = {}
        self.yy_diag: dict[str, dict[str, Tensor]] = {}
        self.yy_block: dict[str, dict[str, Tensor]] = {}
        for g in self.groups:
            self.C[g.name], self.ys[g.name], self.yy_diag[g.name], self.yy_block[g.name] = {}, {}, {}, {}
            for s in self.fed[g.name]:
                sl = tgt.slot(s)
                q = len(sl.layers) * sl.width
                self.C[g.name][s] = torch.zeros(g.n_features, q, **f64)
                self.ys[g.name][s] = torch.zeros(q, **f64)
                self.yy_diag[g.name][s] = torch.zeros(q, **f64)
                if target_cov:
                    self.yy_block[g.name][s] = torch.zeros(len(sl.layers), sl.width, sl.width, **f64)

    def add(self, src: Slots, tgt: Slots) -> None:
        """Accumulate one doc (or one batch row): bf16-rounded features, ``CHUNK_ROWS`` rows per fp32-accumulated
        tensor-core GEMM added into the float64 sums (module doc). Products run on the accumulator's GPU, else on the
        source slots' device. Non-finite features (or squares beyond float32) raise after the doc, from one check of
        the accumulated diagonals (the sums are then unusable; the run stops)."""
        rows = n_rows(src)
        if n_rows(tgt) != rows:
            raise ValueError(f"source has {rows} samples, receiver {n_rows(tgt)}")
        acc = self.device
        work = acc if acc.type == "cuda" else _first(src).device
        f64 = torch.float64
        for start in range(0, rows, CHUNK_ROWS):
            sel = slice(start, min(rows, start + CHUNK_ROWS))
            for g in self.groups:
                x = features(src, [(s, layer) for s in g.slots for layer in g.layers], sel, work)
                self._add_product(self.G[g.name], x, x)
                self.xs[g.name] += x.sum(0, dtype=f64).to(acc)
                for s in self.fed[g.name]:
                    sl = self.tgt.slot(s)
                    y = features(tgt, [(s, layer) for layer in sl.layers], sel, work)
                    self._add_product(self.C[g.name][s], x, y)
                    y32 = y.float()
                    self.ys[g.name][s] += y32.sum(0, dtype=f64).to(acc)
                    self.yy_diag[g.name][s] += (y32 * y32).sum(0, dtype=f64).to(acc)
                    if self.target_cov:
                        yb = y.view(-1, len(sl.layers), sl.width).permute(1, 2, 0)        # [Lt, w, rows]
                        self.yy_block[g.name][s].add_(mm32(yb, yb.transpose(1, 2)).to(acc))
                self.n[g.name] += int(x.shape[0])
        diags = {f"source features (group {g.name})": self.G[g.name].diagonal() for g in self.groups}
        diags.update({f"target features (slot {s})": t for g in self.groups for s, t in self.yy_diag[g.name].items()})
        if not bool(torch.isfinite(torch.cat(list(diags.values()))).all()):      # the one host sync per doc
            bad = [name for name, t in diags.items() if not bool(torch.isfinite(t).all())]
            raise ValueError(f"non-finite {', '.join(bad)}")

    def _add_product(self, into: Tensor, x: Tensor, y: Tensor) -> None:
        """``into += x^T y`` (fp32 tensor-core products into the float64 sums), whole or in ``cols`` column blocks."""
        step = self.cols or y.shape[1]
        for c in range(0, y.shape[1], step):
            into[:, c:c + step].add_(mm32(x.T, y[:, c:c + step]).to(self.device))

    # -- checkpoint state --------------------------------------------------------------------------------------------
    def state(self) -> tuple[dict[str, Tensor], dict[str, object]]:
        """(tensors named as the stats file, ``{"n": {group: n}}``) for ``Checkpoint.save``."""
        return moment_tensors(self._groups()), {"n": dict(self.n)}

    def load_state(self, tensors: Mapping[str, Tensor], state: Mapping[str, object]) -> None:
        """Restore a :meth:`state` exactly (float64 copies, so a resumed pass adds to bit-identical sums)."""
        mine = moment_tensors(self._groups())
        if set(tensors) != set(mine):
            raise ValueError(f"moment state tensors differ: missing {sorted(set(mine) - set(tensors))}, extra "
                             f"{sorted(set(tensors) - set(mine))}")
        for name, t in mine.items():
            src = tensors[name]
            if tuple(src.shape) != tuple(t.shape) or src.dtype != torch.float64:
                raise ValueError(f"moment state {name}: {tuple(src.shape)} {src.dtype} != {tuple(t.shape)} float64")
            t.copy_(src.to(self.device))
        counts = state["n"]
        assert isinstance(counts, Mapping)
        self.n = {g.name: int(counts[g.name]) for g in self.groups}

    def _groups(self) -> dict[str, GroupMoments]:
        return {g.name: GroupMoments(group=g, n=self.n[g.name], G=self.G[g.name], xs=self.xs[g.name],
                                     C=dict(self.C[g.name]), ys=dict(self.ys[g.name]),
                                     yy_diag=dict(self.yy_diag[g.name]),
                                     yy_block=dict(self.yy_block[g.name]) if self.target_cov else None)
                for g in self.groups}

    def result(self, *, docs_sha: str, stride: int, n_docs: int) -> Moments:
        """The accumulated :class:`Moments` (tensors shared with the accumulator, not copied)."""
        return Moments(groups=self._groups(), docs_sha=docs_sha, stride=stride, n_docs=n_docs,
                       target_cov=self.target_cov, scheme=MOMENTS_SCHEME)


# ------------------------------------------------------------------------------------------------- stats file
def moment_tensors(groups: Mapping[str, GroupMoments]) -> dict[str, Tensor]:
    """The stats-file tensor names of ``groups`` (``{g}.G``, ``{g}.xs``, ``{g}.C.{s}``, ...), tensors not copied."""
    out: dict[str, Tensor] = {}
    for name, gm in groups.items():
        out[f"{name}.G"] = gm.G
        out[f"{name}.xs"] = gm.xs
        for s in gm.C:
            out[f"{name}.C.{s}"] = gm.C[s]
            out[f"{name}.ys.{s}"] = gm.ys[s]
            out[f"{name}.yy_diag.{s}"] = gm.yy_diag[s]
            if gm.yy_block is not None:
                out[f"{name}.yy_block.{s}"] = gm.yy_block[s]
    return out


def with_tensors(m: Moments, tensors: Mapping[str, Tensor]) -> Moments:
    """``m`` with every tensor replaced by the same-named one of ``tensors`` (:func:`moment_tensors` names): a host
    snapshot to write in the background while ``m`` stays in use (or is freed)."""
    def pick(name: str, gm: GroupMoments, field: str) -> dict[str, Tensor]:
        return {s: tensors[f"{name}.{field}.{s}"] for s in gm.C}

    groups = {name: GroupMoments(group=gm.group, n=gm.n, G=tensors[f"{name}.G"], xs=tensors[f"{name}.xs"],
                                 C=pick(name, gm, "C"), ys=pick(name, gm, "ys"), yy_diag=pick(name, gm, "yy_diag"),
                                 yy_block=None if gm.yy_block is None else pick(name, gm, "yy_block"))
              for name, gm in m.groups.items()}
    return Moments(groups=groups, docs_sha=m.docs_sha, stride=m.stride, n_docs=m.n_docs, target_cov=m.target_cov,
                   scheme=m.scheme)


def moments_key(m: Moments, *, source: ModelSpec, receiver: ModelSpec, context_len: int,
                slot_schemes: Mapping[str, str], rules: GlobalsConfig) -> str:
    """The ``stats_key`` of ``m``, its doc sha, stride, groups, target covariances and scheme read off ``m`` itself;
    ``context_len`` = the doc set's, ``slot_schemes`` = both adapters' ``SLOT_SCHEME``."""
    return stats_key(source=source, receiver=receiver, docs_sha=m.docs_sha, stride=m.stride, context_len=context_len,
                     groups=tuple(gm.group for gm in m.groups.values()), target_cov=m.target_cov, scheme=m.scheme,
                     slot_schemes=slot_schemes, rules=rules)


def save_moments(path: Path, m: Moments, *, source: ModelSpec, receiver: ModelSpec, context_len: int,
                 slot_schemes: Mapping[str, str], rules: GlobalsConfig, tgt: CacheSpec) -> str:
    """Atomic ``moments.safetensors`` (SCHEMAS.md section 5); returns its :func:`moments_key`. float64 tensors
    ``{g}.G``, ``{g}.xs``, ``{g}.C.{s}``, ``{g}.ys.{s}``, ``{g}.yy_diag.{s}`` (+ ``{g}.yy_block.{s}``);
    ``__metadata__["kvt"]`` = canonical JSON of the format, the key and every key input, ``n_docs``, the groups (with
    n) and the target slot geometry."""
    key = moments_key(m, source=source, receiver=receiver, context_len=context_len, slot_schemes=slot_schemes,
                      rules=rules)
    targets = {}
    for gm in m.groups.values():
        for s in gm.C:
            sl = tgt.slot(s)
            targets[s] = {"layers": list(sl.layers), "width": sl.width}
    meta = {"format": STATS_FORMAT, "stats_key": key, "scheme": m.scheme, "docs_sha": m.docs_sha, "stride": m.stride,
            "context_len": context_len, "n_docs": m.n_docs, "target_cov": m.target_cov,
            "groups": [{"name": gm.group.name, "slots": list(gm.group.slots), "layers": list(gm.group.layers),
                        "widths": list(gm.group.widths), "n": gm.n} for gm in m.groups.values()],
            "targets": targets, "source": plain(source.identity()), "receiver": plain(receiver.identity()),
            "slot_schemes": dict(slot_schemes), "globals": plain(rules.part("docs"))}
    save_safetensors_atomic(Path(path), moment_tensors(m.groups), {"kvt": canonical_json(meta)})
    return key


def load_moments(path: Path, device: str | torch.device = "cpu", *, data: bytearray | None = None) -> Moments:
    """Read a stats file (no mmap) back into :class:`Moments` on ``device``; the metadata must match the tensors.
    ``data`` = the file's bytes when already read (``kvt/fit.py`` reads them while the models load)."""
    tensors, metadata = parse_safetensors(read_bytes(Path(path)) if data is None else data, device=device,
                                          name=str(path))
    meta = json.loads(metadata["kvt"])
    if meta.get("format") != STATS_FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r} is not {STATS_FORMAT!r}")
    used: set[str] = set()

    def take(name: str) -> Tensor:
        if name not in tensors:
            raise ValueError(f"{path}: tensor {name} missing")
        used.add(name)
        return tensors[name]

    groups = {}
    for gd in meta["groups"]:
        g = FeatureGroup(name=gd["name"], slots=tuple(gd["slots"]), layers=tuple(gd["layers"]),
                         widths=tuple(gd["widths"]))
        slots = sorted({k.split(".", 2)[2] for k in tensors if k.startswith(f"{g.name}.C.")})
        cov = bool(meta["target_cov"])
        groups[g.name] = GroupMoments(
            group=g, n=int(gd["n"]), G=take(f"{g.name}.G"), xs=take(f"{g.name}.xs"),
            C={s: take(f"{g.name}.C.{s}") for s in slots}, ys={s: take(f"{g.name}.ys.{s}") for s in slots},
            yy_diag={s: take(f"{g.name}.yy_diag.{s}") for s in slots},
            yy_block={s: take(f"{g.name}.yy_block.{s}") for s in slots} if cov else None)
    if used != set(tensors):
        raise ValueError(f"{path}: unexpected tensors {sorted(set(tensors) - used)}")
    return Moments(groups=groups, docs_sha=meta["docs_sha"], stride=int(meta["stride"]), n_docs=int(meta["n_docs"]),
                   target_cov=bool(meta["target_cov"]), scheme=meta["scheme"])


# ------------------------------------------------------------------------------------------------- device choice
def moments_device(speed: SpeedConfig, need_bytes: int, *, headroom: float = 0.8) -> torch.device:
    """``SpeedConfig.moments_device``: an explicit device as given; ``"auto"`` = the visible GPU with the most free
    memory if ``need_bytes`` fits in ``headroom`` of it (critic #19: the moments may not fit beside both models), else
    the host. Placement only: float64 sums agree across devices to float tolerance. Tensor parallel: this rank's GPU
    (when it fits on every rank's) or the host, an explicit CUDA device meaning this rank's (collective)."""
    from kvt.dist import tp

    if tp.active:     # tensor parallel: each rank's own GPU (never a shared one), or the host for every rank
        own = tp.device()
        if speed.moments_device != "auto":
            dev = torch.device(str(speed.moments_device))
            return own if dev.type == "cuda" else dev
        fits = own.type == "cuda" and need_bytes <= headroom * free_bytes(own)
        return own if tp.agree_min(int(fits)) else torch.device("cpu")
    if speed.moments_device != "auto":
        return torch.device(str(speed.moments_device))
    if torch.cuda.is_available():
        best, idx = max((free_bytes(f"cuda:{i}"), i) for i in range(torch.cuda.device_count()))
        if need_bytes <= headroom * best:
            return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def host_budget_bytes(device: torch.device, *, fraction: float = 0.5) -> int:
    """A memory budget for temporary accumulators on ``device`` (rwridge per-head moments): ``fraction`` of the free
    GPU memory, or of the host's available memory."""
    return int(fraction * free_bytes(device))


# ------------------------------------------------------------------------------------------------- legacy GLM layout
def from_layer_interleaved(legacy: Mapping[str, Tensor], *, n: int, group: FeatureGroup, targets: CacheSpec,
                           slot_order: tuple[str, ...]) -> GroupMoments:
    """The converter spec for the legacy GLM moments (critic #18; ``glm5_map.Moments``): one joint group whose
    features are interleaved PER SOURCE LAYER (``[s0 | s1 ...]`` of ``group.slots`` widths at layer 0, then layer 1,
    ...) and whose Y columns are per TARGET LAYER the slots of ``slot_order`` present on that layer (GLM: [key, value,
    index?]), with ``yy`` the diagonal only. ``legacy`` = {"G", "C", "yy", "ys", "xs"} (float64). Returns the
    :class:`GroupMoments` in the new layout (slot-major features, per-target-slot layer-major columns, no
    ``yy_block``): a pure permutation / split, so fits read off either agree exactly up to the solve."""
    width = group.width
    perm = []
    for si in range(len(group.slots)):
        within = sum(group.widths[:si])
        for li in range(len(group.layers)):
            start = li * width + within
            perm.extend(range(start, start + group.widths[si]))
    perm_t = torch.tensor(perm, dtype=torch.int64, device=legacy["G"].device)
    cols: dict[str, list[int]] = {s: [] for s in slot_order}
    at = 0
    for layer in range(targets.n_layers):
        for s in slot_order:
            sl = targets.slot(s)
            if layer in sl.layers:
                cols[s].extend(range(at, at + sl.width))
                at += sl.width
    if at != legacy["C"].shape[1]:
        raise ValueError(f"legacy C has {legacy['C'].shape[1]} columns, the target layout {at}")
    G = legacy["G"][perm_t[:, None], perm_t[None, :]].clone()
    C = legacy["C"][perm_t]
    idx = {s: torch.tensor(c, dtype=torch.int64, device=C.device) for s, c in cols.items()}
    return GroupMoments(group=group, n=n, G=G, xs=legacy["xs"][perm_t].clone(),
                        C={s: C[:, i].contiguous() for s, i in idx.items()},
                        ys={s: legacy["ys"][i].clone() for s, i in idx.items()},
                        yy_diag={s: legacy["yy"][i].clone() for s, i in idx.items()}, yy_block=None)
