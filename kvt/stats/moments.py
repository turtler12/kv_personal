"""MomentAccumulator: nu-free float64 sufficient statistics of paired (source, receiver) slot features over routed
feature groups, checkpointable mid-pass; the stats safetensors format (SCHEMAS.md section 5); the moments-device
choice (``SpeedConfig.moments_device``).

Per feature group g (``kvt.stats.base`` layout: slot-major, then layer) and per target slot s it feeds (the group of
``route[s]``), over every accumulated sample x (group features) and y (s over its target layers, layer-major):
``G = sum x x^T``, ``xs = sum x``, ``C[s] = sum x y^T``, ``ys[s] = sum y``, ``yy_diag[s] = sum y^2`` and, with
``target_cov`` (Recolor), ``yy_block[s][l] = sum y_l y_l^T`` per target layer. Raw (uncentered) sums, as the GLM
moments (``~/kvt_ref/kvt/glm5_map.py`` ``Moments``) were, so migrated GLM moments extend and every fit (centered or
not) reads them off. Features are rounded to bf16 (the old captures stored bf16; ``glm5_map.cache_features`` rounded
the stripped keys) and then accumulated in float64; the sums of one doc are added in one GEMM per row chunk.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from kvt.config.keys import canonical_json, plain
from kvt.config.schema import DocSetConfig, SpeedConfig
from kvt.models.base import CacheSpec, Routing, Slots
from kvt.stats.base import MOMENTS_SCHEME, FeatureGroup, GroupMoments, Moments
from kvt.store.atomic import load_safetensors, save_safetensors_atomic

STATS_FORMAT = "kvt-stats-v1"
CHUNK_ROWS = 4096          # samples per accumulation GEMM (bounds the fp64 feature temporaries)


def round_features(t: Tensor) -> Tensor:
    """The stage-1 feature rounding: slot features are bf16 numbers before any float64 sum (see module doc)."""
    return t.to(torch.bfloat16)


def group_features(src: Slots, g: FeatureGroup, rows: slice, device: torch.device) -> Tensor:
    """[rows, D] float64 group features of one doc's slots (``[B, T, w]`` per layer, flattened to B*T rows),
    bf16-rounded, slot-major then layer (``FeatureGroup`` layout), on ``device``."""
    parts = []
    for slot in g.slots:
        per = src.get(slot)
        if per is None:
            raise KeyError(f"source slots lack {slot!r} (group {g.name})")
        for layer in g.layers:
            t = per[layer]
            if t is None:
                raise KeyError(f"source slot {slot!r} has no layer {layer}")
            parts.append(round_features(t.reshape(-1, t.shape[-1])[rows]).to(device))
    return torch.cat(parts, dim=-1).to(torch.float64)


def target_features(tgt: Slots, slot: str, layers: tuple[int, ...], rows: slice, device: torch.device) -> Tensor:
    """[rows, Lt * w] float64 bf16-rounded features of one target slot over its layers (layer-major)."""
    per = tgt.get(slot)
    if per is None:
        raise KeyError(f"target slots lack {slot!r}")
    parts = []
    for layer in layers:
        t = per[layer]
        if t is None:
            raise KeyError(f"target slot {slot!r} has no layer {layer}")
        parts.append(round_features(t.reshape(-1, t.shape[-1])[rows]).to(device))
    return torch.cat(parts, dim=-1).to(torch.float64)


def n_rows(slots: Slots) -> int:
    """Samples (B * T) of one doc's slots."""
    for per in slots.values():
        for t in per:
            if t is not None:
                return int(t.shape[0] * t.shape[1])
    raise ValueError("empty slots")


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


class MomentAccumulator:
    """float64 group moments on ``device`` (module doc). ``add`` takes one doc's strided slots of both models."""

    def __init__(self, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                 device: torch.device) -> None:
        self.groups = tuple(groups)
        self.route = dict(route)
        self.tgt = tgt
        self.target_cov = target_cov
        self.device = torch.device(device)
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
        """Accumulate one doc (or one batch row): bf16-rounded features, float64 sums, ``CHUNK_ROWS`` rows per GEMM.
        Non-finite features raise."""
        rows = n_rows(src)
        if n_rows(tgt) != rows:
            raise ValueError(f"source has {rows} samples, receiver {n_rows(tgt)}")
        for start in range(0, rows, CHUNK_ROWS):
            sel = slice(start, min(rows, start + CHUNK_ROWS))
            for g in self.groups:
                x = group_features(src, g, sel, self.device)
                if not bool(torch.isfinite(x).all().item()):
                    raise ValueError(f"non-finite source features (group {g.name})")
                self.G[g.name].addmm_(x.T, x)
                for s in self.fed[g.name]:
                    sl = self.tgt.slot(s)
                    y = target_features(tgt, s, sl.layers, sel, self.device)
                    if not bool(torch.isfinite(y).all().item()):
                        raise ValueError(f"non-finite target features (slot {s})")
                    self.C[g.name][s].addmm_(x.T, y)
                    self.yy_diag[g.name][s] += (y * y).sum(0)
                    self.ys[g.name][s] += y.sum(0)
                    if self.target_cov:
                        yb = y.view(-1, len(sl.layers), sl.width).permute(1, 2, 0)        # [Lt, w, rows]
                        self.yy_block[g.name][s].baddbmm_(yb, yb.transpose(1, 2))
                self.xs[g.name] += x.sum(0)
                self.n[g.name] += int(x.shape[0])

    # -- checkpoint state --------------------------------------------------------------------------------------------
    def state(self) -> tuple[dict[str, Tensor], dict[str, object]]:
        """(tensors named as the stats file, ``{"n": {group: n}}``) for ``Checkpoint.save``."""
        return self._tensors(), {"n": dict(self.n)}

    def _tensors(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for g in self.groups:
            out[f"{g.name}.G"] = self.G[g.name]
            out[f"{g.name}.xs"] = self.xs[g.name]
            for s in self.fed[g.name]:
                out[f"{g.name}.C.{s}"] = self.C[g.name][s]
                out[f"{g.name}.ys.{s}"] = self.ys[g.name][s]
                out[f"{g.name}.yy_diag.{s}"] = self.yy_diag[g.name][s]
                if self.target_cov:
                    out[f"{g.name}.yy_block.{s}"] = self.yy_block[g.name][s]
        return out

    def load_state(self, tensors: Mapping[str, Tensor], state: Mapping[str, object]) -> None:
        """Restore a :meth:`state` exactly (float64 copies, so a resumed pass adds to bit-identical sums)."""
        mine = self._tensors()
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

    def result(self, *, docs_sha: str, stride: int, n_docs: int) -> Moments:
        """The accumulated :class:`Moments` (tensors shared with the accumulator, not copied)."""
        groups = {}
        for g in self.groups:
            groups[g.name] = GroupMoments(group=g, n=self.n[g.name], G=self.G[g.name], xs=self.xs[g.name],
                                          C=dict(self.C[g.name]), ys=dict(self.ys[g.name]),
                                          yy_diag=dict(self.yy_diag[g.name]),
                                          yy_block=dict(self.yy_block[g.name]) if self.target_cov else None)
        return Moments(groups=groups, docs_sha=docs_sha, stride=stride, n_docs=n_docs, target_cov=self.target_cov,
                       scheme=MOMENTS_SCHEME)


# ------------------------------------------------------------------------------------------------- stats file
def _moment_tensors(m: Moments) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for name, gm in m.groups.items():
        out[f"{name}.G"] = gm.G
        out[f"{name}.xs"] = gm.xs
        for s in gm.C:
            out[f"{name}.C.{s}"] = gm.C[s]
            out[f"{name}.ys.{s}"] = gm.ys[s]
            out[f"{name}.yy_diag.{s}"] = gm.yy_diag[s]
            if gm.yy_block is not None:
                out[f"{name}.yy_block.{s}"] = gm.yy_block[s]
    return out


def save_moments(path: Path, m: Moments, *, stats_key: str, source: Mapping[str, object],
                 receiver: Mapping[str, object], docs: DocSetConfig, tgt: CacheSpec) -> None:
    """Atomic ``moments.safetensors`` (SCHEMAS.md section 5): float64 tensors ``{g}.G``, ``{g}.xs``, ``{g}.C.{s}``,
    ``{g}.ys.{s}``, ``{g}.yy_diag.{s}`` (+ ``{g}.yy_block.{s}``), ``__metadata__["kvt"]`` = canonical JSON of the
    format, keys, doc set, groups (with n) and target slot geometry. ``source`` / ``receiver`` = identities."""
    targets = {}
    for gm in m.groups.values():
        for s in gm.C:
            sl = tgt.slot(s)
            targets[s] = {"layers": list(sl.layers), "width": sl.width}
    meta = {"format": STATS_FORMAT, "stats_key": stats_key, "scheme": m.scheme, "docs": plain(docs),
            "docs_sha": m.docs_sha, "stride": m.stride, "n_docs": m.n_docs, "target_cov": m.target_cov,
            "groups": [{"name": gm.group.name, "slots": list(gm.group.slots), "layers": list(gm.group.layers),
                        "widths": list(gm.group.widths), "n": gm.n} for gm in m.groups.values()],
            "targets": targets, "source": plain(source), "receiver": plain(receiver)}
    save_safetensors_atomic(Path(path), _moment_tensors(m), {"kvt": canonical_json(meta)})


def load_moments(path: Path, device: str = "cpu") -> Moments:
    """Read a stats file (no mmap) back into :class:`Moments` on ``device``; the metadata must match the tensors."""
    tensors, metadata = load_safetensors(Path(path), device=device)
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
def _host_available_bytes() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))


def moments_device(speed: SpeedConfig, need_bytes: int, *, headroom: float = 0.8) -> torch.device:
    """``SpeedConfig.moments_device``: an explicit device as given; ``"auto"`` = the visible GPU with the most free
    memory if ``need_bytes`` fits in ``headroom`` of it (critic #19: the moments may not fit beside both models), else
    the host. Placement only: float64 sums agree across devices to float tolerance."""
    if speed.moments_device != "auto":
        return torch.device(str(speed.moments_device))
    if torch.cuda.is_available():
        free = [(torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count())]
        best, idx = max(free)
        if need_bytes <= headroom * best:
            return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def host_budget_bytes(device: torch.device, *, fraction: float = 0.5) -> int:
    """A memory budget for temporary accumulators on ``device`` (rwridge per-head moments): ``fraction`` of the free
    GPU memory, or of the host's available memory."""
    if device.type == "cuda":
        return int(fraction * torch.cuda.mem_get_info(device)[0])
    return int(fraction * _host_available_bytes())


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
