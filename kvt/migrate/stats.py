"""Legacy GLM stage-1 moments -> ``stats/<pair>/<stats_key>/moments.safetensors`` + ``record.json`` (SCHEMAS.md
section 5; critic #18).

The old ``glm5_map.Moments`` (kept nu-free in the resume dir ``glm5_moments-<key>/``) is ONE joint group over every
source feature, interleaved PER SOURCE LAYER as ``[key | value]`` (= new slots ``[rope_k | latent]``), with C columns
per TARGET LAYER ``[key, value, index?]`` (= ``[rope_k, latent, index?]``), ``yy`` the diagonal only and raw fp64 sums
of bf16-rounded features. The new layout is slot-major features and per-target-slot layer-major columns:
``kvt.stats.moments.from_layer_interleaved`` (agent C's converter spec) does the permutation / split; this module
checks the legacy geometry against the two cache specs and writes it (keyed by ``stats_key`` over the map recipe's
stage-1 doc set, capture stride and context length). Nothing is re-accumulated, so a fit read off either layout agrees
up to the solve.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from kvt.config.keys import plain
from kvt.config.schema import GlobalsConfig, ModelSpec
from kvt.models.base import CacheSpec, Routing, feature_groups
from kvt.stats.base import MOMENTS_SCHEME, FeatureGroup, Moments
from kvt.stats.moments import from_layer_interleaved, save_moments
from kvt.store.atomic import write_json_atomic

CONVERTER = "kvt.migrate.stats"
LEGACY_SLOT_ORDER = ("rope_k", "latent", "index")   # the old per-target-layer column order [key, value, index?]
LEGACY_NOTES = (
    "legacy GLM moments (glm5_map.capture_moments): rope keys stripped in fp32 then rounded to bf16 (G8); prefill "
    "chunk 1024 (R1); one doc per forward",
)


class StatsMigrationError(ValueError):
    """The legacy moments do not match the pair's feature group / target geometry."""


def check_geometry(entry: Mapping[str, Any], group: FeatureGroup, tgt: CacheSpec) -> None:
    """The legacy ``n_src`` / ``src_dims`` / ``tgt_dims`` against the new feature group and target slots."""
    if int(entry["n_src"]) != len(group.layers):
        raise StatsMigrationError(f"legacy moments over {entry['n_src']} source layers, group {group.name} has "
                                  f"{len(group.layers)}")
    if tuple(int(d) for d in entry["src_dims"]) != tuple(group.widths):
        raise StatsMigrationError(f"legacy source dims {entry['src_dims']} != group widths {group.widths}")
    want = []
    for t in range(tgt.n_layers):
        dims = []
        for s in LEGACY_SLOT_ORDER:
            sl = tgt.slot(s) if s in tgt.slot_names else None
            dims.append(sl.width if sl is not None and t in sl.layers else 0)
        want.append(tuple(dims))
    got = [tuple(int(x) for x in d) for d in entry["tgt_dims"]]
    if got != want:
        bad = next(i for i, (a, b) in enumerate(zip(got, want, strict=False)) if a != b) if len(got) == len(want) \
            else f"count {len(got)} vs {len(want)}"
        raise StatsMigrationError(f"legacy target dims differ from the receiver's slots (first at target layer {bad})")


def convert(tensors: Mapping[str, Any], entry: Mapping[str, Any], *, route: Routing, src_cache: CacheSpec,
            tgt_cache: CacheSpec, docs_sha: str, stride: int) -> tuple[Moments, tuple[FeatureGroup, ...]]:
    """The new :class:`Moments` of a legacy GLM moments file (one joint group)."""
    groups = feature_groups(route, src_cache)
    if len(groups) != 1:
        raise StatsMigrationError(f"legacy GLM moments are one joint group; the routing gives {len(groups)}")
    g = groups[0]
    check_geometry(entry, g, tgt_cache)
    gm = from_layer_interleaved({k: tensors[k] for k in ("G", "C", "yy", "ys", "xs")}, n=int(entry["n"]), group=g,
                                targets=tgt_cache, slot_order=tuple(s for s in LEGACY_SLOT_ORDER
                                                                    if s in tgt_cache.slot_names))
    m = Moments(groups={g.name: gm}, docs_sha=docs_sha, stride=stride, n_docs=int(entry["docs_done"]),
                target_cov=False, scheme=MOMENTS_SCHEME)
    return m, groups


def write(out_dir: Path, m: Moments, *, source: ModelSpec, receiver: ModelSpec, context_len: int,
          slot_schemes: Mapping[str, str], rules: GlobalsConfig, tgt_cache: CacheSpec, legacy_path: str,
          legacy_entry: Mapping[str, Any]) -> None:
    """``moments.safetensors`` (``kvt.stats.moments.save_moments``) then ``record.json`` (key inputs + provenance +
    ``migrated_from``; the 'done' marker)."""
    out_dir = Path(out_dir)
    key = save_moments(out_dir / "moments.safetensors", m, source=source, receiver=receiver, context_len=context_len,
                       slot_schemes=slot_schemes, rules=rules, tgt=tgt_cache)
    fields = legacy_entry.get("fields") or {}
    record = {"format": "kvt-stats-v1", "stats_key": key, "scheme": m.scheme, "docs_sha": m.docs_sha,
              "stride": m.stride, "context_len": context_len, "n_docs": m.n_docs, "target_cov": m.target_cov,
              "slot_schemes": dict(slot_schemes), "source": source.identity(), "receiver": receiver.identity(),
              "provenance": {"gpu": fields.get("gpu") if isinstance(fields, Mapping) else None},
              "migrated_from": {"path": legacy_path, "legacy_key": legacy_entry.get("key"),
                                "legacy_fields": plain(fields), "legacy_sha256": legacy_entry.get("sha256"),
                                "converter": CONVERTER, "notes": list(LEGACY_NOTES)}}
    write_json_atomic(out_dir / "record.json", record)
