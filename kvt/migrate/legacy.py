"""Readers of the legacy on-disk formats (the old ``kvt`` in ``~/kvt_ref``) and their digest / key formulas,
re-implemented here without importing the old code (both packages are named ``kvt``). Everything is read-only and
returns plain data; the converters in this package turn it into the new artifacts.

Formats (old file:line):

* **TransferMapArtifact** (``mapper.py:534`` save, ``:948`` load): tensors ``layer.<t>.<key|value>.<head>.{weights,
  x_mean, y_mean}`` (+ ``layer.<t>.<kind>.mlp.{up,bias,down}``), metadata ``artifact_json`` (``json.dumps(...,
  sort_keys=True)``). Digest (``mapper.py:148``): sha256 over the artifact JSON with compact separators, then per
  layer (file order) per head (keys then values) ``dtype str + json shape + bytes`` of weights, x_mean, y_mean, then
  every MLP residual's up, bias, down.
* **Glm5Map** (``glm5_map.py:53``): tensors ``<t>.key`` / ``<t>.value`` / ``<t>.index`` (+ ``<t>.index_bias``),
  metadata ``glm5_map`` = ``glm5-mla-v1``, ids, ``source_layers`` and ``metadata`` as JSON strings, ``digest``.
* **Policy group stores** (``distill.py:2034`` ``policy_store_path``, ``:2065`` ``policy_continuations``): one JSON per
  thinking group ``{decode, cont_len, seed, sampling, continuations, stop, stats[, truncated_from]}``; the file name
  carries a key over the exact prompt ids, so :func:`policy_store_key` checks re-built prompts bit for bit.
* **GLM moments** (``glm5_map.py:330``): a ``ResumeState`` dir (``resume.py``) with ``state.json`` (entry
  ``tensors:moments``: path, sha256, docs_done, n, n_src, src_dims, tgt_dims) and ``moments.safetensors`` (fp64 G, C,
  yy, ys, xs).
* **Reason result files** (``reason.py:519-540``): JSONL, header ``{"settings", "batch", "sampler"}``, rows ``{id, arm,
  pred, gold, correct, finished, score, looped, gen_tokens, think_closed, think_tokens, prompt_tokens, context_tokens,
  text, sampler[, max_new, gen_ids, api]}``; read like ``reason.read_results`` (last row per id wins).
* **evaluate-benchmark caches** (``cache.py``): one JSON object ``{key: {"components", "value"}}`` per (model or pair,
  bench variant), filtered by components like ``analysis._rowvals``.
* **Score files**: DevEval ``<result>.scores.jsonl`` (``gen_deveval.py:838``), BCB / MATH-500 / QMSum
  ``_scores/<result>.scores.jsonl``; rows keyed by id + sha256(text) (+ DevEval ``arm_key``), filtered by scorer key.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from torch import Tensor

from kvt.store.atomic import load_safetensors, read_bytes, read_json, read_text

log = logging.getLogger(__name__)

TRANSFER_FORMAT = "real-kv-transfer-map-v1"
GLM5_FORMAT = "glm5-mla-v1"
REASON_PASS_KEYS = frozenset({"max_new", "retry_of_max_new", "context_cap", "batch"})
NATIVE_ARMS = {"B": "full", "A": "full", "Bq": "qonly", "Aq": "qonly"}


class LegacyFormatError(ValueError):
    """A legacy file does not have the structure its format promises."""


# ------------------------------------------------------------------------------------------------- map artifacts
@dataclass(frozen=True)
class LegacyHeadMap:
    """One per-head ridge map of a TransferMapArtifact: ``weights`` [d_in, head_dim], ``x_mean`` [d_in], ``y_mean``
    [head_dim] (the stored dtype)."""

    head: int
    weights: Tensor
    x_mean: Tensor
    y_mean: Tensor


@dataclass(frozen=True)
class LegacyMlp:
    """``gelu(x_c @ up + bias) @ down``; ``down`` columns head-major."""

    up: Tensor
    bias: Tensor
    down: Tensor


@dataclass(frozen=True)
class LegacyLayer:
    target_layer: int
    source_layers: tuple[int, ...]
    key_heads: tuple[LegacyHeadMap, ...]
    value_heads: tuple[LegacyHeadMap, ...]
    key_mlp: LegacyMlp | None
    value_mlp: LegacyMlp | None


@dataclass(frozen=True)
class LegacyTransferMap:
    """A parsed ``real-kv-transfer-map-v1`` artifact: ``description`` = its artifact JSON (ids, revisions, head
    geometry, metadata, per-layer description) and the per-layer maps in file order."""

    description: Mapping[str, Any]
    layers: tuple[LegacyLayer, ...]

    @property
    def source_kv_heads(self) -> int:
        return int(self.description["source_kv_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.description["head_dim"])

    @property
    def metadata(self) -> dict[str, str]:
        return {str(k): str(v) for k, v in (self.description.get("metadata") or {}).items()}

    def digest(self) -> str:
        """The old ``TransferMapArtifact.digest()`` (64 hex): the eval rows of this map carry it."""
        h = hashlib.sha256()
        h.update(json.dumps(self.description, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for lm in self.layers:
            for hm in (*lm.key_heads, *lm.value_heads):
                for t in (hm.weights, hm.x_mean, hm.y_mean):
                    _old_tensor_hash(h, t)
        for lm in self.layers:
            for mlp in (lm.key_mlp, lm.value_mlp):
                if mlp is not None:
                    for t in (mlp.up, mlp.bias, mlp.down):
                        _old_tensor_hash(h, t)
        return h.hexdigest()


def _old_tensor_hash(h: Any, t: Tensor) -> None:
    """``mapper._update_tensor_hash``: numpy dtype name, ``json.dumps(list(shape))`` and the C-contiguous bytes."""
    a = t.detach().cpu().numpy()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(json.dumps(list(a.shape)).encode("utf-8"))
    h.update(np.ascontiguousarray(a).tobytes())


def _parse_transfer(tensors: Mapping[str, Tensor], meta: Mapping[str, str], where: str) -> LegacyTransferMap:
    if "artifact_json" not in meta:
        raise LegacyFormatError(f"{where}: no artifact_json metadata (the local G2n8sup1k copy has none; critic #17)")
    desc = json.loads(meta["artifact_json"])
    if desc.get("format_version") != TRANSFER_FORMAT:
        raise LegacyFormatError(f"{where}: format {desc.get('format_version')!r} is not {TRANSFER_FORMAT!r}")
    used: set[str] = set()

    def take(name: str) -> Tensor:
        if name not in tensors:
            raise LegacyFormatError(f"{where}: tensor {name} missing")
        used.add(name)
        return tensors[name]

    layers = []
    for ld in desc["layer_maps"]:
        t = int(ld["target_layer"])
        heads: dict[str, tuple[LegacyHeadMap, ...]] = {}
        for kind, key in (("key", "key_heads"), ("value", "value_heads")):
            hs = []
            for hd in ld[key]:
                h = int(hd["target_head"])
                base = f"layer.{t}.{kind}.{h}"
                hs.append(LegacyHeadMap(head=h, weights=take(f"{base}.weights"), x_mean=take(f"{base}.x_mean"),
                                        y_mean=take(f"{base}.y_mean")))
            heads[kind] = tuple(hs)
        mlps: dict[str, LegacyMlp | None] = {}
        for kind in ("key", "value"):
            d = ld.get(f"{kind}_mlp")
            if d is None:
                mlps[kind] = None
                continue
            if d.get("activation") != "gelu":
                raise LegacyFormatError(f"{where}: layer {t} {kind} mlp activation {d.get('activation')!r}")
            base = f"layer.{t}.{kind}.mlp"
            mlps[kind] = LegacyMlp(up=take(f"{base}.up"), bias=take(f"{base}.bias"), down=take(f"{base}.down"))
        layers.append(LegacyLayer(target_layer=t, source_layers=tuple(int(s) for s in ld["source_layers"]),
                                  key_heads=heads["key"], value_heads=heads["value"], key_mlp=mlps["key"],
                                  value_mlp=mlps["value"]))
    if used != set(tensors):
        raise LegacyFormatError(f"{where}: tensors outside the artifact JSON: {sorted(set(tensors) - used)[:5]}")
    return LegacyTransferMap(description=desc, layers=tuple(layers))


@dataclass(frozen=True)
class LegacyGlm5Map:
    """A parsed ``glm5-mla-v1`` map: per target layer t its band ``source_layers[t]`` and weights ``"<t>.key"``
    [nu*64, 64], ``"<t>.value"`` [nu*512, 512], ``"<t>.index"`` [nu*576, 128] (+ ``"<t>.index_bias"`` [128])."""

    ids: tuple[str, str, str, str]          # source model id, source revision, target model id, target revision
    source_layers: tuple[tuple[int, ...], ...]
    weights: Mapping[str, Tensor]
    metadata: Mapping[str, str]
    recorded_digest: str | None

    def digest(self) -> str:
        """The old ``Glm5Map.digest()`` (64 hex)."""
        h = hashlib.sha256()
        h.update(json.dumps({"ids": list(self.ids), "layers": [list(s) for s in self.source_layers]},
                            sort_keys=True).encode())
        for name in sorted(self.weights):
            t = self.weights[name].detach().to("cpu").contiguous()
            h.update(name.encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.float().numpy().tobytes())
        return h.hexdigest()


def _parse_glm5(tensors: Mapping[str, Tensor], meta: Mapping[str, str], where: str) -> LegacyGlm5Map:
    if meta.get("glm5_map") != GLM5_FORMAT:
        raise LegacyFormatError(f"{where}: not a {GLM5_FORMAT} map ({meta.get('glm5_map')!r})")
    ids = (meta["source_model_id"], meta["source_revision"], meta["target_model_id"], meta["target_revision"])
    art = LegacyGlm5Map(ids=ids, source_layers=tuple(tuple(int(x) for x in s) for s in json.loads(meta["source_layers"])),
                        weights=dict(tensors), metadata=json.loads(meta.get("metadata", "{}")),
                        recorded_digest=meta.get("digest"))
    if art.recorded_digest and art.digest() != art.recorded_digest:
        raise LegacyFormatError(f"{where}: GLM-5 map digest mismatch (corrupt file?)")
    return art


def read_map(path: Path) -> LegacyTransferMap | LegacyGlm5Map:
    """A legacy mapper file of either format (dispatch on its metadata, as old ``load_mapper_artifact``)."""
    tensors, meta = load_safetensors(Path(path))
    if "glm5_map" in meta:
        return _parse_glm5(tensors, meta, str(path))
    return _parse_transfer(tensors, meta, str(path))


# ------------------------------------------------------------------------------------------------- policy stores
def old_tokens_sha(docs: Iterable[Sequence[int]]) -> str:
    """Old ``resume.tokens_sha``: sha256 (64 hex) of every doc's length and ids as 4-byte little-endian ints."""
    h = hashlib.sha256()
    for doc in docs:
        h.update(len(doc).to_bytes(4, "little"))
        h.update(b"".join(int(t).to_bytes(4, "little") for t in doc))
    return h.hexdigest()


def policy_store_key(decode: str, prefixes: Sequence[Sequence[int]], cont_len: int, *, seed: int,
                     sampling: Mapping[str, Any], stop_ids: Iterable[int], item_keys: Sequence[str]) -> str:
    """The 16-hex key in an old policy group store's file name (``distill.policy_store_path``, natural length, not
    mapped): a function of the exact prompt ids (+ tail), so re-built prompts can be checked against the stored file."""
    fields = {"decode": decode, "prefixes": old_tokens_sha(prefixes), "cont": cont_len, "sampling": dict(sampling),
              "seed": seed, "stop": sorted({int(t) for t in stop_ids}),
              "item_keys": hashlib.sha256(json.dumps(list(item_keys)).encode()).hexdigest()}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def policy_store_name(decode: str, n_rows: int, cont_len: int, key: str) -> str:
    """``<decode>-c<cont_len>-stop-n<rows>-<key>.json``."""
    return f"{decode}-c{cont_len}-stop-n{n_rows}-{key}.json"


_STORE_NAME = re.compile(r"^(?P<decode>.+)-c(?P<cap>\d+)-stop-n(?P<n>\d+)-(?P<key>[0-9a-f]{16})\.json$")


def parse_store_name(name: str) -> dict[str, str]:
    m = _STORE_NAME.match(name)
    if m is None:
        raise LegacyFormatError(f"{name}: not a natural-length policy store file name")
    return m.groupdict()


def read_policy_store(path: Path) -> dict[str, Any]:
    """One group store; every turn checked like ``policy_continuations``' ``valid`` (1..cap tokens, ends at a stop id
    or at the cap, no stop id before its end)."""
    rec = read_json(Path(path))
    if not isinstance(rec, dict) or "continuations" not in rec or "stop" not in rec:
        raise LegacyFormatError(f"{path}: not a natural-length policy store")
    cap, stop = int(rec["cont_len"]), {int(t) for t in rec["stop"]}
    for i, c in enumerate(rec["continuations"]):
        if not (1 <= len(c) <= cap and (len(c) == cap or c[-1] in stop) and not any(t in stop for t in c[:-1])):
            raise LegacyFormatError(f"{path}: continuation {i} is not a valid natural turn (cap {cap})")
    return rec


# ------------------------------------------------------------------------------------------------- GLM moments
def read_glm_moments(state_dir: Path) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """(tensors G / C / yy / ys / xs, the ``tensors:moments`` entry) of an old ``glm5_moments-<key>`` resume dir. The
    entry's absolute path is re-rooted to ``state_dir`` (the dir was copied); its sha256 is checked."""
    state = read_json(Path(state_dir) / "state.json")
    if not isinstance(state, dict):
        raise LegacyFormatError(f"{state_dir}/state.json: not an object")
    entry = (state.get("entries") or {}).get("tensors:moments")
    if entry is None:
        raise LegacyFormatError(f"{state_dir}: no tensors:moments entry")
    path = Path(state_dir) / Path(entry["path"]).name
    buf = read_bytes(path)
    if hashlib.sha256(buf).hexdigest() != entry["sha256"]:
        raise LegacyFormatError(f"{path}: sha256 does not match state.json")
    tensors, _ = load_safetensors(path)
    missing = {"G", "C", "yy", "ys", "xs"} - set(tensors)
    if missing:
        raise LegacyFormatError(f"{path}: missing moment tensors {sorted(missing)}")
    return tensors, {**entry, "fields": state.get("fields"), "key": state.get("key")}


# ------------------------------------------------------------------------------------------------- reason results
def read_lines(path: Path) -> list[dict[str, Any]]:
    """JSON lines of a legacy JSONL file; a torn LAST line is dropped with a warning (mid-file corruption raises)."""
    text = read_text(Path(path))
    lines = text.split("\n")
    out = []
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not text.endswith("\n"):
                log.warning("%s: dropping torn last line", path)
                continue
            raise LegacyFormatError(f"{path}: corrupt line {i + 1}") from None
    return out


def outcome(row: Mapping[str, Any]) -> str:
    """Old ``reason.outcome``: looped | out_of_budget | unparseable | correct | wrong."""
    if row.get("looped"):
        return "looped"
    if not row["finished"]:
        return "out_of_budget"
    if row["pred"] is None:
        return "unparseable"
    return "correct" if row["correct"] else "wrong"


def read_reason(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(header, rows by id) of a legacy reason result file, as ``reason.read_results`` reads it without re-extraction
    (a later row of the same id replaces an earlier one)."""
    header: dict[str, Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    for obj in read_lines(path):
        if "settings" in obj and "id" not in obj:
            header = obj
        elif "id" in obj:
            rows[str(obj["id"])] = {**obj, "outcome": outcome(obj)}
    return header, rows


def reason_header(path: Path) -> dict[str, Any]:
    """The first line of a reason file (``reason_ci._header``), {} when unreadable."""
    try:
        with Path(path).open() as f:
            return json.loads(f.readline())
    except (OSError, json.JSONDecodeError):
        return {}


def n_rows(path: Path) -> int:
    """Old ``reason_ci._n_rows``: newlines minus the header."""
    try:
        return max(0, Path(path).read_bytes().count(b"\n") - 1)
    except OSError:
        return 0


def merge_retry(first: Mapping[str, dict[str, Any]], retry: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Old ``reason.merge_retry`` (rows need ``outcome``)."""
    out = {}
    for i, r in first.items():
        if r["outcome"] == "out_of_budget" and i in retry:
            out[i] = {**retry[i], "retried": True, "first_outcome": r["outcome"]}
        else:
            out[i] = {**r, "retried": False, "first_outcome": r["outcome"]}
    return out


def settings_core(settings: Mapping[str, Any]) -> str:
    """Old ``reason_ci._core``: the settings a retry shares with its first pass."""
    return json.dumps({k: v for k, v in settings.items() if k not in REASON_PASS_KEYS}, sort_keys=True)


def arm_of(settings: Mapping[str, Any], a_model: str, b_model: str) -> str | None:
    """Old ``reason_ci.arm_of``: A / Aq / B / Bq for model-keyed natives, else the file's arm (+ ``+kn``)."""
    if "native" in settings:
        model = settings.get("model")
        letter = "B" if model == b_model else "A" if model == a_model else None
        if letter is None:
            return None
        return letter + ("q" if settings["native"] == "qonly" else "")
    arm = settings.get("arm")
    if arm is None:
        return None
    if settings.get("key_renorm") and not str(arm).startswith("A->B@file:"):
        arm = f"{arm}+kn"
    return str(arm)


@dataclass(frozen=True)
class ArmFiles:
    """What old ``reason_ci.discover`` picked for one arm: the first-pass file (+ settings), its retry and the
    candidates it did not use (``ties``: candidates indistinguishable from the pick except by mtime)."""

    first: Path
    first_settings: Mapping[str, Any]
    retry: Path | None
    losers: tuple[str, ...] = ()
    ties: tuple[str, ...] = ()


def discover(roots: Sequence[Path], bench: str, a_model: str, b_model: str, *, first_max_new: int,
             seed: int = 0) -> dict[str, ArmFiles]:
    """Old ``reason_ci.discover`` over the union of legacy reason roots: per arm the first-pass file at
    ``first_max_new`` and ``seed`` (model-keyed natives over pair-keyed, then most rows, then newest mtime) and the
    retry file of the same core settings with the most rows. Copies on hot disk do not keep the old mtimes, so a pick
    that only mtime decided is reported in ``ties``."""
    files: list[tuple[Path, bool]] = []
    for root in roots:
        broot = Path(root) / bench
        files += [(p, False) for p in sorted((broot / f"{a_model}-to-{b_model}").glob("*.jsonl"))]
        for m in dict.fromkeys((a_model, b_model)):
            files += [(p, True) for p in sorted((broot / "native" / m).glob("*.jsonl"))]
    firsts: dict[str, list[tuple[bool, int, float, Path, dict[str, Any]]]] = {}
    retries: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for p, model_keyed in files:
        st = reason_header(p).get("settings")
        if not isinstance(st, dict) or st.get("seed", seed) != seed:
            continue
        arm = arm_of(st, a_model, b_model)
        if arm is None:
            continue
        if "retry_of_max_new" in st:
            if int(st["retry_of_max_new"]) == first_max_new:
                retries.setdefault(arm, []).append((p, st))
        elif int(st.get("max_new", -1)) == first_max_new:
            firsts.setdefault(arm, []).append((model_keyed, n_rows(p), p.stat().st_mtime, p, st))
    out: dict[str, ArmFiles] = {}
    for arm, cands in firsts.items():
        cands.sort(key=lambda c: c[:3], reverse=True)
        mk, n, _t, p, st = cands[0]
        ties = tuple(str(c[3]) for c in cands[1:] if (c[0], c[1]) == (mk, n))
        rs = sorted(((n_rows(rp), rp) for rp, rst in retries.get(arm, []) if settings_core(rst) == settings_core(st)),
                    key=lambda x: x[0], reverse=True)
        out[arm] = ArmFiles(first=p, first_settings=st, retry=rs[0][1] if rs else None,
                            losers=tuple(str(c[3]) for c in cands[1:]), ties=ties)
    return out


def trace_file(roots: Sequence[Path], bench_split: str, model: str, max_new: int) -> Path:
    """Old ``task_stage2.trace_file`` (target "model"): the unique native ``full-*`` file of ``model`` on
    ``<bench>_task_<split>`` at seed 0 and ``max_new`` (thinking-on: trace_tokens + 64; off: the first-pass budget)."""
    hits = []
    for root in roots:
        d = Path(root) / bench_split / "native" / model
        for p in sorted(d.glob("full-*.jsonl")) if d.exists() else ():
            st = reason_header(p).get("settings", {})
            if st.get("seed") == 0 and st.get("max_new") == max_new and st.get("native") == "full":
                hits.append(p)
    if len(hits) != 1:
        raise FileNotFoundError(f"need exactly one {model} trace file for {bench_split} (seed 0, max_new {max_new}); "
                                f"found {[str(h) for h in hits]}")
    return hits[0]


# ------------------------------------------------------------------------------------------------- choice caches
def cache_path(root: Path, *, model: str | None = None, pair: str | None = None, bench_key: str) -> Path:
    """``<cache root>/native/<model>/<bench>.json`` or ``<cache root>/transfer/<A>-to-<B>/<bench>.json``."""
    if (model is None) == (pair is None):
        raise ValueError("one of model / pair")
    sub = Path("native") / model.replace("/", "_") if model else Path("transfer") / pair  # type: ignore[union-attr]
    return Path(root) / sub / f"{bench_key}.json"


def cache_rows(path: Path, want: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """exact_id -> (components, value) of the cache rows whose components match every key of ``want`` and whose
    value has a ``correct`` (old ``analysis._rowvals``; a later matching row of the same exact id replaces an earlier
    one, as the old dict built from the file did)."""
    if not Path(path).exists():
        return {}
    data = read_json(Path(path))
    if not isinstance(data, dict):
        raise LegacyFormatError(f"{path}: not a cache object")
    out = {}
    for r in data.values():
        comp, val = r.get("components") or {}, r.get("value") or {}
        if all(comp.get(k) == v for k, v in want.items()) and val.get("correct") is not None:
            out[str(comp["exact_id"])] = {"components": comp, "value": val}
    return out


def cache_want(bench_key: str, split: bool, **extra: Any) -> dict[str, Any]:
    """Old ``analysis._want``: benchmark + dtype bfloat16 (+ the amortized prefill tag on split rows)."""
    w: dict[str, Any] = {"benchmark": bench_key, "dtype": "bfloat16", **extra}
    if split:
        w["prefill"] = "amortized-ctx-v1"
    return w


# ------------------------------------------------------------------------------------------------- score files
@dataclass(frozen=True)
class ScoreFileRule:
    """Where one legacy scorer wrote its rows and which rows the plotted scorer key selects: ``sibling`` = DevEval's
    ``<result>.scores.jsonl`` (rows also keyed by ``arm_key``), else ``_scores/<result>.scores.jsonl``; ``field`` /
    ``value`` = the row field holding the scorer key and the plotted key."""

    sibling: bool
    field: str
    value: str
    arm_keyed: bool = False

    def path(self, result: Path) -> Path:
        result = Path(result)
        if self.sibling:
            return result.with_name(result.stem + ".scores.jsonl")
        return result.parent / "_scores" / (result.name.removesuffix(".jsonl") + ".scores.jsonl")


def deveval_arm_key(result: Path, settings: Mapping[str, Any]) -> str:
    """Old ``gen_deveval.arm_key``."""
    if "native" in settings:
        return f"native:{settings['model']}:{settings['native']}"
    return f"{Path(result).parent.name}:{settings.get('arm', Path(result).stem)}"


def score_rows(result: Path, rule: ScoreFileRule) -> dict[tuple[str, str], dict[str, Any]]:
    """(id, sha256(text)) -> the selected legacy score row of a result file (the last matching row wins, as the old
    readers' dicts did); DevEval rows also need the result file's ``arm_key``."""
    path = rule.path(result)
    if not path.exists():
        return {}
    akey = deveval_arm_key(result, reason_header(result).get("settings", {})) if rule.arm_keyed else None
    out = {}
    for r in read_lines(path):
        if "id" not in r or r.get(rule.field) != rule.value:
            continue
        if akey is not None and r.get("arm_key") != akey:
            continue
        out[(str(r["id"]), str(r["text_sha256"]))] = r
    return out


def text_sha256(text: str) -> str:
    """The legacy score-row join key (full sha256 hex of the UTF-8 text)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LegacyRoots:
    """The legacy roots of one study, searched in order (the old pods overlaid natives from the main store with the
    study's own results): reason roots, evaluate-benchmark cache roots, mapper stores, reasoning-mapper roots."""

    reason: tuple[Path, ...] = ()
    cache: tuple[Path, ...] = ()
    mappers: tuple[Path, ...] = ()
    reason_mappers: tuple[Path, ...] = ()
    extra: Mapping[str, tuple[Path, ...]] = field(default_factory=dict)
