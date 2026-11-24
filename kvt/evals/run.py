"""The eval step body: (EvalSpec, ArmId, n, item set, shard) -> the result RowLog, resumable (todo = wanted - present).
:func:`run_eval` loads the arm and calls :func:`run_loaded` (tests drive it with toy adapters); :func:`run_works` runs
several evals of one arm, all generate / traces evals in ONE generator call. Only items fitting the arm's window run
(never truncated); rows in the base file or any shard count as present, and a new local file starts from the stopped
first passes of a sibling result that differs only in its budgets (:func:`_reused`). Under TP every rank computes the
same rows and rank 0 alone writes them.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import platform
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from kvt import paths
from kvt.config.keys import arm_fields, plain, result_globals, result_key
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec, PairConfig, SpeedConfig, VllmServer
from kvt.dist import tp
from kvt.engine.base import SAMPLER
from kvt.evals.arms import MAP_DTYPES, prefix_provider
from kvt.evals.base import RESULTS_FORMAT, ArmId, BenchItem, ItemSet, ResultHeader, ResultRow
from kvt.evals.benches import bench as get_bench
from kvt.evals.choice import ChoiceJob, run_choice
from kvt.evals.generate import GenJob, GenPlan, RowContext, out_of_budget, run_plans, shard_items
from kvt.evals.lengths import arm_window, fork_map, within_window
from kvt.evals.protocol import Prompt, build_prompt, eval_items, head_ids
from kvt.gen.base import Generator
from kvt.maps.artifact import SlotMap
from kvt.models.base import ModelAdapter, Placement
from kvt.models.chat import for_spec, stop_ids
from kvt.pipeline.status import Progress
from kvt.store.rowlog import RowLog, read_with_shards, shard_path

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["EvalWork", "Loaded", "load_arm", "load_export", "run_eval", "run_loaded", "run_works", "wanted_items"]

log = logging.getLogger(__name__)
PIN_KEYS = ("slug", "provider", "quantization")
RESULT_FILE = re.compile(r"([0-9a-f]{16})(?:\.shard\d+)?\.jsonl")
J = TypeVar("J")


def _pin(served: Mapping[str, object]) -> dict[str, object]:
    return {k: served[k] for k in PIN_KEYS if k in served}


@dataclass
class Loaded:
    """What one eval step decodes with: ``decoder`` (local decoding model; control: the adapted source), ``source`` +
    ``slot_map`` (mapped arms), ``generator`` (generate / traces), ``tok``, ``served`` (provenance of local rows).
    """

    model: ModelSpec
    tok: PreTrainedTokenizerBase
    decoder: ModelAdapter | None = None
    source: ModelAdapter | None = None
    slot_map: SlotMap | None = None
    generator: Generator | None = None
    served: Mapping[str, str] | None = None


def wanted_items(eval_id: str, all_items: Sequence[BenchItem], n: int, *, shard: int | None,
                 n_shards: int) -> list[BenchItem]:
    """The items one step runs of ``all_items`` (fill order): the first ``n``, then shard ``shard`` of ``n_shards``."""
    if (shard is None) != (n_shards == 1) or (shard is not None and not 0 <= shard < n_shards):
        raise ValueError(f"bad shard {shard} of {n_shards}")
    if n > len(all_items):
        log.info("%s: n=%d clipped to its %d items", eval_id, n, len(all_items))
    wanted = list(all_items[:n])
    return wanted if shard is None else shard_items(wanted, n_shards)[shard]


def _env() -> dict[str, str]:
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"gpu": gpu, "tf": transformers.__version__, "torch": torch.__version__, "host": platform.node()}


@functools.cache
def git_commit() -> str:
    """Commit of this ``kvt`` checkout (12 hex, ``+dirty`` if tracked files differ; ``unknown`` outside a checkout)."""
    import subprocess

    repo = ["git", "-C", str(Path(__file__).resolve().parents[2])]
    try:
        head = subprocess.run([*repo, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=30,
                              check=True).stdout.strip()
        dirty = subprocess.run([*repo, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                               timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return head + ("+dirty" if dirty else "")


def _by_document(jobs: list[J], key: Callable[[J], str]) -> list[J]:
    """Jobs of one prefix back to back (first-appearance order); rows do not depend on the order."""
    first: dict[str, int] = {}
    for j in jobs:
        first.setdefault(key(j), len(first))
    return sorted(jobs, key=lambda j: first[key(j)])


class _Writer:
    """Opens the RowLog at the first row (so an OpenRouter header carries its pin); TP ranks != 0 only count rows."""

    def __init__(self, path: Path, header: dict[str, object], pin_from_rows: bool) -> None:
        self.path, self.header, self.pin_from_rows = path, header, pin_from_rows
        self.log: RowLog | None = None
        self.n = 0
        self.writes = tp.is_main
        self.progress: Progress | None = None
        self.retries = False
        self.retry_ids: frozenset[str] | None = None

    def __call__(self, row: ResultRow) -> None:
        if self.progress is not None:   # an item is done at its retry row, or a first row needing none
            retry_enabled = self.retries and (self.retry_ids is None or row.id in self.retry_ids)
            done = row.pass_ == "retry" or not (retry_enabled and out_of_budget(row))
            self.progress.add(int(done), row.gen_tokens)
        if not self.writes:
            self.n += 1
            return
        self.n += self._open(row.served).append(row.to_json())

    def _open(self, served: Mapping[str, object]) -> RowLog:
        if self.log is None:
            if self.pin_from_rows and self.header.get("served_pin") is None:
                self.header["served_pin"] = _pin(served)
            self.log = RowLog(self.path, self.header)
        return self.log

    def copy(self, raw: Mapping[str, object]) -> None:
        """Append a stored row unchanged."""
        if self.writes:
            self._open(raw.get("served") or {}).append(raw)   # type: ignore[arg-type]

    def close(self) -> None:
        if self.log is not None:
            self.log.close()


@dataclass(frozen=True)
class EvalWork:
    """One eval node of a step process. ``on_done`` runs once its rows are complete and flushed."""

    spec: EvalSpec
    items: ItemSet
    n: int
    shard: int | None = None
    n_shards: int = 1
    on_done: Callable[[], None] = lambda: None
    tokens: int | None = None          # items beyond the step's planned size stay pending
    ids: tuple[str, ...] | None = None  # a pipeline node's own item set
    retry_max_new: int | None = None   # execution-only retry budget; never enters the result key / protocol
    retry_ids: tuple[str, ...] | None = None  # None: canonical spec retries; tuple: retry only these IDs


def run_loaded(spec: EvalSpec, arm: ArmId, loaded: Loaded, *, models: Mapping[str, ModelSpec], n: int,
               items: ItemSet, shard: int | None, n_shards: int, speed: SpeedConfig, rules: GlobalsConfig,
               code_commit: str | None = None,
               root: Callable[[str], Path] = paths.hot) -> Path:
    """The step body of one eval on loaded objects; returns its base result path."""
    return run_works([EvalWork(spec, items, n, shard, n_shards)], arm, loaded, models=models, speed=speed,
                     rules=rules, code_commit=code_commit, root=root)[0]


def run_works(works: Sequence[EvalWork], arm: ArmId, loaded: Loaded, *, models: Mapping[str, ModelSpec],
              speed: SpeedConfig, rules: GlobalsConfig, code_commit: str | None = None,
              root: Callable[[str], Path] = paths.hot) -> list[Path]:
    """Step bodies of ``works`` (evals of one arm): choice evals sequentially, generate / traces in ONE generator call.
    ``root`` maps a relpath to its location (hot by default). Returns each work's base result path.
    """
    gen = loaded.generator
    writers: list[_Writer] = []
    plans: list[GenPlan] = []
    bases: list[Path] = []

    def prefix(spec: EvalSpec, p: Prompt):  # noqa: ANN202
        ids = p.ids[:p.context_len]
        if not ids or arm.backend.kind == "openrouter":
            return None             # nothing to prefill / a remote model receives the whole turn
        key = arm.label + "|" + hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:16]
        head = head_ids(spec, loaded.model, loaded.tok, p.thinking) if arm.kind == "mapped" else None
        return prefix_provider(arm, key, ids, source=loaded.source, slot_map=loaded.slot_map, head=head)

    ids = [w.spec.id for w in works]
    progress = Progress(f"{arm.label} {','.join(ids[:3])}{f' +{len(ids) - 3}' if len(ids) > 3 else ''}", 0,
                        enabled=tp.is_main).__enter__()
    try:
        for w in works:
            spec = w.spec
            prompts, have, writer, base = _open(w, arm, loaded, models=models, rules=rules, code_commit=code_commit,
                                                root=root)
            writers.append(writer)
            writer.progress, writer.retries = progress, spec.budget_retry is not None or w.retry_max_new is not None
            writer.retry_ids = None if w.retry_ids is None else frozenset(w.retry_ids)
            progress.total += len(prompts)
            bases.append(base)

            def finish(writer: _Writer = writer, w: EvalWork = w) -> None:
                writer.close()
                log.info("%s %s: %d new rows -> %s", w.spec.id, arm.label, writer.n, writer.path)
                w.on_done()

            if spec.mode == "choice":
                if loaded.decoder is None:
                    raise ValueError(f"{spec.id}: choice evals need a local decoding model")
                jobs = _by_document([ChoiceJob(it, p, prefix(spec, p)) for it, p in prompts],
                                    key=lambda j: j.prefix.key if j.prefix is not None else j.item.id)
                run_choice(spec, arm, jobs, loaded.decoder, speed=speed, served=dict(loaded.served or {}),
                           sink=writer)
                finish()
                continue
            if gen is None:
                raise ValueError(f"{spec.id}: generate / traces evals need a generator")
            gjobs = _by_document([GenJob(it, p, prefix(spec, p)) for it, p in prompts],
                                 key=lambda j: j.prefix.key if j.prefix is not None else j.item.id)
            ctx = RowContext(spec=spec, arm=arm, rules=rules, fmt=for_spec(loaded.model, loaded.tok),
                             sampling=models[arm.model].sampling,   # as result_key hashes
                             keep_ids=spec.mode == "traces" or w.items != "eval")
            plans.append(GenPlan(ctx, gjobs, stop_ids=stop_ids(ctx.fmt, loaded.tok), have=have, sink=writer,
                                 on_done=finish, retry_max_new=w.retry_max_new, retry_ids=w.retry_ids))
        if plans:
            assert gen is not None
            run_plans(plans, gen)
    finally:
        for writer in writers:
            writer.close()
        progress.__exit__()
    return bases


def _open(w: EvalWork, arm: ArmId, loaded: Loaded, *, models: Mapping[str, ModelSpec], rules: GlobalsConfig,
          code_commit: str | None, root: Callable[[str], Path]) -> tuple[list, dict[str, ResultRow], _Writer, Path]:
    """One work's unfinished items with prompts, its stored rows, its RowLog writer and base path."""
    spec, items = w.spec, w.items
    bench = get_bench(spec.bench)
    if spec.mode == "traces" and (items == "eval" or arm.backend.kind != "hf"):
        raise ValueError(f"{spec.id}: traces run locally on task_train / task_val (ids are trained on as generated)")
    every = eval_items(spec, bench, items, rules=rules)
    if w.ids is not None:
        keep = set(w.ids)
        wanted = [it for it in every if it.id in keep]
    else:
        wanted = wanted_items(spec.id, every, w.n, shard=w.shard, n_shards=w.n_shards)
        fit = within_window(spec, wanted, arm, models=models, rules=rules, tok=loaded.tok,
                            bench_version=bench.version, max_tokens=w.tokens)
        if len(fit) < len(wanted):
            limit = arm_window(arm, models, rules) if w.tokens is None else min(w.tokens,
                                                                                arm_window(arm, models, rules))
            log.info("%s %s: %d of %d items need more than %d tokens (prompt + largest decode); not run here",
                     spec.id, arm.label, len(wanted) - len(fit), len(wanted), limit)
        wanted = fit
    fields = arm_fields(arm, models)
    sampling = models[arm.model].sampling
    rkey = result_key(spec=spec, bench_version=bench.version, items=items, arm=fields, sampling=sampling, rules=rules)
    base = root(paths.result_rel(spec.id, arm.path_segment(), rkey))
    old_header, old_rows = tp.agree_obj(read_with_shards(base) if tp.is_main else None)
    have = {rid: ResultRow.from_json(r) for rid, r in old_rows.items()}
    pin = old_header.get("served_pin") if old_header else None
    header = ResultHeader(format=RESULTS_FORMAT, result_key=rkey, eval_id=spec.id, bench=spec.bench,
                          bench_version=bench.version, items=items, protocol=spec.protocol(), arm=fields,
                          arm_label=arm.label, shard=w.shard, n_shards=w.n_shards,
                          code_commit=code_commit or git_commit(), env=_env(), served_pin=pin,  # type: ignore[arg-type]
                          created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          globals=rules.part(*result_globals(spec), sampling=sampling))
    hdr: dict[str, object] = plain(header)  # type: ignore[assignment]
    gen = loaded.generator
    remote = arm.backend.kind == "openrouter"
    writer = _Writer(base if w.shard is None else shard_path(base, w.shard), hdr, pin_from_rows=remote)
    missing = {it.id for it in wanted if f"{it.id}|first" not in have}
    if spec.generates and missing and not remote:   # provider sampling is not seeded: OpenRouter rows run again

        def key_of(s: EvalSpec) -> str:
            return result_key(spec=s, bench_version=bench.version, items=items, arm=fields, sampling=sampling,
                              rules=rules)

        reused, donors = tp.agree_obj(_reused(spec, base, missing, key_of, sampler=SAMPLER) if tp.is_main else None)
        for raw in reused:
            writer.copy(raw)
            have[str(raw["rid"])] = ResultRow.from_json(raw)
        if reused:
            log.info("%s %s: %d stopped first-pass rows reused from %s (only the budgets differ)", spec.id,
                     arm.label, len(reused), ", ".join(donors))
    if remote and gen is not None:
        pin = hdr.get("served_pin") or next((_pin(r.served) for r in have.values()), None)
        held = getattr(gen, "served_pin", None)
        if pin and held is None:
            gen.served_pin = pin   # type: ignore[attr-defined]
        elif pin and dict(pin) != dict(held):   # a batched process's generator serves every eval of the endpoint
            raise ValueError(f"{spec.id} {arm.label}: stored rows were served by {pin}, this generator by {held}")

    def finished(it: BenchItem) -> bool:
        first = have.get(f"{it.id}|first")
        if first is None:
            return False
        retry_enabled = (w.retry_ids is None and spec.budget_retry is not None) or (
            w.retry_ids is not None and it.id in w.retry_ids
        )
        return not retry_enabled or not out_of_budget(first) or f"{it.id}|retry" in have

    qonly = arm.kind == "qonly"
    todo = [it for it in wanted if not finished(it)]
    build = functools.partial(build_prompt, spec, model=loaded.model, tok=loaded.tok, qonly=qonly)
    import torch

    workers = torch.get_num_threads()
    built = fork_map(build, todo, workers) if len(todo) > 64 else [build(it) for it in todo]
    return list(zip(todo, built, strict=True)), have, writer, base


def _reused(spec: EvalSpec, base: Path, missing: Collection[str], key_of: Callable[[EvalSpec], str], *,
            sampler: str) -> tuple[list[dict[str, object]], list[str]]:
    """Stopped ``missing`` first passes from results keyed alike but for budgets (pass-1 draws are budget-free)."""
    names = sorted(base.parent.iterdir()) if base.parent.is_dir() else []
    files = {m.group(1): p for p in names if (m := RESULT_FILE.fullmatch(p.name)) and m.group(1) != base.stem}
    cand: list[tuple[str, dict[str, object]]] = []
    for stem, first in sorted(files.items()):
        with open(first, "rb") as f:   # the header line decides before the rows are read
            line = f.readline()
        try:
            header = json.loads(line)["header"]
            proto = header["protocol"]
            old = replace(spec, budget_first=proto["budget_first"],   # type: ignore[index]
                          budget_retry=proto["budget_retry"])          # type: ignore[index]
        except (KeyError, TypeError, ValueError):
            continue
        if header.get("result_key") != stem or key_of(old) != stem:
            continue
        rows = read_with_shards(base.with_name(f"{stem}.jsonl"))[1]
        cand += [(stem, r) for r in rows.values() if r.get("pass") == "first" and r.get("id") in missing
                 and r.get("finish") == "stop" and not r.get("looped") and r.get("sampler") == sampler
                 and int(r.get("gen_tokens") or 0) <= (spec.budget_first or 0)]   # type: ignore[call-overload]
    out: dict[str, tuple[str, dict[str, object]]] = {}
    for stem, r in cand:
        out.setdefault(str(r["rid"]), (stem, r))
    return [r for _, r in out.values()], sorted({stem for stem, _ in out.values()})


# ---- loading
def load_arm(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, models: Mapping[str, ModelSpec],
             speed: SpeedConfig, rules: GlobalsConfig, devices: tuple[str, ...] | None = None,
             source_devices: tuple[str, ...] | None = None, receiver_devices: tuple[str, ...] | None = None,
             device_first_share: float = 1.0, receiver_first_share: float = 1.0,
             tokens: int | None = None, exported: Path | None = None) -> Loaded:
    """Load the arm's models on their layout (or the OpenRouter generator); mapped: source + receiver + map; control:
    source with control weights. ``devices`` overrides placement; ``tokens`` = sequence size the layout is planned for;
    ``source_devices`` / ``receiver_devices`` are an opt-in split override for local mapped arms; ``exported``: a vLLM
    mapped arm's prefix files from its export step (no source or map loaded).
    """
    from kvt.models import registry
    from kvt.models.placement import map_gpu_bytes, stage_tokens, step_layout

    size = stage_tokens(rules) if tokens is None else tokens
    if devices is not None and (source_devices is not None or receiver_devices is not None):
        raise ValueError("devices cannot be combined with source_devices or receiver_devices")
    if (source_devices is None) != (receiver_devices is None):
        raise ValueError("source_devices and receiver_devices must be provided together")
    if source_devices is not None and arm.kind != "mapped":
        raise ValueError("split source/receiver placement is supported only for mapped arms")

    model = models[arm.model]
    if arm.backend.kind == "vllm":
        return _load_vllm(spec, arm, pair, models=models, speed=speed, rules=rules, devices=devices, size=size,
                          exported=exported)
    if arm.backend.kind != "hf":
        if spec.mode == "choice" or arm.backend.kind != "openrouter":
            raise ValueError(f"{spec.id} {arm.label}: {arm.backend.spec_str()} cannot generate here (choice evals run "
                             f"locally; legacy sets are read-only)")
        from kvt.gen.openrouter import OpenRouterGenerator

        assert arm.backend.endpoint is not None
        tok = registry.load_tokenizer(model)
        reask = replace(rules.reask, empty_accept_from=1)   # an eval keeps an empty answer, as a local arm does
        return Loaded(model=model, tok=tok, generator=OpenRouterGenerator(model, arm.backend.endpoint, speed=speed,
                                                                         reask=reask, tok=tok))
    source = slot_map = None
    extra: dict[str, str] = {}
    if arm.kind == "mapped":
        if pair is None or arm.source is None or arm.map_run_key is None:
            raise ValueError(f"{arm.label}: a mapped arm needs its pair, source and map key")
        rel = paths.map_file_rel(pair.name, arm.map_run_key)
        served_src = arm.source_backend is not None
        split = source_devices is not None or receiver_devices is not None
        lay = None if devices or split else step_layout(None if served_src else models[arm.source], model, size,
                                                        train=False, fixed=map_gpu_bytes(pair, arm))
        if not served_src:
            source_place = Placement(source_devices or devices) if lay is None else lay.placement("source")
            source = registry.load(models[arm.source], source_place, speed=speed)
        receiver_place = (Placement(receiver_devices or devices, receiver_first_share)
                          if lay is None else lay.placement("receiver"))
        decoder = registry.load(model, receiver_place, speed=speed)
        slot_map = SlotMap.load(paths.hot(rel))
        if slot_map.digest() != arm.map_digest:
            raise ValueError(f"{arm.label}: map digest {slot_map.digest()} != arm digest {arm.map_digest}")
        if served_src:
            source = _vllm_source(arm, models, slot_map, decoder.input_device)
            extra = source.provenance()
        from kvt.maps import tokfeat

        tokfeat.enable(source, tokfeat.map_kind(slot_map))
        from kvt.models.gemma4 import enable_type_bands_for

        enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})
        assert arm.map_dtype is not None
        slot_map = slot_map.shard(getattr(decoder, "tp", None))
        src = source   # cast once to the eval's map dtype
        slot_map = slot_map.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[arm.map_dtype])
    else:
        place = Placement(devices, device_first_share) if devices else step_layout(None, model, size,
                                                                                   train=False).placement("receiver")
        decoder = registry.load(model, place, speed=speed)
        if arm.kind == "control":
            if pair is None or arm.control_key is None:
                raise ValueError(f"{arm.label}: a control arm needs its pair and control key")
            from kvt.controls.finetune import apply_control

            decoder = apply_control(decoder, paths.hot(paths.control_rel(pair.name, arm.control_key)))
    if hasattr(decoder, "record_inputs"):   # hybrid adapters: the decoder never calls to_slots
        decoder.record_inputs = False
    from kvt.gen.local import LocalGenerator, served_hf

    gen = None if spec.mode == "choice" else LocalGenerator.from_adapter(decoder, speed=speed, loop=rules.loop,
                                                                         served=extra)
    return Loaded(model=model, tok=decoder.tok, decoder=decoder, source=source, slot_map=slot_map, generator=gen,
                  served={**served_hf(decoder), **extra})


def _vllm_source(arm: ArmId, models: Mapping[str, ModelSpec], slot_map: SlotMap, device: object) -> ModelAdapter:
    """The mapped arm's source on its ``source_backend`` server (no source weights here), rows on ``device``; checks
    the server and that it holds every source slot the map reads before anything is built."""
    from kvt.dist import tp
    from kvt.gen.vllm_source import VllmSource

    assert arm.source is not None and arm.source_backend is not None and arm.source_backend.server is not None
    if tp.active:
        raise ValueError(f"{arm.label}: a source on {arm.source_backend.spec_str()} under tensor parallelism would "
                         "capture once per rank; decode this arm on a vLLM server too")
    source = VllmSource(arm.source_backend.server, models[arm.source], device=device)   # type: ignore[arg-type]
    source.check_map(slot_map)
    source.connect()
    return source   # type: ignore[return-value]


def prefix_device(source: ModelAdapter, server: VllmServer, visible: str | None = None) -> str:
    """Where a served mapped arm packs its prefixes: the source's first GPU when none of the source's GPUs is one of
    ``server.devices`` (physical ids, read through ``visible`` = this process's ``CUDA_VISIBLE_DEVICES``), else host
    RAM (the server holds that GPU's memory)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "") if visible is None else visible
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    gpus = list(dict.fromkeys(source.layer_devices))
    if not gpus or any(d.type != "cuda" for d in gpus) or not all(e.isdigit() for e in entries):
        return "cpu"
    idx = [0 if d.index is None else d.index for d in gpus]
    if entries and max(idx) >= len(entries):
        return "cpu"
    phys = {int(entries[i]) if entries else i for i in idx}
    return "cpu" if phys & set(server.devices) else str(source.input_device)


def _load_vllm(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, models: Mapping[str, ModelSpec],
               speed: SpeedConfig, rules: GlobalsConfig, devices: tuple[str, ...] | None, size: int,
               exported: Path | None = None) -> Loaded:
    """A ``vllm`` arm: the server decodes; a mapped arm loads only its source + map here and packs each prefix with
    a weightless receiver (:func:`kvt.models.registry.layout_only`), or (``exported``) reads them from files."""
    from kvt.dist import tp
    from kvt.gen.vllm import VllmGenerator
    from kvt.models import registry

    if spec.mode == "choice":
        raise ValueError(f"{spec.id} {arm.label}: choice evals run on hf, not {arm.backend.spec_str()}")
    if tp.active:   # idle ranks spin in NCCL waits on the server's GPUs and slow its decode
        raise ValueError(f"{arm.label}: a step decoding on {arm.backend.spec_str()} runs without tensor parallelism")
    assert arm.backend.server is not None
    model = models[arm.model]
    tok = registry.load_tokenizer(model)
    if arm.kind != "mapped":
        return Loaded(model=model, tok=tok, generator=VllmGenerator(arm.backend.server, tok=tok, loop=rules.loop))
    if exported is not None:   # an export step built the prefixes: named here, never built
        receiver = registry.layout_only(model, "cpu")
        rec = exported / EXPORT_SERVED
        extra = json.loads(rec.read_text()) if rec.is_file() else {}   # the source server's provenance
        gen = VllmGenerator(arm.backend.server, tok=tok, loop=rules.loop, receiver=receiver, files=exported,
                            served=extra)
        return Loaded(model=model, tok=tok, decoder=receiver, source=_Unbuilt(arm.label), slot_map=_Unbuilt(arm.label),  # type: ignore[arg-type]
                      generator=gen)
    source, slot_map, extra = _mapped_source(arm, pair, models=models, speed=speed, devices=devices, size=size)
    receiver = registry.layout_only(model, prefix_device(source, arm.backend.server))
    gen = VllmGenerator(arm.backend.server, tok=tok, loop=rules.loop, receiver=receiver, served=extra)
    return Loaded(model=model, tok=tok, decoder=receiver, source=source, slot_map=slot_map, generator=gen)


class _Unbuilt:
    """The source / map of a decode from exported files: any use means a prefix would be built here."""

    def __init__(self, label: str) -> None:
        self.label = label

    def __getattr__(self, name: str) -> object:
        raise RuntimeError(f"{self.label}: this step decodes from exported prefix files; nothing builds a prefix here "
                           f"(asked for {name!r})")


EXPORT_SERVED = "source.json"
"""The provenance of the source that built an export directory's files (a vLLM source server's), read by the decode."""


def load_export(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, models: Mapping[str, ModelSpec],
                speed: SpeedConfig, rules: GlobalsConfig, devices: tuple[str, ...] | None = None,
                tokens: int | None = None) -> Loaded:
    """A vLLM mapped arm's export step: its source (HF, tensor parallel allowed: the receiver's server is down, or its
    ``source_backend`` server) + map, and a weightless receiver on the source's first GPU; ``Loaded.generator`` is left
    to the caller (a :class:`~kvt.gen.vllm.PrefixExporter`)."""
    from kvt.models import registry
    from kvt.models.placement import stage_tokens

    if spec.mode == "choice" or arm.kind != "mapped" or arm.backend.kind != "vllm":
        raise ValueError(f"{spec.id} {arm.label}: only a generating mapped arm decoded on vLLM exports its prefixes")
    model = models[arm.model]
    size = stage_tokens(rules) if tokens is None else tokens
    source, slot_map, extra = _mapped_source(arm, pair, models=models, speed=speed, devices=devices, size=size)
    dev = source.input_device
    receiver = registry.layout_only(model, str(dev) if dev.type == "cuda" else "cpu")
    return Loaded(model=model, tok=registry.load_tokenizer(model), decoder=receiver, source=source, slot_map=slot_map,
                  served=extra)


def _mapped_source(arm: ArmId, pair: PairConfig | None, *, models: Mapping[str, ModelSpec], speed: SpeedConfig,
                   devices: tuple[str, ...] | None, size: int) -> tuple[ModelAdapter, SlotMap, dict[str, str]]:
    """(source, map on the source's devices, row provenance) of a mapped arm whose receiver is not loaded here: the HF
    source alone on its layout, or its ``source_backend`` server."""
    from kvt.models import registry
    from kvt.models.placement import map_gpu_bytes, step_layout

    if pair is None or arm.source is None or arm.map_run_key is None:
        raise ValueError(f"{arm.label}: a mapped arm needs its pair, source and map key")
    slot_map = SlotMap.load(paths.hot(paths.map_file_rel(pair.name, arm.map_run_key)))
    if slot_map.digest() != arm.map_digest:
        raise ValueError(f"{arm.label}: map digest {slot_map.digest()} != arm digest {arm.map_digest}")
    extra: dict[str, str] = {}
    if arm.source_backend is not None:   # rows + map on the step's first device
        import torch

        dev = devices[0] if devices else "cuda" if torch.cuda.is_available() else "cpu"
        source = _vllm_source(arm, models, slot_map, dev)
        extra = source.provenance()
    else:
        lay = None if devices else step_layout(None, models[arm.source], size, train=False,
                                               fixed=map_gpu_bytes(pair, arm))   # the source alone: the server decodes
        source = registry.load(models[arm.source], Placement(devices) if lay is None else lay.placement("receiver"),
                               speed=speed)
    from kvt.maps import tokfeat

    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    from kvt.models.gemma4 import enable_type_bands_for

    enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})
    assert arm.map_dtype is not None
    src = source
    slot_map = slot_map.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[arm.map_dtype])
    return source, slot_map, extra   # type: ignore[return-value]


def run_eval(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, n: int, items: ItemSet, shard: int | None,
             n_shards: int, speed: SpeedConfig, rules: GlobalsConfig, code_commit: str | None = None,
             devices: tuple[str, ...] | None = None) -> Path:
    """Load the arm (:func:`load_arm`) and run the step (:func:`run_loaded`); returns the base result path."""
    from kvt.config.load import load_model

    models = {m: load_model(m) for m in {arm.model} | ({arm.source} if arm.source else set())}
    loaded = load_arm(spec, arm, pair, models=models, speed=speed, rules=rules, devices=devices)
    try:
        return run_loaded(spec, arm, loaded, models=models, n=n, items=items, shard=shard, n_shards=n_shards,
                          speed=speed, rules=rules, code_commit=code_commit)
    finally:
        if loaded.generator is not None:
            loaded.generator.close()
