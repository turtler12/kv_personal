"""The eval step body: (EvalSpec, ArmId, n, item set, shard) -> the result RowLog, resumable (todo = wanted -
present).

:func:`run_eval` loads what the arm needs (decoding model, source + map for mapped arms, the control weights, a local
or OpenRouter generator) and calls :func:`run_loaded`, which does the work on already loaded objects (tests drive it
with toy adapters). :func:`run_works` runs several evals of one arm (a batched step process): choice evals one after
another, every generate / traces eval in ONE generator call, each eval closed (and its node marked done) when its
last row lands:

1. Items: a pipeline node passes its own (``EvalWork.ids``: the pair's D29 set of answered items, its shard, the
   windows; ``kvt.pipeline.steps.EvalBody.wanted``); otherwise the eval's items on ``items`` in fill order
   (``kvt.evals.protocol.eval_items``; traces: the task split), the first ``n`` (n clips the item count), then this
   shard's part (``generate.shard_items``), then only the items whose prompt plus largest decode fits the arm's window
   (``kvt.evals.lengths.within_window``; the rest are beyond it and never run, so no prompt is truncated and no
   budget clipped).
2. File: ``results/<eval>/<arm segment>/<result_key>[.shard<i>].jsonl`` on hot; rows already in the base file or any
   shard count as present, so a larger n, another shard count or a crash resumes without redoing a row.
3. Prompts in the decoding model's format (``build_prompt``; forked workers over 64 items); each item's prefix per
   arm (``arms.prefix_provider``, keyed by the prefix ids so a document's questions share one build), jobs grouped by
   document.
4. Mode: ``choice`` (local) -> ``choice.run_choice``; ``generate`` -> first pass + retry in one stream
   (``generate.GenPlan``); ``traces`` -> first pass only, ids kept, local only. Rows stream into the RowLog (flushed every 32 rows / 30 s, on SIGTERM and at close).

The header is written with the first row (an OpenRouter arm's ``served_pin`` is that row's served endpoint; later
rows that drift raise in the generator). Returns the base result path (the shard files sit next to it).

Tensor parallelism (``docs/TP.md``): every rank runs the same items (rank 0's stored rows decide what is left) and
computes the same rows (identical logits, seeded sampling); rank 0 alone writes them. A mapped arm's map is checked
against its digest, then sharded to the receiver rank's heads (``SlotMap.shard``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from kvt import paths
from kvt.config.keys import arm_fields, plain, result_globals, result_key
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec, PairConfig, SpeedConfig
from kvt.dist import tp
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

__all__ = ["EvalWork", "Loaded", "load_arm", "run_eval", "run_loaded", "run_works", "wanted_items"]

log = logging.getLogger(__name__)
PIN_KEYS = ("slug", "provider", "quantization")
J = TypeVar("J")


@dataclass
class Loaded:
    """What one eval step decodes with. ``decoder`` = the local decoding model (choice; local generate / traces;
    control arms: the adapted source); ``source`` + ``slot_map`` = mapped arms; ``generator`` = generate / traces;
    ``tok`` = the decoding model's tokenizer; ``served`` = provenance of local rows."""

    model: ModelSpec
    tok: PreTrainedTokenizerBase
    decoder: ModelAdapter | None = None
    source: ModelAdapter | None = None
    slot_map: SlotMap | None = None
    generator: Generator | None = None
    served: Mapping[str, str] | None = None


def wanted_items(eval_id: str, all_items: Sequence[BenchItem], n: int, *, shard: int | None,
                 n_shards: int) -> list[BenchItem]:
    """The items one step runs, of the eval's items ``all_items`` in fill order (``kvt.evals.protocol.eval_items``):
    the first ``n``, then shard ``shard`` of ``n_shards``."""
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
    """The commit of the git checkout this ``kvt`` runs from (12 hex, ``+dirty`` when tracked files differ from it),
    recorded in every result header (never keyed); ``unknown`` outside a checkout (e.g. a synced copy)."""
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
    """Opens the RowLog at the first row (so an OpenRouter header carries that row's pin). A tensor-parallel rank
    other than 0 counts its rows and writes nothing (rank 0 writes the same rows)."""

    def __init__(self, path: Path, header: dict[str, object], pin_from_rows: bool) -> None:
        self.path, self.header, self.pin_from_rows = path, header, pin_from_rows
        self.log: RowLog | None = None
        self.n = 0
        self.writes = tp.is_main
        self.progress: Progress | None = None
        self.retries = False

    def __call__(self, row: ResultRow) -> None:
        if self.progress is not None:   # an item is done at its retry row, or a first row needing none
            done = row.pass_ == "retry" or not (self.retries and out_of_budget(row))
            self.progress.add(int(done), row.gen_tokens)
        if not self.writes:
            self.n += 1
            return
        if self.log is None:
            if self.pin_from_rows and self.header.get("served_pin") is None:
                self.header["served_pin"] = {k: row.served[k] for k in PIN_KEYS if k in row.served}
            self.log = RowLog(self.path, self.header)
        self.n += self.log.append(row.to_json())

    def close(self) -> None:
        if self.log is not None:
            self.log.close()


@dataclass(frozen=True)
class EvalWork:
    """One eval node of a step process: the eval, its item set, ``n`` and shard. ``on_done`` runs once its rows are
    complete and flushed (generate mode: when its last row lands, so its score can start while other evals of the
    process still decode)."""

    spec: EvalSpec
    items: ItemSet
    n: int
    shard: int | None = None
    n_shards: int = 1
    on_done: Callable[[], None] = lambda: None
    tokens: int | None = None          # the step's planned sequence size (node args): items beyond it stay pending
    ids: tuple[str, ...] | None = None  # a pipeline node's items (its D29 pair set, shard and windows applied)


def run_loaded(spec: EvalSpec, arm: ArmId, loaded: Loaded, *, models: Mapping[str, ModelSpec], n: int,
               items: ItemSet, shard: int | None, n_shards: int, speed: SpeedConfig, rules: GlobalsConfig,
               code_commit: str | None = None,
               root: Callable[[str], Path] = paths.hot) -> Path:
    """The step body of one eval on loaded objects (:func:`run_works`); returns its base result path."""
    return run_works([EvalWork(spec, items, n, shard, n_shards)], arm, loaded, models=models, speed=speed,
                     rules=rules, code_commit=code_commit, root=root)[0]


def run_works(works: Sequence[EvalWork], arm: ArmId, loaded: Loaded, *, models: Mapping[str, ModelSpec],
              speed: SpeedConfig, rules: GlobalsConfig, code_commit: str | None = None,
              root: Callable[[str], Path] = paths.hot) -> list[Path]:
    """The step bodies of ``works`` (evals of one arm) on loaded objects (module doc). Choice evals run one after
    another; every generate / traces eval shares ONE generator call (``generate.run_plans``: first passes and
    retries of all of them in one stream). ``root`` maps a relpath to its location (hot by default). Returns each
    work's base result path."""
    gen = loaded.generator
    writers: list[_Writer] = []
    plans: list[GenPlan] = []
    bases: list[Path] = []

    def prefix(spec: EvalSpec, p: Prompt):  # noqa: ANN202
        ids = p.ids[:p.context_len]
        if not ids or arm.backend.kind != "hf":
            return None             # nothing to prefill / a remote backend receives the whole turn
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
            writer.progress, writer.retries = progress, spec.budget_retry is not None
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
                             sampling=models[arm.model].sampling,   # the decoding model's (as result_key hashes)
                             keep_ids=spec.mode == "traces" or w.items != "eval")
            plans.append(GenPlan(ctx, gjobs, stop_ids=stop_ids(ctx.fmt, loaded.tok), have=have, sink=writer,
                                 on_done=finish))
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
    """One work's unfinished items with their prompts, its stored rows, its RowLog writer and base path (module doc,
    1-3)."""
    spec, items = w.spec, w.items
    bench = get_bench(spec.bench)
    if spec.mode == "traces" and (items == "eval" or arm.backend.kind != "hf"):
        raise ValueError(f"{spec.id}: traces run locally on task_train / task_val (ids are trained on as generated)")
    every = eval_items(spec, bench, items, rules=rules)
    if w.ids is not None:              # the node's own item set (kvt.pipeline.steps.EvalBody.wanted: D29, windows)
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
    sampling = models[arm.model].sampling   # the decoding model's profiles
    rkey = result_key(spec=spec, bench_version=bench.version, items=items, arm=fields, sampling=sampling, rules=rules)
    base = root(paths.result_rel(spec.id, arm.path_segment(), rkey))
    old_header, old_rows = tp.agree_obj(read_with_shards(base) if tp.is_main else None)   # rank 0's rows
    have = {rid: ResultRow.from_json(r) for rid, r in old_rows.items()}
    pin = old_header.get("served_pin") if old_header else None
    header = ResultHeader(format=RESULTS_FORMAT, result_key=rkey, eval_id=spec.id, bench=spec.bench,
                          bench_version=bench.version, items=items, protocol=spec.protocol(), arm=fields,
                          arm_label=arm.label, shard=w.shard, n_shards=w.n_shards,
                          code_commit=code_commit or git_commit(), env=_env(), served_pin=pin,  # type: ignore[arg-type]
                          created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          globals=rules.part(*result_globals(spec), sampling=sampling))
    hdr: dict[str, object] = plain(header)  # type: ignore[assignment]
    writer = _Writer(base if w.shard is None else shard_path(base, w.shard), hdr,
                     pin_from_rows=arm.backend.kind == "openrouter")
    gen = loaded.generator
    if arm.backend.kind == "openrouter" and gen is not None:
        pin = hdr.get("served_pin") or next(({k: r.served[k] for k in PIN_KEYS if k in r.served}
                                             for r in have.values()), None)
        held = getattr(gen, "served_pin", None)
        if pin and held is None:
            gen.served_pin = pin   # type: ignore[attr-defined]  # drift vs the stored rows raises
        elif pin and dict(pin) != dict(held):   # a batched process's generator serves every eval of the endpoint
            raise ValueError(f"{spec.id} {arm.label}: stored rows were served by {pin}, this generator by {held}")

    def finished(it: BenchItem) -> bool:
        first = have.get(f"{it.id}|first")
        if first is None:
            return False
        return spec.budget_retry is None or not out_of_budget(first) or f"{it.id}|retry" in have

    qonly = arm.kind == "qonly"
    todo = [it for it in wanted if not finished(it)]
    build = functools.partial(build_prompt, spec, model=loaded.model, tok=loaded.tok, qonly=qonly)
    import torch

    workers = torch.get_num_threads()   # the step's CPU share (the runner's OMP_NUM_THREADS)
    built = fork_map(build, todo, workers) if len(todo) > 64 else [build(it) for it in todo]
    return list(zip(todo, built, strict=True)), have, writer, base


# ------------------------------------------------------------------------------------------------- loading
def load_arm(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, models: Mapping[str, ModelSpec],
             speed: SpeedConfig, rules: GlobalsConfig, devices: tuple[str, ...] | None = None,
             tokens: int | None = None) -> Loaded:
    """Load the arm's models (module doc). Native / qonly: the model on its layout (``placement.step_layout``) or
    the OpenRouter generator; mapped: source and receiver on the pair's layout + the map; control:
    the source with its control weights. ``devices`` overrides every placement (CPU
    runs). ``tokens`` = the sequence size the layout is planned for (the step's node args; None: ``stage_tokens``)."""
    from kvt.models import registry
    from kvt.models.placement import map_gpu_bytes, stage_tokens, step_layout

    size = stage_tokens(rules) if tokens is None else tokens

    model = models[arm.model]
    if arm.backend.kind != "hf":
        if spec.mode == "choice" or arm.backend.kind != "openrouter":
            raise ValueError(f"{spec.id} {arm.label}: {arm.backend.spec_str()} cannot generate here (choice evals run "
                             f"locally; legacy sets are read-only)")
        from kvt.gen.openrouter import OpenRouterGenerator

        assert arm.backend.endpoint is not None
        tok = registry.load_tokenizer(model)
        return Loaded(model=model, tok=tok, generator=OpenRouterGenerator(model, arm.backend.endpoint, speed=speed,
                                                                         reask=rules.reask, tok=tok))
    source = slot_map = None
    if arm.kind == "mapped":
        if pair is None or arm.source is None or arm.map_run_key is None:
            raise ValueError(f"{arm.label}: a mapped arm needs its pair, source and map key")
        rel = paths.map_file_rel(pair.name, arm.map_run_key)
        lay = None if devices else step_layout(models[arm.source], model, size, train=False,
                                               fixed=map_gpu_bytes(pair, arm))
        source = registry.load(models[arm.source], Placement(devices) if lay is None else lay.placement("source"),
                               speed=speed)
        decoder = registry.load(model, Placement(devices) if lay is None else lay.placement("receiver"), speed=speed)
        slot_map = SlotMap.load(paths.hot(rel))
        if slot_map.digest() != arm.map_digest:
            raise ValueError(f"{arm.label}: map digest {slot_map.digest()} != arm digest {arm.map_digest}")
        from kvt.maps import tokfeat

        tokfeat.enable(source, tokfeat.map_kind(slot_map))   # a map reading token features: lookups of the ids
        from kvt.models.gemma4 import enable_type_bands_for

        enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})   # a type-band map
        assert arm.map_dtype is not None
        slot_map = slot_map.shard(getattr(decoder, "tp", None))   # tensor parallel: the receiver rank's heads only
        src = source   # each layer map on the device of its first source layer, cast once to the eval's map dtype
        slot_map = slot_map.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[arm.map_dtype])
    else:
        place = Placement(devices) if devices else step_layout(None, model, size,
                                                               train=False).placement("receiver")
        decoder = registry.load(model, place, speed=speed)
        if arm.kind == "control":
            if pair is None or arm.control_key is None:
                raise ValueError(f"{arm.label}: a control arm needs its pair and control key")
            from kvt.controls.finetune import apply_control

            decoder = apply_control(decoder, paths.hot(paths.control_rel(pair.name, arm.control_key)))
    if hasattr(decoder, "record_inputs"):   # hybrid adapters: the decoder never calls to_slots (kvt/models/qwen3_5.py)
        decoder.record_inputs = False
    from kvt.gen.local import LocalGenerator, served_hf

    gen = None if spec.mode == "choice" else LocalGenerator.from_adapter(decoder, speed=speed, loop=rules.loop)
    return Loaded(model=model, tok=decoder.tok, decoder=decoder, source=source, slot_map=slot_map, generator=gen,
                  served=served_hf(decoder))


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
