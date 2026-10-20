"""The eval step body: (EvalSpec, ArmId, n, item set, shard) -> the result RowLog, resumable (todo = wanted -
present).

:func:`run_eval` loads what the arm needs (decoding model, source + map for mapped arms, the control weights, a local
or OpenRouter generator) and calls :func:`run_loaded`, which does the work on already loaded objects (tests drive it
with toy adapters):

1. Items: the eval's items on ``items`` in eval order (``kvt.evals.protocol.eval_items``; traces: the task split),
   the first ``n`` (n clips the item count), then this shard's part (``generate.shard_items``).
2. File: ``results/<eval>/<arm segment>/<result_key>[.shard<i>].jsonl`` on hot; rows already in the base file or any
   shard count as present, so a larger n, another shard count or a crash resumes without redoing a row.
3. Prompts in the decoding model's format (``build_prompt``); each item's prefix per arm (``arms.prefix_provider``,
   keyed by the prefix ids so a document's questions share one build), jobs grouped by document.
4. Mode: ``choice`` (local) -> ``choice.run_choice``; ``generate`` -> first pass + retry; ``traces`` -> first pass,
   ids kept. Rows stream into the RowLog (flushed every 32 rows / 30 s, on SIGTERM and at close).

The header is written with the first row (an OpenRouter arm's ``served_pin`` is that row's served endpoint; later
rows that drift raise in the generator). Returns the base result path (the shard files sit next to it).
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import EvalSpec, ModelSpec, PairConfig, SpeedConfig
from kvt.evals.arms import prefix_provider
from kvt.evals.base import RESULTS_FORMAT, ArmId, BenchItem, ItemSet, ResultHeader, ResultRow
from kvt.evals.benches import bench as get_bench
from kvt.evals.benches.core import BenchBase
from kvt.evals.choice import ChoiceJob, run_choice
from kvt.evals.generate import GenJob, RowContext, out_of_budget, run_generate, shard_items
from kvt.evals.protocol import Prompt, build_prompt, eval_items
from kvt.evals.traces import run_traces
from kvt.gen.base import Generator
from kvt.maps.artifact import SlotMap
from kvt.models.base import ModelAdapter, Placement
from kvt.models.chat import for_spec, stop_ids
from kvt.store.rowlog import RowLog, read_with_shards, shard_path

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["Loaded", "load_arm", "run_eval", "run_loaded", "wanted_items"]

log = logging.getLogger(__name__)
PIN_KEYS = ("slug", "provider", "quantization")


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


def wanted_items(spec: EvalSpec, bench: BenchBase, items: ItemSet, n: int, *, shard: int | None, n_shards: int,
                 filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
    """The items one step runs: the first ``n`` in eval order, then shard ``shard`` of ``n_shards``."""
    if (shard is None) != (n_shards == 1) or (shard is not None and not 0 <= shard < n_shards):
        raise ValueError(f"bad shard {shard} of {n_shards}")
    all_items = eval_items(spec, bench, items, filter_tok)
    if n > len(all_items):
        log.info("%s: n=%d clipped to the %d items of %s", spec.id, n, len(all_items), items)
    wanted = all_items[:n]
    return wanted if shard is None else shard_items(wanted, n_shards)[shard]


def _env() -> dict[str, str]:
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"gpu": gpu, "tf": transformers.__version__, "torch": torch.__version__, "host": platform.node()}


def _prefix_key(arm: ArmId, ids: Sequence[int]) -> str:
    return arm.label + "|" + hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:16]


def _by_document(jobs: list, key) -> list:  # noqa: ANN001
    """Jobs of one prefix back to back (first-appearance order); rows do not depend on the order."""
    first: dict[str, int] = {}
    for j in jobs:
        first.setdefault(key(j), len(first))
    return sorted(jobs, key=lambda j: first[key(j)])


class _Writer:
    """Opens the RowLog at the first row (so an OpenRouter header carries that row's pin)."""

    def __init__(self, path: Path, header: dict[str, object], pin_from_rows: bool) -> None:
        self.path, self.header, self.pin_from_rows = path, header, pin_from_rows
        self.log: RowLog | None = None
        self.n = 0

    def __call__(self, row: ResultRow) -> None:
        if self.log is None:
            if self.pin_from_rows and self.header.get("served_pin") is None:
                self.header["served_pin"] = {k: row.served[k] for k in PIN_KEYS if k in row.served}
            self.log = RowLog(self.path, self.header)
        self.n += self.log.append(row.to_json())

    def close(self) -> None:
        if self.log is not None:
            self.log.close()


def run_loaded(spec: EvalSpec, arm: ArmId, loaded: Loaded, *, models: Mapping[str, ModelSpec], n: int,
               items: ItemSet, shard: int | None, n_shards: int, speed: SpeedConfig,
               filter_tok: PreTrainedTokenizerBase | None, code_commit: str = "unknown",
               root=paths.hot) -> Path:  # noqa: ANN001
    """The step body on loaded objects (module doc). ``root`` maps a relpath to its location (hot by default)."""
    bench = get_bench(spec.bench)
    if spec.mode == "traces" and items == "eval":
        raise ValueError(f"{spec.id}: traces run on task_train / task_val")
    wanted = wanted_items(spec, bench, items, n, shard=shard, n_shards=n_shards, filter_tok=filter_tok)
    fields = arm_fields(arm, models)
    rkey = result_key(spec=spec, bench_version=bench.version, items=items, arm=fields)
    base = root(paths.result_rel(spec.id, arm.path_segment(), rkey))
    out = base if shard is None else shard_path(base, shard)
    old_header, old_rows = read_with_shards(base)
    have = {rid: ResultRow.from_json(r) for rid, r in old_rows.items()}
    header = ResultHeader(format=RESULTS_FORMAT, result_key=rkey, eval_id=spec.id, bench=spec.bench,
                          bench_version=bench.version, items=items, protocol=spec.protocol(), arm=fields,
                          arm_label=arm.label, shard=shard, n_shards=n_shards, code_commit=code_commit, env=_env(),
                          served_pin=old_header.get("served_pin") if old_header else None,  # type: ignore[arg-type]
                          created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    hdr = json.loads(json.dumps({k: getattr(header, k) for k in header.__dataclass_fields__}, default=dict))
    writer = _Writer(out, hdr, pin_from_rows=arm.backend.kind == "openrouter")
    if arm.backend.kind == "openrouter" and loaded.generator is not None:
        pin = hdr.get("served_pin") or next(({k: r.served[k] for k in PIN_KEYS if k in r.served}
                                             for r in have.values()), None)
        if pin and getattr(loaded.generator, "served_pin", None) is None:
            loaded.generator.served_pin = pin   # type: ignore[attr-defined]  # drift vs the stored rows raises
    qonly = arm.kind == "qonly"

    def finished(it: BenchItem) -> bool:
        first = have.get(f"{it.id}|first")
        if first is None:
            return False
        if spec.mode != "generate" or spec.budget_retry is None:
            return True
        return not out_of_budget(first) or f"{it.id}|retry" in have

    prompts: list[tuple[BenchItem, Prompt]] = [
        (it, build_prompt(spec, it, loaded.model, loaded.tok, qonly=qonly, templates=bench.templates))
        for it in wanted if not finished(it)]

    def prefix(p: Prompt):  # noqa: ANN202
        if p.context_len == 0 or arm.backend.kind != "hf":
            return None             # nothing to prefill / a remote backend receives the whole turn
        ids = p.ids[:p.context_len]
        return prefix_provider(arm, _prefix_key(arm, ids), ids, source=loaded.source, slot_map=loaded.slot_map,
                               spec=spec)

    try:
        if spec.mode == "choice":
            if loaded.decoder is None:
                raise ValueError(f"{spec.id}: choice evals need a local decoding model")
            jobs = [ChoiceJob(it, p, prefix(p)) for it, p in prompts if f"{it.id}|first" not in have]
            run_choice(spec, arm, jobs, loaded.decoder, templates=bench.templates, speed=speed,
                       served=dict(loaded.served or {}), sink=writer)
        else:
            if loaded.generator is None:
                raise ValueError(f"{spec.id}: generate / traces evals need a generator")
            gjobs = _by_document([GenJob(it, p, prefix(p)) for it, p in prompts],
                                 key=lambda j: j.prefix.key if j.prefix is not None else j.item.id)
            ctx = RowContext(spec=spec, arm=arm, bench=bench, fmt=for_spec(loaded.model), tok=loaded.tok,
                             keep_ids=spec.mode == "traces" or items != "eval")
            stops = stop_ids(ctx.fmt, loaded.tok)
            if spec.mode == "traces":
                run_traces(ctx, gjobs, loaded.generator, stop_ids=stops, have=have, sink=writer)
            else:
                run_generate(ctx, gjobs, loaded.generator, stop_ids=stops, have=have, sink=writer)
    finally:
        writer.close()
    log.info("%s %s: %d new rows -> %s", spec.id, arm.label, writer.n, out)
    return base


# ------------------------------------------------------------------------------------------------- loading
def _placement(ids: Sequence[int], first_share: float = 1.0) -> Placement:
    import torch

    if not torch.cuda.is_available():
        return Placement(("cpu",))
    return Placement(tuple(f"cuda:{i}" for i in ids), first_share=first_share)


def load_arm(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, models: Mapping[str, ModelSpec],
             speed: SpeedConfig, devices: tuple[str, ...] | None = None) -> Loaded:
    """Load the arm's models (module doc). Native / qonly: the model on its ``ModelSpec.gpus`` devices (or the
    OpenRouter generator); mapped: source and receiver on the pair's eval layout + the map; control: the source with
    its control weights. ``devices`` overrides every placement (CPU runs)."""
    from kvt.models import registry

    model = models[arm.model]
    if arm.backend.kind == "openrouter":
        if spec.mode == "choice":
            raise ValueError(f"{spec.id}: choice evals run locally")
        from kvt.gen.openrouter import OpenRouterGenerator

        assert arm.backend.endpoint is not None
        tok = registry.load_tokenizer(model)
        return Loaded(model=model, tok=tok, generator=OpenRouterGenerator(model, arm.backend.endpoint, speed=speed,
                                                                         tok=tok))
    source = slot_map = None
    if arm.kind == "mapped":
        if pair is None or arm.source is None or arm.map_run_key is None:
            raise ValueError(f"{arm.label}: a mapped arm needs its pair, source and map key")
        lay = pair.layout.eval
        src_place = Placement(devices) if devices else _placement(lay.source)
        rcv_place = Placement(devices) if devices else _placement(lay.receiver, lay.first_share)
        source = registry.load(models[arm.source], src_place, speed=speed)
        decoder = registry.load(model, rcv_place, speed=speed)
        slot_map = SlotMap.load(paths.hot(paths.map_file_rel(pair.name, arm.map_run_key)))
        if slot_map.digest() != arm.map_digest:
            raise ValueError(f"{arm.label}: map digest {slot_map.digest()} != arm digest {arm.map_digest}")
    else:
        place = Placement(devices) if devices else _placement(range(model.gpus))
        decoder = registry.load(model, place, speed=speed)
        if arm.kind == "control":
            if pair is None or arm.control_key is None:
                raise ValueError(f"{arm.label}: a control arm needs its pair and control key")
            from kvt.controls.finetune import apply_control

            decoder = apply_control(decoder, paths.hot(paths.control_rel(pair.name, arm.control_key)))
    from kvt.gen.local import LocalGenerator, served_hf

    gen = None if spec.mode == "choice" else LocalGenerator.from_adapter(decoder, speed=speed)
    return Loaded(model=model, tok=decoder.tok, decoder=decoder, source=source, slot_map=slot_map, generator=gen,
                  served=served_hf(decoder))


def run_eval(spec: EvalSpec, arm: ArmId, pair: PairConfig | None, *, n: int, items: ItemSet, shard: int | None,
             n_shards: int, speed: SpeedConfig, code_commit: str = "unknown",
             devices: tuple[str, ...] | None = None) -> Path:
    """Load the arm (:func:`load_arm`) and run the step (:func:`run_loaded`); returns the base result path."""
    from kvt.config.load import load_model
    from kvt.models import registry

    names = {arm.model} | ({arm.source} if arm.source else set())
    models = {m: load_model(m) for m in names}
    bench = get_bench(spec.bench)
    filter_tok = (registry.load_tokenizer(load_model(spec.filter_tokenizer))
                  if bench.uses_filter and items == "eval" else None)
    loaded = load_arm(spec, arm, pair, models=models, speed=speed, devices=devices)
    try:
        return run_loaded(spec, arm, loaded, models=models, n=n, items=items, shard=shard, n_shards=n_shards,
                          speed=speed, filter_tok=filter_tok, code_commit=code_commit)
    finally:
        if loaded.generator is not None:
            loaded.generator.close()
