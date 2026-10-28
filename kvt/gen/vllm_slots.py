"""vLLM decode of eval rows (``kvt_vllm``): :class:`ExportGenerator` writes each request and its prefix file (the
receiver's cache plugin) under a directory: a pipeline ``export`` step (the server down, :class:`kvt.gen.vllm.
ExportedPrefixes` decodes them), or rounds of export -> ``kvt_vllm/decode.py`` -> ingest (:class:`ReplayGenerator`
feeds its outputs through the eval's row path) via ``python -m kvt.gen.vllm_slots {export,ingest} --pipeline P --step
KEY --dir D``."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt.config.schema import BackendId, LoopConfig
from kvt.engine.padded import is_looping
from kvt.gen.base import Finish, GenRequest, GenResult
from kvt.store import atomic

__all__ = ["REQUESTS", "RESULTS", "ExportGenerator", "ReplayGenerator", "export_cache", "finish_tokens",
           "request_digest", "to_result"]

log = logging.getLogger(__name__)
REQUESTS, RESULTS, KV_DIR = "requests.jsonl", "results.jsonl", "kv"
TAG = re.compile(r"^\d+:")
"""Row-id prefix of one eval among several in a generator call (:func:`kvt.evals.generate.run_plans`)."""


def _layout() -> Any:
    """``kvt_vllm.layout`` (torch + safetensors only), importable from the repo root."""
    from kvt_vllm import layout

    return layout


# ------------------------------------------------------------------------------------------------- phase A
def cache_tensors(cache: Any, length: int, index_layers: Sequence[int], rope: int
                  ) -> tuple[Tensor, Tensor, Tensor | None]:
    """(latent [L, T, C], k_pe [L, T, r], index [I, T, D]) on CPU in vLLM's order from an MLA DynamicCache (HF-native
    rotated rope keys: the rope dims are reordered, never re-rotated)."""
    lay = _layout()
    lat, kpe, ix = [], [], []
    for i, layer in enumerate(cache.layers):
        lat.append(layer.keys[0, 0, :length].detach().cpu())
        kpe.append(lay.hf_to_vllm_rope(layer.values[0, 0, :length].detach().cpu(), rope))
        if i in index_layers:
            k = getattr(layer, "indexer_keys", None)
            if k is None or k.numel() == 0:
                raise ValueError(f"layer {i}: no indexer keys in the cache, expected on layers {tuple(index_layers)}")
            ix.append(lay.hf_to_vllm_rope(k[0, :length].detach().cpu(), rope))
    return torch.stack(lat), torch.stack(kpe), (torch.stack(ix) if ix else None)


def export_cache(cache: Any, path: Path, *, length: int, index_layers: Sequence[int], rope: int,
                 extra: Mapping[str, str] | None = None) -> int:
    """Write positions [0, length) of an MLA DynamicCache as a ``kvt_vllm`` cache file; returns its bytes."""
    lat, kpe, ix = cache_tensors(cache, length, index_layers, rope)
    _layout().save_kv(path, lat, kpe, ix, index_layers=index_layers, extra=extra)
    return path.stat().st_size


def request_digest(req: GenRequest, n_ctx: int) -> str:
    """sha256 (16 hex) of what a request's decode depends on (prompt, prefix length, budget, seed, stops, sampling)."""
    s = req.sampling
    body = [list(req.prompt_ids), n_ctx, req.max_new, req.seed, sorted(req.stop_ids), req.stop_loops,
            None if s is None else [s.temperature, s.top_p, s.top_k, s.min_p, s.presence_penalty]]
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()[:16]


def request_line(req: GenRequest, kv: str | None) -> dict[str, object]:
    """One ``requests.jsonl`` line (``kv`` = cache file relative to the directory, None: vLLM prefills everything)."""
    n_ctx = req.prefix.length if (req.prefix is not None and kv is not None) else 0
    s = req.sampling
    return {"row_id": req.row_id, "digest": request_digest(req, n_ctx), "prompt_ids": list(req.prompt_ids),
            "n_ctx": n_ctx, "kv": kv, "max_new": req.max_new, "seed": req.seed, "stop_ids": sorted(req.stop_ids),
            "sampling": None if s is None else {"temperature": s.temperature, "top_p": s.top_p, "top_k": s.top_k,
                                                "min_p": s.min_p, "presence_penalty": s.presence_penalty}}


def _read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["row_id"]] = rec
    return out


class ExportGenerator:
    """Writes every request not yet decoded and its prefix file (``receiver``'s cache plugin, once per document)
    instead of generating; ``sink`` is never called. Files are written atomically and an existing one is never rebuilt
    (resumable per document). ``max_bytes``: stop adding documents past that many file bytes (later rounds take the
    rest); ``room``: refuse before building when the files do not fit the disk; ``requests``: also write
    ``requests.jsonl`` (the offline decoder's input); ``index``: record item id -> file in that JSON file. ``receiver``
    None: no files (vLLM prefills whole prompts, as for native arms)."""

    backend = BackendId(kind="hf")

    def __init__(self, out: Path, receiver: Any | None, *, max_bytes: int | None = None, write: bool = True,
                 chunk: int | None = None, requests: bool = True, room: bool = False, index: str | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.out, self.receiver, self.max_bytes, self.write, self.chunk = Path(out), receiver, max_bytes, write, chunk
        self.requests, self.room, self.index = requests, room, index
        self.log = log or log_info
        self.plugin = None
        if receiver is not None:
            from kvt_vllm import arch

            self.plugin = arch.for_kind(receiver.kind)
        self.exported = 0
        self.deferred = 0
        self.spent = 0   # estimated bytes of other directories' caches counted against ``max_bytes`` (same on all ranks)
        self.built: list[str] = []   # prefix keys built by this generator

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], Any], *, done: frozenset[str]) -> None:
        """Export ``reqs`` (``sink`` is never called: rows come from a decode of the files)."""
        from kvt.dist import tp
        from kvt.engine.padded import by_prefix

        reqs = by_prefix([r for r in reqs if r.row_id not in done])
        (self.out / KV_DIR).mkdir(parents=True, exist_ok=True)
        have = _read_jsonl(self.out / REQUESTS)
        decoded = _read_jsonl(self.out / RESULTS)
        # every TP rank must build the same prefixes: files are listed once here (only rank 0 writes them) and the
        # budget counts estimated bytes, never what rank 0 has written so far
        files = {p.name: p.stat().st_size for p in (self.out / KV_DIR).glob("*.safetensors")}
        used = self.spent + sum(files.values())
        lines, builds, items = [], [], {}
        for r in reqs:
            if self.receiver is not None and r.prefix is None:   # vLLM would prefill it natively: never a map row
                raise ValueError(f"{r.row_id}: a mapped arm's request without its mapped prefix")
            cached = r.prefix is not None and self.receiver is not None
            if decoded.get(r.row_id, {}).get("digest") == request_digest(r, r.prefix.length if cached else 0):
                continue
            kv = None
            if cached:
                name = file_name(r.prefix.key)
                path = self.out / KV_DIR / name
                if name not in files:
                    est = self.plugin.file_bytes(self.receiver, r.prefix.length)
                    if self.max_bytes is not None and used and used + est > self.max_bytes:
                        self.deferred += 1
                        continue
                    builds.append((r, path, est))
                    files[name] = est
                    used += est
                    self.spent += est
                kv = f"{KV_DIR}/{name}"
                items[TAG.sub("", r.row_id).rsplit("|", 1)[0]] = kv
            line = request_line(r, kv)
            if have.get(r.row_id, {}).get("digest") != line["digest"]:
                lines.append(line)
        tp.lockstep_check("vllm export plan", ([r.row_id for r, _, _ in builds], [x["digest"] for x in lines]))
        need = sum(e for _, _, e in builds)
        if self.room and builds:
            err = tp.agree_obj(_no_room(self.out, need) if tp.is_main else None)
            if err:
                raise RuntimeError(err)
        if self.write:
            for stale in (self.out / KV_DIR).glob("*.part"):   # a killed export's unfinished file
                stale.unlink(missing_ok=True)
        tokens = sum(r.prefix.length for r, _, _ in builds)
        self.log(f"vllm export: {len(builds)} prefix files to build ({tokens} tokens, ~{need / 1e9:.2f} GB), "
                 f"{len(files) - len(builds)} already there -> {self.out / KV_DIR}")
        t0 = time.time()
        for i, (r, path, est) in enumerate(builds):   # collective under TP: the same documents in the same order
            self._build(r, path)
            self.built.append(r.prefix.key)
            self.log(f"vllm export: {i + 1}/{len(builds)} {path.name} ({r.prefix.length} tokens, "
                     f"{est / 1e9:.2f} GB) {time.time() - t0:.0f}s")
        if self.write and self.requests and lines:
            with open(self.out / REQUESTS, "a") as f:
                for line in lines:
                    f.write(json.dumps(line) + "\n")
        if self.write and self.index is not None:
            path = self.out / self.index
            old = json.loads(path.read_text()) if path.is_file() else {}
            atomic.write_json_atomic(path, {**old, **items})
        self.exported += len(lines)
        log.info("vllm export: %d requests written, %d deferred past the cache budget -> %s", len(lines),
                 self.deferred, self.out)

    def _build(self, r: GenRequest, path: Path) -> None:
        """Build ``r``'s prefix and write its file (rank 0; every rank builds), as the server's prefix producer does."""
        from kvt.engine.padded import fill_limits

        a = self.receiver
        assert r.prefix is not None and self.plugin is not None
        with torch.inference_mode():
            cache = r.prefix.build(a, self.chunk or fill_limits(a)[0])
            if not self.write:
                return
            rows = a.cache_rows(cache, r.prefix.length)
        del cache
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        self.plugin.save(tmp, rows, extra={"prefix": r.prefix.key, "revision": str(a.spec.revision)})
        os.replace(tmp, path)

    def close(self) -> None:
        return None


def file_name(key: str) -> str:
    """The prefix file of document prefix ``key`` (one per document, :class:`kvt.gen.vllm.PrefixProducer` too)."""
    return hashlib.sha256(key.encode()).hexdigest()[:24] + ".safetensors"


def file_extra(path: Path) -> dict[str, str]:
    """The ``extra`` record (``prefix``, ``revision``) of a prefix file any cache plugin wrote."""
    from safetensors import safe_open

    with safe_open(str(path), "pt") as f:
        return dict(json.loads((f.metadata() or {}).get("extra") or "{}"))


def _no_room(out: Path, need: int) -> str | None:
    """Why ``need`` more bytes of prefix files do not fit the disk under ``out`` (None: they do)."""
    from kvt.maps.stored import HEADROOM

    free = shutil.disk_usage(out).free
    if need <= (1 - HEADROOM) * free:
        return None
    return (f"vllm export: {need / 1e9:.1f} GB of prefix files do not fit the {free / 1e9:.1f} GB free under {out} "
            "(point the server's export_dir at a larger pod-local disk)")


def log_info(msg: str) -> None:
    log.info("%s", msg)


# ------------------------------------------------------------------------------------------------- ingest
def finish_tokens(out: Sequence[int], req: GenRequest, loop: LoopConfig | None, *, engine_finish: str,
                  stop_reason: object = None) -> tuple[list[int], Finish]:
    """(ids, finish) of a vLLM output under the local engine's row rule: a stop id ends the row (kept), then the
    budget, then (``loop`` when the request stops loops) a loop at a ``check_every`` boundary; "error" otherwise."""
    toks = list(out)
    if engine_finish == "stop" and isinstance(stop_reason, int) and stop_reason in req.stop_ids \
            and (not toks or toks[-1] != stop_reason):
        toks.append(stop_reason)
    rule = loop if req.stop_loops else None
    for n in range(1, len(toks) + 1):
        if toks[n - 1] in req.stop_ids:
            return toks[:n], "stop"
        if n >= req.max_new:
            return toks[:n], "length"
        if rule is not None and n % rule.check_every == 0 and is_looping(toks[:n], rule):
            return toks[:n], "length"
    return toks, "error"


def to_result(req: GenRequest, raw: Mapping[str, Any], tok: Any, loop: LoopConfig | None,
              served: Mapping[str, str] | None = None) -> GenResult:
    """The GenResult of one ``results.jsonl`` line (text decoded with the receiver tokenizer as the local engine)."""
    ids, finish = finish_tokens(raw["ids"], req, loop, engine_finish=str(raw.get("finish_reason")),
                                stop_reason=raw.get("stop_reason"))
    n = len(req.prompt_ids)
    err = None if finish != "error" else (f"vLLM ended after {len(raw['ids'])} of {req.max_new} tokens "
                                          f"({raw.get('finish_reason')}) without a stop id")
    prov = {**{str(k): str(v) for k, v in dict(raw.get("served") or {}).items()}, **dict(served or {})}
    return GenResult(row_id=req.row_id, ids=tuple(ids), text=tok.decode(ids, skip_special_tokens=False),
                     finish=finish, prompt_tokens=n, prompt_tokens_local=n, gen_tokens=len(ids), served=prov,
                     error=err, sampler=prov.get("sampler"))


class ReplayGenerator:
    """Ingest: hands the eval's sink each request's decoded row from ``results.jsonl`` (digest-checked); requests
    without one (and follow-up retries) stay pending for the next export."""

    backend = BackendId(kind="hf")

    def __init__(self, out: Path, tok: Any, loop: LoopConfig | None, served: Mapping[str, str] | None = None) -> None:
        self.out, self.tok, self.loop, self.served = Path(out), tok, loop, dict(served or {})
        self.ingested = 0
        self.pending: list[str] = []

    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], Iterable[GenRequest] | None], *,
            done: frozenset[str]) -> None:
        results = _read_jsonl(self.out / RESULTS)
        sent = _read_jsonl(self.out / REQUESTS)
        queue = [r for r in reqs if r.row_id not in done]
        while queue:
            r = queue.pop(0)
            raw = results.get(r.row_id)
            line = sent.get(r.row_id)
            if raw is None or line is None:
                self.pending.append(r.row_id)
                continue
            if raw.get("digest") != request_digest(r, int(line["n_ctx"])) or raw.get("digest") != line["digest"]:
                raise ValueError(f"{r.row_id}: decoded row was made for another request (digest "
                                 f"{raw.get('digest')} vs {request_digest(r, int(line['n_ctx']))}); re-export")
            self.ingested += 1
            queue.extend(sink(to_result(r, raw, self.tok, self.loop, self.served)) or ())
        log.info("vllm ingest: %d rows, %d pending", self.ingested, len(self.pending))

    def close(self) -> None:
        return None


# ------------------------------------------------------------------------------------------------- CLI
class Unloaded:
    """Stands in for a mapped arm's source / map at ingest: prefixes are named, never built."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"ingest builds no prefix (asked for .{name})")


BOUND = "bound.json"


def bind_dir(out: Path, stamp: Mapping[str, Any]) -> None:
    """Tie an exchange directory to one step and arm (map digest included): digests and cache file names carry the
    prompt and the arm label only, so a directory reused after a map refit would serve the old map's caches / rows."""
    path = Path(out) / BOUND
    want = json.loads(json.dumps(stamp, sort_keys=True, default=str))
    if path.exists():
        have = json.loads(path.read_text())
        if have != want:
            raise SystemExit(f"{out} belongs to {have}, not {want}: use a fresh --dir")
        return
    path.write_text(json.dumps(want, sort_keys=True, indent=1) + "\n")


def _body(pipeline: Path, step: str) -> Any:
    from kvt.pipeline.runner import planned

    p = planned(pipeline)
    node = p.node(step)
    if node is None:
        raise KeyError(f"{step}: no such step in {pipeline}")
    return p, node, node.body()


def _cache_bytes(d: Path) -> int:
    return sum(f.stat().st_size for f in (Path(d) / KV_DIR).glob("*.safetensors"))


def main(argv: Sequence[str] | None = None) -> int:
    from kvt.dist import tp
    from kvt.evals.run import EvalWork, Loaded, load_arm, run_works
    from kvt.models import registry
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import step_context
    from kvt.pipeline.steps import local_devices

    ap = argparse.ArgumentParser(prog="python -m kvt.gen.vllm_slots", description=__doc__)
    ap.add_argument("phase", choices=("export", "ingest"))
    ap.add_argument("--pipeline", type=Path, required=True)
    ap.add_argument("--step", action="append", required=True,
                    help="an eval / native step key of the pipeline (kvt run P --plan); repeat with --dir per step")
    ap.add_argument("--dir", type=Path, action="append", required=True,
                    help="exchange directory of the step (e.g. /dev/shm/kvt_vllm/<name>)")
    ap.add_argument("--max-gb", type=float, default=None, help="cache files per export round, over all the dirs")
    a = ap.parse_args(argv)
    if len(a.step) != len(a.dir):
        raise SystemExit(f"{len(a.step)} --step but {len(a.dir)} --dir")
    on_disk = {d: _cache_bytes(d) for d in a.dir}   # read once, before rank 0 writes anything (same on every rank)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    import faulthandler
    import signal

    from kvt.pipeline.tensor_parallel import join

    faulthandler.register(signal.SIGUSR1, all_threads=True)   # `kill -USR1 <rank>` prints stacks, as in `kvt step`
    join()   # under torchrun: TP ranks, as `kvt step` runs them
    tp.lockstep_check("vllm export inputs", (a.phase, a.step, sorted((str(d), b) for d, b in on_disk.items())))
    jobs, arm0, loaded = [], None, None
    for step, out in zip(a.step, a.dir, strict=True):
        p, node, body = _body(a.pipeline, step)
        arm = body.arm()
        if arm is None:
            raise RuntimeError(f"{step}: its map does not exist yet")
        if arm.backend.kind != "hf" or arm.kind not in ("mapped", "native"):
            raise SystemExit(f"{step}: arm {arm.label} ({arm.kind}, {arm.backend.kind}); vLLM rows go only into "
                             "local hf mapped / native keys of the vLLM-served model")
        if arm0 is not None and arm != arm0:
            raise SystemExit(f"{step}: arm {arm.label} differs from the first step's {arm0.label} (one arm per call)")
        arm0 = arm
        out.mkdir(parents=True, exist_ok=True)
        bind_dir(out, {"step": step, "arm": dataclasses.asdict(arm)})
        jobs.append((step, out, node, body, p))
    _, _, node, body, p = jobs[0]
    arm = arm0
    rules, speed = body.ctx.rules, step_context(node, p.ctx, Ledger(), log_fn=print).speed
    models = body.models()
    model = models[arm.model]
    tok = registry.load_tokenizer(model)
    stub = Unloaded() if arm.kind == "mapped" else None
    if a.phase == "export":
        if arm.kind == "mapped":   # source + receiver build the mapped prefixes (loaded once for every step)
            loaded = load_arm(body.spec, arm, body.pair, models=models, speed=speed, rules=rules,
                              devices=local_devices())
            if loaded.generator is not None:
                loaded.generator.close()
        else:                      # vLLM prefills the whole prompt: no model here
            loaded = Loaded(model=model, tok=tok)
    built = 0   # estimated bytes this call has built so far (identical on every rank)
    for step, out, _, body, _ in jobs:
        works = [EvalWork(body.spec, body.items, body.n, body.shard, body.n_shards,
                          ids=tuple(it.id for it in body.wanted()))]
        if a.phase == "export":
            budget = None if a.max_gb is None else int(a.max_gb * 2**30)   # over all the dirs
            gen = ExportGenerator(out, loaded.decoder, max_bytes=budget, write=tp.is_main)
            gen.spent = built + sum(b for d, b in on_disk.items() if d != out)
            loaded.generator = gen
            before = gen.spent
            run_works(works, arm, loaded, models=models, speed=speed, rules=rules)
            built += gen.spent - before
            print(json.dumps({"step": step, "exported": gen.exported, "deferred": gen.deferred}), flush=True)
        else:
            replay = ReplayGenerator(out, tok, rules.loop, served={"revision": str(model.revision)})
            ld = Loaded(model=model, tok=tok, source=stub, slot_map=stub, generator=replay)  # type: ignore[arg-type]
            run_works(works, arm, ld, models=models, speed=speed, rules=rules)
            print(json.dumps({"step": step, "ingested": replay.ingested, "pending": len(replay.pending)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
