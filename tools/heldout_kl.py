"""Stage-2 HELD-OUT KL of saved KVLingo (ridge_distill) mappers: the fit's own early-stop / best-checkpoint check.

The quantity is exactly the one a KVLingo fit logs as ``distill A->B: base (step -1) heldout KL=...`` /
``step N ... best heldout KL=...`` (kvt/distill.py, CLAUDE.md §3 "Stage-2 stopping"): mean over the learned stage's
held-out rows of the full-vocab forward KL(teacher native over the whole row || B on the mapped prefix) over each row's
supervised continuation (per-row mean over its tokens, then mean over rows). Same code as the fit, not a re-implementation:

* rows + teacher model: ``kvt.distill.prepare_distill_data`` (the fit's doc drawing, policy continuations from
  ``$KVT_POLICY_STORE``, thinking tails, split masks);
* objective: ``kvt.distill.build_objective`` + ``prefill_heldout_teachers`` (teacher memo) + ``heldout_kls`` -- the
  fit's TRAINING-OBJECTIVE path ``DocObjective.loss(pure_kl=True)``: source prefill -> map in fp32
  (``(x - x_mean) @ W + y_mean``, cast to the runtime dtype) -> B's continuation pass on the mapped prefix cache.
  NOT the eval path (``kvt.arm.bridge_cache``, bf16 map).
* the map: the mapper file's weights (``kvt.distill.saved_map_state``). A fitted file holds the low-rank adapter
  FOLDED (W = W0 + A @ B), while the fit's check computed ``x W0 + (x A) B``: identical maps, different fp32 rounding
  (exact for an ``adapter="full"`` fit and for an untrained base; tests/kvt/test_heldout_kl.py).

Several mappers whose run configs define the SAME held-out rows (e.g. a kv_nu contrast: ν 8 vs ν 16) are scored in
ONE process: one load of both models, one set of rows, one teacher pass (the memo, ``KVT_TEACHER_MEMO_GB``, default
24, holds the teachers between mappers; rows that do not fit are recomputed per mapper). A run config whose held-out
rows / supervised spans / KL settings differ from the first is refused.

    python tools/heldout_kl.py --prefill ministral-3B --decode mistral-128B \\
        --eval nu8=/root/m18/runconfigs/mistral_sup1k_L31500.json:mapper-k8-...-ridge_distill.safetensors \\
        --eval nu16=/root/m18/runconfigs/mistral_sup1k_nu16_L31500.json:mapper-k16-...-ridge_distill.safetensors
    python tools/heldout_kl.py --prefill A --decode B --run-config rc.json --mapper m1.safetensors [--mapper m2 ...]

A bare mapper file name is looked up under ``$KVT_MAPPER_ROOT/<A>-to-<B>/``. The receiver spans ``KVT_RECEIVER_GPUS``
(kvt/mistral3.py) exactly as in ``kvt learn``; the source and the map sit on ``--device``. Sanity check printed per
mapper: the fit's own logged best held-out KL (artifact metadata: ``distill_best_heldout_kl``, else the early-stop
curve at its best step) next to this tool's value -- close, not bitwise (fold rounding; other GPU / kernels).
Output: stdout + JSON (``--out``, default ``$KVT_RUN_ROOT/heldout_kl/<A>-to-<B>-<names>.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OBJECTIVE = ("fit held-out check: kvt.distill.heldout_kls -> DocObjective.loss(pure_kl=True); map applied in fp32 by "
             "the training objective ((x - x_mean) @ W + y_mean, W = the saved folded map), cast to the runtime dtype; "
             "full-vocab forward KL(teacher native || B on the mapped prefix) per row (mean over its supervised "
             "tokens), then mean over the held-out rows")


@dataclass
class Eval:
    """One mapper to score: its name, the learned-stage config that defines its held-out rows, and the artifact."""

    name: str
    cfg: Any                     # kvt.distill.DistillConfig of the run config
    spec: Any                    # the run config's CalibrationSpec (FineWeb doc drawing)
    artifact: Any                # TransferMapArtifact
    info: dict                   # provenance for the JSON (paths, run hash, slug, metadata excerpts)


# ------------------------------------------------------------------------------------------------ configs / mappers
def stage_of(rc: Any) -> tuple[Any, Any]:
    """(DistillConfig, CalibrationSpec) of a ridge_distill run config, exactly as `kvt learn --run-config` builds them;
    refuses learned stages whose held-out check this tool cannot reproduce from a mapper file alone."""
    if rc.method != "ridge_distill":
        raise SystemExit(f"heldout_kl: run config {rc.run_hash()} is method {rc.method!r}, not ridge_distill (KVLingo)")
    _attn, cfg = rc.stage_configs()
    if cfg is None:
        raise SystemExit(f"heldout_kl: run config {rc.run_hash()} has no learned stage (base only): no held-out rows")
    if cfg.data == "traces":
        raise SystemExit("heldout_kl: task stage 2 (data='traces') scores TraceKL, not this check")
    if cfg.teacher_topk is not None:
        raise SystemExit("heldout_kl: top-k teacher configs (smoke runs) are not supported (exact-KL fits only)")
    if "student" in (cfg.continuation_source, cfg.heldout_source):
        raise SystemExit("heldout_kl: student rollouts make the rows depend on the base map: not supported")
    if int(getattr(cfg, "decoder_lora_rank", 0) or 0):
        raise SystemExit("heldout_kl: decoder-LoRA fits need the LoRA as well as the map: not supported")
    return cfg, rc.calibration_spec()


def resolve_mapper(path: str, prefill: str, decode: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    root = os.environ.get("KVT_MAPPER_ROOT")
    if root and len(p.parts) == 1:
        q = Path(root) / f"{prefill}-to-{decode}" / p.name
        if q.exists():
            return q
    raise SystemExit(f"heldout_kl: mapper {path} not found (nor under $KVT_MAPPER_ROOT/{prefill}-to-{decode}/)")


def fit_logged(meta: dict) -> dict:
    """The fit's own held-out KLs recorded in the artifact metadata: best (and the base = step 0 of the early-stop
    curve). ``best_step`` is in the log's notation ("@ step N" = optimizer-step index; -1 = the base)."""
    out: dict[str, Any] = {"best_kl": None, "best_step": None, "base_kl": None, "source": None}
    if meta.get("distill_best_step") is not None:
        out["best_step"] = int(meta["distill_best_step"])
    curve = json.loads(meta["distill_es_curve"]) if meta.get("distill_es_curve") else None
    if curve is not None and "0" in curve:
        out["base_kl"] = float(curve["0"])
    if meta.get("distill_best_heldout_kl") is not None:
        out.update(best_kl=float(meta["distill_best_heldout_kl"]), source="metadata distill_best_heldout_kl")
    elif curve is not None and meta.get("distill_es_best_step") in curve:
        out.update(best_kl=float(curve[meta["distill_es_best_step"]]),
                   source=f"metadata distill_es_curve[{meta['distill_es_best_step']}] (steps done at the best check)")
    return out


def load_eval(name: str, rc_path: str, mapper: str, prefill: str, decode: str, *, sha: bool) -> Eval:
    from kvt.mapper import load_mapper_artifact
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(rc_path).read_text()))
    cfg, spec = stage_of(rc)
    path = resolve_mapper(mapper, prefill, decode)
    art = load_mapper_artifact(path, device="cpu")
    meta = dict(art.metadata)
    info: dict[str, Any] = {
        "run_config": str(rc_path), "run_hash": rc.run_hash(), "slug": rc.slug(), "kv_nu": rc.kv_nu,
        "mapper": str(path), "mapper_bytes": path.stat().st_size,
        "mapper_fit": meta.get("fit"), "mapper_stage": meta.get("stage"),
        "source_layers_per_target": sorted({len(lm.source_layers) for lm in art.layer_maps}),
        "fit_logged": fit_logged(meta),
    }
    if sha:
        from kvt.artifacts import sha256_file

        info["mapper_sha256"] = sha256_file(path)
    try:  # the run config's own mapper slot (a mismatch is allowed -- e.g. scoring a base map -- but flagged)
        from kvt import store

        slot = store.mapper_path(prefill, decode, k=rc.kv_nu, lam=rc.ridge_lambda, stride=spec.capture_stride,
                                 standardize=False, calib_key=store.slot_key(prefill, decode, spec),
                                 method="ridge_distill")
        info["run_config_slot"] = slot.name
        if slot.name != path.name:
            print(f"[heldout_kl] WARNING {name}: {path.name} is not run config {rc.run_hash()}'s mapper slot "
                  f"({slot.name})", flush=True)
    except Exception as e:  # noqa: BLE001  (e.g. a domain pool sidecar missing on this machine)
        info["run_config_slot"] = f"unresolved: {e!r}"
    return Eval(name=name, cfg=cfg, spec=spec, artifact=art, info=info)


# ------------------------------------------------------------------------------------------------ held-out identity
def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def heldout_identity(data: Any, cfg: Any) -> dict:
    """Everything that defines the held-out check's numbers apart from the map: the held-out rows' exact token ids,
    their supervised lengths and KL masks, the teacher, and the KL-shaping knobs. Two configs with equal identities
    score a map identically."""
    n_tr = data.n_train
    he = [list(map(int, d)) for d in data.heldout_docs]
    conts = [cfg.continuation_len] * len(he) if data.conts is None else [int(c) for c in data.conts[n_tr:]]
    masks = None
    if data.split_masks is not None:
        masks = [data.split_masks[n_tr + j].tolist() if (n_tr + j) in data.split_masks else None
                 for j in range(len(he))]
    return {
        "rows": len(he), "rows_sha": _digest(he), "conts": conts, "masks_sha": _digest(masks),
        "teacher": data.teacher_name, "continuation_len": cfg.continuation_len,
        "kl": {"cw_eps": cfg.cw_eps, "key_renorm": cfg.key_renorm, "pair_shuffle": cfg.pair_shuffle,
               "split_at_context": bool(getattr(cfg, "split_at_context", False))},
    }


def _rekey(d: dict, old_n: int, new_n: int) -> dict:
    return {k - old_n + new_n: v for k, v in d.items()}


# ------------------------------------------------------------------------------------------------ scoring
def _refuse_generation(*_a: Any, **_k: Any) -> Any:
    raise SystemExit("heldout_kl: the fit's policy continuations are not in $KVT_POLICY_STORE (the fit read them "
                     f"there; {os.environ.get('KVT_POLICY_STORE', '<unset>')}): this tool never samples them")


def no_policy_generation() -> Any:
    """Policy continuations come from the store the fit wrote/read; a store miss would SAMPLE them with the receiver
    (hours, and not the fit's rows if anything differs) -- refused instead."""
    from unittest import mock

    return mock.patch("kvt.reason.generate", _refuse_generation)


def score(prefill: str, decode: str, evals: list[Eval], *, device: str, dtype: str,
          models: tuple | None = None, log: Any = print) -> dict:
    """Held-out KL of every eval's map, sharing the models, the rows and the teacher memo. Returns the JSON record."""
    import torch

    from kvt.decode import empty_cuda, runtime_dtype
    from kvt.distill import (build_objective, distill_batches, heldout_kls, prepare_distill_data,
                             prefill_heldout_teachers, saved_map_state)

    if not evals:
        raise ValueError("score: no mappers")
    t0 = time.perf_counter()
    rt_dtype = runtime_dtype(dtype)
    train_dev = torch.device(device if torch.cuda.is_available() else "cpu")
    _train_batch, eval_batch = distill_batches()
    timings: dict[str, float] = {}
    datas, ident0 = [], None
    for ev in evals:  # rows per eval's run config (the first call loads the models the fit's way)
        t = time.perf_counter()
        with no_policy_generation():
            data = prepare_distill_data(prefill, decode, None, ev.cfg, ev.spec, device=device, dtype=dtype,
                                        models=models)
        if models is None:
            models = (data.source, data.target, data.tmodel)
            timings["load_models_and_rows_s"] = time.perf_counter() - t
        ident = heldout_identity(data, ev.cfg)
        if ident0 is None:
            ident0 = ident
        elif ident != ident0:
            diff = sorted(k for k in ident if ident[k] != ident0[k])
            raise SystemExit(f"heldout_kl: {ev.name}'s run config defines different held-out data than "
                             f"{evals[0].name}'s (differs in {diff}); score them in separate runs")
        datas.append(data)
    for m in (models[0].model, models[1].model):
        for p in m.parameters():
            p.requires_grad_(False)
    log(f"[heldout_kl] {prefill}->{decode}: {ident0['rows']} held-out rows (rows sha {ident0['rows_sha']}), "
        f"supervised tokens {sum(ident0['conts'])} ({min(ident0['conts'])}-{max(ident0['conts'])} per row), "
        f"teacher {ident0['teacher']}, eval batch {eval_batch}")

    shared: dict | None = None  # the first mapper's teacher memo + held-out source caches (map-independent), its n_train
    results = []
    for ev, data in zip(evals, datas):
        t = time.perf_counter()
        cfg0, coefs, means = saved_map_state(ev.artifact, ev.cfg, train_dev)
        obj = build_objective(prefill, decode, data, ev.artifact, cfg0, coefs=coefs, lora={}, means=means,
                              teacher=None, plc=None, train_dev=train_dev, rt_dtype=rt_dtype)
        if shared is None:
            prefill_heldout_teachers(obj, data, cfg0, None, None)
            timings["teacher_memo_s"] = time.perf_counter() - t
            log(f"[heldout_kl] teacher memo: {len(obj.teacher_memo)}/{ident0['rows']} held-out rows "
                f"({obj.teacher_memo_bytes / 2**30:.1f} GiB host, {obj.teacher_memo_gpu_bytes / 2**30:.1f} GiB device; "
                f"the rest recomputed per mapper)")
        else:  # the same rows (identity checked): reuse the teacher memo and the held-out source caches
            n_old = shared["n_train"]
            obj.teacher_memo = _rekey(shared["teacher_memo"], n_old, data.n_train)
            obj.src_cache = _rekey(shared["src_cache"], n_old, data.n_train)
            for k in ("teacher_memo_bytes", "teacher_memo_gpu_bytes", "src_cache_bytes"):
                setattr(obj, k, shared[k])
        t_kl = time.perf_counter()
        vals = heldout_kls(obj, data.all_docs, data.n_train, eval_batch)
        mean = sum(vals) / len(vals)  # (the fit's _heldout_kl: same sum order)
        dt = time.perf_counter() - t_kl
        fl = ev.info["fit_logged"]
        rec = {"name": ev.name, **ev.info, "heldout_kl": mean, "per_row_kl": vals, "kl_wall_s": round(dt, 1)}
        if fl["best_kl"] is not None:
            rec["minus_fit_logged_best"] = mean - fl["best_kl"]
        results.append(rec)
        ref = (f"fit logged best {fl['best_kl']:.4f} @ step {fl['best_step']} -> diff {mean - fl['best_kl']:+.5f}"
               if fl["best_kl"] is not None else "no fit-logged best KL in the metadata")
        log(f"[heldout_kl] {ev.name}: heldout KL={mean:.4f} (nu {ev.info['kv_nu']}, {len(vals)} rows, {dt:.0f} s); "
            f"{ref}" + (f"; fit base (step 0) {fl['base_kl']:.4f}" if fl["base_kl"] is not None else ""))
        if shared is None:
            shared = {"n_train": data.n_train, **{k: getattr(obj, k) for k in (
                "teacher_memo", "src_cache", "teacher_memo_bytes", "teacher_memo_gpu_bytes", "src_cache_bytes")}}
        del obj, coefs, means  # (the map's fp32 weights on the device: freed before the next mapper)
        empty_cuda()
    gpu = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu[f"cuda:{i}"] = {"name": torch.cuda.get_device_name(i),
                                "peak_alloc_gib": round(torch.cuda.max_memory_allocated(i) / 2**30, 2),
                                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(i) / 2**30, 2)}
    return {"prefill": prefill, "decode": decode, "objective": OBJECTIVE, "device": str(train_dev), "dtype": dtype,
            "receiver_gpus": os.environ.get("KVT_RECEIVER_GPUS", ""), "heldout": ident0, "evals": results,
            "timings_s": {k: round(v, 1) for k, v in timings.items()}, "wall_s": round(time.perf_counter() - t0, 1),
            "gpu": gpu}


# ------------------------------------------------------------------------------------------------ CLI
def parse_evals(a: argparse.Namespace) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for spec in a.eval or []:
        if "=" not in spec or ":" not in spec.split("=", 1)[1]:
            raise SystemExit(f"--eval {spec!r}: expected NAME=RUN_CONFIG_JSON:MAPPER")
        name, rest = spec.split("=", 1)
        rc, mapper = rest.split(":", 1)
        out.append((name, rc, mapper))
    if a.mapper:
        if not a.run_config:
            raise SystemExit("--mapper needs --run-config")
        out += [(Path(m).stem, a.run_config, m) for m in a.mapper]
    elif a.run_config:
        raise SystemExit("--run-config needs at least one --mapper")
    if not out:
        raise SystemExit("pass --run-config RC --mapper M [--mapper M ...] and/or --eval NAME=RC:MAPPER ...")
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate eval names {names}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", help="run config JSON defining the held-out rows of every --mapper")
    ap.add_argument("--mapper", action="append", help="mapper file (repeatable; scored on --run-config's rows)")
    ap.add_argument("--eval", action="append", help="NAME=RUN_CONFIG_JSON:MAPPER (repeatable; same held-out data)")
    ap.add_argument("--device", default="cuda:0", help="source model + map device (receiver: KVT_RECEIVER_GPUS)")
    ap.add_argument("--dtype", default="bfloat16", help="model dtype (kvt learn's default: bfloat16)")
    ap.add_argument("--no-sha", action="store_true", help="skip the mapper files' sha256 (provenance only)")
    ap.add_argument("--out", help="JSON output (default $KVT_RUN_ROOT/heldout_kl/<A>-to-<B>-<names>.json)")
    a = ap.parse_args(argv)
    specs = parse_evals(a)
    evals = [load_eval(n, rc, m, a.prefill, a.decode, sha=not a.no_sha) for n, rc, m in specs]
    rec = score(a.prefill, a.decode, evals, device=a.device, dtype=a.dtype)
    try:
        import subprocess

        rec["git_commit"] = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                                           capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        rec["git_commit"] = ""
    rec["argv"] = sys.argv if argv is None else ["tools/heldout_kl.py", *argv]
    out = Path(a.out) if a.out else (Path(os.environ.get("KVT_RUN_ROOT", ".")) / "heldout_kl"
                                     / f"{a.prefill}-to-{a.decode}-{'-'.join(n for n, _, _ in specs)}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print("\n" + "\n".join(f"{r['name']:>16s}  heldout KL {r['heldout_kl']:.4f}   (nu {r['kv_nu']}, {r['run_hash']}, "
                           f"fit-logged best {r['fit_logged']['best_kl']})" for r in rec["evals"]))
    print(f"[heldout_kl] wrote {out} ({rec['wall_s']:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
