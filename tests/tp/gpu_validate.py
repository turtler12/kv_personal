"""GPU validation of the GQA tensor-parallel stack (``docs/TP.md``; results in ``docs/TP_VALIDATION.md``). Not a
pytest module: a script run on a GPU pod, one process per GPU under ``torchrun`` (or plain ``python`` for TP1).

``run``: load one GQA model (``--model``, a ``configs/models`` name) head-sharded over the group (TP1 = the plain
one-device placement, today's path) and measure, rank 0 writing ``<out>/tp<N>.pt`` and printing JSON:

* the last-token logits (fp32 copy of the bf16 logits) of :data:`PROMPTS` (8 fixed texts, one forward each);
* greedy continuations of the same prompts through the engine (``kvt.engine.padded.PaddedEngine``, CUDA graphs per
  ``--graphs``, ``--greedy`` tokens, stop ids off), and the kernel verdicts (``kvt.models.kernels.report``: a CUDA
  graph FALLBACK under TP shows there);
* the decode throughput of ``--rows`` rows of ``--prompt-len`` random-token prompts decoded ``--new`` tokens each
  (greedy, stop ids off: every row runs its full budget), timed after one untimed warm-up call, with graphs as
  ``--graphs`` and, with ``--eager-too``, eager.

``compare``: per prompt, KL(TP1 || TPN) of the last-token distributions and the greedy agreement length (tokens
before the first difference), for every ``tp<N>.pt`` in ``<out>`` against ``tp1.pt``.

Usage (pod, under the GPU lock)::

    .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/tp/gpu_validate.py run \\
        --model qwen3-8b --out /root/kvt-test/tp-val/q8
    .venv/bin/python tests/tp/gpu_validate.py compare --out /root/kvt-test/tp-val/q8
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

PROMPTS = (
    "The history of the Roman Empire spans several centuries, beginning with",
    "def quicksort(xs):\n    \"\"\"Sort a list of integers.\"\"\"\n",
    "Question: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nAnswer:",
    "Photosynthesis is the process by which plants convert light energy into",
    "Translate to French: 'The weather is lovely today and we are going to the beach.'\nFrench:",
    "List three prime numbers greater than 100:",
    "In 1905, Albert Einstein published four papers that",
    "The key differences between TCP and UDP are",
)


def _load(model: str, dtype: str = "bfloat16", layer_split: bool = False):  # noqa: ANN202
    """The adapter of ``model`` on this rank: head-sharded under TP, the plain one-device placement at TP1 (or, with
    ``layer_split``, today's byte-balanced layer split over every visible GPU); ``dtype`` other than bf16 (an fp32
    reference) loads through ``load_text_model`` + ``GqaAdapter.from_model``."""
    from kvt.config.load import load_models
    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.models import registry
    from kvt.models.base import Placement

    spec = load_models()[model]
    place = tp_placement() if tp.world > 1 else Placement(devices=(str(tp.device()),))
    if layer_split and tp.world == 1:
        place = Placement(devices=tuple(f"cuda:{i}" for i in range(torch.cuda.device_count())))
    if dtype == "bfloat16":
        return spec, registry.load(spec, place, speed=SpeedConfig())
    from kvt.models.gqa import GqaAdapter, load_text_model

    model, dmap = load_text_model(spec, place, dtype=getattr(torch, dtype))
    return spec, GqaAdapter.from_model(spec, model, dmap, place)


def _requests(ids: list[list[int]], max_new: int, prefix: str):  # noqa: ANN202
    from kvt.gen.base import GenRequest

    return [GenRequest(row_id=f"{prefix}{i}", prompt_ids=tuple(p), messages=None, thinking=False, max_new=max_new,
                       sampling=None, seed=i, stop_ids=frozenset()) for i, p in enumerate(ids)]


def _engine_run(a, reqs, graphs: bool | str) -> tuple[dict[str, list[int]], float, dict]:  # noqa: ANN001
    from kvt.config.load import load_globals
    from kvt.engine.padded import PaddedEngine

    out: dict[str, list[int]] = {}
    eng = PaddedEngine(a, loop=load_globals().loop, slots="auto", cuda_graphs=graphs)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    eng.generate(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0, dict(eng.stats)


def run(args: argparse.Namespace) -> None:
    from kvt.dist import tp
    from kvt.models import kernels
    from kvt.pipeline.tensor_parallel import join

    join()
    logging.basicConfig(level=logging.INFO if tp.is_main else logging.ERROR,
                        format=f"%(asctime)s r{tp.rank} %(name)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    spec, a = _load(args.model, args.dtype, args.layer_split)
    torch.cuda.synchronize()
    res: dict[str, object] = {"model": args.model, "tp": tp.world, "gpu": torch.cuda.get_device_name(0),
                              "layer_split_gpus": torch.cuda.device_count() if args.layer_split else None,
                              "load_s": round(time.perf_counter() - t0, 1),
                              "mem_gib_after_load": round(torch.cuda.memory_allocated() / 2**30, 2)}
    prompt_ids = [list(a.tok(p).input_ids) for p in PROMPTS]
    logits = []
    with torch.inference_mode():
        for ids in prompt_ids:
            t = torch.tensor(ids)
            out = a.forward(t[None], a.new_cache(), position_ids=torch.arange(len(ids)))
            logits.append(out.logits[0, -1].float().cpu())
    from kvt.stats.capture import doc_slots

    g0 = torch.Generator().manual_seed(1)
    cap_ids = torch.randint(1000, min(len(a.tok), 100_000), (1, args.capture_len), generator=g0)
    slots = doc_slots(a, cap_ids, stride=1)   # stage-1 capture, gathered to the whole receiver's heads under TP
    slots = {k: [None if t is None else t[0].to("cpu", torch.bfloat16) for t in v] for k, v in slots.items()}
    if args.logits_only:
        if tp.is_main:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            torch.save({"logits": torch.stack(logits), "slots": slots, "res": res},
                       Path(args.out) / f"tp{tp.world}-{args.dtype}.pt")
            print("RESULT " + json.dumps(res, default=str), flush=True)
        tp.shutdown()
        return
    greedy, _, gstats = _engine_run(a, _requests(prompt_ids, args.greedy, "g"), args.graphs)
    res["greedy_stats"] = gstats
    g = torch.Generator().manual_seed(0)
    hi = min(len(a.tok), 100_000)
    rows = [torch.randint(1000, hi, (args.prompt_len,), generator=g).tolist() for _ in range(args.rows)]
    modes = [("graphs", args.graphs)] + ([("eager", False)] if args.eager_too else [])
    for name, mode in modes:
        _engine_run(a, _requests(rows, args.new, "w"), mode)   # warm-up (kernel checks, allocator, compile)
        torch.cuda.reset_peak_memory_stats()
        got, wall, stats = _engine_run(a, _requests(rows, args.new, "d"), mode)
        toks = sum(len(v) for v in got.values())
        res[f"decode_{name}"] = {"rows": args.rows, "prompt_len": args.prompt_len, "new": args.new, "tokens": toks,
                                 "s": round(wall, 2), "tok_per_s": round(toks / wall, 1), "stats": stats,
                                 "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    res["kernels"] = kernels.report()
    if tp.is_main:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"logits": torch.stack(logits), "greedy": [greedy[f"g{i}"] for i in range(len(PROMPTS))],
                    "slots": slots, "res": res}, out_dir / (f"tp{tp.world}.pt" if not args.layer_split else
                                                            f"tp1-layersplit{torch.cuda.device_count()}.pt"))
        print("RESULT " + json.dumps(res, default=str), flush=True)
    tp.shutdown()


def compare(args: argparse.Namespace) -> None:
    out = Path(args.out)
    ref = torch.load(out / args.ref)
    lp1 = ref["logits"].log_softmax(-1)
    def slot_err(a: dict, b: dict) -> dict[str, list[float]]:
        """Per slot: [mean, max] over layers of the relative Frobenius error of ``a``'s captured slots vs ``b``'s."""
        got = {}
        for k in b:
            errs = [float((x.float() - y.float()).norm() / y.float().norm()) for x, y in zip(a[k], b[k], strict=True)
                    if y is not None]
            got[k] = [sum(errs) / len(errs), max(errs)]
        return got

    ref32 = sorted(out.glob("tp*-float32.pt"))
    if ref32:   # bf16 noise scale: KL(fp32 TP1 || each), and fp32 TPN vs fp32 TP1 (pure sharding error)
        r32 = torch.load(out / "tp1-float32.pt")
        lp32, ref32_slots = r32["logits"].log_softmax(-1), r32.get("slots")
        for path in sorted(out.glob("tp*.pt")):
            lpx = torch.load(path)["logits"].log_softmax(-1)
            kl = (lp32.exp() * (lp32 - lpx)).sum(-1)
            got = torch.load(path)
            print(json.dumps({"vs_fp32_tp1": path.stem, "kl_mean": kl.mean().item(), "kl_max": kl.max().item(),
                              "top1_agree": (lp32.argmax(-1) == lpx.argmax(-1)).float().mean().item(),
                              "slot_rel_err": slot_err(got["slots"], ref32_slots) if "slots" in got else None}))
    for path in sorted(p for p in out.glob("tp*.pt") if "float" not in p.stem):
        got = torch.load(path)
        lpn = got["logits"].log_softmax(-1)
        kl = (lp1.exp() * (lp1 - lpn)).sum(-1)
        agree = []
        for a, b in zip(ref["greedy"], got["greedy"], strict=True):
            n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
            agree.append(n)
        top1 = (lp1.argmax(-1) == lpn.argmax(-1)).float().mean().item()
        r = got["res"]
        print(json.dumps({"file": path.name, "tp": r["tp"], "kl_mean": kl.mean().item(), "kl_max": kl.max().item(),
                          "kl": [round(x, 7) for x in kl.tolist()], "top1_agree": top1, "greedy_agree": agree,
                          "greedy_len": [len(x) for x in got["greedy"]],
                          "max_abs_logit_diff": (got["logits"] - ref["logits"]).abs().max().item(),
                          "slot_rel_err": slot_err(got["slots"], ref["slots"]) if "slots" in got else None,
                          "load_s": r["load_s"], "mem_gib": r["mem_gib_after_load"],
                          **{k: {kk: v[kk] for kk in ("tok_per_s", "s", "peak_gib")} | {"graphs": v["stats"]["graphs"]}
                             for k, v in r.items() if k.startswith("decode_")},
                          "fallbacks": {k: v for k, v in r["kernels"].items() if v is not None}}))


def _rows(path: Path, scores: Path | None) -> dict[str, dict]:
    """The FINAL row of every item of a result file by item id (its retry when it has one, else its first pass),
    ``correct`` taken from ``scores`` (a generate eval's score file) by (id, pass, text sha), as the scorer keys it:
    a score file may also hold rows of other passes of the same result key (e.g. a full pass's shards)."""
    from kvt.scoring.common import text_sha

    rows: dict[str, dict] = {}
    for line in path.read_text().splitlines()[1:]:
        r = json.loads(line)
        if r.get("pass", "first") != "first" or r["id"] not in rows:
            rows[r["id"]] = r
    if scores is not None:
        got = {}
        for line in scores.read_text().splitlines()[1:]:
            sc = json.loads(line)
            got[(sc["id"], sc.get("pass", "first"), sc["text_sha"])] = sc["correct"]
        for r in rows.values():
            r["correct"] = got[(r["id"], r.get("pass", "first"), text_sha(r.get("text") or ""))]
    return rows


def evalcmp(args: argparse.Namespace) -> None:
    """Paired accuracy difference (new - ref) of one eval arm, 95% bootstrap CI over whole documents (2000 draws),
    plus prediction / text agreement and, for choice evals, the largest option-mass difference."""
    import random

    ref = _rows(Path(args.ref), Path(args.ref_scores) if args.ref_scores else None)
    new = _rows(Path(args.new), Path(args.new_scores) if args.new_scores else None)
    ids = sorted(set(ref) & set(new))
    docs: dict[str, list[float]] = {}
    for i in ids:
        docs.setdefault(ref[i]["doc"], []).append(float(bool(new[i]["correct"])) - float(bool(ref[i]["correct"])))
    keys = sorted(docs)
    rng = random.Random(0)
    draws = []
    for _ in range(2000):
        pick = [docs[keys[rng.randrange(len(keys))]] for _ in keys]
        draws.append(sum(map(sum, pick)) / sum(map(len, pick)))
    draws.sort()
    acc = {k: sum(bool(d[i]["correct"]) for i in ids) / len(ids) for k, d in (("ref", ref), ("new", new))}
    masses = [abs((new[i].get("option_mass") or 0) - (ref[i].get("option_mass") or 0)) for i in ids]
    print(json.dumps({"label": args.label, "items": len(ids), "only_ref": len(set(ref) - set(new)),
                      "only_new": len(set(new) - set(ref)), "acc_ref": acc["ref"], "acc_new": acc["new"],
                      "diff": acc["new"] - acc["ref"], "ci95": [draws[50], draws[1949]],
                      "pred_agree": sum(ref[i]["pred"] == new[i]["pred"] for i in ids) / len(ids),
                      "text_equal": sum(ref[i].get("text") == new[i].get("text") for i in ids) / len(ids),
                      "max_option_mass_diff": max(masses) if masses else None}))


def stage2(args: argparse.Namespace) -> None:
    """``kvt perf --stage stage2`` (``kvt.perf.Perf.stage2``: synthetic examples, the pair's recipe, ``--steps``
    optimizer steps, from ``--base-map`` (a stored map) when given, else from kvt.perf's synthetic stage 1) with the
    training record kept: rank 0 prints the timing JSON and the record's losses / held-out KL history (``RESULT``
    line). Under ``torchrun`` the receiver is head-sharded (``kvt.perf``)."""
    from kvt import perf as kperf
    from kvt.config.load import load_pair
    from kvt.dist import tp
    from kvt.methods import base as mbase
    from kvt.pipeline.tensor_parallel import join

    join()
    logging.basicConfig(level=logging.INFO if tp.is_main else logging.ERROR,
                        format=f"%(asctime)s r{tp.rank} %(name)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    real = mbase.stage2_plugin
    recs: list[object] = []

    def keep(kind: str):  # noqa: ANN202
        cls = real(kind)

        class Kept(cls):   # type: ignore[valid-type, misc]
            def train(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                out = super().train(*a, **k)
                recs.append(out[1])
                return out

        return Kept

    mbase.stage2_plugin = keep   # type: ignore[assignment]
    p = load_pair(args.pair, maps=(args.map,))
    pf = kperf.Perf(p, args.map, args.n, None, log=print if tp.is_main else lambda s: None)
    if args.recompute != "auto":
        from dataclasses import replace

        pf.speed = replace(pf.speed, recompute=args.recompute == "on")
    if args.base_map:   # stage 2 from a trained map (a meaningful held-out KL) instead of a synthetic stage 1
        from kvt.maps.artifact import SlotMap

        pf.base = SlotMap.load(Path(args.base_map))
    if args.whole_tgt_cache:   # local workaround (TP_VALIDATION.md bug 1): kvt.perf hands stage 1 the LOCAL CacheSpec
        from kvt.stats.gather import full_cache

        s1ctx = mbase.Stage1Context

        def whole(**kw):  # noqa: ANN003, ANN202
            return s1ctx(**{**kw, "tgt_cache": full_cache(pf.tgt)})

        mbase.Stage1Context = whole   # type: ignore[assignment, misc]
    t = pf.stage2(max(args.n, 2 * pf.method.stage2.optim.eff_batch), args.steps)   # type: ignore[union-attr]
    if tp.is_main:
        print("RESULT " + json.dumps({"tp": tp.world, "load_s": pf.load_s, "stage2": t, "record": recs[-1] if recs
                                      else None}, default=str), flush=True)
    tp.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--greedy", type=int, default=64)
    r.add_argument("--rows", type=int, default=32)
    r.add_argument("--prompt-len", type=int, default=512)
    r.add_argument("--new", type=int, default=256)
    r.add_argument("--graphs", default="auto", type=lambda s: {"true": True, "false": False}.get(s, s))
    r.add_argument("--eager-too", action="store_true")
    r.add_argument("--dtype", default="bfloat16", help="model dtype (non-bf16: --logits-only, file tp<N>-<dtype>.pt)")
    r.add_argument("--logits-only", action="store_true", help="only the logits and the capture (no engine)")
    r.add_argument("--capture-len", type=int, default=1024, help="tokens of the stage-1 capture check")
    r.add_argument("--layer-split", action="store_true", help="TP1 = the layer split over every visible GPU")
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("--ref", default="tp1.pt", help="the reference file in --out (e.g. tp1-layersplit4.pt)")
    e = sub.add_parser("evalcmp")
    e.add_argument("--label", default="")
    e.add_argument("--ref", required=True)
    e.add_argument("--new", required=True)
    e.add_argument("--ref-scores")
    e.add_argument("--new-scores")
    s2 = sub.add_parser("stage2")
    s2.add_argument("--pair", required=True)
    s2.add_argument("--map", required=True)
    s2.add_argument("--n", type=int, default=8)
    s2.add_argument("--steps", type=int, default=20)
    s2.add_argument("--seed", type=int, default=0)
    s2.add_argument("--recompute", choices=("auto", "on", "off"), default="auto", help="SpeedConfig.recompute")
    s2.add_argument("--base-map", help="map.safetensors to train stage 2 from (default: kvt.perf's synthetic stage 1)")
    s2.add_argument("--whole-tgt-cache", action="store_true",
                    help="workaround: give kvt.perf's stage-1 context the whole receiver's CacheSpec (a no-op at TP1)")
    args = ap.parse_args()
    {"run": run, "compare": compare, "evalcmp": evalcmp, "stage2": stage2}[args.cmd](args)


if __name__ == "__main__":
    main()
