"""Source-prefill gate (2 GPUs: the HF source on cuda:0, its vLLM capture server on the other), for real mapped
prefixes of eval steps: (a) per-layer map inputs (NRMSE, cosine) of the vLLM vs the HF capture at the positions the
capture holds, next to HF's own noise (another prefill chunk; embeddings re-rounded once in bf16) and, for slots vLLM
stores quantised, the quantiser's round trip; (b) the mapped receiver rows built from each; (c) with
``--receiver-server``, first-token top-k logprobs of the receiver injected with each; kvt_vllm/gates/README.md."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.config.schema import BackendId  # noqa: E402

JITTER = 2.0 ** -8
"""Relative input-embedding jitter of the HF noise run: one bf16 rounding (half an ulp), seeded."""


def nrmse_cos(x: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """(||x - ref|| / ||ref||, mean row cosine) in float32 on ``ref``'s device."""
    a, b = x.to(ref.device).float().reshape(-1, x.shape[-1]), ref.float().reshape(-1, ref.shape[-1])
    err = float((a - b).norm() / b.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=-1, eps=1e-30).mean())
    return err, cos


def compare(got: dict[str, list[Any]], ref: dict[str, list[Any]], names: list[str],
            cols: Any = None) -> dict[str, list[list[float]]]:
    """slot -> per layer [layer, nrmse, cosine] (layers without the slot skipped); ``cols(slot, layer, T)`` = the
    positions of [B, T, w] slots compared (None: all)."""
    out: dict[str, list[list[float]]] = {}
    for s in names:
        out[s] = []
        for i, (g, r) in enumerate(zip(got[s], ref[s], strict=True)):
            if g is None or r is None:
                continue
            at = None if cols is None else cols(s, i, int(r.shape[1]))
            if at is not None:
                g, r = g[:, at.to(g.device)], r[:, at.to(r.device)]
            out[s].append([i, *nrmse_cos(g, r)])
    return out


class Collect:
    """A Generator that only records each first-pass request's mapped prefix (nothing is generated)."""

    backend = BackendId(kind="hf")

    def __init__(self) -> None:
        self.reqs: dict[str, Any] = {}

    def run(self, reqs: Any, sink: Any, *, done: frozenset[str]) -> None:
        for r in reqs:
            if r.row_id.endswith("|first") and r.prefix is not None:
                self.reqs.setdefault(r.prefix.key, r)

    def close(self) -> None:
        return None


def pick(reqs: list[Any], k: int, lo: int, hi: int) -> list[Any]:
    """``k`` requests spread over prefix lengths in [lo, hi] (shortest, longest, quantiles between)."""
    ok = sorted((r for r in reqs if lo <= r.prefix.length <= hi), key=lambda r: r.prefix.length)
    if len(ok) <= k:
        return ok
    return [ok[round(j * (len(ok) - 1) / max(1, k - 1))] for j in range(k)]


@contextmanager
def jittered(model: Any, seed: int = 0) -> Iterator[None]:
    """``model``'s input embeddings re-rounded once in bf16 (x * (1 + u * JITTER), u uniform in [-1, 1], seeded)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    calls = []

    def hook(_m: Any, _args: Any, out: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        u = torch.rand(out.shape, generator=g).to(out.device) * 2 - 1
        return (out.float() * (1 + u * JITTER)).to(out.dtype)

    h = model.get_input_embeddings().register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()
    if not calls:
        raise RuntimeError("the jitter hook never ran: the source forward bypasses its input-embedding module")


def noise_of(*bases: dict[str, list[list[float]]]) -> dict[str, list[list[float]]]:
    """Per slot and layer the largest HF-vs-HF NRMSE of ``bases`` (cosine of the same)."""
    out: dict[str, list[list[float]]] = {}
    for s in bases[0]:
        out[s] = [max(rows, key=lambda r: r[1]) for rows in zip(*(b[s] for b in bases), strict=True)]
    return out


def verdict(a: dict[str, list[list[float]]], base: dict[str, list[list[float]]], ratio: float) -> list[str]:
    """Failures: a layer above ``ratio`` x HF's own noise there."""
    bad = []
    for s, rows in a.items():
        noise = {int(r[0]): r[1] for r in base[s]}
        for i, e, _c in rows:
            if e > ratio * noise[int(i)]:
                bad.append(f"{s} L{int(i)}: {e:.2e} vs HF-HF {noise[int(i)]:.2e}")
    return bad


def table(title: str, a: dict[str, list[list[float]]], base: dict[str, list[list[float]]]) -> None:
    print(f"\n{title}\n{'slot':<8}{'layer':>6}{'vllm nrmse':>13}{'vllm cos':>12}{'hf-hf nrmse':>13}{'ratio':>8}")
    for s, rows in a.items():
        noise = {int(r[0]): r for r in base[s]}
        for i, e, c in rows:
            n = noise[int(i)][1]
            print(f"{s:<8}{int(i):>6}{e:>13.3e}{c:>12.6f}{n:>13.3e}{e / n if n else math.inf:>8.2f}")


def topk_logprobs(http: Any, server: Any, req: Any, path: Path, n: int, k: int) -> dict[str, float]:
    """First-token top-``k`` logprobs of ``req``'s prompt on ``server`` with positions [0, n) injected from
    ``path``."""
    body = {"model": server.model, "prompt": list(req.prompt_ids), "max_tokens": 1, "temperature": 0.0, "n": 1,
            "logprobs": k, "kv_transfer_params": {"kvt_kv": str(path), "kvt_n_ctx": n, "kvt_row": f"gate/{path.stem}"}}
    r = http.post(f"{server.url}/v1/completions", json=body)
    r.raise_for_status()
    reply = r.json()
    fills = (reply.get("kv_transfer_params") or {}).get("kvt_fills") or []
    if not fills or any(f["injected"] != n or f["local"] != 0 for f in fills):
        raise RuntimeError(f"{req.row_id}: prefix not injected whole: {fills}")
    return dict(reply["choices"][0]["logprobs"]["top_logprobs"][0])


def logprob_diff(got: dict[str, float], ref: dict[str, float]) -> dict[str, float]:
    """top-1 agreement, mean / max |dlogprob| on ``ref``'s top-k (a token missing from ``got`` at its k-th value)."""
    floor = min(got.values())
    d = [abs(got.get(t, floor) - v) for t, v in ref.items()]
    return {"top1": float(max(got, key=got.get) == max(ref, key=ref.get)), "mean_abs": sum(d) / len(d),
            "max_abs": max(d), "overlap": len(set(got) & set(ref)) / len(ref)}


def main(argv: list[str] | None = None) -> int:
    from kvt import paths
    from kvt.config.load import load_vllm_servers
    from kvt.evals.arms import MAP_DTYPES
    from kvt.evals.run import EvalWork, Loaded, run_works
    from kvt.gen.vllm import connect, run_dir
    from kvt.gen.vllm_slots import _body
    from kvt.gen.vllm_source import VllmSource
    from kvt.maps import bridge, tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import step_context

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pipeline", type=Path, required=True)
    ap.add_argument("--step", action="append", required=True, help="a mapped eval step key (repeat)")
    ap.add_argument("--server", required=True, help="the source's capture server (configs/vllm.toml)")
    ap.add_argument("--per-step", type=int, default=2, help="documents per step, spread over lengths")
    ap.add_argument("--min-tokens", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=131072)
    ap.add_argument("--items", default="", help="item ids instead of the length spread (comma-separated)")
    ap.add_argument("--chunks", default="2048,1024", help="the two HF prefill chunk sizes (reference first)")
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--receiver-server", default="", help="a running receiver server: gate (c)")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    c_ref, c_alt = (int(x) for x in a.chunks.split(","))
    servers = load_vllm_servers()
    a.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"docs": [], "fail": []}
    sources: dict[str, Any] = {}
    for step in a.step:
        p, node, body = _body(a.pipeline, step)
        arm = body.arm()
        if arm is None or arm.kind != "mapped":
            raise SystemExit(f"{step}: needs a mapped arm with a fitted map")
        models, rules = body.models(), body.ctx.rules
        speed = step_context(node, p.ctx, Ledger(), log_fn=print).speed
        src_spec, rcv_spec = models[arm.source], models[arm.model]
        if arm.source not in sources:
            hf = registry.load(src_spec, Placement(("cuda:0",)), speed=speed)
            vs = VllmSource(servers[a.server], src_spec, device="cuda:0")
            vs.connect()
            sources[arm.source] = hf, vs
        hf, vs = sources[arm.source]
        receiver = registry.layout_only(rcv_spec, "cpu")
        slot_map = SlotMap.load(paths.hot(paths.map_file_rel(body.pair.name, arm.map_run_key)))
        if slot_map.digest() != arm.map_digest:
            raise SystemExit(f"{step}: map digest {slot_map.digest()} != arm digest {arm.map_digest}")
        vs.check_map(slot_map)
        kind = tokfeat.map_kind(slot_map)
        for s in (hf, vs):
            tokfeat.enable(s, kind)
        if kind is not None and not torch.equal(tokfeat.table(hf), tokfeat.table(vs)):
            raise SystemExit(f"{src_spec.name}: the checkpoint's embedding table differs from the HF adapter's")
        dt = MAP_DTYPES[arm.map_dtype]
        maps = {"hf": slot_map.to(lambda m, h=hf: h.layer_devices[m.inputs[0][0]], dt),
                "vllm": slot_map.to("cuda:0", dt)}
        col = Collect()
        loaded = Loaded(model=rcv_spec, tok=registry.load_tokenizer(rcv_spec), decoder=receiver, source=hf,
                        slot_map=maps["hf"], generator=col)   # type: ignore[arg-type]
        wanted = tuple(it.id for it in body.wanted())
        run_works([EvalWork(body.spec, body.items, body.n, ids=wanted)], arm, loaded, models=models, speed=speed,
                  rules=rules, root=lambda rel: a.out / "results" / rel)
        reqs = list(col.reqs.values())
        items = set(filter(None, a.items.split(",")))
        docs = [r for r in reqs if r.row_id.split("|")[0].split(":")[-1] in items] if items else \
            pick(reqs, a.per_step, a.min_tokens, a.max_tokens)
        for r in docs:
            head = r.prefix.head
            need = bridge.head_path(receiver, head) if head else None
            if need is not None and not need.is_file():
                raise SystemExit(f"{rcv_spec.name}: gate (b) needs the stored native head rows {need} (head "
                                 f"{list(head)}); compute them once with the real weights: "
                                 f"{bridge.HEADS_CMD.format(model=rcv_spec.name)}, then copy the file here")
        from kvt_vllm import arch

        reads = {m for lm in slot_map.layers for _l, m in lm.inputs}
        plugin = arch.for_model_type(vs.model_type)
        names = [s for s in vs.captured() if s in reads]
        quant = [s for s in names if s in getattr(plugin, "quantised", ())]
        for r in docs:
            n = r.prefix.length
            ids = torch.tensor([r.prefix.ids], dtype=torch.long, device="cuda:0")
            print(f"\n=== {step} {r.row_id}: {n} source tokens", flush=True)
            with torch.inference_mode():
                ref = hf.capture_slots(ids, chunk=c_ref)
                alt = hf.capture_slots(ids, chunk=c_alt)
                hc = compare(alt, ref, names, vs.kept)
                del alt
                with jittered(hf.model):
                    alt = hf.capture_slots(ids, chunk=c_ref)
                hj = compare(alt, ref, names, vs.kept)
                del alt
                hh = noise_of(hc, hj)
                vl = compare(vs.capture_slots(ids), ref, names, vs.kept)
                hq = compare({s: [None if x is None else plugin.round_trip(s, x) for x in ref[s]] for s in quant}, ref,
                             quant, vs.kept)
                del ref
                torch.cuda.empty_cache()
                rows, files = {}, {}
                for var, (src, chunk) in {"hf": (hf, c_ref), "hf_alt": (hf, c_alt), "hf_jit": (hf, c_ref),
                                          "vllm": (vs, c_ref)}.items():
                    with jittered(hf.model) if var == "hf_jit" else nullcontext():
                        cache = bridge.mapped_prefix(src, receiver, maps["vllm" if src is vs else "hf"],
                                                     torch.tensor([r.prefix.ids], dtype=torch.long), map_dtype=dt,
                                                     head=r.prefix.head, source_chunk=chunk)
                    rows[var] = receiver.cache_rows(cache, n)
                    del cache
                    if a.receiver_server:
                        files[var] = run_dir(servers[a.receiver_server]) / "kv" / f"gate-{var}.safetensors"
                        files[var].parent.mkdir(parents=True, exist_ok=True)
                        arch.for_kind(receiver.kind).save(files[var], rows[var], extra={"prefix": r.prefix.key})
                mapped = [s.name for s in receiver.cache.mapped_slots if s.name in rows["hf"]]   # masked states: none
                mc, mj = compare(rows["hf_alt"], rows["hf"], mapped), compare(rows["hf_jit"], rows["hf"], mapped)
                mh, mv = noise_of(mc, mj), compare(rows["vllm"], rows["hf"], mapped)
                rows.clear()
            doc = {"step": step, "row": r.row_id, "tokens": n, "inputs": {"vllm": vl, "hf_chunk": hc, "hf_jitter": hj,
                                                                         "quant_round_trip": hq},
                   "mapped": {"vllm": mv, "hf_chunk": mc, "hf_jitter": mj}, "quantised": quant}
            exact = {s: vl[s] for s in names if s not in quant}
            vq, fq = {s: vl[s] for s in quant}, noise_of({s: hh[s] for s in quant}, hq) if quant else {}
            table(f"(a) map inputs, vLLM vs HF chunk {c_ref} (HF-HF = max of chunk {c_alt}, jittered embeddings)",
                  exact, hh)
            if quant:
                table(f"(a') map inputs vLLM stores quantised ({', '.join(quant)}; FLAGGED), vs HF chunk {c_ref} "
                      "(floor = max of HF-HF and the quantiser's round trip of the HF rows)", vq, fq)
            table("(b) mapped receiver rows, from the vLLM capture vs the HF one", mv, mh)
            fails = [f"(a) {x}" for x in verdict(exact, hh, a.ratio)] + \
                [f"(a') quantised {x}" for x in verdict(vq, fq, a.ratio)] + \
                [f"(b) {x}" for x in verdict(mv, mh, a.ratio)]
            if a.receiver_server:
                import httpx

                srv = servers[a.receiver_server]
                with httpx.Client(timeout=httpx.Timeout(7200.0, connect=30.0)) as http:
                    connect(srv, http)
                    lp = {v: topk_logprobs(http, srv, r, f, n, a.topk) for v, f in files.items()}
                for f in files.values():
                    f.unlink(missing_ok=True)
                doc["logprobs"] = {v: logprob_diff(lp[v], lp["hf"]) for v in ("vllm", "hf_alt", "hf_jit")}
                print(f"(c) first-token top-{a.topk}: vLLM vs HF {doc['logprobs']['vllm']}; "
                      f"HF chunk {doc['logprobs']['hf_alt']}; HF jitter {doc['logprobs']['hf_jit']}")
            doc["fail"] = fails
            report["docs"].append(doc)
            report["fail"] += [f"{r.row_id} {x}" for x in fails]
            print(f"verdict {r.row_id}: {'PASS' if not fails else 'FAIL'}" + "".join(f"\n  {x}" for x in fails[:20]),
                  flush=True)
            (a.out / "source_gate.json").write_text(json.dumps(report, indent=1))
    if not report["docs"]:
        report["fail"].append("no document in the length range / --items")
    print(f"\nsource gate: {len(report['docs'])} documents, {'PASS' if not report['fail'] else 'FAIL'} "
          f"({len(report['fail'])} layer failures) -> {a.out / 'source_gate.json'}")
    for s in sources.values():
        s[1].close()
    return 0 if not report["fail"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
