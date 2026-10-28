"""Training-rows gate: a vLLM server's strided rows of a few stage-1 docs vs the HF ``to_slots`` at the same positions
(per slot and layer, NRMSE), and its final hidden states of a few stage-2 examples vs HF's (per-token KL through the
HF output head), each next to HF's own noise (another prefill chunk; embeddings re-rounded once in bf16). ``--phase hf``
stores the HF side, ``--phase vllm`` compares (a server owning every GPU); ``all`` runs both; README.md here."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm.gates.source_gate import compare, jittered, noise_of, table, verdict  # noqa: E402

HEAD_KEYS = ("lm_head.weight", "head.weight")
"""Checkpoint keys of the output embedding: transformers' name, then DeepSeek's own."""


def hf_hidden(model: Any, ids: list[int], start: int, chunk: int) -> torch.Tensor:
    """HF final hidden states (the output head's input) [len(ids) - start, d] of one prefill at ``chunk``."""
    from kvt.train.batching import output_head

    fed: list[torch.Tensor] = []
    h = output_head(model).register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
    try:
        with torch.inference_mode():
            model.prefill(torch.tensor([ids], device=model.input_device), logits_to_keep=len(ids) - start,
                          chunk=chunk)
    finally:
        h.remove()
    return torch.cat([f[0] for f in fed])[-(len(ids) - start):].cpu()


def kl_rows(head: torch.Tensor, p: torch.Tensor, q: torch.Tensor, rows: int = 256) -> torch.Tensor:
    """Per-token KL(softmax(p W^T) || softmax(q W^T)) [n] in float32 (``head`` W [V, d] on its device)."""
    out = []
    for a in range(0, int(p.shape[0]), rows):
        lp = torch.log_softmax(p[a:a + rows].to(head.device).float() @ head.float().T, -1)
        lq = torch.log_softmax(q[a:a + rows].to(head.device).float() @ head.float().T, -1)
        out.append((lp.exp() * (lp - lq)).sum(-1).cpu())
    return torch.cat(out) if out else torch.zeros(0)


def head_weight(spec: Any, device: str) -> torch.Tensor:
    """The output embedding [V, d] from ``spec``'s checkpoint."""
    from kvt.gen.vllm_source import checkpoint_tensor

    for k in HEAD_KEYS:
        try:
            return checkpoint_tensor(spec, k, device)
        except KeyError:
            continue
    raise KeyError(f"{spec.name}: none of {HEAD_KEYS} in its checkpoint")


def inputs(a: argparse.Namespace) -> tuple[Any, Any, list[list[int]], list[tuple[list[int], int]], int]:
    """(fit inputs, model spec, doc token ids, (example ids, start), stride) of the gate."""
    from kvt.fit import config_context, fit_inputs, stage2_data

    fi = fit_inputs(config_context((a.pair,), (a.map,)), a.pair, a.map)
    spec = fi.src if a.model == "source" else fi.tgt
    stride = int(fi.method.stage1.docs.stride)
    docs = [list(d.ids)[:a.max_tokens] for d in fi.docs.train[:a.docs]]
    exs: list[tuple[list[int], int]] = []
    if a.teacher:
        if a.examples_from == "docs":
            exs = [(d, max(1, len(d) - a.cont)) for d in docs[:a.examples]]
        else:
            data = stage2_data(fi)
            for e in (*data.heldout, *data.train):
                ids = [*e.prefix, *e.cont]
                if len(ids) <= a.max_tokens and len(exs) < a.examples:
                    exs.append((ids, len(e.prefix)))
    return fi, spec, docs, exs, stride


def phase_hf(a: argparse.Namespace, out: Path) -> Any:
    """The HF side: reference rows / hidden states and HF's own noise per doc / example -> ``out/hf.pt``; returns the
    loaded model."""
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt_vllm import arch

    fi, spec, docs, exs, stride = inputs(a)
    c_ref, c_alt = (int(x) for x in a.chunks.split(","))
    hf = registry.load(spec, Placement(tuple(a.devices.split(","))), speed=SpeedConfig().over(fi.pair.speed))
    plugin = arch.for_kind(hf.kind)
    names = [s for s in hf.cache.slot_names if s in set(plugin.step_slots) | set(plugin.block_slots)]
    quant = [s for s in names if s in getattr(plugin, "quantised", ())]
    rec: dict[str, Any] = {"model": spec.name, "stride": stride, "names": names, "quant": quant, "docs": [],
                           "examples": []}
    for ids in docs:
        t = torch.tensor([ids], device=hf.input_device)
        with torch.inference_mode():
            ref = hf.capture_slots(t, stride=stride, chunk=c_ref)
            hc = compare(hf.capture_slots(t, stride=stride, chunk=c_alt), ref, names)
            with jittered(hf.model):
                hj = compare(hf.capture_slots(t, stride=stride, chunk=c_ref), ref, names)
            hq = compare({s: [None if x is None else plugin.round_trip(s, x) for x in ref[s]] for s in quant}, ref,
                         quant)
        rec["docs"].append({"ids": ids, "ref": {s: [None if x is None else x.cpu() for x in ref[s]] for s in names},
                            "hf_chunk": hc, "hf_jitter": hj, "quant_round_trip": hq})
        print(f"hf rows: doc of {len(ids)} tokens, {len(range(0, len(ids), stride))} positions", flush=True)
    w = (head_weight(spec, str(hf.input_device)) if a.head_from == "checkpoint" else _module_head(hf)) if exs else None
    for ids, start in exs:
        ref = hf_hidden(hf, ids, start, c_ref)
        alt = hf_hidden(hf, ids, start, c_alt)
        with jittered(hf.model):
            jit = hf_hidden(hf, ids, start, c_ref)
        rec["examples"].append({"ids": ids, "start": start, "ref": ref, "kl_chunk": kl_rows(w, ref, alt),
                                "kl_jitter": kl_rows(w, ref, jit)})
        print(f"hf teacher: example of {len(ids)} tokens, {len(ids) - start} rows", flush=True)
    torch.save(rec, out / "hf.pt")
    return hf


def _module_head(hf: Any) -> torch.Tensor:
    from kvt.train.batching import output_head

    return output_head(hf).weight.detach()


def phase_vllm(a: argparse.Namespace, out: Path, hf: Any = None) -> int:
    """The vLLM side against ``out/hf.pt``: tables, verdicts -> ``out/train_gate.json``; non-zero on a failure."""
    from kvt.config.load import load_vllm_servers
    from kvt.gen.vllm_source import VllmSource, VllmTeacher

    rec = torch.load(out / "hf.pt", weights_only=False)
    _fi, spec, _docs, _exs, _stride = inputs(a)
    if spec.name != rec["model"]:
        raise SystemExit(f"{out / 'hf.pt'} holds {rec['model']}, the gate asks {spec.name}")
    srv = load_vllm_servers()[a.server]
    names, quant, stride = rec["names"], rec["quant"], rec["stride"]
    report: dict[str, Any] = {"model": spec.name, "server": a.server, "stride": stride, "docs": [], "examples": [],
                              "fail": []}
    if rec["docs"]:
        src = VllmSource(srv, spec)
        src.connect()
        for d in rec["docs"]:
            ids, ref = d["ids"], d["ref"]
            got = src.capture_stride(ids, torch.arange(0, len(ids), stride), slots=tuple(names))
            vl = compare(got, ref, names)
            hh = noise_of(d["hf_chunk"], d["hf_jitter"])
            exact = {s: vl[s] for s in names if s not in quant}
            vq, fq = {s: vl[s] for s in quant}, noise_of({s: hh[s] for s in quant}, d["quant_round_trip"])
            table(f"stride rows, doc of {len(ids)} tokens: vLLM vs HF (HF-HF = max of chunk, jittered embeddings)",
                  exact, hh)
            if quant:
                table(f"stride rows vLLM stores quantised ({', '.join(quant)}; FLAGGED; floor = max of HF-HF and the "
                      "quantiser's round trip)", vq, fq)
            fails = [f"rows {x}" for x in verdict(exact, hh, a.ratio)] + \
                [f"rows quantised {x}" for x in verdict(vq, fq, a.ratio)]
            report["docs"].append({"tokens": len(ids), "vllm": vl, "hf_chunk": d["hf_chunk"],
                                   "hf_jitter": d["hf_jitter"], "quant_round_trip": d["quant_round_trip"],
                                   "fail": fails})
            report["fail"] += [f"doc {len(report['docs']) - 1} {x}" for x in fails]
        src.close()
    if rec["examples"]:
        head = _module_head(hf) if hf is not None and a.head_from == "module" else head_weight(spec, a.head_device)
        t = VllmTeacher(srv, spec)
        t.connect()
        print(f"\nteacher KL(HF || x) per token, through the HF output head\n{'example':<9}{'rows':>6}"
              f"{'vllm mean':>12}{'vllm max':>11}{'hf-hf mean':>12}{'ratio':>8}{'hidden nrmse':>14}")
        for k, e in enumerate(rec["examples"]):
            got = t.hidden(e["ids"], e["start"])
            kl = kl_rows(head, e["ref"], got)
            noise = max(float(e["kl_chunk"].mean()), float(e["kl_jitter"].mean()))
            v = float(kl.mean())
            err = float((got.float() - e["ref"].float()).norm() / e["ref"].float().norm().clamp_min(1e-30))
            print(f"{k:<9}{len(kl):>6}{v:>12.3e}{float(kl.max()):>11.3e}{noise:>12.3e}"
                  f"{v / noise if noise else float('inf'):>8.2f}{err:>14.3e}")
            fail = v > a.ratio * noise
            report["examples"].append({"rows": len(kl), "kl_vllm_mean": v, "kl_vllm_max": float(kl.max()),
                                       "kl_hf_chunk_mean": float(e["kl_chunk"].mean()),
                                       "kl_hf_jitter_mean": float(e["kl_jitter"].mean()), "hidden_nrmse": err,
                                       "fail": fail})
            if fail:
                report["fail"].append(f"teacher example {k}: KL {v:.3e} > {a.ratio} x HF-HF {noise:.3e}")
        t.close()
    (out / "train_gate.json").write_text(json.dumps(report, indent=1))
    print(f"\ntrain gate {spec.name} on {a.server}: {len(report['docs'])} docs, {len(report['examples'])} examples, "
          f"{'PASS' if not report['fail'] else 'FAIL'}" + "".join(f"\n  {x}" for x in report["fail"][:30]))
    return 0 if not report["fail"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", required=True, help="e.g. deepseek-v4-flash__deepseek-v4-pro")
    ap.add_argument("--map", required=True, help="the map recipe whose stage-1 docs / stride / stage-2 data are used")
    ap.add_argument("--model", choices=("source", "receiver"), required=True, help="the pair model the server serves")
    ap.add_argument("--server", required=True, help="its vLLM server (configs/vllm.toml)")
    ap.add_argument("--phase", choices=("all", "hf", "vllm"), default="all")
    ap.add_argument("--devices", default="cuda:0", help="HF placement (comma-separated)")
    ap.add_argument("--docs", type=int, default=2)
    ap.add_argument("--examples", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=32768, help="docs cut to this; longer examples skipped")
    ap.add_argument("--no-teacher", dest="teacher", action="store_false")
    ap.add_argument("--examples-from", choices=("stage2", "docs"), default="stage2",
                    help="docs: each doc's last --cont tokens as the continuation")
    ap.add_argument("--cont", type=int, default=512)
    ap.add_argument("--chunks", default="2048,1024", help="the two HF prefill chunk sizes (reference first)")
    ap.add_argument("--head-from", choices=("module", "checkpoint"), default="module",
                    help="the HF output head: the loaded model's (phase all / hf) or read from the checkpoint")
    ap.add_argument("--head-device", default="cpu", help="where phase vllm alone computes the KL")
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    hf = phase_hf(a, a.out) if a.phase in ("all", "hf") else None
    if a.phase == "hf":
        return 0
    if a.phase == "vllm":
        a.head_from = "checkpoint"
    return phase_vllm(a, a.out, hf)


if __name__ == "__main__":
    raise SystemExit(main())
