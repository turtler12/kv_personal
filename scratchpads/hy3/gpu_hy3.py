"""GPU smoke of the Hy pair on a layer-truncated Hy3 (TP 1 vs TP N) and the 1.8B, run on a pod from a checkout of
branch hy3 (PYTHONPATH):

  python gpu_hy3.py prep <hy3 download dir> <dst dir> <layers>
  CUDA_VISIBLE_DEVICES=0 python gpu_hy3.py run <dst dir> <out.pt> [ctx]                       (TP 1)
  torchrun --standalone --nproc-per-node 2 gpu_hy3.py run <dst dir> <out.pt> [ctx]            (TP 2)
  python gpu_hy3.py compare <tp1.pt> <tp2.pt>
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import torch

PROMPT = ("The history of the transistor begins in 1947 at Bell Labs, where John Bardeen, Walter Brattain and William "
          "Shockley demonstrated the first point-contact device. Summarise the next two decades of its development.")


def prep(src: str, dst: str, layers: int) -> None:
    s, d = Path(src), Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((s / "config.json").read_text())
    cfg["num_hidden_layers"] = layers
    if isinstance(cfg.get("mlp_layer_types"), list):
        cfg["mlp_layer_types"] = cfg["mlp_layer_types"][:layers]
    cfg["num_nextn_predict_layers"] = 0
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    index = json.loads((s / "model.safetensors.index.json").read_text())
    keep = {}
    for k, f in index["weight_map"].items():
        m = re.match(r"model\.layers\.(\d+)\.", k)
        if m is None or int(m.group(1)) < layers:
            if not (s / f).exists():
                raise FileNotFoundError(f"{k} lives in {f}, not downloaded")
            keep[k] = f
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": keep}, indent=1))
    for f in {*keep.values(), "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"}:
        if (s / f).exists() and not (d / f).exists():
            os.symlink(s / f, d / f)
    print(f"{d}: {layers} layers, {len(keep)} tensors in {len(set(keep.values()))} shards", flush=True)


def _spec(local: str):  # noqa: ANN202
    import dataclasses

    from kvt.config.load import load_model

    spec = load_model("hy3")
    n = int(json.loads((Path(local) / "config.json").read_text())["num_hidden_layers"])
    return dataclasses.replace(spec, name=f"hy3-L{n}", hf_id=local, tokenizer_id=local,
                               geometry=dict(spec.geometry, layers=n), weight_gb=spec.weight_gb * n / 80)


def _full(t: torch.Tensor, plan, hd: int) -> torch.Tensor:  # noqa: ANN001
    """A rank's KV-head columns -> the whole width (summed over ranks: replicated heads counted once per rank)."""
    from kvt.dist import tp
    from kvt.dist.shard import kv_slice

    if plan is None:
        return t
    s = kv_slice(plan.n_kv, tp.world, tp.rank)
    out = torch.zeros(*t.shape[:-1], plan.n_kv * hd, dtype=torch.float32, device=t.device)
    out[..., s.start * hd:s.stop * hd] = t.float()
    return tp.all_reduce(out)


def run(local: str, out_path: str, ctx: int = 0) -> None:
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.models import chat, kernels
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter

    tp.init_from_env()
    spec = _spec(local)
    placement = tp_placement() if tp.world > 1 else Placement(devices=("cuda:0",))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    a = GqaAdapter.load(spec, placement, train=True)
    torch.cuda.synchronize()
    res: dict = {"world": tp.world, "layers": a.cache.n_layers, "load_s": time.time() - t0,
                 "weights_gb": torch.cuda.memory_allocated() / 1e9, "rope": a.rope_provenance,
                 "experts_impl": str(getattr(a.model.config, "_experts_implementation", None)),
                 "kernels": kernels.report()}
    fmt, tok = chat.for_spec(spec), a.tok
    ids = torch.tensor(chat.encode(tok, fmt.turn(PROMPT, False)))
    hd = a.head_dim
    with torch.no_grad():
        pre = a.prefill(ids[None])
        res["logits"] = pre.logits[0, -1].float().cpu()
        # slot round trip: native cache -> slots -> cache, then the next token's logits
        slots = a.to_slots(pre.cache)
        back = a.from_slots(slots, positions=torch.arange(len(ids))[None], dtype=a.dtype, frozen=False)
        nxt = pre.logits[0, -1].argmax()[None, None]
        p = torch.tensor([[len(ids)]])
        res["rt_native"] = a.forward(nxt, pre.cache, position_ids=p).logits[0, -1].float().cpu()
        res["rt_slots"] = a.forward(nxt, back, position_ids=p).logits[0, -1].float().cpu()
        res["slots"] = {s: [_full(t, a.tp, hd).cpu() for t in per[::max(1, len(per) // 4)]] for s, per in slots.items()}
        a.prepare_decode()
        pre = a.prefill(ids[None])
        ds = a.new_decode_state(1, len(ids) + 40)
        ds.insert(0, pre.cache, len(ids))
        tokn = int(pre.logits[0, -1].argmax())
        toks, steps = [tokn], []
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(31):
            lg = ds.step(torch.tensor([tokn]), torch.tensor([True]))
            steps.append(lg[0].float().cpu())
            tokn = int(lg[0].argmax())
            toks.append(tokn)
        torch.cuda.synchronize()
        res["step_ms_eager"] = (time.time() - t1) / 31 * 1e3
    res["tokens"], res["step_logits"], res["text"] = toks, torch.stack(steps), tok.decode(toks)
    # stage-2 shape: frozen mapped prefix (P tokens) + continuation (C tokens), CE backward into the slots
    P, C = (ctx - 1024, 1024) if ctx else (64, 32)
    base = ids.tolist()
    seq = torch.tensor((base * (1 + (P + C) // len(base)))[:P + C])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t2 = time.time()
    with torch.no_grad():
        sl = a.to_slots(a.prefill(seq[None, :P]).cache)
    torch.cuda.synchronize()
    res["prefill_s"] = time.time() - t2
    leaf = {s: [t.detach().clone().requires_grad_() for t in per] for s, per in sl.items()}
    t3 = time.time()
    with a.grad_context():
        cache = a.from_slots(leaf, positions=torch.arange(P)[None], dtype=a.dtype, frozen=True)
        lg = a.forward(seq[None, P:], cache, position_ids=torch.arange(P, P + C)[None], logits_to_keep=0).logits
        torch.nn.functional.cross_entropy(lg[0, :-1].float(), seq[P + 1:].to(lg.device)).backward()
    torch.cuda.synchronize()
    res["fwd_bwd_s"] = time.time() - t3
    res["stage2_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["P"], res["C"] = P, C
    res["grads"] = {s: [_full(t.grad, a.tp, hd).cpu() for t in leaf[s][::max(1, len(leaf[s]) // 4)]] for s in leaf}
    peaks = tp.all_gather(torch.tensor([res["stage2_peak_gb"]], device=tp.device()), 0) if tp.world > 1 else None
    if tp.is_main:
        if peaks is not None:
            res["stage2_peak_gb_ranks"] = peaks.cpu().tolist()
        torch.save(res, out_path)
        skip = ("logits", "step_logits", "grads", "slots", "rt_native", "rt_slots")
        print({k: v for k, v in res.items() if k not in skip}, flush=True)
        kl = torch.nn.functional.kl_div(res["rt_slots"].log_softmax(-1), res["rt_native"].log_softmax(-1),
                                        log_target=True, reduction="sum")
        print(f"slot round trip KL(native || via slots) = {float(kl):.3e}, greedy agree "
              f"{int(res['rt_native'].argmax() == res['rt_slots'].argmax())}", flush=True)
    tp.shutdown()


def compare(ref_path: str, got_path: str) -> None:
    ref, got = torch.load(ref_path), torch.load(got_path)

    def kl(p: torch.Tensor, q: torch.Tensor) -> float:
        return float(torch.nn.functional.kl_div(q.log_softmax(-1), p.log_softmax(-1), log_target=True,
                                                reduction="sum"))

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))

    agree = sum(int(x == y) for x, y in zip(ref["tokens"], got["tokens"]))
    first = next((i for i, (x, y) in enumerate(zip(ref["tokens"], got["tokens"])) if x != y), len(ref["tokens"]))
    out = {"kl_last": kl(ref["logits"], got["logits"]), "tokens_agree": f"{agree}/{len(ref['tokens'])}",
           "first_diff": first,
           "kl_steps_while_agree": max([kl(r, g) for r, g in zip(ref["step_logits"][:first], got["step_logits"][:first])]
                                       or [0.0]),
           "slots_rel": max(rel(g, r) for s in ref["slots"] for g, r in zip(got["slots"][s], ref["slots"][s])),
           "grads_rel": max(rel(g, r) for s in ref["grads"] for g, r in zip(got["grads"][s], ref["grads"][s]))}
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3])
