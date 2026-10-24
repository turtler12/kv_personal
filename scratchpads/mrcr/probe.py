"""K/V splice probe (branch mrcr-investigate, 2026-10-24; reports/1024_exact_retrieval_gap.md fix plan #1): eval-only.

The canonical mapped arm of a pipeline node (``eval-<pair>/map:<map>/<eval>/screen``: its arm, D29 item ids and loaded
models), decoded on a receiver cache in which chosen rows of the MAPPED slots are replaced by the receiver's OWN
native slots of the same context (its prefill -> ``to_slots``; RoPE-free, so the swap is per position) before
``from_slots``. The D27 native head is applied as in the real arm. Rows are written under a scratch root
(``/root/kvt/probe/<tag>/results/...``), never the store, then scored with the eval's own scorer.

Modes (``--mode``, ``;``-separated ``key=value``):
  slots=k,v        which slots are native (k, v, or both); default none (= the mapped arm, a sanity re-run)
  layers=a-b       receiver layers to splice (inclusive), default all
  rows=all|user|assistant|gold|instances   positions to splice: every context row, rows inside the history's user /
                   assistant turns (from <|im_start|> to <|im_end|> inclusive, by role), MRCR oracles: only the gold
                   reply's turn / every reply to the same request (native rows computed in the full context), default all
  heads=a-b        KV heads to splice (column blocks of head_dim), default all
  alpha=f          spliced value = native + f * (mapped - native) (fidelity dose-response; default 0 = native)

  python scratchpads/mrcr/probe.py --pipeline configs/pipelines/mrcr-night.toml --eval mrcr@off --mode "slots=k"
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path("/root/kvt/probe")


def parse_mode(text: str) -> dict:
    out = {"slots": (), "layers": None, "rows": "all", "heads": None, "alpha": 0.0}
    for part in filter(None, (p.strip() for p in text.split(";"))):
        k, v = part.split("=")
        if k == "slots":
            out["slots"] = tuple(s for s in v.split(",") if s)
        elif k in ("layers", "heads"):
            a, b = v.split("-")
            out[k] = (int(a), int(b))
        elif k == "rows":
            out["rows"] = v
        elif k == "alpha":
            out["alpha"] = float(v)
        else:
            raise ValueError(f"unknown mode key {k!r}")
    return out


GOLD: dict[str, tuple[set[int], set[int]]] = {}
"""MRCR oracle rows: sha of the prefix ids -> (assistant-turn ordinals of the gold reply, of every reply to the same
request); filled in main for rows=gold / rows=instances."""


def prefix_key(ids) -> str:  # noqa: ANN001
    import hashlib

    return hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()


def role_rows(ids: list[int], tok, role: str, which: set[int] | None = None) -> torch.Tensor:
    """Bool [T]: positions inside history turns of ``role`` (<|im_start|>role ... <|im_end|> inclusive); ``which``
    = only those turns of the role (0-based ordinal among the role's turns)."""
    start, end = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    mask = torch.zeros(len(ids), dtype=torch.bool)
    i, n_role = 0, 0
    while i < len(ids):
        if ids[i] == start:
            j = i + 1
            while j < len(ids) and ids[j] != end:
                j += 1
            head = tok.decode(ids[i + 1:i + 3])
            if head.startswith(role):
                if which is None or n_role in which:
                    mask[i:j + 1] = True
                n_role += 1
            i = j + 1
        else:
            i += 1
    return mask


def install(mode: dict, tok) -> None:
    """Replace MappedPrefix.build / pieces by the spliced build (one piece = the whole prefix)."""
    from kvt.evals import arms
    from kvt.maps.bridge import _put_head, head_rows, map_chunked, source_slots

    def build(self, receiver):  # noqa: ANN001, ANN202
        with torch.inference_mode():
            ids = torch.tensor([self.ids], dtype=torch.long)
            slots = source_slots(self.source, ids)
            t = ids.shape[1]
            positions = torch.arange(t, dtype=torch.long)
            cast = {s.name: receiver.dtype for s in receiver.cache.slots if s.rope is None}
            mapped = map_chunked(slots, self.slot_map, map_dtype=arms.MAP_DTYPES[self.map_dtype], chunk=None,
                                 cast=cast)
            del slots
            head = head_rows(receiver, ids, self.head)
            if head is not None:
                _put_head(mapped, [head], positions)
            if mode["slots"]:
                out = receiver.prefill(ids.to(receiver.input_device), logits_to_keep=1)
                nat = receiver.to_slots(out.cache)
                del out
                if mode["rows"] == "all":
                    rows = torch.ones(t, dtype=torch.bool)
                elif mode["rows"] in ("gold", "instances"):
                    gold, inst = GOLD[prefix_key(self.ids)]
                    rows = role_rows(list(self.ids), tok, "assistant", gold if mode["rows"] == "gold" else inst)
                    assert rows.any(), "oracle rows not found"
                else:
                    rows = role_rows(list(self.ids), tok, mode["rows"])
                for name in mode["slots"]:
                    per = mapped[name] = list(mapped[name])
                    lo, hi = mode["layers"] or (0, len(per) - 1)
                    for i in range(lo, hi + 1):
                        x, y = per[i], nat[name][i]
                        if x is None:
                            continue
                        y = y.to(x.device, x.dtype)
                        r = rows.to(x.device)
                        if mode["heads"] is None:
                            cols = slice(None)
                        else:
                            hd = x.shape[-1] // receiver_kv_heads(receiver)
                            cols = slice(mode["heads"][0] * hd, (mode["heads"][1] + 1) * hd)
                        z = x.clone()
                        al = mode["alpha"]      # 0 = native rows; alpha = native + alpha * (mapped - native)
                        z[0, r, cols] = y[0, r, cols] if al == 0 else y[0, r, cols] + al * (x[0, r, cols] - y[0, r, cols])
                        per[i] = z
                del nat
            cache = receiver.from_slots(mapped, positions=positions.to(receiver.input_device), dtype=receiver.dtype,
                                        frozen=False)
            del mapped
            return cache

    def pieces(self, receiver, chunk):  # noqa: ANN001, ANN202
        yield build(self, receiver)

    arms.MappedPrefix.build = build
    arms.MappedPrefix.pieces = pieces


def slice_items(p, ref, ev: str, rule: str) -> list:  # noqa: ANN001
    """The first K eval items of every document (rule per_doc:K), restricted to the mapped reference arm's window
    (source and receiver), fixed once in a json file so every arm runs the same ids."""
    from kvt.evals.benches import bench
    from kvt.evals.lengths import within_window
    from kvt.pipeline.steps import eval_items_of

    every = eval_items_of(p.ctx, ref.spec, "eval")
    by_id = {it.id: it for it in every}
    f = ROOT / "slices" / f"{ev}-{rule.replace(':', '')}.json"
    if f.exists():
        return [by_id[i] for i in json.loads(f.read_text())]
    k = int(rule.split(":")[1])
    seen: dict[str, int] = {}
    picked = []
    arm = ref.arm()
    fit = {it.id for it in within_window(ref.spec, every, arm, models=ref.models(), rules=p.ctx.rules,
                                          tok=p.ctx.tokenizer(arm.model), bench_version=bench(ref.spec.bench).version)}
    src_arm = type(arm)(kind="native", label="src", model=arm.source, backend=arm.backend)
    fit &= {it.id for it in within_window(ref.spec, every, src_arm, models=ref.models(), rules=p.ctx.rules,
                                           tok=p.ctx.tokenizer(arm.source), bench_version=bench(ref.spec.bench).version)}
    for it in every:
        if it.id in fit and seen.get(it.doc, 0) < k:
            seen[it.doc] = seen.get(it.doc, 0) + 1
            picked.append(it)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([it.id for it in picked]))
    return picked


def receiver_kv_heads(receiver) -> int:  # noqa: ANN001
    cfg = getattr(receiver, "config", None) or getattr(receiver.model, "config")
    return int(cfg.num_key_value_heads)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--map", default="sup1k_tok")
    ap.add_argument("--eval", default="mrcr@off")
    ap.add_argument("--mode", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--only", default="", help="comma-separated item-id substrings / RULER task names to keep")
    ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke)")
    ap.add_argument("--node", default="", help="run this pipeline node's arm instead (e.g. a native node)")
    ap.add_argument("--slice", default="", help="per_doc:K = the first K eval items of every document (a NON-canonical "
                                               "diagnostic set; ids fixed once from the mapped node's window, "
                                               "/root/kvt/probe/slices/<eval>-<slice>.json)")
    a = ap.parse_args()
    from kvt.evals.run import EvalWork, load_arm, run_works
    from kvt.evals.base import ResultRow
    from kvt.models.chat import for_spec
    from kvt.pipeline.runner import node_speed, planned
    from kvt.pipeline.steps import eval_items_of
    from kvt.scoring.common import Reply
    from kvt.store.rowlog import read_with_shards

    t0 = time.time()
    p = planned(Path(a.pipeline), None)
    ref_node = p.node(f"eval-{a.pair}/map:{a.map}/{a.eval}/screen")
    node = p.node(a.node) if a.node else ref_node
    body = node.body()
    arm = body.arm()
    items = body.wanted()
    if a.slice:
        items = slice_items(p, ref_node.body(), a.eval, a.slice)
    if a.only:
        keys = a.only.split(",")
        items = [it for it in items if any(k in it.id or k == it.meta.get("task") for k in keys)]
    if a.limit:
        items = items[:a.limit]
    speed = node_speed(p.ctx, node, p.ctx.pipeline)
    loaded = load_arm(body.spec, arm, body.pair, models=body.models(), speed=speed, rules=p.ctx.rules,
                      tokens=body.tokens)
    mode = parse_mode(a.mode)
    if mode["rows"] in ("gold", "instances"):    # MRCR oracle rows (module doc)
        from kvt.evals.protocol import build_prompt

        for it in items:
            g = it.gold[len(it.meta["prefix"]):].strip()
            asst = [i for i, m in enumerate(it.history) if m.role == "assistant"]
            gi = next(i for i in asst if it.history[i].content.strip() == g)
            req = it.history[gi - 1].content
            inst = {asst.index(i + 1) for i, m in enumerate(it.history[:-1]) if m.role == "user" and m.content == req
                    and it.history[i + 1].role == "assistant"}
            pr = build_prompt(body.spec, it, loaded.model, loaded.tok, qonly=False)
            GOLD[prefix_key(pr.ids[:pr.context_len])] = ({asst.index(gi)}, inst)
    install(mode, loaded.tok)
    root = ROOT / a.tag
    work = EvalWork(body.spec, "eval", body.n, ids=tuple(it.id for it in items), tokens=body.tokens)
    base, = run_works([work], arm, loaded, models=body.models(), speed=speed, rules=p.ctx.rules,
                      root=lambda rel: root / rel)
    _, raw = read_with_shards(base)
    rows = [ResultRow.from_json(r) for k, r in raw.items() if k.endswith("|first")]
    by_id = {it.id: it for it in eval_items_of(p.ctx, body.spec, "eval")}
    reply = Reply(fmt=for_spec(loaded.model, loaded.tok), thinking=False, after_think=False, answer_pattern=None,
                  boxed_fallback=False)
    import importlib

    scorer = importlib.import_module(f"kvt.scoring.{body.spec.scorer}")
    scores = list(scorer.score(rows, by_id, harness=None, reply=reply))
    out = [s.to_json() for s in scores]
    (root / "scores.jsonl").write_text("".join(json.dumps(d) + "\n" for d in out))
    vals = [float(d.get("score", 0.0)) for d in out]
    kinds = Counter(str((d.get("detail") or {}).get("kind")) for d in out)
    summary = {"tag": a.tag, "mode": a.mode, "eval": a.eval, "n": len(vals), "mean": sum(vals) / max(1, len(vals)),
               "kinds": kinds, "secs": round(time.time() - t0)}
    (root / "summary.json").write_text(json.dumps(summary) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
