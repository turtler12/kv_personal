"""Teacher-forced MRCR copy test (branch mrcr-investigate, 2026-10-24; brainstorm B #1 / reports/1009 "the bar is
near-perfect recall (>= .99), not good recall").

For the D29 MRCR screen items: build an arm's receiver cache of the history exactly as the eval does (the canonical
map node's MappedPrefix; probe.py splice modes apply, e.g. "slots=k,v" = all native), then teacher-force the native
question tail + the GOLD reply (prefix string + the gold message, then <|im_end|>) and read, per gold token, whether
the receiver's top-1 is the gold token and its NLL. Separates copy fidelity (given the right instance) from instance
choice. Per item: top-1 accuracy, flips (gold tokens not top-1), flips after the first 16 tokens (past the instance
choice), summed NLL. Summary over all items and over the items the native 8B answers exactly (scores file).

  CUDA_VISIBLE_DEVICES=3 python scratchpads/mrcr/copytest.py --tag ct-map [--map task_mrcr_tok] [--mode "slots=k,v"]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import probe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--map", default="sup1k_tok")
    ap.add_argument("--mode", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from kvt.evals.arms import prefix_provider
    from kvt.evals.protocol import build_prompt, head_ids
    from kvt.evals.run import load_arm
    from kvt.pipeline.runner import node_speed, planned

    p = planned(Path(a.pipeline), None)
    node = p.node(f"eval-{a.pair}/map:{a.map}/mrcr@off/screen")
    body = node.body()
    arm = body.arm()
    items = body.wanted()[:a.limit or None]
    loaded = load_arm(body.spec, arm, body.pair, models=body.models(), speed=node_speed(p.ctx, node, p.ctx.pipeline),
                      rules=p.ctx.rules, tokens=body.tokens)
    tok, rec = loaded.tok, loaded.decoder
    mode = probe.parse_mode(a.mode)
    if mode["rows"] in ("gold", "instances"):
        raise SystemExit("copytest: oracle row modes are not wired here")
    probe.install(mode, tok)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    native = {}
    nb = p.node("native-qwen3-8b/hf/native/mrcr@off/eval/screen").body().base()
    for f in nb.parent.glob(nb.stem + ".scores/*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if "id" in r and r.get("pass", "first") == "first":
                native[r["id"]] = float(r["score"])
    out = []
    for it in items:
        pr = build_prompt(body.spec, it, loaded.model, tok, qonly=False)
        ctx, rest = list(pr.ids[:pr.context_len]), list(pr.ids[pr.context_len:])
        gold = tok(it.gold, add_special_tokens=False)["input_ids"] + [end]
        head = head_ids(body.spec, loaded.model, tok, pr.thinking)
        pre = prefix_provider(arm, "ct", tuple(ctx), source=loaded.source, slot_map=loaded.slot_map, head=head)
        with torch.inference_mode():
            cache = pre.build(rec)
            feed = torch.tensor([rest + gold[:-1]], dtype=torch.long)
            pos = torch.arange(len(ctx), len(ctx) + feed.shape[1])
            fo = rec.forward(feed, cache, position_ids=pos, logits_to_keep=len(gold))
            lp = torch.log_softmax(fo.logits[0].float(), dim=-1)
            g = torch.tensor(gold, device=lp.device)
            top1 = lp.argmax(-1) == g
            nll = -lp.gather(-1, g[:, None])[:, 0]
            del cache, fo
        flips = int((~top1).sum())
        out.append({"id": it.id, "n": len(gold), "acc": float(top1.float().mean()), "flips": flips,
                    "flips_after16": int((~top1[16:]).sum()), "first_flip": int((~top1).nonzero()[0]) if flips else -1,
                    "nll_sum": float(nll.sum()), "native_exact": native.get(it.id, 0.0) >= 0.99})
        torch.cuda.empty_cache()
    root = probe.ROOT / a.tag
    root.mkdir(parents=True, exist_ok=True)
    (root / "copytest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))

    def summ(rows: list[dict]) -> dict:
        n = max(1, len(rows))
        return {"items": len(rows), "acc": sum(r["acc"] for r in rows) / n,
                "zero_flip": sum(r["flips"] == 0 for r in rows), "zero_flip_after16": sum(r["flips_after16"] == 0
                                                                                          for r in rows),
                "flips_p50": sorted(r["flips"] for r in rows)[len(rows) // 2] if rows else 0,
                "flips_after16_p50": sorted(r["flips_after16"] for r in rows)[len(rows) // 2] if rows else 0,
                "nll_sum_p50": sorted(r["nll_sum"] for r in rows)[len(rows) // 2] if rows else 0}

    s = {"tag": a.tag, "map": a.map, "mode": a.mode, "all": summ(out),
         "native_exact_items": summ([r for r in out if r["native_exact"]])}
    (root / "copytest_summary.json").write_text(json.dumps(s) + "\n")
    print("COPYTEST", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
