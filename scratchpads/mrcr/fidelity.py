"""Per-role mapping fidelity on MRCR prefixes (branch mrcr-investigate, 2026-10-24): are the mapped ASSISTANT-reply rows
(where the K/V splice probe puts the MRCR loss) mapped less accurately than user / opener rows, or is the receiver
just more sensitive there?

For the first N D29 MRCR items of the canonical map node: the mapped slots (as the eval builds them, D27 head native)
and the receiver's native slots of the same history (RoPE-free, ``to_slots``). Per slot (k, v), layer band (0-11,
12-23, 24-35) and row role (user / assistant / other = markers outside turns): the unit-free relative error
||mapped - native|| / ||native|| per row, and the cosine, averaged over rows (user 2026-10-24: losses / NRMSE need a
normalized form to compare).

  CUDA_VISIBLE_DEVICES=3 python scratchpads/mrcr/fidelity.py --n 20
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--map", default="sup1k_tok")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="/root/kvt/logs/mrcr/fidelity.json")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from probe import role_rows

    from kvt.evals import arms
    from kvt.evals.protocol import build_prompt, head_ids
    from kvt.evals.run import load_arm
    from kvt.maps.bridge import _put_head, head_rows, map_chunked, source_slots
    from kvt.pipeline.runner import node_speed, planned

    p = planned(Path(a.pipeline), None)
    node = p.node(f"eval-{a.pair}/map:{a.map}/mrcr@off/screen")
    body = node.body()
    arm = body.arm()
    loaded = load_arm(body.spec, arm, body.pair, models=body.models(), speed=node_speed(p.ctx, node, p.ctx.pipeline),
                      rules=p.ctx.rules, tokens=body.tokens)
    rec, src, tok = loaded.decoder, loaded.source, loaded.tok
    acc: dict[tuple, list[float]] = defaultdict(list)
    for it in body.wanted()[:a.n]:
        pr = build_prompt(body.spec, it, loaded.model, tok, qonly=False)
        ids_l = list(pr.ids[:pr.context_len])
        head = head_ids(body.spec, loaded.model, tok, pr.thinking)
        with torch.inference_mode():
            ids = torch.tensor([ids_l], dtype=torch.long)
            t = ids.shape[1]
            cast = {s.name: rec.dtype for s in rec.cache.slots if s.rope is None}
            mapped = map_chunked(source_slots(src, ids), loaded.slot_map, map_dtype=arms.MAP_DTYPES[arm.map_dtype],
                                 chunk=None, cast=cast)
            h = head_rows(rec, ids, head)
            if h is not None:
                _put_head(mapped, [h], torch.arange(t))
            out = rec.prefill(ids.to(rec.input_device), logits_to_keep=1)
            nat = rec.to_slots(out.cache)
            del out
            roles = {"user": role_rows(ids_l, tok, "user"), "assistant": role_rows(ids_l, tok, "assistant")}
            roles["other"] = ~(roles["user"] | roles["assistant"])
            for name in ("k", "v"):
                for i, (x, y) in enumerate(zip(mapped[name], nat[name], strict=True)):
                    if x is None:
                        continue
                    x, y = x[0].float(), y[0].to(x.device).float()
                    rel = (x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)
                    cos = torch.nn.functional.cosine_similarity(x, y, dim=-1)
                    band = f"L{12 * (i // 12)}-{12 * (i // 12) + 11}"
                    for role, m in roles.items():
                        m = m.to(rel.device)
                        if m.any():
                            acc[(name, band, role, "rel")].append(float(rel[m].mean()))
                            acc[(name, band, role, "cos")].append(float(cos[m].mean()))
            del mapped, nat
        torch.cuda.empty_cache()
    res = {"|".join(k): sum(v) / len(v) for k, v in sorted(acc.items())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name in ("k", "v"):
        print(f"\n{name}: relative error ||m-n||/||n|| (cosine) by layer band x role, {a.n} items")
        for band in ("L0-11", "L12-23", "L24-35"):
            print(f"  {band:7s} " + "  ".join(
                f"{role}: {res.get(f'{name}|{band}|{role}|rel', float('nan')):.3f} "
                f"({res.get(f'{name}|{band}|{role}|cos', float('nan')):.3f})" for role in ("user", "assistant", "other")))


if __name__ == "__main__":
    main()
