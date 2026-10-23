"""GPU smoke (fit-rank0-moments): plain stage-1 moments from a real plain pass vs the plain block of the token-feature
moments of the same docs (kvt.stats.moments.drop_shared), both captured on one GPU in memory (no stats file: pod disk),
then the plain reldepth stage-1 map solved from each. Prints bitwise / max-abs-diff per tensor and the two digests.

    python scratchpads/fr0/smoke_plain_from_tok.py --pair qwen3-1.7b__qwen3-4b --plain smoke --tok smoke_tok
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-4b")
    ap.add_argument("--plain", default="smoke")
    ap.add_argument("--tok", default="smoke_tok")
    a = ap.parse_args()

    from kvt.config.schema import SpeedConfig
    from kvt.fit import Models, _stage1_context, config_context, fit_inputs
    from kvt.maps import tokfeat
    from kvt.methods.base import stage1_plugin
    from kvt.stats.capture import capture_moments
    from kvt.stats.moments import drop_shared, moment_tensors
    from kvt.store.checkpoint import Checkpoint

    ctx = config_context((a.pair,), maps=(a.plain, a.tok))
    fp, ft = fit_inputs(ctx, a.pair, a.plain), fit_inputs(ctx, a.pair, a.tok)
    assert fp.docs.sha == ft.docs.sha and ft.stats_key in fp.tok_stats_keys, "tok stats key not in the plain fit's list"
    speed = SpeedConfig(moments_device="cuda:0")
    models = Models(fp, speed, train=False, devices=("cuda:0",))
    src, tgt = models()
    s1 = fp.method.stage1

    def cap(groups, tag):  # noqa: ANN001, ANN202
        t0 = time.time()
        m = capture_moments(src, tgt, fp.docs, fp.route, groups, stride=s1.docs.stride, target_cov=False,
                            ckpt=Checkpoint(f"fr0-{tag}", {"t": time.time()}, root=ctx_root() / tag), speed=speed,
                            log=lambda s: None)
        print(f"{tag} moments in {time.time() - t0:.1f}s", flush=True)
        return m

    plain_m = cap(fp.groups, "plain")
    tokfeat.enable(src, str(ft.method.stage1.token_features))
    tok_m = cap(ft.groups, "tok")
    sliced = drop_shared(tok_m, fp.groups)
    ta, tb = moment_tensors(plain_m.groups), moment_tensors(sliced.groups)
    rows = {}
    for k in ta:
        d = (ta[k] - tb[k]).abs().max().item()
        rel = d / max(ta[k].abs().max().item(), 1e-300)
        rows[k] = {"bitwise": bool(torch.equal(ta[k], tb[k])), "max_abs": d, "max_rel": rel}
    print(json.dumps({"tensors": rows}, indent=1), flush=True)
    del tok_m
    torch.cuda.empty_cache()

    digests = {}
    for tag, m in (("plain", plain_m), ("sliced", sliced)):
        s1ctx, _ = _stage1_context(fp, models, Checkpoint(f"fr0-fit-{tag}", {"t": time.time()},
                                                          root=ctx_root() / f"fit-{tag}"), speed=speed,
                                   log=lambda s: None)
        s1ctx.moments = lambda m=m: m
        base, rec = stage1_plugin(s1.kind)().fit(s1, s1ctx)
        digests[tag] = {"digest": base.digest(), "nrmse": rec.get("nrmse", {}).get("pooled")}
    print(json.dumps({"maps": digests, "map_bitwise": digests["plain"]["digest"] == digests["sliced"]["digest"],
                      "moments_bitwise": all(r["bitwise"] for r in rows.values())}), flush=True)


def ctx_root():  # noqa: ANN201
    from pathlib import Path

    from kvt import paths

    return Path(paths.hot("_hot/fr0"))


if __name__ == "__main__":
    main()
