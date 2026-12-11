"""Copy test: does the mapped prefill RETAIN the context's exact information? (diagnostic, no training)

For each item the prefix ``<|im_start|>user\\n{context}\\n\\n`` is prefilled (native B, or A then mapped), and B is
teacher-forced on

    Repeat the puzzle above exactly, word for word.<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{context}

(an empty think block = Qwen3's non-thinking answer format). Reported over the re-emitted context tokens: top-1 accuracy
and mean NLL, split into VALUE tokens (inside an occurrence of one of the puzzle's attribute values -- the backticked
names/values, wherever they occur in the text) and OTHER tokens. Native B is the ceiling; B with no context the floor.

Conditions (``--conds``): native, none, mapped, mapped_kn (key RMS-norm re-imposed, ``arm.renorm_keys``), and ORACLE
SWAPS on the mapped cache: nativeK (B's native keys + mapped values), nativeV (mapped keys + native values),
nativeL<a>-<b> (layers a..b fully native), native_sink (position 0 native).

    python -m kvt.reason_copytest --bench zebralogic --cfg kv_r16_d500_v2@fineweb-16k-s16-n200 --examples 32
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

INSTR = "Repeat the puzzle above exactly, word for word."


def value_spans(context: str) -> list[tuple[int, int]]:
    vals = set(re.findall(r"`([^`]+)`", context))
    spans = []
    for v in vals:
        for m in re.finditer(r"\b" + re.escape(v) + r"\b", context, flags=re.I):
            spans.append((m.start(), m.end()))
    return spans


def main(argv: list[str] | None = None) -> int:
    import torch

    from . import arm as arm_mod
    from . import reason as R
    from . import reason_benches  # noqa: F401
    from .decode import decode_boundary
    from .mapper import load_mapper_artifact
    from .modeling import QwenRotaryAdapter
    from .registry import load_model

    ap = argparse.ArgumentParser(prog="python -m kvt.reason_copytest")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--cfg", required=True, help="mapper: campaign id or file:<name>")
    ap.add_argument("--examples", type=int, required=True)
    ap.add_argument("--conds", nargs="*", default=["native", "none", "mapped", "mapped_kn", "nativeK", "nativeV",
                                                     "native_sink", "nativeL0-8", "nativeL9-17", "nativeL18-26",
                                                     "nativeL27-35"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    bench = R.REASON_BENCHES[a.bench]
    items = bench.load()[:a.examples]
    pm_b, dm_b = load_model("1.7B", device=a.device, dtype="bfloat16"), load_model("8B", device=a.device, dtype="bfloat16")
    pm, dm, tok = pm_b.model.eval(), dm_b.model.eval(), dm_b.tokenizer
    srope, trope = QwenRotaryAdapter(pm), QwenRotaryAdapter(dm)
    if a.cfg.startswith("file:"):
        artifact = load_mapper_artifact(str(R.reason_mapper_path(a.cfg[5:])), device=a.device)
        if artifact.metadata.get("key_renorm") == "1":  # trained with key renorm: "mapped" must use it too
            a.conds = [c for c in a.conds if c != "mapped_kn"]
            print("[copytest] mapper trained with key_renorm: 'mapped' = mapped + key renorm", flush=True)
    else:
        from . import store
        from .evaluate_benchmark import _LAMBDA, _STANDARDIZE

        method, _p, spec = R.resolve_cfg(a.cfg)
        rec = store.find("1.7B", "8B", lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                         calib_key=spec.key(), method=method, k=None)
        artifact = load_mapper_artifact(rec.path, device=a.device)
    stats: dict[str, dict[str, list]] = {c: {"value": [], "other": []} for c in a.conds}
    for it in items:
        prefix = tok.encode(R.HEAD + it.context.strip() + "\n\n", add_special_tokens=False)
        head = tok.encode(R.HEAD, add_special_tokens=False)
        body = it.context.strip()
        pre_cont = tok.encode(INSTR + R.TAIL + "<think>\n\n</think>\n\n", add_special_tokens=False)
        enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
        body_ids, offs = enc["input_ids"], enc["offset_mapping"]
        spans = value_spans(body)
        is_val = [any(s < e2 and s2 < e for s2, e2 in spans) for s, e in offs]
        cont = pre_cont + body_ids
        with torch.inference_mode():
            native = arm_mod.run_native(dm, torch.tensor([prefix])).cache
            src = pm(input_ids=torch.tensor([prefix], device=a.device), use_cache=True, logits_to_keep=1).past_key_values
            mapped = arm_mod.bridge_cache(pm, dm, artifact, src, bridge="mapped", source_rope=srope, target_rope=trope,
                                          key_renorm=artifact.metadata.get("key_renorm") == "1")
            mapped_kn = arm_mod.bridge_cache(pm, dm, artifact, src, bridge="mapped", source_rope=srope,
                                             target_rope=trope, key_renorm=True)
            noctx = arm_mod.run_native(dm, torch.tensor([head])).cache
        for c in a.conds:
            if c == "native":
                cache, ids = native, cont
            elif c == "none":
                cache, ids = noctx, cont
            elif c == "mapped":
                cache, ids = mapped, cont
            elif c == "mapped_kn":
                cache, ids = mapped_kn, cont
            elif c == "nativeK":
                cache, ids = tuple((nk, mv) for (nk, _), (_, mv) in zip(native, mapped)), cont
            elif c == "nativeV":
                cache, ids = tuple((mk, nv) for (_, nv), (mk, _) in zip(native, mapped)), cont
            elif c == "native_sink":
                cache = tuple((torch.cat([nk[:, :, :1], mk[:, :, 1:]], 2), torch.cat([nv[:, :, :1], mv[:, :, 1:]], 2))
                              for (nk, nv), (mk, mv) in zip(native, mapped))
                ids = cont
            elif c.startswith("nativeL"):
                lo, hi = map(int, c[len("nativeL"):].split("-"))
                cache = tuple(n if lo <= li <= hi else m for li, (n, m) in enumerate(zip(native, mapped)))
                ids = cont
            else:
                raise ValueError(c)
            with torch.inference_mode():
                out = decode_boundary(dm, torch.tensor([ids], device=a.device), cache)
            logits = out.logits[0].float()  # row j predicts ids[j+1]
            n0 = len(pre_cont)  # body token k sits at ids[n0 + k], predicted by row n0 + k - 1
            rows = logits[n0 - 1:n0 - 1 + len(body_ids)]
            tgt = torch.tensor(body_ids, device=rows.device)
            nll = torch.nn.functional.cross_entropy(rows, tgt, reduction="none")
            top1 = (rows.argmax(-1) == tgt).float()
            for k in range(len(body_ids)):
                stats[c]["value" if is_val[k] else "other"].append((float(top1[k]), float(nll[k])))
            del out, logits
    res = {}
    for c in a.conds:
        res[c] = {}
        for cls in ("value", "other"):
            v = stats[c][cls]
            res[c][cls] = {"top1": sum(x for x, _ in v) / max(len(v), 1), "nll": sum(y for _, y in v) / max(len(v), 1),
                           "n": len(v)}
        print(f"[copytest] {a.bench} {a.cfg} {c:14s} value top1 {res[c]['value']['top1']:.3f} nll "
              f"{res[c]['value']['nll']:.3f} | other top1 {res[c]['other']['top1']:.3f} nll {res[c]['other']['nll']:.3f}",
              flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"bench": a.bench, "cfg": a.cfg, "examples": a.examples, "results": res}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
