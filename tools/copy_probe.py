"""Long-range COPY probe of saved mappers: can B recall exact text from far back through the mapped cache?

Generic (held-out FineWeb, no eval data, no planted facts) and cheap enough to run online. For each held-out doc and
context length L, the haystack is doc[:L - S] (S = span length). Spans of S tokens are taken from INSIDE the haystack
at several relative depths; each probe appends one span after the haystack: the first C tokens are the cue, and the
probe scores B's log p of the remaining S - C tokens (teacher-forced) given haystack + cue. A prefills the haystack
ONCE per (doc, L); the mapped cache is reused by every span (B decodes cue + targets on top, cache not mutated).
Reference rows: "B native" (B's own haystack cache: the ceiling) and "A alone" (A natively).

--mode planted: natural spans are partly predictable from language, so they also reward local language modelling.
Planted mode measures PURE recall: R records " [code KEY: v1 v2 v3 v4]" (KEY and the v's random common words,
unpredictable) are spliced into the haystack at the relative depths; each probe appends "\n[code KEY:" and scores
B's log p of the value tokens " v1 v2 v3 v4]" -- no eval data, a different template from the needle benchmarks.
--mode question: the same, but retrieval by a REWORDED question (semantic match, not exact-prefix copy): records
" The ATTR of KEY is v1 v2." and the probe "\nQuestion: What is the ATTR of KEY?\nAnswer:" scoring " v1 v2".

    python tools/copy_probe.py --prefill 1.7B --decode 4B --docs longctx_heldout.json --lengths 8192 16384 32768 \\
        --depths 0.05 0.25 0.5 0.75 0.95 --mapper kv=/path/a.safetensors --out probe_1.7B-4B.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import torch

    from kvt import arm as arm_mod
    from kvt.cache_adapter import to_legacy_cache
    from kvt.decode import decode_boundary
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    ap = argparse.ArgumentParser(prog="tools/copy_probe.py")
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--n-docs", type=int, default=None)
    ap.add_argument("--lengths", type=int, nargs="+", required=True)
    ap.add_argument("--depths", type=float, nargs="+", default=[0.05, 0.25, 0.5, 0.75, 0.95])
    ap.add_argument("--span", type=int, default=32)
    ap.add_argument("--cue", type=int, default=8)
    ap.add_argument("--mode", choices=["natural", "planted", "question"], default="natural")
    ap.add_argument("--mapper", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--mapper-glob", default=None, help="glob of mapper files; name = file stem")
    ap.add_argument("--no-refs", action="store_true", help="skip the B-native / A-alone reference rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    import glob as _glob
    mappers = [tuple(m.split("=", 1)) for m in a.mapper]
    if a.mapper_glob:
        mappers += [(Path(p).stem, p) for p in sorted(_glob.glob(a.mapper_glob))]
    docs = [d["ids"] for d in json.loads(Path(a.docs).read_text())["docs"]][: a.n_docs]
    S, C = a.span, a.cue
    src = load_model(a.prefill, device=a.device, dtype="bfloat16").model.eval()
    dst = load_model(a.decode, device=a.device, dtype="bfloat16").model.eval()
    srope, trope = QwenRotaryAdapter(src), QwenRotaryAdapter(dst)

    def ids(x):
        return torch.tensor([x], dtype=torch.long, device=a.device)

    import random
    import re as _re
    from kvt.registry import load_tokenizer
    tok = load_tokenizer(a.decode)
    words = sorted({w[1:] for w, i in tok.get_vocab().items() if _re.fullmatch(r"\u0120[a-z]{4,8}", w)})

    def probes(d, L):
        """(haystack ids, [(query prefix ids, cue length, target ids)]) for one doc and length."""
        if a.mode == "natural":
            hay = d[: L - S]
            spans = [hay[int(p * (len(hay) - S)): int(p * (len(hay) - S)) + S] for p in a.depths]
            return hay, [(sp, C) for sp in spans]
        rng = random.Random(f"{a.mode}-{L}-{d[0]}-{d[1]}-{d[2]}")
        recs = []
        attrs = ("password", "codename", "motto", "signal", "keyword")
        for j, _ in enumerate(a.depths):
            if a.mode == "planted":
                key, vals = rng.choice(words), [rng.choice(words) for _ in range(4)]
                recs.append((tok.encode(f" [code {key}: " + " ".join(vals) + "]", add_special_tokens=False),
                             tok.encode(f"\n[code {key}:", add_special_tokens=False),
                             tok.encode(" " + " ".join(vals) + "]", add_special_tokens=False)))
            else:
                key, vals, attr = rng.choice(words), [rng.choice(words) for _ in range(2)], attrs[j % len(attrs)]
                recs.append((tok.encode(f" The {attr} of {key} is " + " ".join(vals) + ".", add_special_tokens=False),
                             tok.encode(f"\nQuestion: What is the {attr} of {key}?\nAnswer:", add_special_tokens=False),
                             tok.encode(" " + " ".join(vals), add_special_tokens=False)))
        budget = L - sum(len(r[0]) for r in recs) - max(len(r[1]) + len(r[2]) for r in recs)
        body, hay, prev = d[:budget], [], 0
        for p, (rec, _, _) in zip(a.depths, recs):
            cut = int(p * budget)
            hay += body[prev:cut] + rec
            prev = cut
        hay += body[prev:]
        return hay, [(q + t, len(q)) for _, q, t in recs]

    def score(model, cache, probe) -> float:
        """Mean log p of probe[cue:] given the cached haystack + probe[:cue] (teacher-forced)."""
        span, cue = probe
        logits = decode_boundary(model, ids(span[:-1]), cache).logits[0].float()
        lp = torch.log_softmax(logits[cue - 1:], -1)
        tgt = torch.tensor(span[cue:], device=lp.device)
        return float(lp.gather(-1, tgt[:, None]).mean())

    out_path = Path(a.out)
    out = json.loads(out_path.read_text()) if out_path.exists() else {}

    def run(name, cache_fn):
        if name in out:
            return
        t0 = time.time()
        res = {str(L): [] for L in a.lengths}
        with torch.inference_mode():
            for d in docs:
                for L in a.lengths:
                    hay, spans = probes(d, L)
                    cache = cache_fn(hay)
                    res[str(L)].append([score(dst if name != "A alone" else src, cache, sp) for sp in spans])
                    del cache
        out[name] = res
        torch.cuda.empty_cache()
        out_path.write_text(json.dumps({**out, "_meta": {"prefill": a.prefill, "decode": a.decode, "span": S, "cue": C,
                                                          "depths": a.depths, "lengths": a.lengths, "n_docs": len(docs)}}))
        means = "  ".join(f"{L}: {sum(map(sum, v)) / sum(map(len, v)):.3f}" for L, v in res.items())
        print(f"[copy_probe] {name}: mean log p {means}  ({time.time() - t0:.0f}s)", flush=True)

    def native(model):
        return lambda hay: tuple((k, v) for k, v in to_legacy_cache(
            model(input_ids=ids(hay), use_cache=True, logits_to_keep=1).past_key_values))

    if not a.no_refs:
        run("B native", native(dst))
        run("A alone", native(src))
    for name, path in mappers:
        if name in out:
            continue
        art = load_mapper_artifact(path, device=a.device)

        def mapped(hay, art=art):
            cache = src(input_ids=ids(hay), use_cache=True, logits_to_keep=1).past_key_values
            return arm_mod.bridge_cache(src, dst, art, cache, bridge="mapped", source_rope=srope, target_rope=trope)

        run(name, mapped)
        del art
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
