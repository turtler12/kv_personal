"""Round-5 side check (critic round 2, report 1015 §10.16): on which token classes do the hazard events (8B-native
p < .01 of the token the map's trajectory sampled) fall along ZebraLogic own trajectories? CPU only: the existing 8k
ZebraLogic-50 readouts (per-token own_kl / own_natp, tools/why_long_output.py readout) + the maps' merged eval rows,
re-tokenized exactly as the readout did (tok.encode(text)[:8192]).

Token classes (by the word the token belongs to):
  value    -- an attribute value listed in the puzzle context (the backticked values, e.g. `Arnold`, `cherry`)
  position -- house / position words and numerals 1..6 / first..sixth / left / right / next / between
  clue     -- 'clue' / 'clues' and the numeral right after it
  other    -- everything else
Reports per class: share of tokens, of all hazard events, of the FIRST hazard event per trajectory (and the first 3), and
of own KL; enrichment = event share / token share.

    python tools/round5_tokclass.py --maps G2n8 G2n8sup1k
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REASON = "/dev/shm/why_long_store/reason/zebralogic/1.7B-to-8B"
POS_WORDS = {"house", "houses", "position", "positions", "left", "right", "next", "between", "adjacent", "first", "second",
             "third", "fourth", "fifth", "sixth", "1", "2", "3", "4", "5", "6"}
CLASSES = ("value", "position", "clue", "other")


def word_spans(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0).lower()) for m in re.finditer(r"[A-Za-z]+|\d+", text)]


def classify(text: str, offsets: list[tuple[int, int]], values: set[str]) -> list[str]:
    spans = word_spans(text)
    cls_of_word = []
    for k, (_, _, w) in enumerate(spans):
        if w in values:
            c = "value"
        elif w in ("clue", "clues") or (w.isdigit() and k > 0 and spans[k - 1][2] in ("clue", "clues")):
            c = "clue"
        elif w in POS_WORDS:
            c = "position"
        else:
            c = "other"
        cls_of_word.append(c)
    starts = np.array([s for s, _, _ in spans]) if spans else np.zeros(0, int)
    ends = np.array([e for _, e, _ in spans]) if spans else np.zeros(0, int)
    out = []
    for a, b in offsets:
        # the word overlapping this token's character span (first overlap); none -> other (punctuation / space)
        j = np.searchsorted(ends, a, side="right")
        c = "other"
        if j < len(spans) and starts[j] < b:
            c = cls_of_word[j]
        out.append(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--readout-root", default="/root/why_long/readout/zebralogic")
    a = ap.parse_args()
    from why_long_output import arm_rows

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt.registry import load_tokenizer

    tok = load_tokenizer("8B")
    items = R.REASON_BENCHES["zebralogic"].load()[:a.n]
    by_id = {it.id: it for it in items}
    for m in a.maps:
        rows = arm_rows("zebralogic", f"{REASON}/A-_B@file_{m}-*.jsonl", by_id)
        tokc = {c: 0 for c in CLASSES}
        evc = {c: 0 for c in CLASSES}
        first = {c: 0 for c in CLASSES}
        first3 = {c: 0 for c in CLASSES}
        klc = {c: 0.0 for c in CLASSES}
        late_ev = {c: 0 for c in CLASSES}
        late_tok = {c: 0 for c in CLASSES}
        n_traj = 0
        for j, it in enumerate(items):
            with np.load(Path(a.readout_root) / f"{m}_8k" / f"{j:03d}.npz") as z:
                if f"{m}_8k.own_natp" not in z.files:
                    continue
                natp, okl = z[f"{m}_8k.own_natp"], z[f"{m}_8k.own_kl"]
            text = rows[it.id]["text"]
            ids = tok.encode(text, add_special_tokens=False)[:8192]
            if len(ids) != len(natp):
                print(f"  skip {it.id}: {len(ids)} tokens vs readout {len(natp)}")
                continue
            # character offsets of each token by incremental decoding (exact for this tokenizer's byte-level BPE)
            offs, pos = [], 0
            pieces = [tok.decode([t]) for t in ids]
            for p in pieces:
                offs.append((pos, pos + len(p)))
                pos += len(p)
            dec = "".join(pieces)
            values = {v.lower() for v in re.findall(r"`([^`]+)`", it.context) for v in re.findall(r"[A-Za-z]+|\d+", v)}
            cls = classify(dec, offs, values)
            ev = np.where(natp < 0.01)[0]
            n_traj += 1
            for t, c in enumerate(cls):
                tokc[c] += 1
                klc[c] += float(okl[t])
                if t >= 1024:
                    late_tok[c] += 1
            for k, t in enumerate(ev):
                evc[cls[t]] += 1
                if t >= 1024:
                    late_ev[cls[t]] += 1
                if k == 0:
                    first[cls[t]] += 1
                if k < 3:
                    first3[cls[t]] += 1
        T, E, F1, F3, K = (sum(d.values()) for d in (tokc, evc, first, first3, klc))
        LE, LT = sum(late_ev.values()), sum(late_tok.values())
        print(f"\n## {m}: {n_traj} trajectories, {T} tokens, {E} hazard events ({1000 * E / max(T, 1):.2f} / 1k)")
        print("| class | token share | all events (enrich) | first event (enrich) | first 3 (enrich) | late 1k+ events (enrich vs late tokens) | own KL share (enrich) |")
        print("|---|---|---|---|---|---|---|")
        for c in CLASSES:
            ts = tokc[c] / max(T, 1)
            lts = late_tok[c] / max(LT, 1)
            f = lambda x, tot, base: f"{x / max(tot, 1):.3f} ({(x / max(tot, 1)) / base:.2f}×)" if base > 0 else "–"
            print(f"| {c} | {ts:.3f} | {f(evc[c], E, ts)} | {f(first[c], F1, ts)} | {f(first3[c], F3, ts)} | "
                  f"{f(late_ev[c], LE, lts)} | {klc[c] / max(K, 1e-9):.3f} ({(klc[c] / max(K, 1e-9)) / ts:.2f}×) |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
