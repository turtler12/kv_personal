"""Derive a SHORTER-cap policy store from an existing one: no new generation.

A run config whose stage 2 samples B's natural turns per thinking group (kvt.distill.mixed_thinking_requests: prompts-
only chat corpus, continuation_source policy, continuation_mode natural) looks its turns up in KVT_POLICY_STORE under a
key that includes the turn cap (continuation - len(tail)). A config that only LOWERS the cap (same prompts, same
streams, same sampling / stop ids / seed) would sample the same turns cut at the new cap: token t of row i is drawn
from row i's own stream whatever the budget (kvt.distill.policy_continuations). This tool writes that store file from
the source config's cached turns -- each turn truncated to the new cap -- so the two arms supervise identical tokens
(bitwise, not "up to GPU float differences") and the fit triggers no generation.

A turn that stopped (last token = a stop id) within the new cap is kept whole; a longer turn is cut to the cap (it then
has no stop token: "capped", exactly what natural sampling at that cap records). stop / stats are recomputed as
policy_continuations would write them (kvt.distill.natural_policy_stats); ``truncated_from`` records the source file.

    python tools/truncate_policy_store.py --src /root/r4/G2n8.json --dst /root/r4/G2n8sup1k.json [--write]

Without --write: dry run (paths, checks, token stats). With --write: writes the missing files, then re-runs the fit's
own lookup (kvt.distill.mixed_thinking_turns with model=None: a store miss would fail instead of generating)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def fit_inputs(rc_path: str, prefill: str, decode: str, tok) -> dict:
    """What distill_artifact builds before sampling (prompts-only chat corpus, natural policy, per-row thinking):
    prompts / thinking flags in [*train, *held-out] order, the mixed_thinking_requests and their store paths."""
    from kvt.distill import mixed_thinking_requests, policy_store_path
    from kvt.reasoning_corpus import distill_docs, row_thinking
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(rc_path).read_text()))
    d = rc.stage_configs()[1]
    if not (d.data.startswith("reasoning:") and d.chat_layout == "prompt" and d.continuation_mode == "natural"
            and d.continuation_source == "policy" and d.heldout_source != "student"):
        raise SystemExit(f"{rc_path}: not a natural-policy chat-prompt stage 2")
    tr, he, tr_c, he_c = distill_docs(d.data, tok, n_train=d.distill_docs, n_heldout=d.heldout_docs,
                                      cont_len=d.continuation_len, max_len=d.distill_seq_len,
                                      mode=d.continuation_mode, layout=d.chat_layout, draw_len=d.distill_draw_len,
                                      min_response=d.min_response)
    flags = row_thinking(d.data, n_train=d.distill_docs, n_heldout=d.heldout_docs)
    if flags is None:
        raise SystemExit(f"{rc_path}: corpus has no per-row thinking flags")
    if d.max_train_docs is not None:
        tr, tr_c = tr[: d.max_train_docs], tr_c[: d.max_train_docs]
    thinking = [*flags[0][: len(tr)], *flags[1]]
    conts = [*tr_c, *he_c]
    prompts = [x[:-conts[i]] for i, x in enumerate([*tr, *he])]
    tails, reqs = mixed_thinking_requests(tok, prompts, thinking, d.continuation_len)
    for r in reqs:
        r["path"] = policy_store_path(decode, r["prefixes"], r["cap"], seed=0, sampling=r["sampling"],
                                      stop_ids=r["stop_ids"], item_keys=r["item_keys"])
    return {"rc": rc, "d": d, "prompts": prompts, "thinking": thinking, "tails": tails, "reqs": reqs,
            "n_train": len(tr), "n_heldout": len(he)}


def valid(c: list[int], cap: int, stop: set[int]) -> bool:  # = policy_continuations' check (natural / stop mode)
    return 1 <= len(c) <= cap and (len(c) == cap or c[-1] in stop) and not any(t in stop for t in c[:-1])


def main(argv: list[str] | None = None) -> int:
    from kvt.distill import mixed_thinking_turns, natural_policy_stats
    from kvt.reasoning_corpus import parse_data, selfstudy_rows
    from kvt.registry import load_tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="run config whose policy store files exist (e.g. G2n8.json)")
    ap.add_argument("--dst", required=True, help="run config with a lower continuation cap (e.g. G2n8sup1k.json)")
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    print(f"KVT_POLICY_STORE={os.environ.get('KVT_POLICY_STORE')}")
    tok = load_tokenizer(a.prefill)
    src, dst = fit_inputs(a.src, a.prefill, a.decode, tok), fit_inputs(a.dst, a.prefill, a.decode, tok)

    # same rows, same order, same flags, same per-group prefixes / streams / sampling / stop ids: only the cap differs
    assert src["prompts"] == dst["prompts"] and src["thinking"] == dst["thinking"], "rows differ"
    assert (src["n_train"], src["n_heldout"]) == (dst["n_train"], dst["n_heldout"]), "train / held-out split differs"
    assert [r["flag"] for r in src["reqs"]] == [r["flag"] for r in dst["reqs"]]
    for rs, rd in zip(src["reqs"], dst["reqs"]):
        for k in ("idx", "prefixes", "sampling", "stop_ids", "item_keys"):
            assert rs[k] == rd[k], f"thinking={rs['flag']}: {k} differs"
        assert rd["cap"] <= rs["cap"], "the destination cap must not exceed the source cap"

    name = parse_data(dst["d"].data)[0]
    n_tr, n_he = dst["n_train"], dst["n_heldout"]
    rows = selfstudy_rows(name, n_tr + n_he, None)
    fam = [r["family"] for r in rows[n_he:n_he + n_tr]] + [r["family"] for r in rows[:n_he]]  # [*train, *held-out]
    sup = {"src": [0] * len(fam), "dst": [0] * len(fam)}
    cut = [False] * len(fam)

    for rs, rd in zip(src["reqs"], dst["reqs"]):
        rec = json.loads(Path(rs["path"]).read_text())
        conts, stop, cap = rec["continuations"], set(rd["stop_ids"]), rd["cap"]
        assert rec["cont_len"] == rs["cap"] and rec["seed"] == 0 and rec["sampling"] == rs["sampling"] \
            and rec["stop"] == sorted(rs["stop_ids"]) and len(conts) == len(rs["idx"]), f"{rs['path']}: header mismatch"
        assert all(valid(c, rs["cap"], stop) for c in conts), f"{rs['path']}: invalid source turn"
        new = [c[:cap] for c in conts]
        assert all(valid(c, cap, stop) for c in new) and all(n == c[:len(n)] for n, c in zip(new, conts))
        tail = len(dst["tails"][rd["idx"][0]])
        for i, c, n in zip(rd["idx"], conts, new):
            sup["src"][i], sup["dst"][i], cut[i] = tail + len(c), tail + len(n), len(n) < len(c)
        print(f"thinking={rd['flag']}: {len(new)} rows, cap {rs['cap']} -> {cap}; src {rs['path'].name}\n"
              f"  dst {rd['path']} ({'exists' if rd['path'].exists() else 'missing'})\n"
              f"  src stats {rec['stats']}\n  dst stats {natural_policy_stats(new, cap, stop)}")
        if a.write:
            out = {"decode": rec["decode"], "cont_len": cap, "seed": rec["seed"], "sampling": rec["sampling"],
                   "continuations": new, "stop": rec["stop"], "stats": natural_policy_stats(new, cap, stop),
                   "truncated_from": rs["path"].name}
            if rd["path"].exists():
                got = json.loads(rd["path"].read_text())
                assert got["continuations"] == new, f"{rd['path']} exists with DIFFERENT turns: refusing to overwrite"
                print("  already present, identical turns")
            else:
                tmp = rd["path"].with_suffix(".tmp")
                tmp.write_text(json.dumps(out))
                tmp.replace(rd["path"])
                print("  written")
            back = json.loads(rd["path"].read_text())["continuations"]
            assert len(back) == len(conts) and all(b == c[:cap] for b, c in zip(back, conts)), "read-back mismatch"
            print(f"  verified: {len(back)} rows in order, each = the first min(len, {cap}) source tokens")

    # token stats (supervised span per doc = tail + turn, as distill_artifact's conts)
    def table(which: str, idx: range) -> str:
        tot = sum(sup[which][i] for i in idx)
        by = Counter()
        for i in idx:
            by[fam[i]] += sup[which][i]
        return f"{tot:,} (" + ", ".join(f"{f} {by[f] / tot:.1%}" for f in sorted(by)) + ")"

    for label, idx in (("train", range(n_tr)), ("all", range(n_tr + n_he))):
        print(f"supervised tokens [{label}]: src {table('src', idx)}\n                       dst {table('dst', idx)}")
    n_by, cut_by = Counter(fam[:n_tr]), Counter(f for f, c in zip(fam[:n_tr], cut[:n_tr]) if c)
    print("train turns cut by the new cap: " + ", ".join(f"{f} {cut_by[f]}/{n_by[f]} ({cut_by[f] / n_by[f]:.0%})"
                                                         for f in sorted(n_by))
          + f"; total {sum(cut_by.values())}/{n_tr} ({sum(cut_by.values()) / n_tr:.0%})")

    if a.write:  # the fit's own lookup: model=None, so a store miss raises instead of sampling
        missing = [r["path"] for r in dst["reqs"] if not r["path"].exists()]
        assert not missing, f"missing {missing}"
        tails, pol = mixed_thinking_turns(None, a.decode, tok, dst["prompts"], dst["thinking"],
                                          dst["d"].continuation_len)
        assert tails == dst["tails"] and len(pol) == len(fam)
        assert [len(t) + len(c) for t, c in zip(tails, pol)] == sup["dst"]
        print(f"fit lookup (mixed_thinking_turns, model=None): {len(pol)} turns from the store, no generation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
