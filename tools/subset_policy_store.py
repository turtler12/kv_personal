"""Policy store for a run whose stage-2 corpus is a ROW SUBSET of the source run's corpus (arm LOGO-KK, report
1015_why_long_output.md §10.13: generic-selfstudy minus its Knights-and-Knaves rows): no generation.

The fit (kvt.distill.mixed_thinking_turns) looks its turns up per thinking group under a key of (prefixes, cap,
sampling, stop ids, seed, item keys = the row's index in the fit's [*train, *held-out] order). Dropping rows changes the
prefixes and re-indexes the rows, so the subset run's keys differ from the source's and it would SAMPLE again. This tool
writes the subset run's store files from the source run's cached turns, row matched by corpus row id (the same prompt
tokens are asserted), so the two arms supervise bitwise-identical turns on every shared row and the fit triggers no
generation. Same cap / sampling / stop ids / seed are asserted per group.

    python tools/subset_policy_store.py --src /root/r4/G2n8.json --dst /root/r4/G2n8nokk.json [--write]

Without --write: dry run (row counts, paths). With --write: writes the missing files, re-reads them, and re-runs the
fit's own lookup (mixed_thinking_turns with model=None: a store miss raises instead of sampling)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def row_ids(x: dict) -> list[str]:
    """Corpus row id of each fit index ([*train, *held-out] order, as distill_docs)."""
    from kvt.reasoning_corpus import parse_data, selfstudy_rows

    name = parse_data(x["d"].data)[0]
    n_tr, n_he = x["n_train"], x["n_heldout"]
    rows = selfstudy_rows(name, n_tr + n_he, None)
    order = rows[n_he:n_he + n_tr] + rows[:n_he]
    return [r["id"] for r in order]


def main(argv: list[str] | None = None) -> int:
    from truncate_policy_store import fit_inputs, valid

    from kvt.distill import mixed_thinking_turns, natural_policy_stats
    from kvt.registry import load_tokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="run config whose policy store files exist (e.g. G2n8.json)")
    ap.add_argument("--dst", required=True, help="run config whose corpus is a row subset (e.g. G2n8nokk.json)")
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    print(f"KVT_POLICY_STORE={os.environ.get('KVT_POLICY_STORE')}")
    tok = load_tokenizer(a.prefill)
    src, dst = fit_inputs(a.src, a.prefill, a.decode, tok), fit_inputs(a.dst, a.prefill, a.decode, tok)
    sid, did = row_ids(src), row_ids(dst)
    s_at = {r: i for i, r in enumerate(sid)}
    assert len(s_at) == len(sid), "source row ids not unique"
    missing = [r for r in did if r not in s_at]
    assert not missing, f"{len(missing)} destination rows not in the source (e.g. {missing[:3]})"
    m = [s_at[r] for r in did]  # destination fit index -> source fit index
    for i, j in enumerate(m):
        assert dst["prompts"][i] == src["prompts"][j] and dst["thinking"][i] == src["thinking"][j], f"row {did[i]}"
        assert dst["tails"][i] == src["tails"][j]
    # split membership is kept: a held-out row stays held-out, a train row stays train
    assert all((i >= dst["n_train"]) == (j >= src["n_train"]) for i, j in enumerate(m)), "split membership differs"
    dropped = Counter(sid[j].split(":")[1] for j in set(range(len(sid))) - set(m))
    print(f"rows: src {len(sid)} ({src['n_train']} + {src['n_heldout']}) -> dst {len(did)} ({dst['n_train']} + "
          f"{dst['n_heldout']}); dropped by source {dict(dropped)}")

    src_turn: dict[int, list[int]] = {}
    src_req = {r["flag"]: r for r in src["reqs"]}
    for rs in src["reqs"]:
        rec = json.loads(Path(rs["path"]).read_text())
        stop = set(rs["stop_ids"])
        assert rec["cont_len"] == rs["cap"] and rec["seed"] == 0 and rec["sampling"] == rs["sampling"] \
            and rec["stop"] == sorted(stop) and len(rec["continuations"]) == len(rs["idx"]), f"{rs['path']}: header"
        assert all(valid(c, rs["cap"], stop) for c in rec["continuations"]), f"{rs['path']}: invalid turn"
        src_turn.update(zip(rs["idx"], rec["continuations"]))
        rs["rec"] = rec
    for rd in dst["reqs"]:
        rs = src_req[rd["flag"]]
        for k in ("cap", "sampling", "stop_ids"):
            assert rd[k] == rs[k], f"thinking={rd['flag']}: {k} differs"
        turns = [src_turn[m[i]] for i in rd["idx"]]
        stop, cap = set(rd["stop_ids"]), rd["cap"]
        out = {"decode": rs["rec"]["decode"], "cont_len": cap, "seed": 0, "sampling": rd["sampling"],
               "continuations": turns, "stop": sorted(stop), "stats": natural_policy_stats(turns, cap, stop),
               "subset_of": rs["path"].name}
        print(f"thinking={rd['flag']}: {len(turns)} rows (src group {len(rs['idx'])}), cap {cap}\n"
              f"  src {rs['path'].name}\n  dst {rd['path']} ({'exists' if rd['path'].exists() else 'missing'})\n"
              f"  dst stats {out['stats']}")
        if a.write:
            p = rd["path"]
            if p.exists():
                assert json.loads(p.read_text())["continuations"] == turns, f"{p} exists with DIFFERENT turns"
                print("  already present, identical turns")
            else:
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(out))
                tmp.replace(p)
                print("  written")
            back = json.loads(p.read_text())["continuations"]
            assert back == [src_turn[m[i]] for i in rd["idx"]], "read-back mismatch"
            print(f"  verified: {len(back)} turns, each bitwise the source turn of the same corpus row")
    if a.write:
        tails, pol = mixed_thinking_turns(None, a.decode, tok, dst["prompts"], dst["thinking"],
                                          dst["d"].continuation_len)
        assert tails == dst["tails"] and pol == [src_turn[j] for j in m]
        print(f"fit lookup (mixed_thinking_turns, model=None): {len(pol)} turns from the store, no generation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
