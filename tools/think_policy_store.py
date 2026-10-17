"""Policy store for arm H2 (sup1k-think, report 1015_why_long_output.md §10.12): the run whose corpus turns EVERY row
thinking-on (generic-selfstudy-think) reuses the source run's thinking-on turns and samples only the flipped rows.

The fit (kvt.distill.mixed_thinking_turns) looks its turns up per thinking group under a key of (prefixes, cap,
sampling, stop ids, seed, item keys). With every row thinking-on there is ONE group: all rows, prefix = prompt + TAIL,
cap = continuation - len(TAIL), Qwen3 thinking sampling, item key = the row's fit index. For the rows that were already
thinking-on in the source run (sup1k), that is exactly the source's thinking-on request (same prompt + tail, cap,
sampling, stop ids, per-row stream str(i)) -> their turns are REUSED bitwise; only the flipped (formerly thinking-off)
rows are sampled, by the fit's own function (policy_continuations, same seed / streams / cap / sampling), into their own
store file. ``compose`` then writes the combined file at the key the fit looks up, so the fit triggers no generation.

    python tools/think_policy_store.py plan     --src /root/r4/G2n8sup1k.json --dst /root/r4/G2n8sup1kthink.json
    python tools/think_policy_store.py generate --src ... --dst ...  [--device cuda:0]   # GPU: the flipped rows only
    python tools/think_policy_store.py compose  --src ... --dst ... [--write]             # CPU: combined store + lookup
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def inputs(a: argparse.Namespace) -> dict:
    from truncate_policy_store import fit_inputs

    from kvt.distill import policy_store_path
    from kvt.registry import load_tokenizer

    tok = load_tokenizer(a.prefill)
    src, dst = fit_inputs(a.src, a.prefill, a.decode, tok), fit_inputs(a.dst, a.prefill, a.decode, tok)
    assert src["prompts"] == dst["prompts"], "prompts differ"
    assert (src["n_train"], src["n_heldout"]) == (dst["n_train"], dst["n_heldout"]), "split differs"
    assert all(dst["thinking"]), "destination: not every row thinking-on"
    s_on = [r for r in src["reqs"] if r["flag"]]
    s_off = [r for r in src["reqs"] if not r["flag"]]
    assert len(s_on) == 1 and len(s_off) == 1 and len(dst["reqs"]) == 1 and dst["reqs"][0]["flag"]
    s_on, s_off, d = s_on[0], s_off[0], dst["reqs"][0]
    n = len(dst["prompts"])
    assert d["idx"] == list(range(n)) and d["item_keys"] == [str(i) for i in range(n)]
    assert (d["cap"], d["sampling"], d["stop_ids"]) == (s_on["cap"], s_on["sampling"], s_on["stop_ids"]), \
        "cap / sampling / stop ids differ from the source's thinking-on group"
    for j, i in enumerate(s_on["idx"]):  # the reused rows: identical prefix (prompt + TAIL) and stream key
        assert d["prefixes"][i] == s_on["prefixes"][j] and d["item_keys"][i] == s_on["item_keys"][j]
    flip = list(s_off["idx"])
    new = {"idx": flip, "prefixes": [d["prefixes"][i] for i in flip], "item_keys": [str(i) for i in flip]}
    new["path"] = policy_store_path(a.decode, new["prefixes"], d["cap"], seed=0, sampling=d["sampling"],
                                    stop_ids=d["stop_ids"], item_keys=new["item_keys"])
    print(f"KVT_POLICY_STORE={os.environ.get('KVT_POLICY_STORE')}\n"
          f"rows {n}: reused {len(s_on['idx'])} (source thinking-on {s_on['path'].name}, "
          f"{'exists' if s_on['path'].exists() else 'MISSING'}), new {len(flip)} (formerly thinking-off)\n"
          f"cap {d['cap']} (continuation {dst['d'].continuation_len} - tail {len(dst['tails'][0])}), sampling "
          f"{d['sampling']}, stop {sorted(d['stop_ids'])}\n"
          f"new rows' store file: {new['path']} ({'exists' if new['path'].exists() else 'missing'})\n"
          f"fit lookup file: {d['path']} ({'exists' if d['path'].exists() else 'missing'})", flush=True)
    return {"tok": tok, "src": src, "dst": dst, "s_on": s_on, "d": d, "new": new}


def cmd_generate(a: argparse.Namespace) -> None:
    from kvt.distill import policy_continuations
    from kvt.registry import load_model

    x = inputs(a)
    m = load_model(a.decode, device=a.device, dtype="bfloat16")
    got = policy_continuations(m.model, a.decode, x["new"]["prefixes"], x["d"]["cap"], seed=0,
                               sampling=x["d"]["sampling"], stop_ids=x["d"]["stop_ids"],
                               item_keys=x["new"]["item_keys"])
    print(f"generated / loaded {len(got)} turns -> {x['new']['path']}", flush=True)


def cmd_compose(a: argparse.Namespace) -> None:
    from truncate_policy_store import valid

    from kvt.distill import mixed_thinking_turns, natural_policy_stats

    x = inputs(a)
    d, s_on, new = x["d"], x["s_on"], x["new"]
    cap, stop = d["cap"], set(d["stop_ids"])
    rec_on = json.loads(Path(s_on["path"]).read_text())
    rec_new = json.loads(Path(new["path"]).read_text())
    for rec, req, nm in ((rec_on, s_on, "reused"), (rec_new, new, "new")):
        assert rec["cont_len"] == cap and rec["seed"] == 0 and rec["sampling"] == d["sampling"] \
            and rec["stop"] == sorted(stop) and len(rec["continuations"]) == len(req["idx"]), f"{nm}: header mismatch"
        assert all(valid(c, cap, stop) for c in rec["continuations"]), f"{nm}: invalid turn"
    turns: list = [None] * len(d["idx"])
    for i, c in zip(s_on["idx"], rec_on["continuations"]):
        turns[i] = c
    for i, c in zip(new["idx"], rec_new["continuations"]):
        turns[i] = c
    assert all(t is not None for t in turns)
    out = {"decode": a.decode, "cont_len": cap, "seed": 0, "sampling": d["sampling"], "continuations": turns,
           "stop": sorted(stop), "stats": natural_policy_stats(turns, cap, stop),
           "composed_from": {"reused": s_on["path"].name, "new": new["path"].name}}
    fam = {}
    from kvt.reasoning_corpus import selfstudy_rows

    rows = selfstudy_rows("generic-selfstudy", x["dst"]["n_train"] + x["dst"]["n_heldout"], None)
    nh = x["dst"]["n_heldout"]
    order = rows[nh:] + rows[:nh]
    for i, t in enumerate(turns):
        f = order[i]["family"]
        st = fam.setdefault(f, {"n": 0, "tokens": 0, "capped": 0})
        st["n"] += 1
        st["tokens"] += len(t)
        st["capped"] += not (t and t[-1] in stop)
    print("turn stats by family (mean tokens, capped):",
          {f: (round(v["tokens"] / v["n"]), f"{v['capped']}/{v['n']}") for f, v in fam.items()}, flush=True)
    if a.write:
        p = d["path"]
        if p.exists():
            assert json.loads(p.read_text())["continuations"] == turns, f"{p} exists with DIFFERENT turns"
            print(f"{p} already present, identical turns")
        else:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(out))
            tmp.replace(p)
            print(f"written {p}")
        back = json.loads(p.read_text())["continuations"]
        assert [back[i] for i in s_on["idx"]] == rec_on["continuations"], "reused turns not identical"
        tails, pol = mixed_thinking_turns(None, a.decode, x["tok"], x["dst"]["prompts"], x["dst"]["thinking"],
                                          x["dst"]["d"].continuation_len)
        assert pol == turns and all(t == x["dst"]["tails"][0] for t in tails)
        print(f"fit lookup (mixed_thinking_turns, model=None): {len(pol)} turns from the store, no generation; "
              f"{len(s_on['idx'])} reused bitwise, {len(new['idx'])} new")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "generate", "compose"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.cmd == "plan":
        inputs(a)
    elif a.cmd == "generate":
        cmd_generate(a)
    else:
        cmd_compose(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
