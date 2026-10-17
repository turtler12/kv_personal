"""Policy store for a run whose stage-2 corpus is a ROW SUPERSET of the source run's corpus (arm sup1k+ctab, report
1015_why_long_output.md §10.16: generic-selfstudy + 276 constraint-table rows): reuse every source turn, sample only
the new rows.

The fit (kvt.distill.mixed_thinking_turns) looks its turns up per thinking group under a key of (prefixes, cap,
sampling, stop ids, seed, item keys = the row's index in the fit's [*train, *held-out] order). Adding rows changes the
prefixes and re-indexes the rows, so the superset run's keys differ from the source's. This tool:

* ``plan``: matches every destination row to a source row by corpus row id (same prompt tokens, thinking flag and tail
  asserted; split membership kept); rows with no source row are NEW;
* ``generate`` (GPU): samples the NEW rows of each thinking group with the fit's own function (policy_continuations:
  seed 0, the group's cap / sampling / stop ids, item keys = their destination fit indices -> the same per-row streams
  the fit would use) into their own store file;
* ``compose``: writes each destination group's store file (reused source turns bitwise + the new turns) and re-runs the
  fit's own lookup (model=None: a store miss raises instead of sampling).

    python tools/superset_policy_store.py plan|generate|compose --src /root/r4/G2n8sup1k.json \\
        --dst /root/r4/G2n8sup1kctab.json [--device cuda:0] [--write]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def inputs(a: argparse.Namespace) -> dict:
    from subset_policy_store import row_ids
    from truncate_policy_store import fit_inputs, valid

    from kvt.distill import policy_store_path
    from kvt.registry import load_tokenizer

    print(f"KVT_POLICY_STORE={os.environ.get('KVT_POLICY_STORE')}")
    tok = load_tokenizer(a.prefill)
    src, dst = fit_inputs(a.src, a.prefill, a.decode, tok), fit_inputs(a.dst, a.prefill, a.decode, tok)
    sid, did = row_ids(src), row_ids(dst)
    s_at = {r: i for i, r in enumerate(sid)}
    assert len(s_at) == len(sid) and len(set(did)) == len(did), "row ids not unique"
    assert set(sid) <= set(did), "destination is not a superset of the source"
    m = {i: s_at[r] for i, r in enumerate(did) if r in s_at}  # dst fit index -> src fit index
    for i, j in m.items():
        assert dst["prompts"][i] == src["prompts"][j] and dst["thinking"][i] == src["thinking"][j], f"row {did[i]}"
        assert dst["tails"][i] == src["tails"][j]
        assert (i >= dst["n_train"]) == (j >= src["n_train"]), f"row {did[i]}: split membership differs"
    new_idx = [i for i in range(len(did)) if i not in m]
    print(f"rows: src {len(sid)} ({src['n_train']} + {src['n_heldout']}) -> dst {len(did)} ({dst['n_train']} + "
          f"{dst['n_heldout']}); reused {len(m)}, new {len(new_idx)} "
          f"(by source {dict(Counter(did[i].split(':')[1] for i in new_idx))}, held-out "
          f"{sum(i >= dst['n_train'] for i in new_idx)})")
    src_turn: dict[int, list[int]] = {}
    src_req = {r["flag"]: r for r in src["reqs"]}
    for rs in src["reqs"]:
        rec = json.loads(Path(rs["path"]).read_text())
        stop = set(rs["stop_ids"])
        assert rec["cont_len"] == rs["cap"] and rec["seed"] == 0 and rec["sampling"] == rs["sampling"] \
            and rec["stop"] == sorted(stop) and len(rec["continuations"]) == len(rs["idx"]), f"{rs['path']}: header"
        assert all(valid(c, rs["cap"], stop) for c in rec["continuations"]), f"{rs['path']}: invalid turn"
        src_turn.update(zip(rs["idx"], rec["continuations"]))
    groups = []
    for rd in dst["reqs"]:
        rs = src_req.get(rd["flag"])
        if rs is not None:
            for k in ("cap", "sampling", "stop_ids"):
                assert rd[k] == rs[k], f"thinking={rd['flag']}: {k} differs from the source group"
        pos = {i: q for q, i in enumerate(rd["idx"])}
        nw = [i for i in rd["idx"] if i not in m]
        new = {"idx": nw, "prefixes": [rd["prefixes"][pos[i]] for i in nw], "item_keys": [str(i) for i in nw]}
        assert new["item_keys"] == [rd["item_keys"][pos[i]] for i in nw]  # = the fit's own stream keys
        new["path"] = policy_store_path(a.decode, new["prefixes"], rd["cap"], seed=0, sampling=rd["sampling"],
                                        stop_ids=rd["stop_ids"], item_keys=new["item_keys"]) if nw else None
        groups.append({"rd": rd, "new": new})
        print(f"thinking={rd['flag']}: {len(rd['idx'])} rows = {len(rd['idx']) - len(nw)} reused + {len(nw)} new; "
              f"cap {rd['cap']}\n  new rows' file: {new['path']} "
              f"({'exists' if new['path'] and new['path'].exists() else 'missing' if nw else '-'})\n"
              f"  fit lookup file: {rd['path']} ({'exists' if rd['path'].exists() else 'missing'})", flush=True)
    return {"tok": tok, "src": src, "dst": dst, "m": m, "src_turn": src_turn, "groups": groups}


def cmd_generate(a: argparse.Namespace) -> None:
    from kvt.distill import policy_continuations
    from kvt.registry import load_model

    x = inputs(a)
    todo = [g for g in x["groups"] if g["new"]["idx"]]
    if not todo:
        return
    mdl = load_model(a.decode, device=a.device, dtype="bfloat16")
    for g in todo:
        rd, new = g["rd"], g["new"]
        got = policy_continuations(mdl.model, a.decode, new["prefixes"], rd["cap"], seed=0, sampling=rd["sampling"],
                                   stop_ids=rd["stop_ids"], item_keys=new["item_keys"])
        print(f"thinking={rd['flag']}: generated / loaded {len(got)} new turns -> {new['path']}", flush=True)


def cmd_compose(a: argparse.Namespace) -> None:
    from truncate_policy_store import valid

    from kvt.distill import mixed_thinking_turns, natural_policy_stats

    x = inputs(a)
    m, src_turn = x["m"], x["src_turn"]
    want: dict[int, list[int]] = {}
    for g in x["groups"]:
        rd, new = g["rd"], g["new"]
        cap, stop = rd["cap"], set(rd["stop_ids"])
        newt = {}
        if new["idx"]:
            rec = json.loads(Path(new["path"]).read_text())
            assert rec["cont_len"] == cap and rec["seed"] == 0 and rec["sampling"] == rd["sampling"] \
                and rec["stop"] == sorted(stop) and len(rec["continuations"]) == len(new["idx"]), "new: header"
            assert all(valid(c, cap, stop) for c in rec["continuations"]), "new: invalid turn"
            newt = dict(zip(new["idx"], rec["continuations"]))
        turns = [src_turn[m[i]] if i in m else newt[i] for i in rd["idx"]]
        want.update(zip(rd["idx"], turns))
        out = {"decode": a.decode, "cont_len": cap, "seed": 0, "sampling": rd["sampling"], "continuations": turns,
               "stop": sorted(stop), "stats": natural_policy_stats(turns, cap, stop),
               "composed_from": {"reused": "source run's store", "new": new["path"].name if new["path"] else None}}
        if new["idx"]:
            print(f"thinking={rd['flag']}: new-row stats {natural_policy_stats(list(newt.values()), cap, stop)}")
        if a.write:
            p = rd["path"]
            if p.exists():
                assert json.loads(p.read_text())["continuations"] == turns, f"{p} exists with DIFFERENT turns"
                print(f"  {p.name} already present, identical turns")
            else:
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(out))
                tmp.replace(p)
                print(f"  written {p}")
    if a.write:
        tails, pol = mixed_thinking_turns(None, a.decode, x["tok"], x["dst"]["prompts"], x["dst"]["thinking"],
                                          x["dst"]["d"].continuation_len)
        assert tails == x["dst"]["tails"] and pol == [want[i] for i in range(len(pol))]
        assert all(pol[i] == src_turn[j] for i, j in m.items())
        print(f"fit lookup (mixed_thinking_turns, model=None): {len(pol)} turns from the store, no generation; "
              f"{len(m)} reused bitwise from the source run, {len(pol) - len(m)} new")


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
    {"plan": inputs, "generate": cmd_generate, "compose": cmd_compose}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
