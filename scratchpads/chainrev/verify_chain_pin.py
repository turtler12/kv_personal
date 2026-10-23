"""CPU checks of the built chain prompt-set pin and the sup1k_tok_chain recipe (branch chainrev). Run on the pod from
a checkout of the branch with KVT_HOT pointing at a hot tree that holds the pins (no GPU, no writes outside KVT_HOT):

    python scratchpads/chainrev/verify_chain_pin.py [--plan configs/pipelines/chainrev-8b.toml ...]

1. v1 rows byte-identical and in order; 2. every gold re-derived from its stored context (kvt.data.chain_gen.verify)
and no banned phrase in the generated text; RULER vt wording counted over the whole chain contexts; 3. the prompt set
loads (TOML provenance == pin manifest) and split_rows(1651, 129) has the same chain share in train and held-out;
4. the resolved sup1k_tok_chain recipe differs from sup1k_tok only in stage2.data.{prompts, n_train, n_heldout};
5. (--plan) each pipeline plans without errors; prints every fit node's digest (to compare keys across checkouts).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

PIN = "generic-selfstudy-chain-qwen3-v1"
RULER_VT = ("VAR ", "Find all variables", "assigned the value", "variable assignment", "chain(s) of", "assgined")


def _flat(x: object, pre: str = "") -> dict[str, object]:
    if isinstance(x, dict):
        out: dict[str, object] = {}
        for k, v in x.items():
            out.update(_flat(v, f"{pre}{k}."))
        return out
    return {pre[:-1]: x}


def check_pin() -> None:
    from kvt import paths
    from kvt.data import chain_gen as CH
    from kvt.data.prompts import load_prompt_set, split_rows

    hot = paths.hot(paths.data_rel(PIN))
    raw = [x for x in (hot / "contexts.jsonl").read_bytes().split(b"\n") if x]
    v1 = [x for x in (paths.hot(paths.data_rel("generic-selfstudy-v1")) / "contexts.jsonl").read_bytes().split(b"\n")
          if x]
    rows = [json.loads(x) for x in raw]
    base = [x for x, r in zip(raw, rows, strict=True) if r["family"] != "chain"]
    print(f"rows {len(rows)}; v1 rows byte-identical and in order: {base == v1} ({len(base)} of {len(v1)})")
    side = json.loads((hot / "chain_facts.json").read_text())
    by = {r["id"]: r for r in rows}
    bad, banned, ruler = 0, 0, Counter()
    for s in side:
        ctx = by[s["id"]]["context"]
        t = CH.ChainTask(s["style"], s["mode"], [b["text"] for b in s["blocks"]], s["ordered"], s["question"],
                         s["gold"], "\n", s["detail"])
        bad += bool(CH.verify(ctx, t))
        banned += bool(CH.banned_in(t))
        for p in RULER_VT:
            ruler[p] += (ctx + "\n\n" + s["question"]).count(p)
        assert by[s["id"]]["fill"] == {"question": s["question"]}
    print(f"chain rows {len(side)}: gold re-derived from the stored context OK for {len(side) - bad}; "
          f"rows with a banned phrase in generated text: {banned}")
    print(f"RULER vt wording anywhere in the chain contexts + questions (haystack incl.): {dict(ruler)}")
    print("style x mode:", dict(sorted(Counter((s["style"], s["mode"]) for s in side).items())))
    pset = load_prompt_set(PIN)
    train, held = split_rows(pset, n_train=1651, n_heldout=129)
    ct, ch = sum(r.family == "chain" for r in train), sum(r.family == "chain" for r in held)
    print(f"prompt set {pset.name} sha {pset.sha}: {len(pset.rows)} rows; train {len(train)} ({ct} chain, "
          f"{ct / len(train):.1%}), held-out {len(held)} ({ch} chain, {ch / len(held):.1%}); chain thinking "
          f"{ {r.thinking for r in pset.rows if r.family == 'chain'} }")


def check_recipe() -> None:
    from kvt.config.load import load_pair, to_dict

    pair = load_pair("qwen3-1.7b__qwen3-8b", maps=["sup1k_tok", "sup1k_tok_chain"])
    a, b = (_flat(to_dict(pair.maps[m])) for m in ("sup1k_tok", "sup1k_tok_chain"))
    diff = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    print("sup1k_tok -> sup1k_tok_chain resolved differences:")
    for k, v in diff.items():
        print(f"  {k}: {v[0]!r} -> {v[1]!r}")


def check_plans(pipelines: list[str], out_dir: str | None = None) -> None:
    from kvt.models.placement import Gpus
    from kvt.pipeline.dag import load_context, plan

    for p in pipelines:
        ctx = load_context(Path(p), gpus=Gpus.parse("4x141"))
        dag = plan(ctx)
        print(f"{p}: {len(dag.steps)} steps, plan errors {len(dag.errors())}")
        for e in dag.errors()[:5]:
            print("  ", e)
        for k, n in sorted(dag.steps.items(), key=lambda kv: kv[0].name):
            if k.kind == "fit":
                print(f"  fit {k.name}: digest {n.digest} out {n.spec.out}")
        keys = dag.output_keys()
        print(f"  output keys: {len(keys)}")
        if out_dir:
            (Path(out_dir) / (Path(p).stem + ".keys.json")).write_text(json.dumps(keys, indent=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", nargs="*", default=[])
    ap.add_argument("--only-plan", action="store_true")
    ap.add_argument("--keys-out", default=None, help="write each plan's output keys here (<pipeline>.keys.json)")
    a = ap.parse_args()
    if not a.only_plan:
        check_pin()
        check_recipe()
    check_plans(a.plan, a.keys_out)


if __name__ == "__main__":
    main()
