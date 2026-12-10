"""Apply the frozen token-transition residual to the 12 paired development prefixes."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import digest
from kvt_vllm.inkling_transition_memory import lookup, restore, transition, tweak
from scripts.inkling_dev_prefix_adapt import states
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    meta = read(a.weights / "index.json")
    assert meta["complete"] and meta["weight_sha256"] == sha(a.weights / "weights.pt")
    assert meta["contract"] == sha(a.weights / "contract.json") and meta["held"] == sha(a.weights / "held.json")
    assert read(a.weights / "contract.json")["base"] == sha(a.ridge / "index.json")
    score = meta["means"]

    def loss(arm):
        return score[arm][0] + 0.025 * score[arm][1]

    mode = min(("both", "key", "value", "unigram"), key=loss)
    a.output.mkdir(parents=True, exist_ok=False)
    if loss(mode) >= min(loss("base"), loss("shuffled")):
        save(a.output / "mapping-complete.json", dict(n=0, variants=[], reason="held native-query control"))
        return
    w = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    plan = read(a.base / "plan.json")
    check_plan(plan)
    base = read(a.base / "base6/mapping.json")
    assert base["plan_sha256"] == plan["plan_sha256"] and len(plan["items"]) == 12
    name = "mini-transition-" + mode
    recipe = dict(
        name=name,
        weights=meta["weight_sha256"],
        base=sha(a.base / "base6/mapping.json"),
        plan=plan["plan_sha256"],
        calibration=meta["held"],
        code=sha(Path(__file__)),
        mapping_code=sha(Path(__file__).parents[1] / "kvt_vllm/inkling_transition_memory.py"),
        source="six Mini visits at all original positions",
        selector=False,
        uses_question=False,
    )
    gains = w["unigram_gain"].clone(), w["bigram_gain"].clone()
    if mode in ("key", "value"):
        skip = 1 if mode == "key" else 0
        for g in gains:
            g[skip] = 0
    if mode == "unigram":
        gains[1].zero_()
    m = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), recipe=recipe, items={})
    save(a.output / "plan.json", plan)
    save(a.output / name / "plan.json", plan)
    save(a.output / name / "variant.json", dict(recipe=recipe))
    for j in plan["items"]:
        uid = j["uid"]
        n = j["prefix_length"]
        h = j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        r = base["items"][uid]
        tr = r["translation"]
        assert tr["source_visit_limit"] == 6 and tr["target_input_ids_sha256"] == digest(ids)
        env = read_envelopes(a.base / "small", r["artifact"], tr["target_identity"], ids)
        initial = states(env, n)
        tokens = torch.tensor(ids, dtype=torch.long)
        pairs = transition(tokens)
        for ix in torch.arange(h, n).split(512):
            x = tweak(initial[ix], restore(lookup(tokens[ix], w["unigrams"]), w["basis"]), gains[0])
            initial[ix] = tweak(x, restore(lookup(pairs[ix], w["bigrams"]), w["basis"]), gains[1])
        rows = initial.view(n, 16, 8, 128)
        for rank, e in enumerate(env):
            for bank in range(8):
                for i, state in enumerate(("cached_k", "cached_v")):
                    e["snapshot"]["states"][6 * bank + 5]["groups"][state].flatten(1).copy_(rows[:, 2 * bank + i, rank])
        art = "transition-" + digest([uid, m["mapper_digest"]])
        m["items"][uid] = dict(
            artifact=art,
            **save_translated(a.output / "small", art, env),
            translation=dict(
                source_identity=tr["source_identity"],
                target_identity=tr["target_identity"],
                original_prefix_sha256=digest(ids),
                mini_original_tokens=n,
                native_opening_tokens=h,
            ),
        )
        print("mapped", uid, flush=True)
    save(a.output / name / "mapping.json", m)
    save(a.output / "mapping-complete.json", dict(n=12, variants=[name]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "ridge", "weights", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
