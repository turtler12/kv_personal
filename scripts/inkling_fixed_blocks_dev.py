"""Evaluate original-position Small block KV and Mini-translated gaps with paired full-budget answers."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_fixed_blocks import MODES, chunks, collect_chunk, merge_global, native_work, standalone_ids
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_fixed_block_resume import available
from scripts.inkling_official_dev_screen import decode
from scripts.inkling_official_inventory import read, save, sha


def capture_order(plan, priority):
    items = plan["items"]
    if priority is None:
        return items
    by_uid = {j["uid"]: j for j in items}
    chosen = []
    for candidate in priority["items"]:
        original = by_uid[candidate["uid"]]
        assert original["boundary"]["input_ids"] == candidate["boundary"]["input_ids"]
        assert original["prefix_length"] == candidate["prefix_length"]
        assert original["boundary"]["native_head_tokens"] == candidate["boundary"]["native_head_tokens"]
        chosen.append(candidate["uid"])
    assert len(set(chosen)) == len(chosen) == 2
    return [by_uid[k] for k in chosen] + [j for j in items if j["uid"] not in chosen]


def prepared(a, engine, plan):
    llm, info = engine
    mapping = read(a.base / "base6/mapping.json")
    assert mapping["plan_sha256"] == plan["plan_sha256"]
    assert set(mapping["items"]) == {j["uid"] for j in plan["items"]}
    root = a.output / "small"
    variants = {}
    for mode in MODES:
        label = "blocks-" + mode
        case = a.output / label
        recipe = dict(
            name=label,
            block_tokens=1024,
            preceding_overlap=128,
            right_aligned=True,
            modulus=MODES[mode][1],
            kept_residues=MODES[mode][0],
            native_groups=MODES[mode][2],
            original_positions=True,
            selector=False,
            mode=mode,
            terminal="native final block local and short-convolution history",
            mapped=sha(a.base / "base6/mapping.json") if mode != "all-native" else None,
            code_sha256=sha(Path(collect_chunk.__code__.co_filename)),
        )
        save(case / "plan.json", plan)
        save(case / label / "variant.json", dict(recipe=recipe))
        save(case / label / "plan.json", plan)
        variants[mode] = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), items={})
    priority = read(a.priority_plan) if a.priority_plan else None
    ordered = capture_order(plan, priority)
    for j in ordered:
        n, h = j["prefix_length"], j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        uid = j["uid"]
        part = chunks(n, h)
        row = mapping["items"][uid]
        t = read_envelopes(a.base / "small", row["artifact"], info["identity"], ids)
        assert row["translation"]["source_visit_limit"] == 6
        base = {}
        exact = {}
        for rank, env in enumerate(t):
            for v in range(5, 48, 6):
                for s in ("cached_k", "cached_v"):
                    val = env["snapshot"]["states"][v]["groups"][s]
                    base[(rank, v, s)] = val.clone()
                    exact[(rank, v, s)] = torch.empty_like(val)
        captures = []
        for c in part:
            short = standalone_ids(ids, h, c)
            art = "block-" + digest([j["uid"], c.start, c.stop, short])
            art, existing = available(root, art, info["identity"], short)
            if existing is None:
                pilot.native_generate(
                    llm, short, {}, transfer=dict(inkling_action="capture", inkling_artifact=art), capture=True
                )
                pilot.wait_capture_receipts(root, art, 8)
            envs = read_envelopes(root, art, info["identity"], short)
            collect_chunk(exact, t, envs, c, h, n)
            captures.append(
                dict(
                    start=c.start,
                    stop=c.stop,
                    overlap_start=c.overlap_start,
                    from_end=c.from_end,
                    input_sha256=digest(short),
                    artifact=art,
                    rank_sha256=[e["rank_receipt"]["sha256"] for e in envs],
                )
            )
            del envs
        for mode, manifest in variants.items():
            for (rank, v, s), baseline in base.items():
                dest = t[rank]["snapshot"]["states"][v]["groups"][s]
                merge_global(dest, baseline, exact[rank, v, s], part, h, s, mode)
                if mode == "all-native":
                    assert torch.equal(dest, exact[rank, v, s])
            key = "fixed-" + digest([uid, manifest["mapper_digest"]])
            work = native_work(part, h, mode)
            key, receipts = available(root, key, info["identity"], ids)
            if receipts is None:
                saved = save_translated(root, key, t)
            else:
                saved = dict(rank_receipts=receipts, scope="verified existing offline publication")
            manifest["items"][uid] = dict(
                artifact=key,
                **saved,
                translation=dict(
                    source_identity=info["identity"] if mode == "all-native" else row["translation"]["source_identity"],
                    target_identity=info["identity"],
                    original_input_ids_sha256=j["boundary"]["input_ids_sha256"],
                    native_suffix_tokens=len(j["boundary"]["input_ids"]) - n,
                    mini_original_tokens=0 if mode == "all-native" else n,
                    head=h,
                    prefix=n,
                    **work,
                ),
                captures_digest=digest(captures),
            )
        save(
            a.output / "captures" / (digest(uid) + ".json"),
            dict(uid=uid, original_prefix_sha256=digest(ids), captures=captures),
        )
        # The speed canary needs only two complete immutable rank sets. Full answer decoding
        # still requires the separate all-twelve marker and follows the unmodified plan.
        for mode, manifest in variants.items():
            label = "blocks-" + mode
            save(a.output / label / label / "mapping.json", manifest)
        save(
            a.output / "prepared-items.json",
            dict(
                items=list(next(iter(variants.values()))["items"]),
                complete=len(next(iter(variants.values()))["items"]) == len(ordered),
                plan_sha256=plan["plan_sha256"],
                expected=len(ordered),
            ),
        )
        print("prepared", uid, len(part), flush=True)
    for mode, m in variants.items():
        label = "blocks-" + mode
        case = a.output / label
        save(case / label / "mapping.json", m)
        save(case / "mapping-complete.json", dict(n=len(plan["items"]), variants=[label]))
    save(a.output / "prepared.json", dict(complete=True, n=len(plan["items"]), modes=list(MODES)))


def run(a):
    plan = read(a.plan)
    pilot.check_plan(plan)
    assert len(plan["items"]) == 12 and read(a.base / "plan.json") == plan
    small = a.output / "small"
    settings = SimpleNamespace(
        arm="big",
        tp=8,
        batch_tokens=2048,
        gpu_memory_utilization=0.96,
        quality_batch=8,
        model=str(a.model),
        revision=a.revision,
        engine_config=a.engine_config,
        max_model_len=None,
    )
    engine = pilot.open_engine(settings, small, plan)
    if not (a.output / "prepared.json").is_file():
        prepared(a, engine, plan)
    results = []
    for mode in MODES:
        label = "blocks-" + mode
        case = a.output / label
        if not (case / "summary.json").is_file():
            if time.time() + a.minimum > a.deadline:
                break
            decode(
                SimpleNamespace(
                    root=case,
                    receiver_root=small,
                    model=a.model,
                    revision=a.revision,
                    engine_config=a.engine_config,
                    quality_batch=8,
                    followup_root=None,
                ),
                engine,
            )
        data = read(case / "summary.json")
        assert data["complete"] and len(data["rows"]) == 12
        results.append(
            dict(
                name=label,
                summary_sha256=sha(case / "summary.json"),
                scores=[r["scoring"]["score"] for r in data["rows"]],
            )
        )
        save(a.output / "progress.json", dict(cases=results))
        print("decoded", label, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "base", "model", "engine-config", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--priority-plan", type=Path)
    p.add_argument("--revision", default="885d78bfca61a7e9a498e33cfa7ad35850533b8c")
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--minimum", type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(8)
    run(args)
