"""Oracle-only native state swaps on unchanged real development questions.

These artifacts contain full native Small prefix work. They are diagnostic
controls, ineligible for deployment, retention promotion, or speedup claims.
"""

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_replay_batch as replay
from kvt_vllm.inkling_fixed_tail_quality import score
from kvt_vllm.inkling_map import save_translated
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank, verify_ranks

VARIANTS = ["native_all", "native_global_k", "native_global_v", "native_global_kv", "native_local_conv"] + [
    f"native_global{v}" for v in (23, 29, 35, 41, 47)
]


def read(path):
    return json.loads(path.read_text())


def selected(variant, visit, state):
    assert variant in VARIANTS
    global_layer = visit % 6 == 5
    if variant == "native_all":
        return True
    if variant == "native_local_conv":
        return not global_layer or state.startswith("conv_")
    if variant == "native_global_k":
        return global_layer and state == "cached_k"
    if variant == "native_global_v":
        return global_layer and state == "cached_v"
    if variant == "native_global_kv":
        return global_layer and state in ("cached_k", "cached_v")
    return visit == int(variant.removeprefix("native_global")) and state in ("cached_k", "cached_v")


def replace_states(mapped, native, variant):
    assert mapped["identity"] == native["identity"] and mapped["prefix_sha256"] == native["prefix_sha256"]
    a, b = mapped["snapshot"], native["snapshot"]
    for key in ("rank", "world", "prefix_length", "signature"):
        assert digest(a[key]) == digest(b[key]), key
    result = copy.deepcopy(mapped)
    changed = []
    for visit, (dst, src) in enumerate(zip(result["snapshot"]["states"], b["states"], strict=True)):
        for key in ("kv_start", "conv_start"):
            assert dst[key] == src[key], key
        assert dst["groups"].keys() == src["groups"].keys()
        for state, target in dst["groups"].items():
            reference = src["groups"][state]
            assert target.shape == reference.shape and target.dtype == reference.dtype
            if selected(variant, visit, state):
                target.copy_(reference)
                assert torch.equal(target, reference)
                changed.append([visit, state])
    return result, changed


@torch.inference_mode()
def prepare(a):
    plan, baseline, teacher = read(a.plan), read(a.mapping), read(a.teacher / "summary.json")
    pilot.check_plan(plan)
    assert baseline["plan_sha256"] == plan["plan_sha256"] and teacher["complete"]
    assert len(plan["items"]) == 4 and all(j["generation"]["max_tokens"] == 2048 for j in plan["items"])
    refs = {r["uid"]: r for r in teacher["records"]}
    assert set(refs) == {j["uid"] for j in plan["items"]}
    a.root.mkdir(parents=True, exist_ok=False)
    atomic_write(a.root / "plan.json", plan)
    policies, mappings = {}, {}
    for variant in a.variants:
        (a.root / variant).mkdir()
        policy = dict(
            format="inkling-realdev-native-state-oracle-v1",
            variant=variant,
            oracle_only=True,
            deployable=False,
            baseline_mapping_sha256=file_digest(a.mapping),
            native_reference_sha256=file_digest(a.teacher / "summary.json"),
            source_sha256=file_digest(Path(__file__)),
            original_plan_sha256=plan["plan_sha256"],
        )
        policies[variant] = policy
        mappings[variant] = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(policy), items={})
        atomic_write(a.root / variant / "plan.json", plan)
        atomic_write(a.root / variant / "variant.json", policy)
    for job in plan["items"]:
        uid, ref, entry = job["uid"], refs[job["uid"]], baseline["items"][job["uid"]]
        ids, end = job["boundary"]["input_ids"], job["prefix_length"]
        assert ref["original_input_ids_sha256"] == digest(ids) and ref["prefix_sha256"] == digest(ids[:end])
        rank_refs = sorted(ref["native"], key=lambda r: r["rank"])
        assert [r["rank"] for r in rank_refs] == list(range(8))
        native = []
        for r in rank_refs:
            path = a.teacher / r["file"]
            assert file_digest(path) == r["sha256"]
            native.append(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
        ranks = verify_ranks(a.receiver_root, entry["artifact"], native[0]["identity"], end, digest(ids[:end]), 8)
        mapped = [
            dict(
                identity=r["identity"],
                prefix_sha256=r["prefix_sha256"],
                snapshot=load_rank(a.receiver_root, entry["artifact"], r),
            )
            for r in ranks
        ]
        for variant in a.variants:
            targets = []
            for before, truth in zip(mapped, native, strict=True):
                changed, names = replace_states(before, truth, variant)
                changed["snapshot"]["oracle"] = dict(
                    policy=policies[variant],
                    replaced_groups=names,
                    native_rank_sha256=rank_refs[truth["snapshot"]["rank"]]["sha256"],
                )
                targets.append(changed)
            artifact = "oracle-" + digest([policies[variant], uid])
            translation = {**entry["translation"], "oracle": policies[variant], "oracle_replaced_groups": names}
            mappings[variant]["items"][uid] = dict(
                artifact=artifact,
                translation=translation,
                oracle_only=True,
                **save_translated(a.root / "small", artifact, targets),
            )
            atomic_write(a.root / variant / "mapping.json", mappings[variant])
        print("prepared", uid, flush=True)
    atomic_write(a.root / "mapping-complete.json", dict(complete=True, variants=a.variants, oracle_only=True))


def decode(a, engine=None):
    plan = read(a.root / "plan.json")
    prepared = read(a.root / "mapping-complete.json")
    assert prepared["complete"] and set(a.variants) <= set(prepared["variants"])
    settings = SimpleNamespace(
        plan=a.root / "plan.json",
        directory=a.root,
        arms=["mapped"],
        model=str(a.model),
        revision=a.revision,
        tp=8,
        batch_tokens=2048,
        gpu_memory_utilization=0.96,
        quality_batch=4,
        preserve_batches=False,
        max_model_len=None,
        engine_config=a.engine_config,
        arm="big",
    )
    engine = engine or pilot.open_engine(settings, a.root / "small", plan)
    rows = []
    for variant in a.variants:
        settings.directory = a.root / variant
        replay.run(settings, engine=engine, receiver_root=a.root / "small")
        for job in plan["items"]:
            path = a.root / variant / "responses/mapped" / (digest(job["uid"]) + ".json")
            response = read(path)
            assert response["status"] == "ok" and {r["rank"] for r in response["load_receipts"]} == set(range(8))
            scored = score(plan, job, response, full_budget=True)
            assert scored["score_status"] == "scored"
            rows.append(
                dict(
                    uid=job["uid"],
                    variant=variant,
                    oracle_only=True,
                    deployable=False,
                    scoring=scored,
                    response=response,
                    response_sha256=file_digest(path),
                    full_budget=True,
                )
            )
        atomic_write(a.root / "progress.json", dict(rows=rows, completed_variant=variant, oracle_only=True))
        print(variant, [(r["uid"], r["scoring"]["score"]) for r in rows if r["variant"] == variant], flush=True)
    atomic_write(
        a.root / "summary.json",
        dict(
            complete=True,
            variants=a.variants,
            rows=rows,
            oracle_only=True,
            deployable=False,
            original_plan_sha256=plan["plan_sha256"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "decode"])
    p.add_argument("--root", type=Path, required=True)
    for name in ("plan", "mapping", "teacher", "receiver-root", "model", "engine-config"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--revision")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS[:4])
    args = p.parse_args()
    prepare(args) if args.phase == "prepare" else decode(args)
