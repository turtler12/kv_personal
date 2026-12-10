"""Matched full-budget development comparison from one genuine capture set.

Auxiliary variants share the same anchor, native early states and mapped local
states. Each global overlay fully replaces its predecessor before publication.
This is development evidence, not an official-test or serving-latency claim.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_replay_batch as replay
from kvt_vllm.inkling_fixed_tail_quality import score
from kvt_vllm.inkling_map import _tensor_digest, save_translated, translate
from kvt_vllm.inkling_official_auxiliary import DiskArena, check_capture
from kvt_vllm.inkling_official_recipe import recipe
from kvt_vllm.inkling_small_aux_map import AuxMapper, AuxWeights
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_ridge_apply import ResidentRidge


def checked_load(ref, source_root, original_root):
    path = source_root / Path(ref["path"]).relative_to(original_root)
    if sha(path) != ref["sha256"]:
        raise ValueError("development capture changed")
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def prepare(plan_path, output):
    if output.exists():
        raise ValueError("screen root already exists")
    original = read(plan_path)
    pilot.check_plan(original)
    jobs = [copy.deepcopy(j) for j in original["items"] if j["uid"].startswith(("quality_chat@off:", "ruler@off:"))]
    if len(jobs) != 4 or any(j["generation"]["max_tokens"] != 2048 for j in jobs):
        raise ValueError("screen requires two QuALITY/two RULER with original2048 budgets")
    plan = copy.deepcopy(original)
    plan.pop("plan_sha256")
    plan.update(items=jobs, parent_plan_sha256=original["plan_sha256"], scope="disjoint_actual_benchmark_development4")
    plan["quality"]["ledger"]["items"] = [j["boundary"] for j in jobs]
    plan = pilot.freeze_plan(plan)
    save(output / "plan.json", plan)
    return plan


@torch.inference_mode()
def map_variants(args):
    plan = read(args.root / "plan.json")
    exports = read(args.exports)
    rows = {r["uid"]: r for r in exports["records"]}
    index = read(args.base / "index.json")
    variants = {}
    if plan["repair_policy"] != {"window": args.document_tail, "maximum_fraction": 0.5}:
        raise ValueError("declared native tail differs from the frozen plan")
    for name in args.variants:
        path = {"original": args.original_aux, "mixed": args.mixed_aux, "attention": args.attention_aux}[name]
        policy = recipe(
            args.base,
            path,
            capture_early=True,
            document_tail=args.document_tail,
            base_map_batch_rows=8192,
            attention=name == "attention",
        )
        if policy["auxiliary_anchor_visit"] != 17:
            raise ValueError("matched screen requires both Small17 checkpoints")
        mapper_type = AuxMapper
        if name == "attention":
            from kvt_vllm import inkling_attention_aux_map as attention
            from scripts import inkling_attention_aux_fit as attention_model

            weights = attention.AuxWeights(path, args.device)
            mapper_type = attention.AuxMapper
            policy.update(
                format="inkling-development-attention-composite-v1",
                attention_weights_sha256=weights.attention_sha256,
                attention_runtime_sha256=sha(Path(attention.__file__)),
                attention_model_source_sha256=sha(Path(attention_model.__file__)),
                attention_training_recipe=weights.attention_recipe,
            )
            policy["recipe_digest"] = digest({k: v for k, v in policy.items() if k != "recipe_digest"})
        else:
            weights = AuxWeights(path, args.device)
        variants[name] = (weights, policy, mapper_type)
        save(args.root / name / "plan.json", plan)
        save(args.root / name / "variant.json", dict(recipe=policy, source_exports_sha256=sha(args.exports)))
    started = time.time()
    mappings = {name: dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(index), items={}) for name in variants}
    with ResidentRidge(args.base, index["run"]["provenance"], device=args.device, dtype=torch.bfloat16) as mapper:
        for job in plan["items"]:
            row = rows[job["uid"]]
            refs = row["state_snapshots"]
            groups = {
                role: [checked_load(ref, args.source_root, args.original_source_root) for ref in refs[role]]
                for role in ["source", "head"]
            }
            embedding = checked_load(refs["embeddings"], args.source_root, args.original_source_root)
            ids, n, h = job["boundary"]["input_ids"], job["prefix_length"], job["boundary"]["native_head_tokens"]
            if isinstance(embedding, dict):
                if embedding["prefix_sha256"] != digest(ids[:n]):
                    raise ValueError("embedding prefix differs")
                embedding = embedding["embeddings"]
            bundle = dict(
                identity=groups["source"][0]["identity"],
                embeddings=embedding,
                info=dict(
                    token_hash=digest(ids[:n]), stride=1, shape=list(embedding.shape), sha256=_tensor_digest(embedding)
                ),
            )
            targets, receipt = translate(
                mapper,
                groups["source"],
                provenance=index["run"]["provenance"],
                source_input_ids=ids[:n],
                target_input_ids=ids[:n],
                embedding_bundle=bundle,
                target_identity=groups["head"][0]["identity"],
                target_signature=groups["head"][0]["snapshot"]["signature"],
                head_input_ids=ids[:h],
                heads=groups["head"],
                batch_rows=8192,
                device=args.device,
                output_device=args.device,
            )
            cap = row["auxiliary_capture"]
            check_capture(cap, job, 17, True)
            arena = DiskArena(
                targets, embedding, groups["source"][0]["identity"], groups["source"][0]["snapshot"]["signature"]
            )
            for name, (weights, policy, mapper_type) in variants.items():
                context = SimpleNamespace(arena=arena, auxiliary=weights, capture=cap, result_root=args.source_root)
                if args.device == "cpu" and name != "attention":
                    from scripts.inkling_dev_anchor_depths import reference_overlay

                    proof = reference_overlay(arena, cap, args.source_root, weights, h)
                    overlay = dict(
                        **proof,
                        global_conv_policy="mapped",
                        temporal_weights_sha256=None,
                        cpu_reference_implementation_sha256=sha(Path(reference_overlay.__code__.co_filename)),
                    )
                else:
                    overlay = mapper_type.replace_globals(context, h)
                if overlay.get("global_conv_policy", "mapped") != "mapped" or overlay["temporal_weights_sha256"]:
                    raise ValueError("screen changed convolution/temporal architecture")
                artifact = "screen-" + digest([policy["recipe_digest"], job["uid"]])
                translation = {**receipt, "auxiliary": overlay, "recipe_digest": policy["recipe_digest"]}
                mappings[name]["items"][job["uid"]] = dict(
                    artifact=artifact,
                    translation=translation,
                    recipe=policy,
                    auxiliary_capture=cap,
                    **save_translated(args.receiver_root or args.root / "small", artifact, targets),
                )
                save(args.root / name / "mapping.json", mappings[name])
            print(job["uid"], "both variants mapped", flush=True)
            del targets, groups, arena, context, embedding
    save(
        args.root / "mapping-complete.json",
        dict(seconds=time.time() - started, variants=list(variants), n=len(plan["items"])),
    )


def decode(args, engine=None):
    plan = read(args.root / "plan.json")
    pilot.check_plan(plan)
    count = len(plan["items"])
    assert count == read(args.root / "mapping-complete.json")["n"] and count > 0
    settings = SimpleNamespace(
        plan=args.root / "plan.json",
        directory=args.root,
        arms=["mapped"],
        model=str(args.model),
        revision=args.revision,
        tp=8,
        batch_tokens=2048,
        gpu_memory_utilization=0.96,
        quality_batch=getattr(args, "quality_batch", 4),
        preserve_batches=False,
        max_model_len=None,
        engine_config=args.engine_config,
        arm="big",
    )
    receiver_root = args.receiver_root or args.root / "small"
    engine = engine or pilot.open_engine(settings, receiver_root, plan)
    began = time.time()
    rows = []
    for variant in read(args.root / "mapping-complete.json")["variants"]:
        settings.directory = args.root / variant
        started = time.time()
        replay.run(settings, engine=engine, receiver_root=receiver_root)
        for job in plan["items"]:
            path = args.root / variant / "responses/mapped" / (digest(job["uid"]) + ".json")
            response = read(path)
            if response["status"] != "ok" or sorted(x["rank"] for x in response["load_receipts"]) != list(range(8)):
                raise ValueError("missing valid generation or receiver receipts")
            result = score(plan, job, response, full_budget=True)
            if result["score_status"] != "scored":
                raise ValueError("canonical development scorer failed")
            rows.append(
                dict(
                    uid=job["uid"],
                    variant=variant,
                    scoring=result,
                    response=response,
                    response_sha256=sha(path),
                    variant_sha256=sha(args.root / variant / "variant.json"),
                    full_budget=True,
                    capped=response["response"]["finish"] == "length",
                )
            )
        save(
            args.root / "progress.json",
            dict(
                rows=rows,
                completed_variant=variant,
                variant_seconds=time.time() - started,
                total_seconds=time.time() - began,
            ),
        )
        print(
            variant,
            [(r["uid"], r["scoring"]["score"], r["capped"]) for r in rows if r["variant"] == variant],
            flush=True,
        )
    save(
        args.root / "summary.json",
        dict(
            complete=True,
            development_only=True,
            n=count,
            rows=rows,
            elapsed_seconds=time.time() - began,
            plan_sha256=plan["plan_sha256"],
        ),
    )
    if args.followup_root:
        controls = {r["uid"]: r for r in map(json.loads, args.native_controls.read_text().splitlines())}
        for job in plan["items"]:
            if controls[job["uid"]]["input_ids_sha256"] != job["boundary"]["input_ids_sha256"]:
                raise ValueError("conditional comparison native prompt differs")
        native_mean = mean(controls[j["uid"]]["answers"]["big"]["score"] for j in plan["items"])
        mixed_mean = mean(r["scoring"]["score"] for r in rows if r["variant"] == "mixed")
        triggered = mixed_mean < 0.70 or native_mean - mixed_mean > 0.10
        save(
            args.root / "conditional-decision.json",
            dict(
                triggered=triggered,
                mixed_mean=mixed_mean,
                native_small_mean=native_mean,
                rule="mixed<0.70 or Small-mixed>0.10",
                native_controls_sha256=sha(args.native_controls),
            ),
        )
        if triggered:
            followup = read(args.followup_root / "plan.json")
            if followup["repair_policy"] != {"window": 1024, "maximum_fraction": 0.5}:
                raise ValueError("conditional follow-up is not registered fixed1024")
            if [(j["uid"], j["boundary"]["input_ids"], j["generation"]) for j in followup["items"]] != [
                (j["uid"], j["boundary"]["input_ids"], j["generation"]) for j in plan["items"]
            ]:
                raise ValueError("conditional follow-up changed questions or budgets")
            next_args = copy.copy(args)
            next_args.root, next_args.followup_root = args.followup_root, None
            decode(next_args, engine)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "map", "decode"])
    p.add_argument("--root", type=Path, required=True)
    for key in [
        "plan",
        "exports",
        "base",
        "original-aux",
        "mixed-aux",
        "attention-aux",
        "source-root",
        "original-source-root",
        "model",
        "engine-config",
        "receiver-root",
        "followup-root",
        "native-controls",
    ]:
        p.add_argument("--" + key, type=Path)
    p.add_argument("--revision")
    p.add_argument("--document-tail", type=int, choices=[64, 1024], default=64)
    p.add_argument("--variants", nargs="+", choices=["original", "mixed", "attention"], default=["original", "mixed"])
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if a.phase == "prepare":
        prepare(a.plan, a.root)
    elif a.phase == "map":
        map_variants(a)
    else:
        decode(a)


if __name__ == "__main__":
    main()
