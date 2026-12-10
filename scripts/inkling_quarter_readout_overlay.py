"""Dev-only fixed-quarter native caches with calibrated Mini K/V in skipped rows."""

import argparse
import copy
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_fixed_blocks import chunks, used
from kvt_vllm.inkling_map import _checked, read_envelopes, save_translated
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_fixed_block_resume import available
from scripts.inkling_official_inventory import read, save, sha

NAME = "blocks-quarter-matched-readout"


def exact(a, b):
    return (
        a.dtype == b.dtype == torch.bfloat16
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
    )


@torch.inference_mode()
def combine(native, donor, n, head):
    assert len(native) == len(donor) == 8 and 0 < head < n
    targets = copy.deepcopy(native)
    partition = chunks(n, head)
    count = dict(protected_groups=0, protected_heads=0, native_intervals=0, donor_intervals=0, changed_gap_intervals=0)
    for rank, (before, prediction, target) in enumerate(zip(native, donor, targets, strict=True)):
        assert before["identity"] == prediction["identity"] and before["prefix_sha256"] == prediction["prefix_sha256"]
        a, b, dest = before["snapshot"], prediction["snapshot"], target["snapshot"]
        assert a["signature"] == b["signature"] and a["prefix_length"] == b["prefix_length"] == n
        assert a["rank"] == b["rank"] == rank and len(a["states"]) == len(b["states"]) == 48
        for visit, spec in enumerate(a["signature"]):
            global_layer = spec["window"] is None
            assert global_layer == (visit % 6 == 5)
            assert a["states"][visit]["kv_start"] == b["states"][visit]["kv_start"]
            assert a["states"][visit]["conv_start"] == b["states"][visit]["conv_start"]
            for state, original in a["states"][visit]["groups"].items():
                out = dest["states"][visit]["groups"][state]
                predicted = b["states"][visit]["groups"][state]
                assert original.shape == predicted.shape and original.dtype == predicted.dtype == torch.bfloat16
                if global_layer and state in ("cached_k", "cached_v"):
                    assert len(out) == n and a["states"][visit]["kv_start"] == 0
                    for part in partition:
                        if not used(part, "quarter"):
                            out[part.start : part.stop].copy_(predicted[part.start : part.stop])
                    assert exact(out[:head], original[:head])
                    count["protected_heads"] += 1
                    for part in partition:
                        span = slice(part.start, part.stop)
                        if used(part, "quarter"):
                            assert exact(out[span], original[span])
                            count["native_intervals"] += 1
                        else:
                            assert exact(out[span], predicted[span])
                            count["donor_intervals"] += 1
                            count["changed_gap_intervals"] += int(not exact(out[span], original[span]))
                else:
                    assert exact(out, original)
                    count["protected_groups"] += 1
    assert count["protected_groups"] == 2176 and count["protected_heads"] == 128
    return targets, dict(**count, all_checks_passed=True, signed_bits=True, only_skipped_global_KV_changed=True)


def row_pin(row):
    return dict(artifact=row["artifact"], rank_receipts=row["rank_receipts"], translation=row["translation"])


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available(), "CPU-only overlay must not expose CUDA"
    plan, donor_plan = read(a.native / "plan.json"), read(a.donor / "plan.json")
    pilot.check_plan(plan)
    assert donor_plan == plan and len(plan["items"]) == 12
    native_recipe, donor_recipe = read(a.native / "variant.json")["recipe"], read(a.donor / "variant.json")["recipe"]
    assert native_recipe["mode"] == "quarter" and native_recipe["selector"] is False
    assert native_recipe["block_tokens"] == 1024 and native_recipe["preceding_overlap"] == 128
    assert native_recipe["modulus"] == 4 and native_recipe["kept_residues"] == [0]
    assert native_recipe["native_groups"] == ["cached_k", "cached_v"] and native_recipe["original_positions"] is True
    assert native_recipe["code_sha256"] == sha(Path(chunks.__code__.co_filename))
    assert donor_recipe["name"] == "mini-matched-readout-values"
    assert donor_recipe["selector"] is False and donor_recipe["uses_question"] is False
    donor = read(a.donor / "mapping.json")
    assert donor["plan_sha256"] == plan["plan_sha256"] and len(donor["items"]) == 12
    recipe = dict(
        name=NAME,
        native_variant_sha256=sha(a.native / "variant.json"),
        donor_variant_sha256=sha(a.donor / "variant.json"),
        donor_mapping_sha256=sha(a.donor / "mapping.json"),
        donor_recipe=donor_recipe,
        native_recipe=native_recipe,
        plan_sha256=plan["plan_sha256"],
        policy="only skipped global K/V intervals from donor; every native row/head/local/conv unchanged",
        selector=False,
        uses_question=False,
        code_sha256=sha(Path(__file__)),
        latency="unmeasured; inherits no serving result",
        development_only=True,
    )
    a.output.mkdir(parents=True, exist_ok=True)
    variant = a.output / NAME
    if (variant / "variant.json").exists():
        assert read(variant / "variant.json") == dict(recipe=recipe)
    else:
        save(a.output / "plan.json", plan)
        save(variant / "plan.json", plan)
        save(variant / "variant.json", dict(recipe=recipe))
    mapping_path = variant / "mapping.json"
    mapped = (
        read(mapping_path)
        if mapping_path.exists()
        else dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), items={})
    )
    assert mapped["plan_sha256"] == plan["plan_sha256"] and mapped["mapper_digest"] == digest(recipe)
    validated = set()
    while True:
        assert sha(a.native / "variant.json") == recipe["native_variant_sha256"]
        assert sha(a.donor / "mapping.json") == recipe["donor_mapping_sha256"]
        native = read(a.native / "mapping.json")
        assert native["plan_sha256"] == plan["plan_sha256"]
        for job in plan["items"]:
            uid = job["uid"]
            if uid not in native["items"]:
                continue
            parent, learned = native["items"][uid], donor["items"][uid]
            ids, n, head = job["boundary"]["input_ids"], job["prefix_length"], job["boundary"]["native_head_tokens"]
            identity = parent["rank_receipts"][0]["identity"]
            pins = dict(native_row=digest(row_pin(parent)), donor_row=digest(row_pin(learned)))
            if uid in mapped["items"]:
                old = mapped["items"][uid]
                assert old["source_pins"] == pins
                if uid not in validated:
                    read_envelopes(a.output / "small", old["artifact"], identity, ids[:n])
                    validated.add(uid)
                continue
            native_env = read_envelopes(a.native_root, parent["artifact"], identity, ids[:n])
            donor_env = read_envelopes(a.donor_root, learned["artifact"], identity, ids[:n])
            _checked(native_env, ids[:n], expected_identity=identity)
            _checked(donor_env, ids[:n], expected_identity=identity)
            targets, proof = combine(native_env, donor_env, n, head)
            artifact = "quarter-readout-" + digest([digest(recipe), uid])
            artifact, existing = available(a.output / "small", artifact, identity, ids[:n])
            if existing is None:
                saved = save_translated(a.output / "small", artifact, targets)
            else:
                prior = read_envelopes(a.output / "small", artifact, identity, ids[:n])
                for old, new in zip(prior, targets, strict=True):
                    for x, y in zip(old["snapshot"]["states"], new["snapshot"]["states"], strict=True):
                        assert all(exact(x["groups"][state], value) for state, value in y["groups"].items())
                saved = dict(rank_receipts=existing)
            read_envelopes(a.output / "small", artifact, identity, ids[:n])
            item = dict(
                artifact=artifact,
                **saved,
                source_pins=pins,
                proof=proof,
                translation=dict(parent["translation"], overlay=NAME, overlay_recipe=digest(recipe)),
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                generation=job["generation"],
            )
            save(a.output / "items" / (digest(uid) + ".json"), item)
            mapped["items"][uid] = item
            validated.add(uid)
            save(mapping_path, mapped)
            print("prepared", len(mapped["items"]), uid, proof, flush=True)
        complete = len(mapped["items"]) == 12
        save(a.output / "progress.json", dict(n=len(mapped["items"]), complete=complete, expected=12))
        if complete:
            save(a.output / "mapping-complete.json", dict(n=12, variants=[NAME]))
            save(variant / "complete.json", dict(n=12, mapping_sha256=sha(mapping_path), recipe_sha256=digest(recipe)))
            return
        if not a.wait_until or time.time() >= a.wait_until:
            return
        time.sleep(min(10, max(0.1, a.wait_until - time.time())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "native-root", "donor", "donor-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--wait-until", type=float)
    run(parser.parse_args())
