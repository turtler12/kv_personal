"""Official three-arm scoring for one released bounded confirmation service."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from scripts.inkling_bounded_service import selective_work
from scripts.inkling_confirmation_gate import SEALED_MANIFEST_SHA256
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_routing_quality import subset_quality
from scripts.inkling_score_candidate import export_records


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError("existing scoring artifact differs")
    else:
        path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if rows(path) != values:
            raise ValueError("existing scored rows differ")
    else:
        path.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in values))


def pair_confirmation(
    native_plan, candidate_plan, mini, small, mapped, release, *, expected_manifest=SEALED_MANIFEST_SHA256, routing=None
):
    manifest = native_plan["quality"]["manifest"]
    validate_manifest(manifest)
    if (
        manifest["manifest_sha256"] != expected_manifest
        or manifest["provenance"].get("panel_policy", {}).get("label") != "confirmation"
    ):
        raise ValueError("require released confirmation manifest only")
    if (
        not release["quality_qualified"]
        or not release["speed_qualified"]
        or release["sealed_manifest_sha256"] != expected_manifest
    ):
        raise ValueError("unqualified confirmation release")
    refs = {arm: {r["uid"]: r for r in values} for arm, values in (("small", mini), ("big", small))}
    expected = {i["uid"] for i in manifest["items"]}
    originals = {j["uid"]: j["boundary"] for j in native_plan["items"]}
    jobs = {j["uid"]: j for j in candidate_plan["items"]}
    transfers = {r["uid"]: r for r in mapped}
    if routing is not None:
        from scripts.inkling_lexical_route import POLICY

        if (
            routing["native_plan_sha256"] != native_plan["plan_sha256"]
            or routing["candidate_plan_sha256"] != candidate_plan["plan_sha256"]
            or routing["policy"] != release["routing_policy"]
            or routing["policy"] != POLICY
            or set(routing["by_uid"]) != expected
        ):
            raise ValueError("confirmation routing differs from its frozen policy and inputs")
        for uid, decision in routing["by_uid"].items():
            if decision["original_input_ids_sha256"] != originals[uid]["input_ids_sha256"] or decision["route"] not in {
                "native",
                "transfer",
            }:
                raise ValueError("route belongs to another original prompt")
        long = {uid for uid, d in routing["by_uid"].items() if d["route"] == "transfer"}
    else:
        long = {u for u, o in originals.items() if o["mapped_context_tokens"] >= 1024}
    if (
        any(set(v) != expected for v in refs.values())
        or set(transfers) != long
        or set(jobs) != long
        or len(mini) != len(expected)
        or len(small) != len(expected)
        or len(mapped) != len(transfers)
    ):
        raise ValueError("incomplete or duplicate confirmation sources")
    if (
        candidate_plan["source_plan_sha256"] != native_plan["plan_sha256"]
        or candidate_plan["quality"] != native_plan["quality"]
    ):
        raise ValueError("candidate and native frozen inputs differ")
    paired = []
    by_component = defaultdict(lambda: defaultdict(list))
    for item in manifest["items"]:
        uid = item["uid"]
        original = originals[uid]
        answers = {arm: refs[arm][uid] for arm in ("small", "big")}
        native = answers["big"]
        fallback = uid not in long
        for answer in answers.values():
            if (
                answer["manifest_sha256"] != expected_manifest
                or answer["input_ids_sha256"] != original["input_ids_sha256"]
            ):
                raise ValueError("native control does not use confirmation original IDs")
        chosen = copy.deepcopy(native if fallback else transfers[uid])
        if chosen["generation"] != native["generation"] or chosen["manifest_sha256"] != expected_manifest:
            raise ValueError("candidate generation/manifest differs")
        if fallback:
            work = dict(
                mini_selected_capture_input_tokens=0,
                mini_full_routing_input_tokens=0,
                target_native_original_context_tokens=original["mapped_context_tokens"],
                mapped_cache_slots=0,
                target_native_head_prefill_tokens=0,
                target_native_suffix_prefill_tokens=len(original["input_ids"]),
            )
        else:
            attempt = chosen["runtime_attempt"]
            translation = attempt["mapping_receipt"]["translation"]
            if (
                sorted(r["rank"] for r in attempt["load_receipts"]) != list(range(8))
                or not all(r["prefill_complete"] for r in attempt["load_receipts"])
                or translation["mapper_sha256"] != release["mapper_sha256"]
            ):
                raise ValueError("confirmation mapper or rank proof differs")
            work = selective_work(jobs[uid], chosen, original, release["donor_policy"])
        work.update(
            original_prompt_tokens=len(original["input_ids"]),
            original_context_tokens=original["mapped_context_tokens"],
            target_total_native_prefill_tokens=work["target_native_head_prefill_tokens"]
            + work["target_native_suffix_prefill_tokens"],
        )
        chosen.update(
            arm="mapped",
            candidate_kind="native_full_prompt_fallback" if fallback else "cache_transfer",
            execution_mode="native_full_prompt_fallback" if fallback else "genuine_cache_transfer",
            selected_component=(
                "native_" + routing["by_uid"][uid]["reason"] + "_fallback" if routing else "native_short_fallback"
            )
            if fallback
            else "selective_long",
            policy_work=work,
            confirmation_freeze_sha256=release["freeze_sha256"],
            response_reused=fallback,
        )
        answers["mapped"] = chosen
        delta = chosen["score"] - native["score"]
        flags = ["native_full_prompt_fallback"] if fallback else ["genuine_cache_transfer"]
        if delta < 0:
            flags.append("lost_target_score")
        if native["score"] == 1 and chosen["score"] < 1:
            flags.append("lost_target_full_credit")
        if delta > 0:
            flags.append("candidate_outscores_target")
        if answers["small"]["score"] < native["score"] <= chosen["score"]:
            flags.append("retained_target_gain_over_mini")
        if any(a["raw_response"]["finish"] == "length" for a in answers.values()):
            flags.append("generation_budget_reached")
        paired.append(dict(uid=uid, question=item["question"], gold=item["gold"], answers=answers, flags=flags))
        by_component[chosen["selected_component"]][item["eval_id"]].append(answers)
    summary = summarize(manifest, [a for r in paired for a in r["answers"].values()])
    summary.update(
        panel="sealed_confirmation",
        once_only=True,
        confirmation_freeze_sha256=release["freeze_sha256"],
        native_mini_requests=len(mini),
        native_small_requests=len(small),
        genuine_transfer_requests=len(mapped),
        native_fallback_n=len(expected) - len(mapped),
        per_component={key: subset_quality(value, "mapped") for key, value in by_component.items()},
        no_new_timing_claim=True,
        preconfirmation_timing=release["timing_qualification"],
    )
    return summary, paired


def score_source(root, arm, out, scoring, wrapper):
    plan = read(root / "plan.json")
    folder = root / ("replay-responses" if arm == "mapped_replay" else "responses") / arm
    records = {j["uid"]: read(folder / (digest(j["uid"]) + ".json")) for j in plan["items"]}
    local = out / "local-scored.jsonl"
    exported = export_records(plan, records, arm, scoring=scoring)
    write_rows(local, exported)
    effective = arm if arm in ("small", "big") else "mapped"
    stage = out / "official-bcb"
    args = ["--arm", effective, "--source", str(local), "--stage", str(stage), "--expected-n", str(len(exported))]
    if not stage.exists():
        subprocess.run([sys.executable, str(wrapper), "prepare", *args], check=True)
    if not (stage / "receipts.json").exists():
        subprocess.run([sys.executable, str(stage / "orchestrate.py")], check=True)
    if not (stage / "scored.jsonl").exists():
        subprocess.run([sys.executable, str(wrapper), "join", *args], check=True)
    return rows(stage / "scored.jsonl")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "wrapper", "scoring-config"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    release = read(a.run / "freeze.json")
    if not release["quality_qualified"] or not release["speed_qualified"]:
        raise ValueError("unqualified release")
    scoring = read(a.scoring_config)["scoring"]
    out = a.run / "quality"
    out.mkdir(exist_ok=True)
    mini = score_source(a.run / "native-mini", "small", out / "native-mini", scoring, a.wrapper)
    small = score_source(a.run / "native-small", "big", out / "native-small", scoring, a.wrapper)
    mapped = score_source(a.run / "candidate", "mapped_replay", out / "candidate", scoring, a.wrapper)
    summary, paired = pair_confirmation(
        read(a.run / "native-plan.json"),
        read(a.run / "candidate/plan.json"),
        mini,
        small,
        mapped,
        release,
        routing=read(a.run / "candidate/routing.json") if "routing_policy" in release else None,
    )
    write_rows(out / "paired.jsonl", paired)
    write_rows(out / "interesting.jsonl", [r for r in paired if len(r["flags"]) > 1])
    write_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
