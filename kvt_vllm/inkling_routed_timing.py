"""Time the frozen short/diffuse native fallback policy on eight original, unchanged development prompts."""

import json
import os
from pathlib import Path
from statistics import median

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_attention_coverage import expand

RULE = {"minimum_context_tokens": 1024, "minimum_wide_attention_mass": 0.65}
SCOPE = fast.SCOPE + "-routed-original-questions"
DEV = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"


def implementation_sha():
    return digest(
        [
            fast.implementation_sha(),
            file_digest(__file__),
            file_digest(Path(__file__).parents[1] / "scripts/inkling_attention_coverage.py"),
        ]
    )


class Service(fast.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_sha()


def route_after_capture(actual, probe):
    spans = actual["memory"]["native_evidence_spans"]
    _require(
        probe["original_ids_sha256"] == actual["replay"]["original_boundary"]["input_ids_sha256"],
        "routing input differs",
    )
    _, stats = expand(probe, spans, target=0)
    mass = stats["before"]
    return ("native_fallback" if mass < RULE["minimum_wide_attention_mass"] else "transfer"), {
        "wide_attention_mass": mass
    }


def measure(args):
    from tokenizers import Tokenizer

    plan = json.loads(Path("/development.json").read_text())
    base.pilot.check_plan(plan)
    _require(plan["plan_sha256"] == DEV, "development timing plan differs")
    # Fixed selection from the original order, one question from every task, without inspecting any answer.
    jobs = {}
    for job in plan["items"]:
        jobs.setdefault(job["uid"].split("@")[0], job)
    _require(len(jobs) == 8 and not args.output.exists(), "incomplete or repeated batch")
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(
        mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
        and mini.metadata["directory"] == small.metadata["directory"] == str(args.directory)
        and all(c.metadata["implementation_sha256"] == implementation_sha() for c in (mini, small)),
        "deployment differs",
    )
    args.output.mkdir(parents=True)
    mapper = fast.ResidentPooled(args.checkpoint, mini.metadata, small.metadata, args.device)
    tok = Tokenizer.from_file(str(args.tokenizer))
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=SCOPE,
            mini=mini.metadata,
            small=small.metadata,
            plan_sha256=DEV,
            policy=RULE,
            ordered_uids=[j["uid"] for j in jobs.values()],
            implementation_sha256=implementation_sha(),
            mapper_sha256=mapper.checkpoint_sha256,
            mapper_resident_bytes=mapper.resident_bytes,
        ),
    )
    rows = []
    for idx, j in enumerate(jobs.values()):
        for arm in ("native-small", "routed") if idx % 2 == 0 else ("routed", "native-small"):
            nonce_path = args.output / (digest([j["uid"], arm]) + ".intent.json")
            with nonce_path.open("x") as f:
                json.dump(dict(uid=j["uid"], arm=arm), f)
            short = j["boundary"]["mapped_context_tokens"] < RULE["minimum_context_tokens"]
            if arm == "native-small" or short:
                r = fast.measure_one(
                    j, "native-small", mini, small, mapper, tok, args.directory, scope=SCOPE, evidence_policy=RULE
                )
                r.update(
                    route="native_control" if arm == "native-small" else "native_fallback",
                    donor_prefill_performed=False,
                )
            else:
                r = fast.measure_one(
                    j,
                    "compact-wide",
                    mini,
                    small,
                    mapper,
                    tok,
                    args.directory,
                    scope=SCOPE,
                    evidence_policy=RULE,
                    route_after_capture=route_after_capture,
                )
            r["arm"] = arm
            atomic_write(args.output / (r["nonce"] + ".json"), r)
            rows.append(r)
    pairs = []
    for j in jobs.values():
        pair = {r["arm"]: r for r in rows if r["uid"] == j["uid"]}
        if any(r["status"] != "ok" for r in pair.values()):
            continue
        n, r = pair["native-small"], pair["routed"]
        pairs.append(
            dict(
                uid=j["uid"],
                tokens=len(j["boundary"]["input_ids"]),
                route=r["route"],
                donor=r["donor_prefill_performed"],
                native_ms=n["client_ttft_ms"],
                routed_ms=r["client_ttft_ms"],
                ttft_speedup=n["client_ttft_ms"] / r["client_ttft_ms"],
                native_prefill_ms=n["prefill_to_logits_ms"],
                routed_prefill_ms=r["prefill_to_logits_ms"],
            )
        )
    speed = sum(p["native_ms"] for p in pairs) / sum(p["routed_ms"] for p in pairs) if pairs else None
    atomic_write(
        args.output / "summary.json",
        dict(
            scope=SCOPE,
            pairs=pairs,
            complete_pairs=len(pairs),
            planned_pairs=8,
            ratio_of_total_elapsed=speed,
            median_paired_speedup=median(p["ttft_speedup"] for p in pairs) if pairs else None,
            policy=RULE,
            selection="first frozen question per task; batch one; arm order alternates",
            confirmation_used=False,
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
