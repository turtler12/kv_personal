"""Genuine twelve-visit original-prompt skim followed by a bounded full Mini donor.

The skim is charged as a separate original-length forward. Its discarded
sampler output never enters Small. Both evidence and the second donor's IDs
must match the plan frozen before any receiver answers.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import inspect
import json
import time
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_selective_donor as bounded
from kvt_vllm.inkling_compact_timing import probe_spec
from kvt_vllm.inkling_evidence_replay import select_spans
from kvt_vllm.inkling_selective_development import compare_frozen_job, stage_heads
from kvt_vllm.inkling_selective_timing import SelectiveWorker
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import VERSION, _require
from scripts.inkling_early_selector_screen import EARLY_VISITS, choose, validate_probe

POLICY = dict(
    bounded.POLICY,
    name="early12-wide-selective-complement-v1",
    source_attention_used=True,
    skim_visits=12,
    skim_probe_visits=[5, 11],
    full_depth_donor_visits=48,
    routing="original_context_length_only_before_skim",
    short_threshold=1024,
    mass_scope="conditional document content QK; excludes native relative-position terms",
)
LOOP_SHA = "56ee5d67f7db0a585566eb508633756d2842fa6fb575ecc3c90c3b5acc040ae6"


class EndOfSkim(Exception):
    pass


class SkimWorker(SelectiveWorker):
    allowed_tensor_parallel_worlds = (1, 4)

    def probe_visits(self, visits):
        _require(visits[:2] == [5, 11], "unexpected Mini skim global visits")
        return visits[:2]

    def inkling_skim_mode(self, cut):
        model = self.model_runner.get_model()
        inner = model.model
        if not getattr(self, "skim_installed", False):
            _require(
                type(inner).__name__ == "Inkling2LoopModel"
                and not inner.aux_hidden_state_layers
                and file_digest(Path(inspect.getfile(type(inner)))) == LOOP_SHA,
                "unknown native donor loop",
            )
            native_forward, native_visit = inner.forward, inner._run_layer

            def visit(i, p, *args, **kwargs):
                logical = model.text_config.layer_visit_ids(i)[p]
                _require(logical == len(self.skim_current_visits), "donor visit order changed")
                result = native_visit(i, p, *args, **kwargs)
                self.skim_current_visits.append(logical)
                if self.skim_cut and logical == 11:
                    raise EndOfSkim()
                return result

            def forward(positions, inputs_embeds):
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                self.skim_current_visits = []
                try:
                    result = native_forward(positions, inputs_embeds)
                except EndOfSkim:
                    result = inputs_embeds  # unused feature-request sampler only
                expected = 12 if self.skim_cut else 48
                _require(self.skim_current_visits == list(range(expected)), "unverified actual donor visits")
                with gpu_sync_allowed():
                    actual = positions.detach().cpu().tolist()
                _require(actual and actual == list(range(actual[0], actual[-1] + 1)), "noncontiguous donor positions")
                self.skim_steps.append(
                    dict(
                        tokens=len(actual),
                        visits=expected,
                        positions=[actual[0], actual[-1] + 1],
                        logical_visits=list(self.skim_current_visits),
                    )
                )
                return result

            inner._run_layer, inner.forward = visit, forward
            self.skim_installed = True
        self.skim_steps, self.skim_cut = [], bool(cut)

    def inkling_selective_read(self):
        return dict(
            super().inkling_selective_read(),
            selection_used_attention=True,
            selection_attention_scope="separate twelve-visit original-prompt skim",
        )

    def inkling_skim_steps(self):
        from vllm.distributed import get_tensor_model_parallel_rank

        return dict(rank=get_tensor_model_parallel_rank(), steps=self.skim_steps, native_loop_sha256=LOOP_SHA)


def verify_steps(replies, length, visits, world):
    _require(sorted(r["rank"] for r in replies) == list(range(world)), "missing donor visit proof rank")
    for r in replies:
        cursor = 0
        _require(r["native_loop_sha256"] == LOOP_SHA and r["steps"], "unverified source loop")
        for s in r["steps"]:
            _require(
                s["positions"] == [cursor, cursor + s["tokens"]]
                and s["tokens"] > 0
                and s["visits"] == visits
                and s["logical_visits"] == list(range(visits)),
                "source positions or true visit counts differ",
            )
            cursor += s["tokens"]
        _require(cursor == length, "source forward omitted or repeated tokens")
    return replies


def merge_probes(replies, original):
    _require(replies and sorted(r["rank"] for r in replies) == list(range(len(replies))), "missing skim rank")
    metadata = [{k: v for k, v in r.items() if k not in {"rank", "mass", "sampled_kv_sha256"}} for r in replies]
    _require(len({digest(m) for m in metadata}) == 1, "skim rank geometry differs")
    for r in replies:
        validate_probe(original, r, [5, 11])
        _require(set(map(str, r["sampled_kv_sha256"])) == {"5", "11"}, "missing actual skim K/V samples")
    return dict(
        metadata[0],
        mass=[
            [sum(r["mass"][v][i] for r in replies) / len(replies) for i in range(len(replies[0]["mass"][v]))]
            for v in range(2)
        ],
        rank_proofs=replies,
    )


def selected(original, tokenizer, masses):
    b = original["boundary"]
    head, end = b["native_head_tokens"], original["prefix_length"]
    selection = select_spans(b["input_ids"], head, end, tokenizer, budget=8192)
    selection["budget_tokens"] = min(8192, (end - head) // 2)
    selection["ranges"] = choose(selection, masses, head, end)
    selection["selected_tokens"] = sum(z - a for a, z in selection["ranges"])
    return bounded.selected_job(original, tokenizer, selection, policy=POLICY)


def prepare(native, early, tokenizer):
    pilot.check_plan(native)
    jobs = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    _require(
        len(jobs) == 32
        and len(native["items"]) == 64
        and early["plan_sha256"] == native["plan_sha256"]
        and early["source_revision"] == native["quality"]["config"]["arms"]["small"]["revision"]
        and early["donor_policy"] == "first24-feature-only"
        and set(early["items"]) == {j["uid"] for j in jobs},
        "foreign cached planning probes",
    )
    groups, first, rest = set(), [], []
    for original in jobs:
        p = early["items"][original["uid"]]
        validate_probe(original, p, EARLY_VISITS, early=True)
        job = selected(original, tokenizer, p["mass"][:2])
        job["skim"] = dict(
            policy=POLICY,
            original_input_ids_sha256=original["boundary"]["input_ids_sha256"],
            original_input_tokens=len(original["boundary"]["input_ids"]),
            cached_planning_probe_sha256=digest(p),
            planning_source_visits=24,
            actual_runtime_required_visits=12,
            expected_probe_visits=[5, 11],
            required_full_donor_visits=48,
            runtime_original_forward_required=True,
        )
        task = original["boundary"]["eval_id"]
        (rest if task in groups else first).append(job)
        groups.add(task)
    _require(len(first) == 4 and len(rest) == 28, "changed development partition")

    def frozen(rows, label):
        return pilot.freeze_plan(
            dict(
                kind="quality",
                quality=copy.deepcopy(native["quality"]),
                items=rows,
                source_plan_sha256=native["plan_sha256"],
                selective_policy=POLICY,
                planning_probes_sha256=digest(early),
                scope=label,
                no_answer_or_score_based_selection=True,
            )
        )

    return frozen(first, "early12 genuine skim paired long4"), frozen(
        rest, "early12 remaining28 frozen; not yet requested"
    )


def check_runtime_selection(job, original, tokenizer, probe):
    regenerated = selected(original, tokenizer, probe["mass"])
    frozen = {k: v for k, v in job.items() if k != "skim"}
    notes = []
    compare_frozen_job(frozen, regenerated, uid=job["uid"], notes=notes)
    return dict(all_donor_receiver_control_ids_and_spans_exact=True, diagnostic_score_differences=notes)


def source_cost_receipt(job, record, policy):
    _require(policy == POLICY and job["skim"]["policy"] == POLICY, "skim cost/policy mismatch")
    skim = record["skim"]
    original = job["replay"]["original_boundary"]["input_ids"]
    donor = job["selective"]["donor_input_ids"]
    _require(
        skim["input_ids"] == original
        and skim["input_ids_sha256"] == digest(original)
        and skim["input_tokens"] == len(original)
        and skim["actual_visits"] == 12
        and record["input_ids"] == donor
        and record["input_ids_sha256"] == digest(donor)
        and record["input_tokens"] == len(donor) <= 2048,
        "source cost receipt does not match actual source requests",
    )
    world = len(record["rank_receipts"])
    verify_steps(skim["rank_visit_proofs"], len(original), 12, world)
    verify_steps(record["full_depth_rank_visit_proofs"], len(donor), 48, world)
    h = job["boundary"]["native_head_tokens"]
    return dict(
        format="inkling-early12-selective-global-memory-v1",
        skim=skim,
        source_skim_forward_tokens=len(original),
        source_full_depth_forward_tokens=len(donor),
        source_total_forward_tokens=len(original) + len(donor),
        pipeline_source_total_forward_tokens=len(original) + len(donor),
        source_visit_tokens=12 * len(original) + 48 * len(donor),
        source_full_original_context_forwarded=True,
        source_full_original_context_visits=12,
        source_context_forward_tokens=len(original) + len(donor),
        source_token_accounting="includes original skim and bounded donor head/context/question; excludes discarded sampler",
        target_native_opening_tokens=h,
        target_native_suffix_tokens=len(job["boundary"]["input_ids"]) - job["prefix_length"],
        target_native_total_prefill_tokens=h + len(job["boundary"]["input_ids"]) - job["prefix_length"],
        full_depth_rank_visit_proofs=record["full_depth_rank_visit_proofs"],
        actual_qkv_rank_proofs=record["actual_qkv_rank_proofs"],
    )


def open_source(a, root, plan, originals):
    from vllm import LLM

    _require(importlib.metadata.version("vllm") == VERSION, "pinned vLLM required")
    _require(
        a.tp in (1, 4) and a.revision == plan["quality"]["config"]["arms"]["small"]["revision"],
        "source model or TP differs",
    )
    sizing = dict(plan, items=[dict(j, generation=dict(max_tokens=1)) for j in originals])
    # The native connector checks its shared directory during LLM construction.
    # Create it before workers initialize, including a fresh first capture.
    (root / "mini").mkdir(parents=True, exist_ok=True)
    settings = pilot.engine_kwargs(a, root / "mini", sizing)
    settings["worker_extension_cls"] = "kvt_vllm.inkling_skim_donor.SkimWorker"
    settings["language_model_only"] = True
    started = time.perf_counter()
    llm = LLM(**settings)
    ranks = llm.collective_rpc("inkling_geometry", args=(a.revision,))
    _require(
        sorted(r["rank"] for r in ranks) == list(range(a.tp))
        and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in ranks}) == 1,
        "source geometry ranks differ",
    )
    info = json.loads(json.dumps({k: v for k, v in ranks[0].items() if k != "rank"}))
    atomic_write(root / "mini/engine.json", info)
    atomic_write(
        root / "mini/latest-launch.json", dict(settings=settings, startup_wall_seconds=time.perf_counter() - started)
    )
    return llm, info


def validate_inputs(plan, native, early, tokenizer):
    for value in (plan, native):
        pilot.check_plan(value)
    _require(
        native["plan_sha256"] == plan["source_plan_sha256"]
        and digest(early) == plan["planning_probes_sha256"]
        and plan["selective_policy"] == POLICY,
        "foreign planning or original artifact",
    )
    originals = {j["uid"]: j for j in native["items"]}
    checks = {}
    for job in plan["items"]:
        original, probe = originals[job["uid"]], early["items"][job["uid"]]
        validate_probe(original, probe, EARLY_VISITS, early=True)
        _require(
            job["skim"]["cached_planning_probe_sha256"] == digest(probe) and job["skim"]["policy"] == POLICY,
            "cached probe or policy changed",
        )
        checks[job["uid"]] = check_runtime_selection(job, original, tokenizer, dict(mass=probe["mass"][:2]))
    return dict(
        plan_sha256=plan["plan_sha256"],
        checked_cases=len(checks),
        checks=checks,
        full_original_skim_required_before_bounded_capture=True,
    )


def capture(a, plan, root, native, early, tokenizer):
    validate_inputs(plan, native, early, tokenizer)
    originals = {j["uid"]: j for j in native["items"]}
    _require(a.tp == 1, "initial development skim requires TP1 exact cached parity")
    _require(
        native["plan_sha256"] == plan["source_plan_sha256"] and digest(early) == plan["planning_probes_sha256"],
        "foreign planning or original artifact",
    )
    for job in plan["items"]:
        _require(not (root / "mini" / (digest(job["uid"]) + ".intent.json")).exists(), "source already attempted")
    llm, info = open_source(a, root, plan, [originals[j["uid"]] for j in plan["items"]])
    records = {}
    for job in plan["items"]:
        original = originals[job["uid"]]
        ids = original["boundary"]["input_ids"]
        atomic_write(
            root / "mini" / (digest(job["uid"]) + ".intent.json"),
            dict(
                uid=job["uid"],
                plan_sha256=plan["plan_sha256"],
                original_input_ids_sha256=digest(ids),
                two_real_source_requests=True,
                automatic_retry=False,
            ),
        )
        start = time.perf_counter()
        llm.collective_rpc("inkling_skim_mode", args=(True,))
        llm.collective_rpc("inkling_salience_start", args=(dict(probe_spec(original), verify_feature_samples=True),))
        result = pilot.native_generate(llm, ids, {}, capture=True)
        steps = verify_steps(llm.collective_rpc("inkling_skim_steps"), len(ids), 12, a.tp)
        probe = merge_probes(llm.collective_rpc("inkling_salience_end"), original)
        selection = check_runtime_selection(job, original, tokenizer, probe)
        cached = early["items"][job["uid"]]
        error = max(
            abs(x - y)
            for xrow, yrow in zip(probe["mass"], cached["mass"][:2], strict=True)
            for x, y in zip(xrow, yrow, strict=True)
        )
        _require(error < 1e-5, "true12 probe differs from original first24 prefix")
        if "sampled_kv_sha256" in cached:
            actual = {str(k): v for k, v in probe["rank_proofs"][0]["sampled_kv_sha256"].items()}
            _require(
                actual == {str(k): v for k, v in cached["sampled_kv_sha256"].items() if str(k) in {"5", "11"}},
                "true12 native K/V differs from pinned early24 samples",
            )
        skim = dict(
            input_ids=ids,
            input_ids_sha256=digest(ids),
            input_tokens=len(ids),
            actual_visits=12,
            rank_visit_proofs=steps,
            probe=probe,
            selection_verification=selection,
            cached_prefix_max_mass_error=error,
            request_id=result.request_id,
            discarded_sampler_tokens=list(result.outputs[0].token_ids),
            wall_seconds=time.perf_counter() - start,
        )
        atomic_write(root / "mini" / (digest(job["uid"]) + ".skim.json"), skim)
        llm.collective_rpc("inkling_skim_mode", args=(False,))
        donor_ids, artifact = job["selective"]["donor_input_ids"], job["memory"]["source_artifact"]
        llm.collective_rpc("inkling_selective_arm", args=(len(donor_ids), digest(donor_ids)))
        started = time.perf_counter()
        result = pilot.native_generate(
            llm, donor_ids, {}, capture=True, transfer=dict(inkling_action="capture", inkling_artifact=artifact)
        )
        full_steps = verify_steps(llm.collective_rpc("inkling_skim_steps"), len(donor_ids), 48, a.tp)
        qkv = llm.collective_rpc("inkling_selective_read")
        _require(
            sorted(r["rank"] for r in qkv) == list(range(a.tp))
            and all(r["input_ids_sha256"] == digest(donor_ids) and r["length"] == len(donor_ids) for r in qkv),
            "bounded actual QKV receipt mismatch",
        )
        wait_capture_receipts(root / "mini", artifact, a.tp)
        receipts = verify_ranks(root / "mini", artifact, info["identity"], len(donor_ids), digest(donor_ids), a.tp)
        embeddings = llm.collective_rpc("inkling_embeddings", args=(donor_ids, 1, str(root / "mini"), artifact))
        _require(len(embeddings) == a.tp, "missing real embedding rank")
        records[job["uid"]] = dict(
            artifact=artifact,
            input_ids=donor_ids,
            input_ids_sha256=digest(donor_ids),
            input_tokens=len(donor_ids),
            rank_receipts=receipts,
            request_id=result.request_id,
            capture_and_disk_wall_seconds=time.perf_counter() - started,
            discarded_sampler_tokens=list(result.outputs[0].token_ids),
            skim=skim,
            full_depth_rank_visit_proofs=full_steps,
            actual_qkv_rank_proofs=qkv,
        )
        atomic_write(
            root / "mini/capture.json",
            dict(plan_sha256=plan["plan_sha256"], records=records, complete=len(records) == len(plan["items"])),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "verify", "heads", "capture", "map"])
    for key in [
        "plan",
        "native-plan",
        "early-probes",
        "tokenizer",
        "directory",
        "opening",
        "checkpoint",
        "engine-config",
    ]:
        p.add_argument("--" + key, type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    a = p.parse_args()
    tokenizer = None
    if a.command in {"prepare", "verify", "capture"}:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(a.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        native, early = json.loads(a.native_plan.read_text()), json.loads(a.early_probes.read_text())
    if a.command == "prepare":
        four, rest = prepare(native, early, tokenizer)
        root = pilot.bind_root(a.directory, four)
        atomic_write(root / "remaining28-plan.json", rest)
        atomic_write(
            root / "pre-forward-audit.json",
            dict(
                policy=POLICY,
                plan_sha256=four["plan_sha256"],
                remaining28_plan_sha256=rest["plan_sha256"],
                native_plan_sha256=native["plan_sha256"],
                early_probes_file_sha256=file_digest(a.early_probes),
                tokenizer_sha256=file_digest(a.tokenizer),
                frozen_before_new_answers=True,
                source_requests_per_case=2,
                short_fallback_before_source=True,
            ),
        )
        return
    plan = json.loads(a.plan.read_text())
    _require(plan["selective_policy"] == POLICY, "wrong skim policy")
    root = pilot.bind_root(a.directory, plan)
    if a.command == "verify":
        checks = validate_inputs(plan, native, early, tokenizer)
        remaining = json.loads((root / "remaining28-plan.json").read_text())
        checks["remaining28"] = validate_inputs(remaining, native, early, tokenizer)
        _require(
            len(plan["items"]) == 4
            and len(remaining["items"]) == 28
            and not {j["uid"] for j in plan["items"]}.intersection(j["uid"] for j in remaining["items"]),
            "invalid disjoint frozen partitions",
        )
        atomic_write(root / "runtime-planning-audit.json", checks)
    elif a.command == "heads":
        planning = json.loads((root / "pre-forward-audit.json").read_text())
        stage_heads(plan, a.opening, root / "small", a.checkpoint)
        audit = json.loads((root / "pre-forward-audit.json").read_text())
        audit["planning"] = planning
        for item in audit["items"].values():
            item["selection_before_any_model_forward"] = False
            item["selection_requires_original_length_twelve_visit_skim"] = True
        atomic_write(root / "pre-forward-audit.json", audit)
    elif a.command == "capture":
        capture(a, plan, root, native, early, tokenizer)
    else:
        bounded.map_memory(a, plan, root, policy=POLICY)


if __name__ == "__main__":
    main()
