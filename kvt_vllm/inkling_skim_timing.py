"""Same-policy32K timing: true original12-visit skim plus bounded full48 donor.

Both source requests, original lexical processing, physical proofs, fresh native
Small opening, mapping and suffix first token share one client clock.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from pathlib import Path

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_selective_timing as bounded
from kvt_vllm.inkling_compact_shared import PooledArena
from kvt_vllm.inkling_skim_donor import POLICY, merge_probes, selected, verify_steps
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

SCOPE = "early12-skim-selective2048-cold-same-host-v1"
LENGTHS = (32768,)


def implementation_sha():
    return digest(
        dict(
            bounded=bounded.implementation_sha(),
            skim=file_digest(Path(__file__).with_name("inkling_skim_donor.py")),
            selector=file_digest(Path(__file__).parents[1] / "scripts/inkling_early_selector_screen.py"),
            timing=file_digest(Path(__file__)),
        )
    )


class Service(bounded.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "mini":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_skim_donor.SkimWorker"

    def implementation_digest(self):
        return implementation_sha()

    def request(self, route, body, emit):
        if route == "/capture":
            _require(self.role == "mini", "bounded donor requires Mini")
            self.llm.collective_rpc("inkling_skim_mode", args=(False,))
            result = super().request(route, body, emit)
            steps = verify_steps(
                self.llm.collective_rpc("inkling_skim_steps"),
                len(body["input_ids"]),
                48,
                self.info["identity"]["world"],
            )
            return dict(result, full_depth_rank_visit_proofs=steps)
        if route != "/skim":
            return super().request(route, body, emit)
        _require(
            self.role == "mini" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
            "wrong skim deployment",
        )
        nonce, job = body["nonce"], body["job"]
        _require(
            isinstance(nonce, str) and len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce),
            "invalid skim nonce",
        )
        ids = job["boundary"]["input_ids"]
        _require(
            1024 < len(ids) < self.maximum
            and all(type(t) is int and t >= 0 for t in ids)
            and digest(ids) == job["boundary"]["input_ids_sha256"],
            "invalid exact original skim prompt",
        )
        with (self.root / (nonce + ".skim-intent.json")).open("x") as f:
            json.dump(dict(original_input_ids_sha256=digest(ids), tokens=len(ids), visits=12), f)
        self.llm.collective_rpc("inkling_skim_mode", args=(True,))
        self.llm.collective_rpc(
            "inkling_salience_start", args=(dict(base.probe_spec(job), verify_feature_samples=True),)
        )
        started = time.perf_counter()
        output = base.pilot.native_generate(self.llm, ids, {}, capture=True)
        steps = verify_steps(
            self.llm.collective_rpc("inkling_skim_steps"), len(ids), 12, self.info["identity"]["world"]
        )
        probe = merge_probes(self.llm.collective_rpc("inkling_salience_end"), job)
        result = dict(
            input_ids=ids,
            input_ids_sha256=digest(ids),
            input_tokens=len(ids),
            actual_visits=12,
            rank_visit_proofs=steps,
            probe=probe,
            request_id=output.request_id,
            discarded_sampler_tokens=list(output.outputs[0].token_ids),
            wall_seconds=time.perf_counter() - started,
        )
        atomic_write(self.root / (nonce + ".skim.json"), result)
        return result


class ResidentSkim(bounded.ResidentSelective):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter_id = digest([POLICY, self.checkpoint_sha256])


def measure_one(job, arm, mini, small, mapper, tokenizer, directory, *, clock=time.perf_counter):
    if arm == "native-fallback":
        started = clock()
        _require(
            job["boundary"]["mapped_context_tokens"] < 1024, "native fallback is restricted to the frozen short route"
        )
        first_clock = True

        def routed_clock():
            nonlocal first_clock
            if first_clock:
                first_clock = False
                return started
            return clock()

        value = measure_one(job, "native-small", mini, small, mapper, tokenizer, directory, clock=routed_clock)
        value.update(
            arm="native-fallback",
            service_route="native-before-donor",
            donor_model_requests=0,
            donor_forward_tokens=0,
            actual_target_input_ids=job["boundary"]["input_ids"],
            actual_target_input_ids_sha256=job["boundary"]["input_ids_sha256"],
            transferred_slots=0,
            full_original_native_prompt=True,
        )
        return value
    if arm == "native-small":
        value = base.measure_one(job, arm, mini, small, mapper, tokenizer, directory, clock=clock)
        value.update(
            scope=SCOPE,
            policy=POLICY,
            deployment_sha256=digest([mini.metadata, small.metadata, mapper.checkpoint_sha256, POLICY]),
        )
        return value
    _require(arm == "skim12-selective-transfer", "unknown selective timing arm")
    original = job["boundary"]["input_ids"]
    nonce = uuid.uuid4().hex
    result = dict(
        scope=SCOPE,
        uid=job["uid"],
        arm=arm,
        nonce=nonce,
        status="error",
        prompt_tokens=len(original),
        original_input_ids_sha256=digest(original),
        client_ttft_ms=None,
        pure_engine_prefill_ms=None,
        policy=POLICY,
        deployment_sha256=digest([mini.metadata, small.metadata, mapper.checkpoint_sha256, POLICY]),
    )
    source = target = None
    started = clock()
    try:
        small.call("/begin", dict(nonce=nonce))
        phase = clock()
        result.update(skim_model_request_attempted=True, skim_forward_requested_tokens=len(original))
        skim = mini.call("/skim", dict(nonce=nonce, job=job))
        result["original_twelve_visit_skim_and_proof_ms"] = (clock() - phase) * 1000
        phase = clock()
        actual = selected(job, tokenizer, skim["probe"]["mass"])
        result["full_original_lexical_and_probe_selection_ms"] = (clock() - phase) * 1000
        ids = actual["selective"]["donor_input_ids"]
        bins = actual["memory"]["bins"]
        artifact = digest([nonce, "pooled-mini"])
        source = PooledArena.create(
            directory / "mini" / artifact, mini.metadata["identity"], base.signature(mini.metadata), ids, bins
        )
        phase = clock()
        head = small.call("/head-capture", dict(nonce=nonce, input_ids=original[:12]))
        result["native_head_capture_ms"] = (clock() - phase) * 1000
        phase = clock()
        result.update(donor_model_request_attempted=True, donor_forward_requested_tokens=len(ids))
        capture = mini.call("/capture", dict(nonce=nonce, input_ids=ids, probe=None))
        result["bounded_donor_capture_and_qkv_proof_ms"] = (clock() - phase) * 1000
        _require(
            capture["artifact"] == artifact
            and capture["source_prompt_tokens"] == len(ids)
            and capture["original_full_prompt_forwarded"] is False,
            "wrong selective donor capture",
        )
        verify_steps(capture["full_depth_rank_visit_proofs"], len(ids), 48, mini.metadata["identity"]["world"])
        heads = base.mapping.read_envelopes(
            directory / "small", head["artifact"], small.metadata["identity"], original[:12]
        )
        target_artifact = digest([nonce, "shared-small"])
        phase = clock()
        target, receipt = mapper.translate_pooled(actual, source, heads, directory / "small" / target_artifact)
        receipt.update(
            source_skim_forward_tokens=len(original),
            source_full_depth_forward_tokens=len(ids),
            source_total_forward_tokens=len(original) + len(ids),
            source_visit_tokens=12 * len(original) + 48 * len(ids),
            source_capture_scope="original twelve-visit skim plus separate bounded full48 donor",
            source_full_original_context_forwarded=True,
            source_full_original_context_visits=12,
            target_native_opening_tokens=12,
            target_native_suffix_tokens=len(actual["boundary"]["input_ids"]) - actual["prefix_length"],
            skim=skim,
            full_depth_rank_visit_proofs=capture["full_depth_rank_visit_proofs"],
        )
        result.update(
            mapping_wall_ms=(clock() - phase) * 1000,
            selective=actual["selective"],
            memory=actual["memory"],
            actual_target_input_ids=actual["boundary"]["input_ids"],
            target_prompt_tokens=len(actual["boundary"]["input_ids"]),
            compact_input_ids_sha256=actual["boundary"]["input_ids_sha256"],
            capture=capture,
            skim=skim,
            translation=receipt,
            native_head_capture=head,
            native_head_amortized=False,
            source_payload_bytes=source.config["bytes"],
            target_arena_bytes=target.config["bytes"],
            source_arena_config=source.config,
            target_arena_config=target.config,
            mapper_device=str(mapper.device),
            transfer_scope="same-host GPU-pooled FP32 source mmap and BF16 target mmap; all copies charged",
        )
        phase = clock()

        def first(tokens):
            result.update(
                client_ttft_ms=(clock() - started) * 1000,
                receiver_suffix_to_first_token_ms=(clock() - phase) * 1000,
                token_ids=tokens,
            )

        terminal = small.generate(
            dict(
                nonce=nonce,
                input_ids=actual["boundary"]["input_ids"],
                artifact=target_artifact,
                prefix_length=actual["prefix_length"],
            ),
            first,
        )
        _require(
            terminal["token_ids"] == result["token_ids"]
            and len(terminal["load_receipts"]) == small.metadata["identity"]["world"],
            "selective first-token/physical load proof mismatch",
        )
        result.update(
            status="ok", terminal=terminal, prefill_to_logits_ms=terminal["prefill_timing"]["prefill_to_logits_ms"]
        )
    except Exception as error:
        result["error"] = repr(error)
    finally:
        for arena in [source, target]:
            if arena is not None:
                arena.close()
    result["request_through_receipt_ms"] = (clock() - started) * 1000
    return result


def measure(args):
    from tokenizers import Tokenizer

    _require(
        str(args.directory).startswith("/dev/shm/") and args.length in LENGTHS,
        "selective profile requires same-host frozen length",
    )
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(
        mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
        and mini.metadata["directory"] == small.metadata["directory"] == str(args.directory)
        and mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == implementation_sha(),
        "selective resident deployment differs",
    )
    rows = [json.loads(x) for x in args.inputs.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if len(r["input_ids"]) == args.length]
    _require(
        len(rows) == 3 and {r["id"] for r in rows} == {f"realtext-{i}-{args.length}" for i in range(3)},
        "exact frozen three IDs for requested length required",
    )
    _require(
        args.length < small.metadata["settings"]["max_model_len"]
        and mini.metadata["settings"]["max_model_len"] >= args.length + 1,
        "receiver full-input or bounded skim engine capacity insufficient",
    )
    candidate_arm = "native-fallback" if args.length - 13 < 1024 else "skim12-selective-transfer"
    _require(not args.output.exists(), "selective timing output already attempted")
    args.output.mkdir(parents=True)
    mapper = ResidentSkim(args.checkpoint, mini.metadata, small.metadata, args.device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=SCOPE,
            mini=mini.metadata,
            small=small.metadata,
            policy=POLICY,
            mapper_resident_bytes=mapper.resident_bytes,
            mapper_placement=base.device_placement(args.device),
            checkpoint_sha256=mapper.checkpoint_sha256,
            implementation_sha256=implementation_sha(),
            input_file_sha256=file_digest(args.inputs),
            mapper_startup_seconds=mapper.startup_seconds,
            batch_size=1,
            service_route=candidate_arm,
            donor_input_limit=2048,
            original_skim_depth=12,
            source_model_requests_per_candidate=2,
            full_original_native_control=True,
            raw_boundary="unchanged12-token original opening and1-token suffix as fixed baseline; semantic quality comes from separate long4",
        ),
    )
    attempts = []
    for row in sorted(rows, key=lambda r: r["id"]):
        job = base.raw_job(row["id"], row["input_ids"])
        for arm in ["native-small", candidate_arm]:
            with (args.output / (digest([row["id"], arm]) + ".intent.json")).open("x") as f:
                json.dump(dict(uid=row["id"], arm=arm, input_ids_sha256=digest(row["input_ids"])), f)
            result = measure_one(job, arm, mini, small, mapper, tokenizer, args.directory)
            atomic_write(args.output / (result["nonce"] + ".json"), result)
            attempts.append(result)
            print(
                json.dumps({k: result.get(k) for k in ["uid", "arm", "status", "client_ttft_ms", "error"]}), flush=True
            )
    summaries = {}
    for arm in ["native-small", candidate_arm]:
        values = [r["client_ttft_ms"] for r in attempts if r["arm"] == arm and r["status"] == "ok"]
        summaries[arm] = dict(
            attempts=sum(r["arm"] == arm for r in attempts),
            successful=len(values),
            median_client_ttft_ms=statistics.median(values) if values else None,
        )
    pairs = []
    for row in rows:
        pair = {r["arm"]: r for r in attempts if r["uid"] == row["id"] and r["status"] == "ok"}
        if len(pair) == 2:
            pairs.append(
                dict(
                    uid=row["id"],
                    candidate_arm=candidate_arm,
                    original_input_ids_sha256=digest(row["input_ids"]),
                    native_over_service_client_ttft=pair["native-small"]["client_ttft_ms"]
                    / pair[candidate_arm]["client_ttft_ms"],
                )
            )
    atomic_write(
        args.output / "summary.json",
        dict(
            scope=SCOPE,
            context_tokens=args.length,
            service_route=candidate_arm,
            actual_original_skim_request_attempts=sum(bool(r.get("skim_model_request_attempted")) for r in attempts),
            actual_donor_request_attempts=sum(bool(r.get("donor_model_request_attempted")) for r in attempts),
            completed_donor_captures=sum("capture" in r for r in attempts),
            arms=summaries,
            paired=pairs,
            timing_scope=(
                "cold native Small first-token clock starts at length-only routing, no donor work"
                if candidate_arm == "native-fallback"
                else "one cold client clock includes full-original twelve-visit skim, lexical+probe selection, bounded full48 donorQKV, native head, mapping, copies and streamed Small firsttoken"
            ),
            target_semantics=(
                "exact original prompt native fallback and native control"
                if candidate_arm == "native-fallback"
                else "changed selective donor+32 virtualslots+verbatim early12-selected evidence; full original raw controls"
            ),
            pooling_numerics="same frozen ridge and bins; GPU FP32 reduction order may differ from CPU quality reference",
            native_comparison="co-resident Small control; compare separately to archived standalone Small before production speed claims",
            startup_excluded=True,
            pure_engine_prefill_ms=None,
            no_native_only_fallback=candidate_arm != "native-fallback",
            fallback_rule="original mapped context <1024, before any donor or lexical selection",
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
