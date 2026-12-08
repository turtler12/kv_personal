"""Cold batch-one timing of the identical bounded lexical-complement policy.

Full original lexical preprocessing is inside the first-token clock. Native
Mini executes only the frozen <=2048 selective IDs; Q/K/V samples prove actual
native buffers, but never influence selection. Global GPU pooling and mapping
use the frozen base ridge. Small's real opening is charged on every request.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_compact_shared import PooledArena
from kvt_vllm.inkling_compact_shared_rpc import CompactSharedWorker
from kvt_vllm.inkling_selective_donor import POLICY, selective_job, validate_job
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require, from_model

SCOPE = "selective-2048-lexical-complement-cold-same-host-v1"
LENGTHS = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048575)


def implementation_sha():
    return digest(
        dict(
            fast=fast.implementation_sha(),
            **{
                name: file_digest(Path(__file__).with_name(name))
                for name in ["inkling_selective_timing.py", "inkling_selective_donor.py"]
            },
        )
    )


class SelectiveWorker(CompactSharedWorker):
    def inkling_selective_arm(self, length, token_hash):
        _require(type(length) is int and 32 < length <= 2048, "selective native input exceeds frozen budget")
        model = self.model_runner.get_model()
        geometry = from_model(model)
        visits = sorted(v.logical_visit for v in geometry.visits if v.window is None)
        self.selective_proof = dict(
            length=length,
            input_ids_sha256=token_hash,
            visits=visits,
            sample_positions=sorted({0, length // 2, length - 1}),
            ranges={},
            samples={},
        )
        if getattr(self, "selective_hooks_installed", False):
            return
        for physical, layer in enumerate(model.model.layers):
            logical = model.text_config.layer_visit_ids(physical)
            if not set(logical).intersection(visits):
                continue

            def install(att, logical):
                native = att._fa4_attention

                def proof(md, cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
                    result = native(md, cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
                    spec = self.selective_proof
                    if spec is None:
                        return result
                    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                    with gpu_sync_allowed():
                        stop = int(md.seq_lens[0])
                        begin = stop - md.num_actual_tokens
                        visit = next(
                            v for pi, v in enumerate(logical) if att._pass_cache(pi)[1].data_ptr() == cache.data_ptr()
                        )
                        _require(
                            visit in spec["visits"]
                            and num_decodes == 0
                            and len(q) == md.num_actual_tokens
                            and 0 <= begin < stop <= spec["length"],
                            "selective QKV must be actual bounded prefill",
                        )
                        spec["ranges"].setdefault(visit, []).append([begin, stop])
                        sample = [p for p in spec["sample_positions"] if begin <= p < stop]
                        key, value = att._split_kv_cache(cache)
                        page = key.shape[1]
                        for position in sample:
                            block = int(md.block_table[0, position // page])
                            _require(block > 0, "missing selective native KV page")
                            tensors = dict(
                                q=q[position - begin], k=key[block, position % page], v=value[block, position % page]
                            )
                            spec["samples"].setdefault(visit, []).append(
                                dict(
                                    position=position,
                                    **{
                                        name: dict(
                                            shape=list(t.shape),
                                            dtype=str(t.dtype),
                                            sha256=hashlib.sha256(
                                                t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                                            ).hexdigest(),
                                        )
                                        for name, t in tensors.items()
                                    },
                                )
                            )
                    return result

                att._fa4_attention = proof

            install(layer.attn, logical)
        self.selective_hooks_installed = True

    def inkling_selective_read(self):
        from vllm.distributed import get_tensor_model_parallel_rank

        spec = self.selective_proof
        self.selective_proof = None
        _require(spec is not None and set(spec["samples"]) == set(spec["visits"]), "missing selective QKV proof")
        for visit in spec["visits"]:
            ranges = spec["ranges"][visit]
            _require(
                ranges[0][0] == 0
                and ranges[-1][1] == spec["length"]
                and all(a[1] == b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True))
                and [r["position"] for r in spec["samples"][visit]] == spec["sample_positions"],
                "selective prefill positions missing/replayed",
            )
        return dict(spec, rank=get_tensor_model_parallel_rank(), selection_used_attention=False)


class Service(fast.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "mini":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_selective_timing.SelectiveWorker"

    def implementation_digest(self):
        return implementation_sha()

    def request(self, route, body, emit):
        if route != "/capture":
            return super().request(route, body, emit)
        _require(
            self.role == "mini" and body.get("probe") is None and len(body["input_ids"]) <= 2048,
            "selective capture forbids full-input salience or over-budget source",
        )
        self.llm.collective_rpc("inkling_selective_arm", args=(len(body["input_ids"]), digest(body["input_ids"])))
        result = super().request(route, body, emit)
        proofs = self.llm.collective_rpc("inkling_selective_read")
        _require(
            sorted(p["rank"] for p in proofs) == list(range(self.info["identity"]["world"]))
            and all(p["input_ids_sha256"] == digest(body["input_ids"]) for p in proofs),
            "selective proof rank/ID mismatch",
        )
        return dict(result, actual_qkv_proofs=proofs, original_full_prompt_forwarded=False)


class ResidentSelective(fast.ResidentPooled):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter_id = digest([POLICY, self.checkpoint_sha256])

    def translate_pooled(self, job, source, heads, directory):
        validate_job(job)
        # Existing pooled mapper's original_boundary parameter names the actual
        # source sequence. Adapt only its private view; preserve the real ledger.
        source_view = dict(
            job,
            replay=dict(
                job["replay"],
                original_boundary=dict(
                    job["replay"]["original_boundary"], input_ids=job["selective"]["donor_input_ids"]
                ),
            ),
        )
        arena, receipt = super().translate_pooled(source_view, source, heads, directory)
        receipt.pop("source_full_prompt_sha256", None)
        receipt.update(
            format=SCOPE,
            selective=job["selective"],
            source_actual_input_ids_sha256=job["selective"]["donor_input_ids_sha256"],
            original_request_input_ids_sha256=job["selective"]["original_input_ids_sha256"],
            source_capture_scope="actual selective Mini native global KV, GPU-pooled; no full-original donor",
            source_total_forward_tokens=len(job["selective"]["donor_input_ids"]),
            source_future_lookahead=False,
        )
        return arena, receipt


def measure_one(
    job,
    arm,
    mini,
    small,
    mapper,
    tokenizer,
    directory,
    *,
    clock=time.perf_counter,
    prepare_job=None,
    begun_nonce=None,
    parallel_head=False,
    request_started=None,
):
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
        value = base.measure_one(
            job,
            arm,
            mini,
            small,
            mapper,
            tokenizer,
            directory,
            clock=clock,
            **({"begun_nonce": begun_nonce} if begun_nonce else {}),
        )
        value.update(
            scope=SCOPE,
            policy=POLICY,
            deployment_sha256=digest([mini.metadata, small.metadata, mapper.checkpoint_sha256, POLICY]),
        )
        return value
    _require(arm == "selective-transfer", "unknown selective timing arm")
    original = job["boundary"]["input_ids"]
    nonce = begun_nonce or uuid.uuid4().hex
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
    started = clock() if request_started is None else request_started
    _require(isinstance(started, (int, float)) and started <= clock(), "invalid client request start")
    try:
        if begun_nonce is None:
            small.call("/begin", dict(nonce=nonce))
        phase = clock()
        actual = (prepare_job or selective_job)(job, tokenizer)
        result["full_original_lexical_preprocessing_ms"] = (clock() - phase) * 1000
        ids = actual["selective"]["donor_input_ids"]
        bins = actual["memory"]["bins"]
        artifact = digest([nonce, "pooled-mini"])
        source = PooledArena.create(
            directory / "mini" / artifact, mini.metadata["identity"], base.signature(mini.metadata), ids, bins
        )
        result.update(donor_model_request_attempted=True, donor_forward_requested_tokens=len(ids))
        body = dict(nonce=nonce, input_ids=ids, probe=None)
        if parallel_head:
            from kvt_vllm.inkling_compact_head_timing import head_context
            from kvt_vllm.inkling_compact_parallel_timing import Overlap

            _require(original[:12] == ids[:12], "bounded donor and Small opening differ")
            overlap = Overlap(small, clock)
            capture = overlap.capture(mini, body, source)
            head = overlap.head
            result["concurrent_work"] = overlap.intervals
            head_rows = head_context(small, head, original[:12], directory)
        else:
            phase = clock()
            head = small.call("/head-capture", dict(nonce=nonce, input_ids=original[:12]))
            result["native_head_capture_ms"] = (clock() - phase) * 1000
            phase = clock()
            capture = mini.call("/capture", body)
            result["bounded_donor_capture_and_qkv_proof_ms"] = (clock() - phase) * 1000
            head_rows = nullcontext(
                base.mapping.read_envelopes(
                    directory / "small", head["artifact"], small.metadata["identity"], original[:12]
                )
            )
        _require(
            capture["artifact"] == artifact
            and capture["source_prompt_tokens"] == len(ids)
            and capture["original_full_prompt_forwarded"] is False,
            "wrong selective donor capture",
        )
        target_artifact = digest([nonce, "shared-small"])
        phase = clock()
        with head_rows as heads:
            target, receipt = mapper.translate_pooled(actual, source, heads, directory / "small" / target_artifact)
        result.update(
            mapping_wall_ms=(clock() - phase) * 1000,
            selective=actual["selective"],
            memory=actual["memory"],
            actual_target_input_ids=actual["boundary"]["input_ids"],
            target_prompt_tokens=len(actual["boundary"]["input_ids"]),
            compact_input_ids_sha256=actual["boundary"]["input_ids_sha256"],
            capture=capture,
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
            received = clock()
            result.update(
                client_ttft_ms=(received - started) * 1000,
                receiver_suffix_to_first_token_ms=(received - phase) * 1000,
                client_request_start_monotonic=started,
                first_token_client_monotonic=received,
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
        and mini.metadata["settings"]["max_model_len"] >= 2049,
        "receiver full-input or bounded donor engine capacity insufficient",
    )
    candidate_arm = "native-fallback" if args.length - 13 < 1024 else "selective-transfer"
    _require(not args.output.exists(), "selective timing output already attempted")
    args.output.mkdir(parents=True)
    mapper = ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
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
            actual_donor_request_attempts=sum(bool(r.get("donor_model_request_attempted")) for r in attempts),
            completed_donor_captures=sum("capture" in r for r in attempts),
            arms=summaries,
            paired=pairs,
            timing_scope=(
                "cold native Small first-token clock starts at length-only routing, no donor work"
                if candidate_arm == "native-fallback"
                else "one cold client clock includes full-original lexical preprocessing, actual selective donorQKV, native head, mapping, copies and streamed Small firsttoken"
            ),
            target_semantics=(
                "exact original prompt native fallback and native control"
                if candidate_arm == "native-fallback"
                else "changed selective donor+32 virtualslots+verbatim lexical evidence; full original raw controls"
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
