"""Two genuine full-path query-reranked clocks, no synthesized stage sums."""

import json
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_query_likelihood as q
from kvt_vllm import inkling_query_likelihood_runtime as original
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_evidence_replay import merge_ranges
from kvt_vllm.inkling_selective_donor import selected_job
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_long_quality_inputs import CHECKPOINT, MODEL_PINS

SCOPE = "query-likelihood32-full-path-natural256k-forced-v1"


def implementation():
    return digest([original.implementation(), file_digest(Path(__file__)), file_digest(Path(selective.__file__))])


def ranked(rows):
    return [r["range"] for r in sorted(rows, key=lambda r: (-r["mean_query_logprob"], r["range"][0]))]


def match_inputs(prepared, receipt, parent, uid):
    old = parent["shortlists"][uid]
    _require(
        {k: v for k, v in prepared.items() if k != "shortlist_cpu_ms"}
        == {k: v for k, v in old.items() if k != "shortlist_cpu_ms"},
        "fresh shortlist differs",
    )
    _require(
        ranked(receipt["rows"]) == ranked(parent["rerank_receipts"][uid]["rows"]),
        "resident actual ranked passage order differs from scored TP1 selection",
    )


class Service(original.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "mini":
            settings["max_num_seqs"] = 32
            settings["max_num_batched_tokens"] = 1024
            settings["disable_log_stats"] = False

    def request(self, route, body, emit):
        if route != "/rerank":
            return super().request(route, body, emit)
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        _require(
            self.role == "mini" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
            "wrong rerank service",
        )
        nonce = body["nonce"]
        prepared = body["prepared"]
        candidates = prepared["candidates"]
        _require(
            len(nonce) == 32
            and all(c in "0123456789abcdef" for c in nonce)
            and prepared["policy"] == q.POLICY
            and len(candidates) == 32,
            "foreign rerank request",
        )
        for c in candidates:
            _require(
                0 < c["query_start"] < len(c["prompt_ids"]) < self.maximum
                and c["prompt_ids"][c["query_start"] :] == c["query_ids"],
                "invalid bounded question likelihood request",
            )
        params = [
            SamplingParams(
                temperature=0,
                seed=42,
                max_tokens=1,
                prompt_logprobs=0,
                prompt_logprob_start=c["query_start"] - 1,
                detokenize=False,
                skip_reading_prefix_cache=True,
            )
            for c in candidates
        ]
        metrics_before = [asdict(m) for m in self.llm.get_metrics()]
        start = time.perf_counter()
        outputs = self.llm.generate(
            [TokensPrompt(prompt_token_ids=c["prompt_ids"]) for c in candidates], params, use_tqdm=False
        )
        elapsed = 1000 * (time.perf_counter() - start)
        metrics_after = [asdict(m) for m in self.llm.get_metrics()]
        _require(len(outputs) == 32, "missing actual rerank outputs")
        rows = []
        for c, o in zip(candidates, outputs, strict=True):
            positions = [i for i, row in enumerate(o.prompt_logprobs) if row is not None]
            _require(
                positions == list(range(c["query_start"], len(c["prompt_ids"]))),
                "prompt logprobs returned outside question suffix",
            )
            rows.append(dict(q.score_output(c, o), actual_logprob_positions=positions))
        _require(len({r["request_id"] for r in rows}) == 32, "duplicate rerank engine request")
        return dict(
            uid=prepared["uid"],
            nonce=nonce,
            policy=q.POLICY,
            prepared_sha256=digest(prepared),
            rows=rows,
            identity=self.info["identity"],
            deployment_sha256=self.metadata["deployment_sha256"],
            rerank_wall_ms=elapsed,
            actual_batch_size=32,
            batch_scope="one submitted32-request batch; scheduler chunks/preemptions recorded in actual metrics",
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            actual_mini_forward_tokens=sum(len(c["prompt_ids"]) for c in candidates),
            generated_discarded_tokens=32,
            selection_used_generated_tokens=False,
        )


def measure(args):
    parent = json.loads(args.inputs.read_text())
    jobs, _ = original.linked.validate_natural(parent["natural"], 262144)
    _require(args.length == 262144 and len(jobs) == 2, "exact two natural256K cases required")
    mini, small = selective.base.Client(args.mini_port), selective.base.Client(args.small_port)
    for role, client in [("mini", mini), ("small", small)]:
        _require(
            client.metadata["hostname"] == os.uname().nodename
            and client.metadata["identity"]["model_revision"] == MODEL_PINS[role]
            and client.metadata["implementation_sha256"] == implementation(),
            "foreign runtime",
        )
    _require(mini.metadata["settings"]["max_num_seqs"] == 32, "rerank batch capacity differs")
    mapper = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    mapper.adapter_id = digest([q.POLICY, CHECKPOINT])
    _require(mapper.checkpoint_sha256 == CHECKPOINT, "wrong ridge")
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    args.output.mkdir(parents=True, exist_ok=False)
    dep = dict(
        mini=mini.metadata,
        small=small.metadata,
        checkpoint_sha256=CHECKPOINT,
        mapper_sha256=CHECKPOINT,
        adapter_id=mapper.adapter_id,
        policy=q.POLICY,
        implementation_sha256=implementation(),
        scope=SCOPE,
        hostname=os.uname().nodename,
        plan_sha256=parent["natural"]["plan"]["plan_sha256"],
        mapper_startup_seconds=mapper.startup_seconds,
        clock_scope="resident models and weights; no synthetic warmup; fresh prompt caches; first and second request separately",
        reranker_tp=mini.metadata["identity"]["world"],
        archived_quality_reranker_tp=1,
    )
    atomic_write(args.output / "deployment.json", dep)
    records = []
    for ordinal, job in enumerate(jobs):
        uid = job["uid"]
        nonce = uuid.uuid4().hex
        stem = digest(uid)
        atomic_write(
            args.output / (stem + ".intent.json"),
            dict(uid=uid, nonce=nonce, original_input_ids_sha256=job["boundary"]["input_ids_sha256"]),
        )
        started = time.perf_counter()
        prepared = q.shortlist(job, tok)
        receipt = mini.call("/rerank", dict(nonce=nonce, prepared=prepared))
        ranked_at = time.perf_counter()
        atomic_write(args.output / (stem + ".rerank.json"), dict(prepared=prepared, receipt=receipt))
        # A mismatch is saved and rejected before any donor/head/target call.
        match_inputs(prepared, receipt, parent, uid)
        ranges = merge_ranges(ranked(receipt["rows"])[:12])
        actual = selected_job(job, tok, dict(ranges=ranges, ranking=prepared["lexical_ranking"]), policy=q.POLICY)
        frozen = parent["freeze"][uid]
        _require(
            digest(actual["selective"]["donor_input_ids"]) == frozen["donor"]
            and digest(actual["boundary"]["input_ids"]) == frozen["receiver"]
            and digest(actual["replay"]["compressed_input_ids"]) == frozen["control"],
            "fresh full selector changed scored IDs",
        )
        chosen_at = time.perf_counter()
        result = selective.measure_one(
            job,
            "selective-transfer",
            mini,
            small,
            mapper,
            tok,
            args.directory,
            prepare_job=lambda *_, selected=actual: selected,
            parallel_head=True,
            request_started=started,
        )
        _require(result["status"] == "ok", "full genuine request failed")
        result.update(
            scope=SCOPE,
            policy=q.POLICY,
            ordinal=ordinal,
            full_client_start=started,
            full_client_clock="one monotonic interval before fresh CPU shortlist through streamed Small first token",
            rerank=receipt,
            prepared=prepared,
            rerank_plus_shortlist_client_ms=1000 * (ranked_at - started),
            pre_donor_selection_client_ms=1000 * (chosen_at - started),
            original_lexical_router="native",
            forced_intervention=True,
            original_router_executed=False,
            ranked_ids_equal_scored_qa=True,
            donor_receiver_control_ids_equal_scored_qa=True,
            deployment_sha256=digest([mini.metadata, small.metadata, CHECKPOINT, q.POLICY]),
            actual_native_answer_requests=0,
            discarded_rerank_decode_tokens=32,
        )
        atomic_write(args.output / (stem + ".json"), result)
        records.append(
            dict(
                uid=uid,
                file=stem + ".json",
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                client_ttft_ms=result["client_ttft_ms"],
                prefill_to_logits_ms=result["prefill_to_logits_ms"],
                ordinal=ordinal,
            )
        )
    atomic_write(
        args.output / "summary.json",
        dict(
            complete=True,
            n=2,
            records=records,
            scope=SCOPE,
            service_transfer_n=0,
            forced_intervention_n=2,
            confirmation_release_authority=False,
            no_native_or_control_answers=True,
        ),
    )


if __name__ == "__main__":
    original.linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
