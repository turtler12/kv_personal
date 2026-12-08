"""Isolated four-case exact-state parity and cold-setup/warm delta timing."""

import json
import os
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_linked_anchor_runtime as anchor
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_delta_mapper import ResidentSelectiveDelta
from kvt_vllm.inkling_delta_state import DELTA_FORMAT, DeltaArena, template_spec
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256

SCOPE = "anchor-v2-exact-state-global-delta-dev4-v1"
FILES = ("inkling_delta_state.py", "inkling_delta_mapper.py", "inkling_delta_connector.py", "inkling_delta_runtime.py")


def implementation():
    return digest([anchor.implementation(), *[file_digest(Path(__file__).with_name(n)) for n in FILES], SCOPE])


class Service(anchor.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["kv_transfer_config"].update(
                kv_connector="DeltaConnector", kv_connector_module_path="kvt_vllm.inkling_delta_connector"
            )

    def request(self, route, body, emit):
        if route != "/head-capture" or body.get("delta_template") is not True:
            return super().request(route, body, emit)
        _require(
            self.role == "small" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
            "cached head deployment mismatch",
        )
        nonce = body["nonce"]
        _require(
            isinstance(nonce, str) and len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce),
            "invalid native-head nonce",
        )
        spec = template_spec(
            self.info["identity"], base.signature(self.info), body["input_ids"], self.metadata["deployment_sha256"]
        )
        key = digest(spec)
        if not hasattr(self, "delta_heads"):
            self.delta_heads = {}
        hit = key in self.delta_heads
        if not hit:
            _require(len(self.delta_heads) < 4, "bounded head template cache full; no silent eviction")
            self.delta_heads[key] = super().request(route, body, emit)
        actual = self.delta_heads[key]
        return dict(
            actual,
            reused=hit,
            template_key=key,
            native_head_amortized=hit,
            native_capture_and_audit_wall_ms=0 if hit else actual["native_capture_and_audit_wall_ms"],
            template_creation_receipt=actual,
            request_nonce=body["nonce"],
            native_head_model_requests=0 if hit else 1,
        )

    def verify_target(self, artifact, prefix, ids):
        config = json.loads((self.root / artifact / "arena.json").read_text())
        if config["format"] != DELTA_FORMAT:
            return super().verify_target(artifact, prefix, ids)
        arena = DeltaArena(self.root / artifact)
        try:
            spec = template_spec(
                self.info["identity"], base.signature(self.info), ids[:12], self.metadata["deployment_sha256"]
            )
            _require(
                arena.config["template"] == spec
                and arena.config["length"] == prefix
                and arena.config["prefix_sha256"] == digest(ids[:prefix]),
                "delta target request mismatch",
            )
            return [
                dict(arena.ready("target", r), identity=self.info["identity"])
                for r in range(self.info["identity"]["world"])
            ]
        finally:
            arena.close()


class DeltaClient:
    def __init__(self, client, mapper):
        self.client, self.mapper = client, mapper
        self.metadata = client.metadata

    def call(self, route, body):
        if route == "/head-capture":
            receipt = self.client.call(route, dict(body, delta_template=True))
            self.mapper.head_reference = {k: receipt[k] for k in ("artifact", "rank_receipts")}
            return receipt
        return self.client.call(route, body)

    def generate(self, body, first):
        return self.client.generate(body, first)


def check_result(result, frozen, *, delta=False, audit=False):
    _require(result["status"] == "ok", result.get("error", "request failed"))
    _require(
        result["selective"]["donor_input_ids_sha256"] == frozen["donor"]
        and result["compact_input_ids_sha256"] == frozen["receiver"]
        and result["memory"]["native_evidence_spans"] == frozen["spans"],
        "exact same-policy inputs changed",
    )
    loads = result["terminal"]["load_receipts"]
    _require(
        sorted(r["rank"] for r in loads) == list(range(8)) and all(r["prefill_complete"] for r in loads),
        "missing physical rank receipts",
    )
    if delta:
        _require(
            result["target_arena_bytes"] == 1048576 and result["translation"]["fresh_projection_every_request"],
            "delta payload or fresh projection differs",
        )
        for receipt in loads:
            proof = receipt["delta_restore"]
            _require(
                proof["dynamic_rank_bytes"] == 131072 and proof["immutable_template"],
                "rank delta size or template differs",
            )
            if audit:
                _require(
                    proof["physical_parity"]["all_six_states_bitwise_equal"]
                    and proof["physical_parity"]["tensors"] == 288,
                    "actual physical equivalence missing",
                )


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    plan = bundle["plan"]
    check_plan(plan)
    jobs = plan["items"]
    _require(
        len(jobs) == 4 and len({j["uid"] for j in jobs}) == 4 and bundle["scope"] == SCOPE,
        "only frozen genuine dev4 allowed",
    )
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(
        all(
            c.metadata["hostname"] == os.uname().nodename and c.metadata["implementation_sha256"] == implementation()
            for c in (mini, small)
        ),
        "actual worker deployment differs",
    )
    _require(
        mini.metadata["identity"]["world"] == 4 and small.metadata["identity"]["world"] == 8,
        "actual tensor parallel layout differs",
    )
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    baseline = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    delta = object.__new__(ResidentSelectiveDelta)
    delta.__dict__ = baseline.__dict__.copy()  # Identical resident weights; no duplicate GPU bank.
    _require(baseline.checkpoint_sha256 == delta.checkpoint_sha256 == CHECKPOINT_SHA256, "trained weights changed")
    baseline.adapter_id = delta.adapter_id = digest([anchor.POLICY, CHECKPOINT_SHA256])
    delta_client = DeltaClient(small, delta)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=SCOPE,
            mini=mini.metadata,
            small=small.metadata,
            implementation_sha256=implementation(),
            plan_sha256=plan["plan_sha256"],
            adapter_id=delta.adapter_id,
            checkpoint_sha256=CHECKPOINT_SHA256,
            no_sealed_inputs=True,
            cold_means_first_template_request_not_cold_engine=True,
        ),
    )
    records = []

    def request(job, arm, label, audit):
        with (args.output / (label + ".intent.json")).open("x") as stream:
            json.dump(dict(uid=job["uid"], arm=arm, automatic_retry=False, physical_audit=audit), stream)
        dispatch = {}
        delta.audit_physical = audit
        result = selective.measure_one(
            job,
            "selective-transfer",
            mini,
            delta_client if arm == "delta" else small,
            delta if arm == "delta" else baseline,
            tok,
            args.directory,
            prepare_job=lambda j, t: anchor.routed_selection(j, t, dispatch),
            parallel_head=True,
        )
        result.update(
            scope=SCOPE,
            arm=arm,
            label=label,
            original_router=dispatch,
            physical_audit_charged=audit,
            native_head_amortized=result.get("native_head_capture", {}).get("reused", False),
        )
        atomic_write(args.output / (label + ".json"), result)
        check_result(result, bundle["freeze"][job["uid"]], delta=arm == "delta", audit=audit)
        records.append(
            dict(label=label, uid=job["uid"], arm=arm, client_ttft_ms=result["client_ttft_ms"], audited=audit)
        )
        return result

    parity = []
    for i, job in enumerate(jobs):
        reference = request(job, "current_v2", f"parity-{i}-current", False)
        delta.audit_head_reference = reference["native_head_capture"]
        actual = request(job, "delta", f"parity-{i}-delta", True)
        _require(reference["token_ids"] == actual["token_ids"], "actual greedy first-token parity failed")
        parity.append(dict(uid=job["uid"], first_token_ids=actual["token_ids"], all_rank_states_bitwise_equal=True))
    atomic_write(
        args.output / "parity.json",
        dict(passed=True, n=4, rows=parity, records=list(records), additional_audit_cost_charged=True),
    )
    for i, job in enumerate(jobs):
        outputs = {}
        for arm in ("delta", "current_v2") if i % 2 == 0 else ("current_v2", "delta"):
            outputs[arm] = request(job, arm, f"warm-{i}-{arm}", False)
        _require(
            outputs["delta"]["token_ids"] == outputs["current_v2"]["token_ids"] == parity[i]["first_token_ids"],
            "warm greedy parity changed",
        )
    atomic_write(
        args.output / "summary.json",
        dict(
            complete=True,
            scope=SCOPE,
            plan_sha256=plan["plan_sha256"],
            records=records,
            parity_cases=4,
            mapped_requests=16,
            quality_requests=0,
            cold_first_template_record="parity-0-delta",
            cold_setup_and_audit_fully_charged=True,
            warm_records=8,
            warm_totals={
                a: sum(r["client_ttft_ms"] for r in records if r["arm"] == a and r["label"].startswith("warm-"))
                for a in ("delta", "current_v2")
            },
            template_setup_not_amortized_into_cold=True,
            no_confirmation_authority=True,
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
