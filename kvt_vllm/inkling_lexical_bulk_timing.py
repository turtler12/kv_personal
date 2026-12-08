"""Opt-in packed cold64 with bulk mapper transfers and validated bulk restore."""

import json
import os
from functools import partial
from pathlib import Path

from kvt_vllm import inkling_lexical_panel_timing as panel
from kvt_vllm import inkling_lexical_parallel_timing as packed
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_compact_bulk import ResidentSelectiveBulk
from kvt_vllm.inkling_compact_target import TargetArena
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

base = panel.base
check_plan = panel.check_plan
POLICY = panel.POLICY
FROZEN = panel.FROZEN
run_request = panel.run_request
summarize = panel.summarize
SCOPE = "lexical-concentration-dev64-packed-bulk-map-restore-cold-v1"


def implementation():
    return digest(
        [
            packed.implementation(),
            *[
                file_digest(Path(__file__).with_name(n))
                for n in (
                    "inkling_compact_bulk.py",
                    "inkling_compact_target.py",
                    "inkling_compact_bulk_connector.py",
                    "inkling_lexical_bulk_timing.py",
                )
            ],
        ]
    )


class Service(packed.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["kv_transfer_config"].update(
                kv_connector="BulkTargetConnector", kv_connector_module_path="kvt_vllm.inkling_compact_bulk_connector"
            )

    def verify_target(self, artifact, prefix, ids):
        arena = TargetArena(self.root / artifact)
        try:
            _require(
                arena.config["target"]["identity"] == self.info["identity"]
                and arena.config["length"] == prefix
                and arena.config["prefix_sha256"] == digest(ids[:prefix]),
                "bulk target provenance differs",
            )
            return [
                dict(arena.ready("target", rank), identity=self.info["identity"])
                for rank in range(self.info["identity"]["world"])
            ]
        finally:
            arena.close()


MEASURE_ONE = partial(selective.measure_one, parallel_head=True)


def measure(args, *, measurement=MEASURE_ONE, scope=SCOPE, identity=implementation):
    from tokenizers import Tokenizer

    # The input bundle contains only the frozen original plan and precomputed
    # routes for verification. Decisions during timing use original tokens.
    bundle = json.loads(args.inputs.read_text())
    plan = bundle["plan"]
    check_plan(plan)
    routes = bundle["frozen_file"].encode()
    import hashlib

    assert hashlib.sha256(routes).hexdigest() == FROZEN
    frozen = json.loads(routes)
    assert len(plan["items"]) == 64 and plan["plan_sha256"] == frozen["original_plan_sha256"]
    assert frozen["policy"] == POLICY and not args.output.exists()
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    assert mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
    assert all(
        c.metadata["implementation_sha256"] == identity() and c.metadata["directory"] == str(args.directory)
        for c in [mini, small]
    )
    assert max(len(j["boundary"]["input_ids"]) for j in plan["items"]) < small.metadata["settings"]["max_model_len"]
    assert mini.metadata["settings"]["max_model_len"] == 2049
    args.output.mkdir(parents=True)
    mapper = ResidentSelectiveBulk(args.checkpoint, mini.metadata, small.metadata, args.device)
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=scope,
            mini=mini.metadata,
            small=small.metadata,
            plan_sha256=plan["plan_sha256"],
            frozen_route_sha256=FROZEN,
            implementation_sha256=identity(),
            mapper_sha256=mapper.checkpoint_sha256,
            mapper_resident_bytes=mapper.resident_bytes,
            policy=POLICY,
            batch_size=1,
        ),
    )
    pairs = []
    for i, j in enumerate(plan["items"]):
        results = {}
        for arm in ("native-small", "routed") if i % 2 == 0 else ("routed", "native-small"):
            with (args.output / (digest([j["uid"], arm]) + ".intent.json")).open("x") as f:
                json.dump(dict(uid=j["uid"], arm=arm), f)
            r = run_request(j, arm, mini, small, mapper, tok, args.directory, measure=measurement)
            r["scope"] = scope
            atomic_write(args.output / (r["nonce"] + ".json"), r)
            assert r["status"] == "ok", r.get("error")
            if arm == "routed":
                assert frozen["routes"][j["uid"]]["original_sha256"] == r["original_input_ids_sha256"]
                assert frozen["routes"][j["uid"]]["route"] == r["route"]["route"]
            results[arm] = r
        n, t = results["native-small"], results["routed"]
        pairs.append(
            dict(
                uid=j["uid"],
                tokens=len(j["boundary"]["input_ids"]),
                route=t["route"]["route"],
                native_ms=n["client_ttft_ms"],
                routed_ms=t["client_ttft_ms"],
                donor_tokens=t["actual_donor_tokens"],
                native_end_to_end_prefill_to_logits_ms=n["prefill_to_logits_ms"],
                routed_end_to_end_prefill_to_logits_ms=t["prefill_to_logits_ms"],
            )
        )
    atomic_write(
        args.output / "summary.json",
        dict(
            scope=scope,
            policy=POLICY,
            pairs=pairs,
            complete_pairs=len(pairs),
            **summarize(pairs),
            timing_scope="original tokens before CPU dispatch to streamed first token; cold batch-one requests on warm resident models; real native controls",
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
