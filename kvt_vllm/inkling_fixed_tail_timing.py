"""Cold resident timing for token-aligned full-state translation and fixed native tails.

Use ``serve`` with the native service arguments from inkling_compact_timing,
then ``measure --plan plan.json`` with a frozen fixed-tail pilot plan. Timing
emits one output token regardless of the quality generation budget. Native and
mapped requests consume identical original IDs. Each request charges native
opening capture, donor capture, checksums, full-state mapping, file handoff and
native suffix through the first streamed token on a single client clock.
"""

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as native
from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_attention_adapter import ResidentAttention
from kvt_vllm.inkling_lexical import ResidentLexical
from kvt_vllm.inkling_online import device_placement, signature
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import ResidentRidge

SCOPE = "full-state-fixed-tail-same-host-cold-v1"


def implementation_digest():
    names = (
        "inkling_fixed_tail_timing.py",
        "inkling_compact_timing.py",
        "inkling_map.py",
        "inkling_lexical.py",
        "inkling_attention_adapter.py",
        "inkling_pilot.py",
        "inkling_connector.py",
        "inkling_worker.py",
        "inkling_prefill_clock.py",
    )
    return digest({n: file_digest(Path(__file__).with_name(n)) for n in names})


class Service(native.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        pass

    def implementation_digest(self):
        return implementation_digest()


@torch.inference_mode()
def measure_one(job, arm, mini, small, mapper, adapter, directory, *, clock=time.perf_counter):
    ids = job["boundary"]["input_ids"]
    head, end = job["boundary"]["native_head_tokens"], job["prefix_length"]
    _require(arm in {"native-small", "mapped"} and head == 12 and head < end < len(ids), "invalid fixed-tail job")
    nonce = uuid.uuid4().hex
    result = dict(
        scope=SCOPE,
        uid=job["uid"],
        arm=arm,
        nonce=nonce,
        status="error",
        original_input_ids_sha256=digest(ids),
        prompt_tokens=len(ids),
        native_head_tokens=head,
        prefix_length=end,
        native_suffix_tokens=len(ids) - end,
        client_ttft_ms=None,
        pure_engine_prefill_ms=None,
        phases_ms={},
    )
    phases = result["phases_ms"]
    started = clock()
    checkpoint = started

    def finish_phase(name):
        nonlocal checkpoint
        current = clock()
        phases[name] = (current - checkpoint) * 1000
        checkpoint = current

    try:
        small.call("/begin", {"nonce": nonce})
        finish_phase("receiver_clock_handshake")
        body = dict(nonce=nonce, input_ids=ids)
        if arm == "mapped":
            h = small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:head]))
            finish_phase("native_opening_capture")
            capture = mini.call("/capture", dict(nonce=nonce, input_ids=ids[:end], probe=None))
            finish_phase("mini_capture_and_embedding_export")
            sources = mapping.read_envelopes(
                directory / "mini", capture["artifact"], mini.metadata["identity"], ids[:end]
            )
            heads = mapping.read_envelopes(directory / "small", h["artifact"], small.metadata["identity"], ids[:head])
            embeddings = torch.load(
                directory / "mini" / (capture["artifact"] + ".embeddings.pt"),
                weights_only=True,
                mmap=True,
                map_location="cpu",
            )
            embeddings["identity"] = mini.metadata["identity"]
            finish_phase("source_and_opening_load")
            envelopes, translation = mapping.translate(
                mapper,
                sources,
                provenance=mapper.index["run"]["provenance"],
                source_input_ids=ids[:end],
                target_input_ids=ids[:end],
                embedding_bundle=embeddings,
                target_identity=small.metadata["identity"],
                target_signature=signature(small.metadata),
                head_input_ids=ids[:head],
                heads=heads,
                adapter=adapter,
                output_device="cpu",
            )
            finish_phase("full_state_mapping_and_device_copies")
            artifact = digest([nonce, "mapped"])
            saved = mapping.save_translated(directory / "small", artifact, envelopes)
            result.update(capture=capture, native_head_capture=h, translation=translation, target_ranks=saved)
            del sources, heads, embeddings, envelopes
            finish_phase("target_serialization_and_hashing")
            body.update(artifact=artifact, prefix_length=end)

        def first_token(tokens):
            result.update(client_ttft_ms=(clock() - started) * 1000, token_ids=tokens)
            finish_phase(
                "receiver_load_suffix_and_first_token" if arm == "mapped" else "native_prefill_and_first_token"
            )

        terminal = small.generate(body, first_token)
        _require(result.get("token_ids") == terminal["token_ids"], "terminal token differs")
        injected = end if arm == "mapped" else 0
        _require(
            terminal["original_prompt_tokens"] == len(ids)
            and terminal["injected_tokens"] == injected
            and terminal["native_prompt_tokens"] == len(ids) - injected,
            "terminal prompt boundary differs",
        )
        expected_ranks = set(range(small.metadata["identity"]["world"])) if arm == "mapped" else set()
        loaded = terminal["load_receipts"]
        _require(
            len(loaded) == len(expected_ranks) and {r["rank"] for r in loaded} == expected_ranks,
            "terminal load receipts incomplete",
        )
        result.update(
            status="ok", terminal=terminal, prefill_to_logits_ms=terminal["prefill_timing"]["prefill_to_logits_ms"]
        )
    except Exception as exc:
        result["error"] = repr(exc)
    result["request_through_audit_ms"] = (clock() - started) * 1000
    return result


def measure(args):
    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    mini, small = native.Client(args.mini_port), native.Client(args.small_port)
    _require(
        mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
        and mini.metadata["directory"] == small.metadata["directory"] == str(args.directory),
        "same-host store differs",
    )
    _require(
        mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == implementation_digest(),
        "service implementation differs",
    )
    _require(
        all(
            len(j["boundary"]["input_ids"]) < min(c.metadata["settings"]["max_model_len"] for c in (mini, small))
            for j in plan["items"]
        ),
        "timing prompt exceeds deployed capacity",
    )
    _require(not args.output.exists(), "measurement output must be fresh")
    args.output.mkdir(parents=True)
    provenance = json.loads((args.checkpoint / "index.json").read_text())["run"]["provenance"]
    _require(mini.metadata["role"] == "mini" and small.metadata["role"] == "small", "native service roles differ")
    mapping._provenance(
        provenance,
        mini.metadata["identity"],
        small.metadata["identity"],
        mapping._layout(signature(mini.metadata)),
        mapping._layout(signature(small.metadata)),
    )
    mapper = ResidentRidge(args.checkpoint, provenance, device=args.device)
    adapter = None
    try:
        if args.adapter:
            adapter = ResidentLexical(args.adapter, args.checkpoint, provenance, args.device)
        if args.attention_adapter:
            _require(adapter is not None, "attention correction requires its joint adapter")
            adapter = ResidentAttention(args.attention_adapter, adapter)
        atomic_write(args.output / "plan.json", plan)
        atomic_write(
            args.output / "deployment.json",
            dict(
                scope=SCOPE,
                mini=mini.metadata,
                small=small.metadata,
                implementation_sha256=implementation_digest(),
                ridge_index_sha256=file_digest(args.checkpoint / "index.json"),
                joint_index_sha256=file_digest(args.adapter / "index.json") if args.adapter else None,
                attention_index_sha256=file_digest(args.attention_adapter / "index.json")
                if args.attention_adapter
                else None,
                mapper_placement=device_placement(args.device),
                resident_ridge_bytes=mapper.resident_bytes,
                timing_output_tokens=1,
                timing_generation=dict(temperature=0, seed=42),
            ),
        )
        records = []
        for index, job in enumerate(plan["items"]):
            arms = ("native-small", "mapped") if index % 2 == 0 else ("mapped", "native-small")
            for arm in arms:
                result = measure_one(job, arm, mini, small, mapper, adapter, args.directory)
                atomic_write(args.output / (result["nonce"] + ".json"), result)
                records.append(result)
                print(
                    json.dumps({k: result.get(k) for k in ("uid", "arm", "status", "client_ttft_ms", "error")}),
                    flush=True,
                )
        pairs = []
        for job in plan["items"]:
            by_arm = {r["arm"]: r for r in records if r["uid"] == job["uid"] and r["status"] == "ok"}
            if len(by_arm) == 2:
                n, m = by_arm["native-small"], by_arm["mapped"]
                pairs.append(
                    dict(
                        uid=job["uid"],
                        prompt_tokens=n["prompt_tokens"],
                        native_ms=n["client_ttft_ms"],
                        mapped_ms=m["client_ttft_ms"],
                        speedup=n["client_ttft_ms"] / m["client_ttft_ms"],
                    )
                )
        atomic_write(
            args.output / "summary.json",
            dict(
                scope=SCOPE,
                attempts=len(records),
                successful=sum(r["status"] == "ok" for r in records),
                pairs=pairs,
                target_semantics="original token positions, complete global prefix and live local/convolution histories",
                phase_scope="sequential intervals through first token including file IO; terminal audit timed separately",
                model_startup_excluded=True,
                document_cache_reused=False,
                pure_engine_prefill_ms=None,
            ),
        )
    finally:
        mapper.close()
        if adapter:
            adapter.close()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        native.main(service_class=Service, description=__doc__)
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["measure"])
    for name in ("plan", "directory", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--attention-adapter", type=Path)
    p.add_argument("--mini-port", type=int, default=19330)
    p.add_argument("--small-port", type=int, default=19331)
    p.add_argument("--device", default="cuda:0")
    measure(p.parse_args())


if __name__ == "__main__":
    main()
