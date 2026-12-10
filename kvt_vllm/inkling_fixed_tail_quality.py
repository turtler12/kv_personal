"""Paired continuation checks for the fast full-state fixed-tail transport."""

import argparse
import importlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_online import signature
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts import inkling_quality as quality
from scripts.inkling_ridge_apply import ResidentRidge


def quality_request(service, body):
    """Serve complete greedy continuations with the standard input/load audits."""
    native_mini = body.get("native_mini", False)
    _require(
        service.role == "small"
        and not native_mini
        or service.role == "mini"
        and native_mini
        and service.scope == "trained-depth-full-state-cuda-ipc-v1",
        "invalid quality model role",
    )
    _require(body["deployment_sha256"] == service.metadata["deployment_sha256"], "deployment differs")
    job = body["job"]
    ids = job["boundary"]["input_ids"]
    _require(digest(ids) == job["boundary"]["input_ids_sha256"], "quality input hash differs")
    generation = dict(job["generation"])
    budget = body.get("max_tokens", 0)
    _require(type(budget) is int and 0 <= budget <= generation["max_tokens"], "invalid quality budget")
    if budget:
        generation["max_tokens"] = budget
    _require(generation.get("temperature") == 0 and generation.get("seed") == 42, "greedy seed42 required")
    _require(len(ids) + generation["max_tokens"] <= service.maximum, "quality continuation exceeds capacity")
    artifact = body.get("artifact")
    prefix = body.get("prefix_length", 0)
    if native_mini:
        _require(artifact is None and prefix == 0, "native Mini cannot load transferred state")
        service.llm.collective_rpc("inkling_depth_mode", args=(48,))
    _require((artifact is None and prefix == 0) or (artifact and prefix == job["prefix_length"]), "boundary differs")
    ranks = service.verify_target(artifact, prefix, ids) if artifact else []
    transfer = (
        dict(inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=prefix) if artifact else None
    )
    started = time.perf_counter()
    started_ns = time.time_ns()
    output = pilot.native_generate(service.llm, ids, generation, transfer=transfer)
    native_traces = []
    if native_mini:
        native_traces = service.llm.collective_rpc("inkling_depth_steps")
        _require(
            len(native_traces) == service.info["identity"]["world"]
            and all(
                trace
                and all(step["visits"] == 48 for step in trace)
                and sum(step["tokens"] for step in trace) >= len(ids)
                for trace in native_traces
            ),
            "native Mini did not execute all logical visits",
        )
    loaded = []
    if artifact:
        request_id = pilot.loaded_request_id(output, artifact, prefix, len(ids))
        loaded = pilot.verify_loaded(service.root, artifact, ranks, job, request_id, started_ns)
    parsed = pilot.parsed_quality(service.llm, job, output.outputs[0], service.info["identity"]["model_revision"])
    return dict(
        response=parsed,
        load_receipts=loaded,
        generation=generation,
        input_ids_sha256=digest(ids),
        injected_tokens=prefix,
        native_prompt_tokens=len(ids) - prefix,
        elapsed_seconds=time.perf_counter() - started,
        scope="complete continuation including decode and audit",
        native_donor_step_trace=native_traces,
    )


def compare_ids(candidate, reference):
    """Preserve both sequence lengths when comparing complete and short outputs."""
    common = 0
    for a, b in zip(candidate, reference, strict=False):
        if a != b:
            break
        common += 1
    return dict(
        first_token_equal=bool(candidate and reference and candidate[0] == reference[0]),
        first32_equal=len(candidate) >= 32 and len(reference) >= 32 and candidate[:32] == reference[:32],
        shared_prefix_tokens=common,
        candidate_tokens=len(candidate),
        reference_tokens=len(reference),
        complete_sequence_equal=candidate == reference,
    )


def score(plan, job, result, *, full_budget):
    if not full_budget:
        return dict(score=None, score_status="short_continuation_parity_only")
    manifest = plan["quality"]["manifest"]
    item = next(i for i in manifest["items"] if i["uid"] == job["uid"])
    try:
        return quality.score_response(
            manifest,
            item,
            result["response"],
            {"kind": "python", "response_format": quality.FINAL_CONTENT},
            plan["quality"]["config"].get("scoring", {}),
        )
    except Exception as exc:
        return dict(score=None, score_status="scoring_error", error=repr(exc))


@torch.inference_mode()
def run(args):
    transport = importlib.import_module(args.transport_module)
    FastMapper, create_arena = transport.FastMapper, transport.create_arena
    reference_check = transport.reference_check

    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    refs = json.loads(args.references.read_text())
    _require(refs["plan_sha256"] == plan["plan_sha256"], "reference plan differs")
    references = {row["uid"]: row for row in refs["rows"]}
    args.output.mkdir(parents=True, exist_ok=False)
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == transport.implementation_digest(),
        "quality transport implementation differs",
    )
    _require(mini.metadata["directory"] == small.metadata["directory"] == str(args.directory), "store differs")
    index = json.loads((args.checkpoint / "index.json").read_text())
    provenance = index["run"]["provenance"]
    atomic_write(
        args.output / "deployment.json",
        dict(
            mini=mini.metadata,
            small=small.metadata,
            mapper_index_sha256=file_digest(args.checkpoint / "index.json"),
            plan_sha256=plan["plan_sha256"],
            max_tokens=args.max_tokens,
            precisions=args.precisions,
            transport_module=args.transport_module,
            timing_claim=False,
            state_reference_check_requested=args.verify,
        ),
    )
    records = []
    factory = getattr(transport, "resident_class", getattr(transport, "resident_factory", ResidentRidge))
    with factory(args.checkpoint, provenance, device=args.device) as resident:
        weight_dtypes = sorted({str(entry[3].dtype) for entry in resident._entries})
        deployment = json.loads((args.output / "deployment.json").read_text())
        deployment.update(
            weight_dtypes=weight_dtypes,
            resident_bytes=resident.resident_bytes,
            requested_weight_dtype=os.environ.get("INKLING_RIDGE_DTYPE", "float32"),
            state_reference_check_supported=weight_dtypes == ["torch.float32"],
        )
        deployment["run_digest"] = digest(deployment)
        atomic_write(args.output / "deployment.json", deployment)
        external = []
        if args.baseline_summary:
            external = json.loads(args.baseline_summary.read_text())["records"]
        for job in plan["items"]:
            ids, head, end = job["boundary"]["input_ids"], job["boundary"]["native_head_tokens"], job["prefix_length"]
            _require(digest(ids) == references[job["uid"]]["input_ids_sha256"], "canary prompt differs")
            for arm in ["native-small", *args.precisions]:
                arenas, heads, mapper = [], None, None
                nonce = uuid.uuid4().hex
                row = dict(uid=job["uid"], arm=arm, nonce=nonce, status="error", input_ids_sha256=digest(ids))
                row["weight_dtypes"] = weight_dtypes
                artifact = digest([nonce, "quality-shared"])
                try:
                    body = dict(nonce=nonce, job=job, max_tokens=args.max_tokens)
                    if arm != "native-small":
                        torch.set_float32_matmul_precision(arm)
                        arena = create_arena(
                            args.directory / "small" / artifact, mini.metadata, small.metadata, ids[:end]
                        )
                        arenas.append(arena)
                        (args.directory / "mini" / artifact).symlink_to(arena.directory)
                        h_artifact = digest([nonce, "quality-head"])
                        h_arena = create_arena(
                            args.directory / "small" / h_artifact, small.metadata, small.metadata, ids[:head]
                        )
                        arenas.append(h_arena)
                        small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:head], artifact=h_artifact))
                        mini.call("/capture", dict(nonce=nonce, input_ids=ids[:end], artifact=artifact))
                        heads = h_arena.envelopes("source")
                        mapper = FastMapper(resident, arena, provenance=provenance, batch_rows=args.batch_rows)
                        row["translation"] = mapper.run_head(artifact, heads, head)
                        if args.verify and weight_dtypes == ["torch.float32"]:
                            torch.set_float32_matmul_precision("highest")
                            saved_signature = arena.config["target"]["signature"]
                            try:
                                arena.config["target"]["signature"] = signature(arena.config["target"])
                                row["reference_check"] = reference_check(resident, arena, heads, ids[:end], head)
                            finally:
                                arena.config["target"]["signature"] = saved_signature
                            torch.set_float32_matmul_precision(arm)
                        body.update(artifact=artifact, prefix_length=end)
                    result = small.call("/quality", body)
                    _require(result["input_ids_sha256"] == digest(ids), "served input differs")
                    output = result["response"]["raw_output_ids"]
                    ref_arm = "small" if arm == "native-small" else "mapped"
                    row.update(
                        status="ok",
                        result=result,
                        scoring=score(plan, job, result, full_budget=args.max_tokens == 0),
                        archived_comparison=compare_ids(
                            output, references[job["uid"]]["reference"][ref_arm]["raw_output_ids"]
                        ),
                    )
                    baseline = next(
                        (
                            r
                            for r in [*records, *external]
                            if r["uid"] == job["uid"]
                            and r["arm"] == "highest"
                            and r["status"] == "ok"
                            and r.get("weight_dtypes") == ["torch.float32"]
                        ),
                        None,
                    )
                    if baseline and arm != "native-small":
                        _require(
                            baseline["input_ids_sha256"] == digest(ids)
                            and baseline["result"]["generation"] == result["generation"],
                            "FP32 baseline prompt or generation differs",
                        )
                        row["fresh_fp32_comparison"] = compare_ids(
                            output, baseline["result"]["response"]["raw_output_ids"]
                        )
                except Exception as exc:
                    row.update(status="error", error=repr(exc))
                finally:
                    heads = mapper = None
                    for arena in arenas:
                        path = arena.directory
                        arena.close()
                        shutil.rmtree(path)
                    (args.directory / "mini" / artifact).unlink(missing_ok=True)
                atomic_write(args.output / (nonce + ".json"), row)
                records.append(row)
                print(
                    json.dumps(
                        {
                            k: row.get(k)
                            for k in (
                                "uid",
                                "arm",
                                "status",
                                "scoring",
                                "reference_check",
                                "fresh_fp32_comparison",
                                "archived_comparison",
                                "error",
                            )
                        }
                    ),
                    flush=True,
                )
                atomic_write(args.output / "summary.json", dict(complete=False, records=records))
    atomic_write(args.output / "summary.json", dict(complete=True, records=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "references", "directory", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--transport-module", default="kvt_vllm.inkling_fixed_tail_fast")
    parser.add_argument("--mini-port", type=int, default=19630)
    parser.add_argument("--small-port", type=int, default=19631)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-tokens", type=int, default=64, help="0 uses each frozen full-answer budget")
    parser.add_argument("--batch-rows", type=int, default=4096)
    parser.add_argument("--precisions", nargs="+", choices=["highest", "high", "medium"], default=["highest", "high"])
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
