"""Run fresh native controls or a frozen mapper on a synthetic retrieval panel."""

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
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_quality import final_content_response
from scripts.inkling_retrieval_panel import correct


def cpu_snapshot(value):
    """Detach each exact tensor slice; never serialize an entire shared GPU allocation."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    return value


@torch.inference_mode()
def run(args):
    transport = importlib.import_module(args.transport_module)
    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    if args.score_kind == "synthetic":
        assert plan["synthetic"] and args.gold is not None
        gold = {r["uid"]: r for r in map(json.loads, args.gold.read_text().splitlines())}
    else:
        items = {r["uid"]: r for r in plan["quality"]["manifest"]["items"]}
        gold = {
            j["uid"]: dict(
                uid=j["uid"],
                input_ids_sha256=digest(j["boundary"]["input_ids"]),
                kind=items[j["uid"]]["eval_id"],
                gold=items[j["uid"]]["gold"],
            )
            for j in plan["items"]
        }
    assert set(gold) == {j["uid"] for j in plan["items"]}
    args.output.mkdir(parents=True, exist_ok=False)
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    assert (
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == transport.implementation_digest()
    )
    assert mini.metadata["directory"] == small.metadata["directory"] == str(args.directory)
    deployment = dict(
        mini=mini.metadata,
        small=small.metadata,
        plan_sha256=plan["plan_sha256"],
        gold_sha256=file_digest(args.gold) if args.gold else digest(plan["quality"]["manifest"]),
        score_kind=args.score_kind,
        label=args.label,
        timing_claim=False,
        transport_module=args.transport_module,
    )
    resident = auxiliary = convolution = None
    if args.checkpoint:
        index = json.loads((args.checkpoint / "index.json").read_text())
        depth = index.get("source_visit_limit", 48)
        os.environ["INKLING_DONOR_VISITS"] = str(depth)
        os.environ["INKLING_RIDGE_DTYPE"] = "bfloat16"
        resident = transport.resident_class(args.checkpoint, index["run"]["provenance"], device=args.device)
        deployment.update(
            checkpoint_index_sha256=file_digest(args.checkpoint / "index.json"),
            source_visit_limit=depth,
            weight_dtypes=sorted({str(e[3].dtype) for e in resident._entries}),
        )
    if args.aux_checkpoint:
        auxiliary_module = importlib.import_module(getattr(args, "auxiliary_module", "kvt_vllm.inkling_small_aux_map"))
        deployment["auxiliary_module"] = auxiliary_module.__name__

        assert resident is not None and depth == 6
        auxiliary = auxiliary_module.AuxWeights(
            args.aux_checkpoint, args.device, temporal=args.aux_temporal, global_conv_policy=args.aux_global_conv_policy
        )
        deployment["auxiliary_checkpoint_index_sha256"] = auxiliary.sha256
        deployment["auxiliary_temporal_weights_sha256"] = auxiliary.temporal_sha256
        deployment["auxiliary_global_conv_policy"] = auxiliary.global_conv_policy
    if args.aux_convolution:
        from kvt_vllm.inkling_aux_convolution import NativeConvolutionWeights

        assert (
            auxiliary is not None
            and args.aux_early_states
            and auxiliary_module.__name__ == "kvt_vllm.inkling_small_aux_map"
        )
        convolution = NativeConvolutionWeights(args.aux_convolution, args.device)
        deployment["native_convolution_index_sha256"] = convolution.sha256
    atomic_write(args.output / "deployment.json", deployment)
    records = []
    try:
        snapshot_limit = args.save_target_items if args.save_target_items is not None else (2 if auxiliary else 0)
        for item_number, job in enumerate(plan["items"]):
            ids = job["boundary"]["input_ids"]
            assert digest(ids) == gold[job["uid"]]["input_ids_sha256"]
            for arm in ["mapped"] if resident else ["native-mini", "native-small"]:
                nonce, arenas = uuid.uuid4().hex, []
                artifact = digest([nonce, args.label, job["uid"]])
                row = dict(
                    uid=job["uid"],
                    arm=arm,
                    label=args.label,
                    status="error",
                    kind=gold[job["uid"]]["kind"],
                    input_ids_sha256=digest(ids),
                    gold=gold[job["uid"]]["gold"],
                )
                began = time.monotonic()
                mapper = heads = None
                try:
                    body = dict(nonce=nonce, job=job, max_tokens=0)
                    service = mini if arm == "native-mini" else small
                    if arm == "native-mini":
                        body["native_mini"] = True
                    if resident:
                        head, end = job["boundary"]["native_head_tokens"], job["prefix_length"]
                        if auxiliary:
                            row["auxiliary_capture"] = small.call(
                                getattr(auxiliary_module, "capture_route", "/aux-capture"),
                                dict(
                                    nonce=nonce,
                                    input_ids=ids[:end],
                                    purpose="auxiliary",
                                    truncate=True,
                                    capture=True,
                                    anchor_visit=auxiliary.anchor,
                                    capture_early=args.aux_early_states,
                                    deployment_sha256=small.metadata["deployment_sha256"],
                                ),
                            )
                        arena = transport.create_arena(
                            args.directory / "small" / artifact, mini.metadata, small.metadata, ids[:end]
                        )
                        arenas.append(arena)
                        (args.directory / "mini" / artifact).symlink_to(arena.directory)
                        h_artifact = digest([nonce, "head"])
                        h_arena = transport.create_arena(
                            args.directory / "small" / h_artifact, small.metadata, small.metadata, ids[:head]
                        )
                        arenas.append(h_arena)
                        small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:head], artifact=h_artifact))
                        row["donor_capture"] = mini.call(
                            "/capture", dict(nonce=nonce, input_ids=ids[:end], artifact=artifact)
                        )
                        heads = h_arena.envelopes("source")
                        mapper_type, extra = transport.FastMapper, {}
                        if auxiliary:
                            mapper_type = auxiliary_module.AuxMapper
                            extra = dict(
                                auxiliary=auxiliary, capture=row["auxiliary_capture"], result_root=args.result_root
                            )
                        if convolution:
                            from kvt_vllm.inkling_aux_convolution import NativeConvolutionMapper

                            mapper_type = NativeConvolutionMapper
                            extra["convolution"] = convolution
                        mapper = mapper_type(
                            resident, arena, provenance=index["run"]["provenance"], batch_rows=args.batch_rows, **extra
                        )
                        row["translation"] = mapper.run_head(artifact, heads, head)
                        if item_number < snapshot_limit:
                            folder = args.output / ("transfer-" + digest(job["uid"]))
                            folder.mkdir()
                            snapshots = {}
                            for role, envelopes in (
                                ("source", arena.envelopes("source")),
                                ("head", heads),
                                ("target", arena.envelopes("target")),
                            ):
                                stored = []
                                for rank, envelope in enumerate(envelopes):
                                    path = folder / f"{role}.rank{rank}.pt"
                                    atomic_write(path, cpu_snapshot(envelope), tensor=True)
                                    stored.append(
                                        dict(
                                            rank=rank,
                                            path=str(path),
                                            sha256=file_digest(path),
                                            bytes=path.stat().st_size,
                                        )
                                    )
                                snapshots[role] = stored
                            path = folder / "embeddings.pt"
                            atomic_write(
                                path,
                                dict(
                                    embeddings=cpu_snapshot(arena.tensor("embeddings")),
                                    prefix_sha256=arena.config["prefix_sha256"],
                                ),
                                tensor=True,
                            )
                            snapshots["embeddings"] = dict(
                                path=str(path), sha256=file_digest(path), bytes=path.stat().st_size
                            )
                            row["state_snapshots"] = snapshots
                            row["target_snapshots"] = snapshots["target"]
                        body.update(artifact=artifact, prefix_length=end)
                    result = service.call("/quality", body)
                    assert result["input_ids_sha256"] == digest(ids) and result["generation"] == job["generation"]
                    assert final_content_response(
                        result["response"], {"kind": "python", "response_format": "inkling-final-content-v1"}
                    )
                    if resident:
                        assert len(result["load_receipts"]) == small.metadata["identity"]["world"]
                    if args.score_kind == "official":
                        from kvt_vllm.inkling_fixed_tail_quality import score

                        scored = score(plan, job, result, full_budget=True)
                        assert scored["score"] is not None, scored
                        is_correct = scored["score"] == 1.0
                    else:
                        is_correct = correct(result["response"]["text"], row["gold"])
                        scored = dict(score=float(is_correct), score_status="ok")
                    row.update(
                        status="ok",
                        result=result,
                        correct=is_correct,
                        scoring=scored,
                        full_request_seconds=time.monotonic() - began,
                    )
                except Exception as exc:
                    row["error"] = repr(exc)
                    raise
                finally:
                    mapper = heads = None
                    for arena in arenas:
                        path = arena.directory
                        arena.close()
                        shutil.rmtree(path)
                    (args.directory / "mini" / artifact).unlink(missing_ok=True)
                    records.append(row)
                    atomic_write(args.output / (nonce + ".json"), row)
                    atomic_write(args.output / "summary.json", dict(complete=False, records=records))
                    print(json.dumps({k: row.get(k) for k in ("uid", "arm", "correct", "status", "error")}), flush=True)
    finally:
        if resident:
            resident.close()
    atomic_write(args.output / "summary.json", dict(complete=True, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "directory", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--gold", type=Path)
    p.add_argument("--score-kind", choices=["synthetic", "official"], default="synthetic")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--aux-checkpoint", type=Path)
    p.add_argument(
        "--auxiliary-module",
        choices=(
            "kvt_vllm.inkling_small_aux_map",
            "kvt_vllm.inkling_postglobal_aux",
            "kvt_vllm.inkling_attention_aux_map",
            "kvt_vllm.inkling_anchor_associative_map",
        ),
        default="kvt_vllm.inkling_small_aux_map",
    )
    p.add_argument("--aux-early-states", action="store_true")
    p.add_argument("--aux-temporal", type=Path)
    p.add_argument("--aux-convolution", type=Path)
    p.add_argument("--aux-global-conv-policy", choices=["mapped", "zero"], default="mapped")
    p.add_argument("--save-target-items", type=int)
    p.add_argument("--result-root", type=Path, default=Path("/home/ubuntu/quality-hillclimb-20261210"))
    p.add_argument("--label", required=True)
    p.add_argument("--transport-module", default="kvt_vllm.inkling_depth_transfer")
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-rows", type=int, default=4096)
    run(p.parse_args())
