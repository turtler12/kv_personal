"""Two-request prespecified geometry-matched native cache transport proof."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_question_pipeline as basis
from kvt_vllm.inkling_full_kl import immutable, read
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import _require
from scripts.inkling_full_kl_policy import SETTINGS_SHA

BOUNDARIES = [1024, 2048, 3072, 4095, 4160]
NATIVE_CHUNKS = [dict(start=a, stop=b, count=b - a) for a, b in zip([0, *BOUNDARIES[:-1]], BOUNDARIES, strict=True)]
LOADED_CHUNKS = [dict(start=4095, stop=4160, count=65)]
PROTOCOL = dict(
    format="inkling-full-kl-geometry-recovery-v1",
    new_nonbenchmark_requests=2,
    original_native_kl_limit=1e-5,
    geometry_matched_kl_limit=1e-5,
    all64_causal_positions=list(range(4095, 4159)),
    native_chunks=NATIVE_CHUNKS,
    loaded_chunks=LOADED_CHUNKS,
    prefix_length=4095,
    target_continuation_positions=[4096, 4160],
    restored_six_state_tensors_bitwise=True,
    old_native_boundary_bitwise=True,
    old_monolithic_failure_preserved=True,
    original_teacher_objective_unchanged=True,
    hyperparameters_unchanged=True,
    public_requests=0,
    no_fit_in_this_process=True,
)


def open_engine(args, root, plan):
    from vllm import LLM

    args.role, args.tp, args.max_model_len = "small", 8, 8192
    settings = pilot.engine_kwargs(args, root, plan)
    settings["worker_extension_cls"] = "kvt_vllm.inkling_full_kl_geometry_worker.GeometryWorker"
    settings["scheduler_cls"] = "kvt_vllm.inkling_full_kl_geometry_scheduler.GeometryScheduler"
    settings["kv_transfer_config"].update(
        kv_connector="GeometryConnector", kv_connector_module_path="kvt_vllm.inkling_full_kl_geometry_connector"
    )
    llm = LLM(**settings)
    ranks = llm.collective_rpc("inkling_geometry", args=(args.revision,))
    ranks.sort(key=lambda r: r["rank"])
    _require(
        [r["rank"] for r in ranks] == list(range(8))
        and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in ranks}) == 1,
        "native worker identity/layout disagreement",
    )
    info = json.loads(json.dumps({k: v for k, v in ranks[0].items() if k != "rank"}))
    _require(info == read(root / "engine.json"), "geometry recovery changed model/cache identity")
    atomic_write(root / "geometry-launch.json", dict(settings=settings, identity=info))
    return llm, info


def prior_proof(root, plan):
    uid = plan["declaration"]["split"]["fit"][0]
    requests = {read(p)["label"]: read(p) for p in (root / "requests").glob("*.json") if read(p)["uid"] == uid}
    _require(
        set(requests) == {"teacher", "native-loaded-parity", "zero-baseline", "zero-copy"},
        "different original parity population",
    )
    for record in requests.values():
        _require(
            record["status"] == "ok" and record["settings_sha256"] == SETTINGS_SHA,
            "original request unsuccessful/foreign",
        )
        _require(sorted(r["rank"] for r in record["projection_ranks"]) == list(range(8)), "original rank proof missing")
        _require(record["basis_index_sha256"] == file_digest(root / "adapter/index.json"), "basis changed")
        _require(
            all(
                r["nonce"] == record["nonce"]
                and r["positions"] == list(range(record["spec"]["start"], record["spec"]["stop"]))
                for r in record["projection_ranks"]
            ),
            "historical row/nonce proof differs",
        )
        if record["label"] != "teacher":
            entry = record["mapping_receipt"]
            length = entry["rank_receipts"][0]["prefix_length"]
            verify_ranks(
                root / "small",
                entry["artifact"],
                record["identity"],
                length,
                digest(record["actual_input_ids"][:length]),
                8,
            )
    teacher = requests["teacher"]
    _require(
        teacher["spec"]["start"] == 4095
        and teacher["spec"]["stop"] == 4159
        and len(teacher["actual_input_ids"]) == 4160,
        "original64 causal rows differ",
    )
    path = root / "teachers" / (digest(uid) + ".pt")
    _require(file_digest(path) == teacher["projection_ranks"][0]["teacher_sha256"], "original teacher physical SHA")
    zero = requests["zero-copy"]
    _require(
        zero["projection_ranks"][0]["zero_validation"]["max_logit_absolute_error"] == 0
        and file_digest(root / "validation/zero-baseline.pt") == zero["projection_ranks"][0]["zero_validation_sha256"],
        "zero full-vector identity proof changed",
    )
    from kvt_vllm.inkling_full_kl_geometry_connector import compare_snapshots

    checks = []
    for rank in range(8):
        a, b = (requests[label]["mapping_receipt"] for label in ("zero-baseline", "zero-copy"))
        left = load_rank(root / "small", a["artifact"], a["rank_receipts"][rank])
        right = load_rank(root / "small", b["artifact"], b["rank_receipts"][rank])
        checks.append(dict(rank=rank, groups=compare_snapshots(left, right)))
    old = read(root / "historical-parity.json")
    _require(old["passed"] is False and old["native_kl_limit"] == 1e-5, "historical failed gate must remain failed")
    return uid, requests, path, checks


def run(args):
    root = args.directory
    plan = basis.checked_plan(root)
    uid, old, old_teacher, zero_checks = prior_proof(root, plan)
    ids = old["teacher"]["actual_input_ids"]
    targets = old["teacher"]["original_continuation_ids"]
    _require(targets == ids[-64:], "causal target alignment")
    immutable(
        root / "geometry-protocol.json",
        dict(
            PROTOCOL,
            uid=uid,
            original_input_ids_sha256=digest(ids),
            original_teacher_sha256=file_digest(old_teacher),
            historical_parity_sha256=file_digest(root / "historical-parity.json"),
        ),
    )
    llm, info = open_engine(args, root / "small", plan)
    _require(all(r["identity"] == info["identity"] for r in old.values()), "historical worker identity differs")
    artifact = "geometry-native-" + digest([uid, PROTOCOL])
    projected = root / "geometry-projections"
    projected.mkdir(exist_ok=True)
    saved = []
    for label in ("native-split", "restored-split"):
        destination = root / ("geometry-" + label + ".json")
        _require(not destination.exists(), "geometry request already attempted; preserve and reconcile")
        nonce = digest([PROTOCOL, uid, label])
        spec = dict(uid=uid, nonce=nonce, input_ids_sha256=digest(ids), length=4160, start=4095, stop=4159)
        transfer = dict(inkling_geometry_boundaries=BOUNDARIES)
        ranks = None
        if label == "native-split":
            transfer["inkling_boundary_capture"] = artifact
        else:
            ranks = verify_ranks(root / "small", artifact, info["identity"], 4095, digest(ids[:4095]), 8)
            transfer.update(inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=4095)
        record = dict(
            status="attempting",
            uid=uid,
            label=label,
            nonce=nonce,
            spec=spec,
            actual_input_ids=ids,
            transfer=transfer,
            identity=info["identity"],
            protocol_sha256=digest(PROTOCOL),
        )
        atomic_write(destination, record)
        start_ns = time.time_ns()
        try:
            armed = llm.collective_rpc("inkling_geometry_kl_begin", args=(spec,))
            _require(sorted(r["rank"] for r in armed) == list(range(8)), "missing armed rank")
            output = pilot.native_generate(llm, ids, {}, transfer=transfer, capture=True)
            teacher = projected / "native-split.pt"
            proof = llm.collective_rpc(
                "inkling_geometry_kl_end",
                args=(
                    str(teacher),
                    None if ranks is None else file_digest(teacher),
                    ranks is None,
                    targets,
                    str(projected / (label + "-vectors.pt")),
                    str(old_teacher),
                    file_digest(old_teacher),
                    NATIVE_CHUNKS if ranks is None else LOADED_CHUNKS,
                ),
            )
            proof.sort(key=lambda r: r["rank"])
            _require(
                [r["rank"] for r in proof] == list(range(8))
                and all(r["nonce"] == nonce and r["positions"] == list(range(4095, 4159)) for r in proof),
                "full64 rank proof differs",
            )
            record.update(status="ok", request_id=output.request_id, projection_ranks=proof)
            if ranks is None:
                wait_capture_receipts(root / "small", artifact, 8)
                record["boundary_rank_receipts"] = verify_ranks(
                    root / "small", artifact, info["identity"], 4095, digest(ids[:4095]), 8
                )
            else:
                job = copy.deepcopy(plan["items"][0])
                job["prefix_length"] = 4095
                job["boundary"].update(
                    input_ids=ids, input_ids_sha256=digest(ids), prompt_tokens=4160, native_suffix_tokens=65
                )
                internal = pilot.loaded_request_id(output, artifact, 4095, 4160)
                record["loads"] = pilot.verify_loaded(root / "small", artifact, ranks, job, internal, start_ns)
                audits = [read(root / "small" / f"{artifact}.restore-audit.rank{r}.json") for r in range(8)]
                _require(
                    all(
                        a["bitwise_equal"]
                        and a["request_id"] == internal
                        and a["rank"] == r
                        and a["source_sha256"] == ranks[r]["sha256"]
                        and len(a["groups"]) == 288
                        for r, a in enumerate(audits)
                    ),
                    "missing actual pre-forward bitwise cache proof",
                )
                record["restore_audits"] = audits
        except BaseException as error:
            record.update(status="error", error=repr(error))
            raise
        finally:
            atomic_write(destination, record)
        saved.append(record)
    from kvt_vllm.inkling_full_kl_geometry_connector import compare_snapshots

    old_entry = old["native-loaded-parity"]["mapping_receipt"]
    native_checks = []
    for rank in range(8):
        left = load_rank(root / "small", old_entry["artifact"], old_entry["rank_receipts"][rank])
        right = load_rank(root / "small", artifact, saved[0]["boundary_rank_receipts"][rank])
        native_checks.append(dict(rank=rank, groups=compare_snapshots(left, right)))
    metric = saved[1]["projection_ranks"][0]["metrics"]
    passed = metric["mean_kl"] <= 1e-5 and metric["top1_disagreement"] == 0
    verdict = dict(
        passed=passed,
        protocol=PROTOCOL,
        geometry_matched=metric,
        native_split_vs_original_monolithic=saved[0]["projection_ranks"][0]["versus_original_monolithic"],
        restored_vs_original_monolithic=saved[1]["projection_ranks"][0]["versus_original_monolithic"],
        historical_failed_parity=read(root / "historical-parity.json"),
        historical_failure_reclassified=False,
        native_boundary_bitwise=native_checks,
        zero_cache_bitwise=zero_checks,
        physical_requests={
            p.name: file_digest(p) for p in [root / "geometry-native-split.json", root / "geometry-restored-split.json"]
        },
        original_training_objective_and_hyperparameters_unchanged=True,
        fit_authorized_by_this_process=False,
    )
    atomic_write(root / "geometry-verdict.json", verdict)
    _require(passed, "strict geometry-matched native parity failed; no fitting")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--engine-config", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    run(p.parse_args())


if __name__ == "__main__":
    main()
