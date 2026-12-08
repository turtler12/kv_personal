"""Locked full-KL four-case development QA; immutable linked controls reused."""

import shutil

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_question_pipeline as basis
from kvt_vllm.inkling_full_kl import clone_file, corrected, read
from kvt_vllm.inkling_selective_development import stage_heads
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank
from kvt_vllm.inkling_worker import _require


def run(args):
    root, qa = args.directory, args.directory / "qa"
    locked = read(root / "locked-coefficients.json")
    verdict = read(root / "excluded-verdict.json")
    _require(
        verdict["passed"] and verdict["locked_sha256"] == file_digest(root / "locked-coefficients.json"),
        "heldout-accepted locked weights required",
    )
    if args.phase == "qa-prepare":
        linked = read(args.linked / "plan.json")
        pilot.check_plan(linked)
        _require(linked["plan_sha256"] == basis.LINKED32, "wrong immutable original-ID controls")
        items = {j["uid"]: j for j in linked["items"]}
        plan = pilot.freeze_plan(
            {
                **{k: v for k, v in linked.items() if k != "plan_sha256"},
                "items": [items[u] for u in basis.PUBLIC],
                "scope": "full-KL locked four-case development QA",
                "full_kl_locked_sha256": file_digest(root / "locked-coefficients.json"),
            }
        )
        qa.mkdir(exist_ok=False)
        atomic_write(qa / "plan.json", plan)
        clone_file(args.linked / "mini/engine.json", qa / "mini/engine.json")
        capture = read(args.linked / "mini/capture.json")
        _require(capture["complete"] and capture["plan_sha256"] == basis.LINKED32, "incomplete public source")
        for job in plan["items"]:
            artifact = job["memory"]["source_artifact"]
            _require(
                capture["records"][job["uid"]]["input_ids"] == job["selective"]["donor_input_ids"],
                "different public source IDs",
            )
            for suffix in (".rank0.pt", ".rank0.json", ".embeddings.pt"):
                clone_file(args.linked / "mini" / (artifact + suffix), qa / "mini" / (artifact + suffix))
        stage_heads(plan, args.linked / "small", qa / "small", args.checkpoint)
        source = read(args.linked / "mapping.json")
        selected = {u: source["items"][u] for u in basis.PUBLIC}
        for entry in selected.values():
            for ref in entry["rank_receipts"]:
                load_rank(args.linked / "small", entry["artifact"], ref)
                for suffix in (".pt", ".json"):
                    name = entry["artifact"] + f".rank{ref['rank']}" + suffix
                    clone_file(args.linked / "small" / name, qa / "small" / name)
        atomic_write(qa / "mapping.json", {**source, "plan_sha256": plan["plan_sha256"], "items": selected})
        basis.features(qa, args.checkpoint, plan)
        shutil.copytree(root / "adapter", qa / "adapter")
        mapped = {j["uid"]: corrected(qa, plan, j, locked["coefficients"]) for j in plan["items"]}
        (qa / "mapping.json").rename(qa / "baseline-mapping.json")
        identities = {e["translation"]["mapper_sha256"] for e in mapped.values()}
        _require(len(identities) == 1, "mixed QA adapter identities")
        atomic_write(
            qa / "mapping.json", dict(plan_sha256=plan["plan_sha256"], mapper_digest=identities.pop(), items=mapped)
        )
        atomic_write(
            qa / "reference-reuse.json",
            dict(
                original_linked_plan_sha256=basis.LINKED32,
                original_uids=list(basis.PUBLIC),
                same_generation_and_evidence_ids=True,
                baseline_and_control="immutable official linked32 mapped and evidence_only records",
                new_donor_requests=0,
                new_native_reference_requests=0,
                locked_sha256=file_digest(root / "locked-coefficients.json"),
                excluded_verdict_sha256=file_digest(root / "excluded-verdict.json"),
            ),
        )
    elif args.phase == "qa":
        from kvt_vllm.inkling_replay_batch import run as generate

        args.directory, args.plan = qa, qa / "plan.json"
        args.arms, args.quality_batch, args.mapped_batch, args.tp = ["mapped_replay"], 4, 4, 8
        args.max_model_len = 8192
        generate(args)
    else:
        plan, maps = read(qa / "plan.json"), read(qa / "mapping.json")
        records = {}
        for job in plan["items"]:
            path = qa / "replay-responses/mapped_replay" / (digest(job["uid"]) + ".json")
            record = read(path)
            _require(
                record["status"] == "ok"
                and record["plan_sha256"] == plan["plan_sha256"]
                and record["actual_input_ids"] == job["boundary"]["input_ids"]
                and record["generation"] == job["generation"]
                and len(record["load_receipts"]) == 8
                and record["mapping_receipt"] == maps["items"][job["uid"]],
                "public QA lacks actual matched receipts",
            )
            records[job["uid"]] = file_digest(path)
        atomic_write(
            qa / "completion.json",
            dict(
                complete=True,
                n=4,
                records=records,
                plan_sha256=plan["plan_sha256"],
                mapper_sha256=maps["mapper_digest"],
                locked_sha256=file_digest(root / "locked-coefficients.json"),
                official_score_required_before_promotion=True,
            ),
        )
