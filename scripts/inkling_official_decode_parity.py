"""Check exact short live continuations against the actual disk batch1/2 decoder."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_replay_batch as replay
from kvt_vllm.inkling_map import save_translated
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_official_parity import compare, tensor_bytes_sha


def audit_auxiliary(engine, plan, root, proof, result_root):
    """Exercise the actual disk worker capture against preserved live native states."""
    from kvt_vllm.inkling_official_auxiliary import check_capture

    llm, _ = engine
    records = []
    originals = {r["uid"]: r for r in read(proof / "summary.json")["records"]}
    for job in plan["items"]:
        old = originals[job["uid"]]["auxiliary_capture"]
        anchor = old["anchor_visit"]
        ids = job["boundary"]["input_ids"][: job["prefix_length"]]
        destination = root / "aux-capture" / digest(job["uid"])
        llm.collective_rpc("inkling_aux_begin", args=(job["uid"], len(ids), digest(ids), True, True, anchor, True))
        try:
            pilot.native_generate(llm, ids, dict(max_tokens=1, temperature=0, seed=42))
        finally:
            ranks = llm.collective_rpc("inkling_aux_end", args=(str(destination),))
        cap = dict(
            tokens=len(ids),
            prompt_sha256=digest(ids),
            ranks=ranks,
            anchor_visit=anchor,
            capture_early=True,
            truncate=True,
            capture=True,
        )
        check_capture(cap, job, anchor, True)
        checks = []
        for ref in ranks:
            prior = next(r for r in old["ranks"] if r["rank"] == ref["rank"])
            path = result_root / Path(prior["path"]).relative_to("/result")
            if sha(path) != prior["sha256"] or sha(Path(ref["path"])) != ref["sha256"]:
                raise ValueError("auxiliary capture tensor file changed")
            actual, expected = [
                torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in [Path(ref["path"]), path]
            ]
            for visit in range(5, anchor + 1, 6):
                for state in ["k", "v"]:
                    checks.append(
                        dict(
                            rank=ref["rank"],
                            visit=visit,
                            state=state,
                            **compare(actual["global_banks"][visit][state], expected["global_banks"][visit][state]),
                        )
                    )
            for visit, (a, b) in enumerate(
                zip(actual["early_states"]["states"], expected["early_states"]["states"], strict=True)
            ):
                if (a["kv_start"], a["conv_start"]) != (b["kv_start"], b["conv_start"]):
                    raise ValueError("auxiliary capture positions changed")
                for state in a["groups"]:
                    checks.append(
                        dict(
                            rank=ref["rank"],
                            visit=visit,
                            state=state,
                            **compare(a["groups"][state], b["groups"][state]),
                        )
                    )
        records.append(dict(uid=job["uid"], all_equal=all(c["exact"] for c in checks), capture=cap, checks=checks))
        save(root / "auxiliary-capture-parity.json", dict(records=records, complete=len(records) == 2))
    if not all(r["all_equal"] for r in records):
        raise ValueError("disk native auxiliary capture differs from live service")


def prepare(exports, source_plan, model_config, output):
    if output.exists():
        raise ValueError("decode diagnostic directory already exists")
    source = read(source_plan)
    pilot.check_plan(source)
    refs = []
    jobs = []
    entries = {}
    output.mkdir(parents=True)
    for name in ["binding", "revision"]:
        audit = read(exports / ("disk-" + name + "-audit.json"))
        if not audit["all_equal"] or len(audit["states"]) != 2304:
            raise ValueError("disk/live state parity prerequisite missing")
        folder = exports / digest(audit["uid"])
        manifest = read(folder / "manifest.json")
        job = copy.deepcopy(next(j for j in source["items"] if j["uid"] == audit["uid"]))
        if job["boundary"]["input_ids"] != manifest["input_ids"] or job["prefix_length"] != manifest["prefix_length"]:
            raise ValueError("export uses a different dev question")
        live = read(folder / "live-quality.json")["result"]
        if live["generation"]["max_tokens"] != 32:
            raise ValueError("live diagnostic output budget differs")
        job["generation"] = live["generation"]
        jobs.append(job)
        targets = [
            torch.load(folder / f"target-{rank}.pt", map_location="cpu", weights_only=True, mmap=True)
            for rank in range(8)
        ]
        for row in audit["states"]:
            value = targets[row["rank"]]["snapshot"]["states"][row["visit"]]["groups"][row["state"]]
            if tensor_bytes_sha(value) != row["expected_sha256"]:
                raise ValueError("live target changed after numerical parity")
        artifact = "parity-" + digest([audit["mapper_digest"], job["uid"]])
        entry = dict(
            artifact=artifact, translation=audit["translation"], **save_translated(output / "small", artifact, targets)
        )
        entries[job["uid"]] = entry
        refs.append(
            dict(
                uid=job["uid"],
                input_ids_sha256=job["boundary"]["input_ids_sha256"],
                live=live,
                live_source_sha256=sha(folder / "live-quality.json"),
                state_audit_sha256=sha(exports / ("disk-" + name + "-audit.json")),
            )
        )
    quality = copy.deepcopy(source["quality"])
    quality["config"] = read(model_config)["quality"]["config"]
    quality["ledger"] = dict(items=[j["boundary"] for j in jobs])
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=quality,
            items=jobs,
            scope="short_disjoint_development_decoder_equivalence_not_quality",
        )
    )
    save(output / "plan.json", plan)
    mapper = {e["translation"]["mapper_sha256"] for e in entries.values()}
    if len(mapper) != 1:
        raise ValueError("diagnostic inputs use different mappers")
    mapping = dict(plan_sha256=plan["plan_sha256"], mapper_digest=mapper.pop(), items=entries)
    save(output / "mapping.json", mapping)
    save(output / "references.json", refs)
    for width in [1, 2]:
        save(output / f"batch{width}/plan.json", plan)
        save(output / f"batch{width}/mapping.json", mapping)
    return dict(n=len(jobs), plan_sha256=plan["plan_sha256"])


def prepare_auxiliary(proof, audits, baseline, output):
    from scripts.inkling_official_aux_parity import checked_snapshot

    if output.exists():
        raise ValueError("auxiliary decoder diagnostic already exists")
    plan = copy.deepcopy(read(baseline / "plan.json"))
    live = {r["uid"]: r for r in read(proof / "summary.json")["records"] if r.get("state_snapshots")}
    original = Path(next(iter(live.values()))["state_snapshots"]["embeddings"]["path"]).parent.parent
    entries, references = {}, []
    for job in plan["items"]:
        row = live[job["uid"]]
        audit_path = audits / (digest(job["uid"]) + "-audit.json")
        audit = read(audit_path)
        if not audit["all_equal"] or len(audit["states"]) != 2304:
            raise ValueError("selected auxiliary state parity not established")
        if audit["input_ids_sha256"] != job["boundary"]["input_ids_sha256"]:
            raise ValueError("auxiliary proof uses a different question")
        job["generation"] = row["result"]["generation"]
        target = [checked_snapshot(proof, r, original) for r in row["state_snapshots"]["target"]]
        for state in audit["states"]:
            value = target[state["rank"]]["snapshot"]["states"][state["visit"]]["groups"][state["state"]]
            if tensor_bytes_sha(value) != state["expected_sha256"]:
                raise ValueError("selected auxiliary target changed after parity")
        artifact = "aux-parity-" + digest([audit["recipe"]["recipe_digest"], job["uid"]])
        entries[job["uid"]] = dict(
            artifact=artifact,
            translation=audit["translation"],
            recipe=audit["recipe"],
            **save_translated(output / "small", artifact, target),
        )
        references.append(dict(uid=job["uid"], live=row["result"], state_audit_sha256=sha(audit_path)))
    plan.pop("plan_sha256", None)
    plan = pilot.freeze_plan(plan)
    mapping = dict(
        plan_sha256=plan["plan_sha256"],
        mapper_digest=next(iter(entries.values()))["translation"]["mapper_sha256"],
        items=entries,
    )
    save(output / "plan.json", plan)
    save(output / "mapping.json", mapping)
    save(output / "references.json", references)
    for width in [1, 2]:
        save(output / f"batch{width}/plan.json", plan)
        save(output / f"batch{width}/mapping.json", mapping)
    return dict(n=len(entries), plan_sha256=plan["plan_sha256"])


def run(root, model, revision, engine_config, aux_proof=None, aux_result_root=None):
    plan = read(root / "plan.json")
    args = SimpleNamespace(
        plan=root / "plan.json",
        directory=root,
        arms=["mapped"],
        model=str(model),
        revision=revision,
        tp=8,
        batch_tokens=2048,
        gpu_memory_utilization=0.96,
        quality_batch=8,
        preserve_batches=False,
        max_model_len=65537,
        engine_config=engine_config,
        arm="big",
    )
    if aux_proof:
        pilot.WORKER_EXTENSION = "kvt_vllm.inkling_official_auxiliary.AuxiliaryWorker"
    engine = pilot.open_engine(args, root / "small", plan)
    records = []
    refs = {row["uid"]: row for row in read(root / "references.json")}
    for width in [1, 2]:
        args.quality_batch = width
        args.directory = root / f"batch{width}"
        replay.run(args, engine=engine, receiver_root=root / "small")
        for job in plan["items"]:
            p = args.directory / "responses/mapped" / (digest(job["uid"]) + ".json")
            row = read(p)
            if row["status"] != "ok" or sorted(r["rank"] for r in row["load_receipts"]) != list(range(8)):
                raise ValueError("decoder failed or lacks receiver-load evidence")
            reference = refs[job["uid"]]["live"]
            if row["generation"] != reference["generation"]:
                raise ValueError("diagnostic generation policies differ")
            actual = row["response"]["raw_output_ids"]
            expected = reference["response"]["raw_output_ids"]
            records.append(
                dict(
                    uid=job["uid"],
                    batch_width=width,
                    actual_batch_size=row["batch_size"],
                    original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                    exact=actual == expected,
                    actual_output_ids=actual,
                    live_output_ids=expected,
                    response_sha256=sha(p),
                    load_receipts=row["load_receipts"],
                )
            )
            save(root / "progress.json", dict(records=records, complete=False))
    summary = dict(
        complete=True,
        all_equal=all(r["exact"] for r in records),
        questions=len(plan["items"]),
        diagnostic_output_budgets=sorted({j["generation"]["max_tokens"] for j in plan["items"]}),
        quality_claim=False,
        plan_sha256=plan["plan_sha256"],
        engine=engine[1],
        runtime_sha256=sha(Path(__file__)),
        records=records,
    )
    save(root / "summary.json", summary)
    if aux_proof:
        audit_auxiliary(engine, plan, root, aux_proof, aux_result_root)
    if not summary["all_equal"]:
        raise ValueError("batch/live continuations differ; all actual outputs retained")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "prepare-auxiliary", "run"])
    for key in ["exports", "source-plan", "model-config", "root", "model", "engine-config"]:
        p.add_argument("--" + key, type=Path, required=key == "root")
    p.add_argument("--revision")
    p.add_argument("--aux-proof", type=Path)
    p.add_argument("--aux-result-root", type=Path)
    p.add_argument("--state-audits", type=Path)
    p.add_argument("--baseline", type=Path)
    a = p.parse_args()
    if a.phase == "prepare-auxiliary":
        print(json.dumps(prepare_auxiliary(a.aux_proof, a.state_audits, a.baseline, a.root)))
        return
    result = (
        prepare(a.exports, a.source_plan, a.model_config, a.root)
        if a.phase == "prepare"
        else run(a.root, a.model, a.revision, a.engine_config, a.aux_proof, a.aux_result_root)
    )
    print(json.dumps({k: v for k, v in result.items() if k not in ["records", "engine"]}))


if __name__ == "__main__":
    main()
