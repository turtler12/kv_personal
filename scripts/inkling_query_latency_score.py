"""Strict physical full-path paired timing, archive only actual matching requests."""

import argparse
import json
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_confirmation_release import verify_deployment
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_linked_screen import CHECKPOINT, digest, receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_query_likelihood_budget_run import SOURCE_RUNTIME


def compare(root):
    parent = read(root / "runtime-only.json")
    assert digest(parent) == SOURCE_RUNTIME
    done = read(root / "complete.json")
    decl = read(root / "predeclaration.json")
    assert done["complete"] and done["n"] == 2 and done["declaration_sha256"] == digest(decl)
    folder = root / "profiles/262144/measurements"
    dep = read(folder / "deployment.json")
    stockdir = root / "stock-small/262144"
    stockdep = read(stockdir / "deployment.json")
    stock = read(stockdir / "summary.json")
    identity = verify_deployment(
        dict(dep, batch_size=1), dict(donor_policy=parent["policy"]), mini_world=decl["mini_tp"]
    )
    assert dep["mini"]["settings"]["max_num_seqs"] == 32 and dep["adapter_id"] == digest([parent["policy"], CHECKPOINT])
    assert "--enforce-eager" not in stockdep["command"] and "--no-enable-prefix-caching" in stockdep["command"]
    assert dep["hostname"] == stockdep["hostname"] and stock["n"] == 2
    jobs = {j["uid"]: j for j in parent["natural"]["plan"]["items"] if j["declared_window"] == 262144}
    rows = []
    for s in stock["rows"]:
        uid = s["uid"]
        job = jobs[uid]
        raw = read(folder / (digest(uid) + ".json"))
        native = read(stockdir / s["raw"])
        f = parent["freeze"][uid]
        assert (
            native["status"] == "ok"
            and native["metrics"]["verified"]
            and native["actual_input_ids"] == job["boundary"]["input_ids"]
        )
        assert native["deployment_sha256"] == digest(stockdep) and raw["deployment_sha256"] == identity
        assert (
            raw["original_input_ids_sha256"]
            == job["boundary"]["input_ids_sha256"]
            == native["original_input_ids_sha256"]
        )
        assert (
            raw["ranked_ids_equal_scored_qa"]
            and raw["donor_receiver_control_ids_equal_scored_qa"]
            and raw["forced_intervention"]
        )
        assert (
            raw["rerank"]["identity"] == dep["mini"]["identity"]
            and raw["rerank"]["deployment_sha256"] == dep["mini"]["deployment_sha256"]
        )
        assert len(raw["rerank"]["rows"]) == 32 and raw["rerank"]["generated_discarded_tokens"] == 32
        for c, r in zip(raw["prepared"]["candidates"], raw["rerank"]["rows"], strict=True):
            assert r["actual_prompt_ids"] == c["prompt_ids"] and r["actual_logprob_positions"] == list(
                range(c["query_start"], len(c["prompt_ids"]))
            )
            assert r["query_ids"] == c["query_ids"] and len(r["query_token_logprobs"]) == len(c["query_ids"])
        verify_mapped_answer(
            receiver_proof_view(raw, dep, timing=True),
            dict(
                bounded_donor_ids_sha256=f["donor"],
                bounded_donor_tokens=1024,
                forced_receiver_ids_sha256=f["receiver"],
                forced_native_evidence_spans=f["spans"],
            ),
            dep["adapter_id"],
            source_world=decl["mini_tp"],
        )
        assert (
            0 < raw["pre_donor_selection_client_ms"] < raw["client_ttft_ms"] and len(raw["terminal"]["token_ids"]) == 1
        )
        assert raw["full_client_start"] == raw["client_request_start_monotonic"]
        assert (
            abs(raw["client_ttft_ms"] - 1000 * (raw["first_token_client_monotonic"] - raw["full_client_start"])) < 1e-6
        )
        rows.append(
            dict(
                uid=uid,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                original_tokens=len(job["boundary"]["input_ids"]),
                genuine_full_client_ttft_ms=raw["client_ttft_ms"],
                stock_client_ttft_ms=native["ttft_ms"],
                stock_over_genuine=native["ttft_ms"] / raw["client_ttft_ms"],
                ordinal=raw["ordinal"],
                shortlist_and_rerank_ms=raw["rerank_plus_shortlist_client_ms"],
                total_rerank_forward_tokens=raw["rerank"]["actual_mini_forward_tokens"],
                source_donor_tokens=1024,
                stock_engine_prefill_ms=native["metrics"]["engine_prefill_ms"],
                receiver_prefill_ms=raw["prefill_to_logits_ms"],
                raw_sha256=sha(folder / (digest(uid) + ".json")),
                stock_raw_sha256=sha(stockdir / s["raw"]),
            )
        )
    assert len(rows) == 2 and {r["uid"] for r in rows} == set(jobs)
    return dict(
        complete=True,
        n=2,
        rows=rows,
        stock_over_genuine_total=sum(r["stock_client_ttft_ms"] for r in rows)
        / sum(r["genuine_full_client_ttft_ms"] for r in rows),
        stock_total_ms=sum(r["stock_client_ttft_ms"] for r in rows),
        genuine_total_ms=sum(r["genuine_full_client_ttft_ms"] for r in rows),
        scope=f"same-primary fresh prompt caches; separately resident stock compiledTP8 vs MiniTP{decl['mini_tp']}+SmallTP8; no synthetic warmup",
        startup_excluded_from_request_clocks_but_archived=True,
        original_router_would_transfer_n=0,
        forced_intervention_n=2,
        actual_complete_full_path_clock=True,
        no_sum_of_stage_estimates=True,
        new_answer_queries=0,
        policy_same_scored_ids=True,
        confirmation_release_authority=False,
    )


def run(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    while not (root / "complete.json").exists():
        ssh = (
            "ssh -i "
            + config["reader_key"]
            + " -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="
            + config["primary_hostkey"]
        )
        sp.run(["rsync", "-rt", "-e", ssh, config["remote_source"], str(root) + "/"], check=True)
        if (root / "status.json").exists() and read(root / "status.json")["stage"] == "failed":
            raise RuntimeError("timing rejected or failed; no repeated calls")
        if not (root / "complete.json").exists():
            time.sleep(30)
    save(root / "comparison.json", compare(root))
    package = root / "evidence.tar.gz"
    with tarfile.open(package, "w:gz") as tar:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p != package:
                tar.add(p, arcname=p.relative_to(root), recursive=False)
    for p in [root / "comparison.json", package]:
        publish_file(p, config["archive"] + "/" + p.name)
    save(
        root / "verified.json",
        dict(
            readback_verified=True,
            files={"comparison.json": sha(root / "comparison.json"), "evidence.tar.gz": sha(package)},
            confirmation_release_authority=False,
        ),
    )
    publish_file(root / "verified.json", config["archive"] + "/verified.json")
    print(json.dumps(read(root / "comparison.json")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    run(read(a.config))
