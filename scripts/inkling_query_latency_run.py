"""Two same-host full-path reranker clocks plus compiled native controls; frozen QA IDs."""

import argparse
import fcntl
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_linked_screen import digest
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_long_quality_stock import run as stock
from scripts.inkling_query_likelihood_budget_run import SOURCE_RUNTIME
from scripts.inkling_query_likelihood_run import backup, wait_priority
from scripts.inkling_selective_timing_runner import run_profile


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        parent = read(root / "runtime-only.json")
        assert digest(parent) == SOURCE_RUNTIME
        decl = read(root / "predeclaration.json")
        assert digest(decl) == config["declaration_sha256"]
        jobs = [j for j in parent["natural"]["plan"]["items"] if j["declared_window"] == 262144]
        assert len(jobs) == 2 and decl["uids"] == [j["uid"] for j in jobs]
        cfg = dict(
            config,
            inputs=str(root / "runtime-only.json"),
            backend_module="kvt_vllm.inkling_query_latency",
            separate_profile_stores=True,
            panel_intent=dict(
                planned_prompt_ids=decl["uids"],
                planned_native_controls=0,
                planned_selective_requests=2,
                planned_native_fallback_requests=0,
                additional_native_head_captures=2,
                bounded_donor_forwards=2,
                planned_candidate_arm="full-path-query-reranker-forced",
                max_donor_tokens=1024,
                actual_rerank_requests=64,
                planned_answer_requests=0,
                planned_timing_requests=2,
            ),
        )
        wait_priority(config)
        save(root / "status.json", dict(stage="queued_full_rerank_clock"))
        backup(config)
        with acquire(config, root):
            wait_priority(config)
            run_profile(
                cfg,
                dict(
                    length=262144,
                    small_kv_bytes=config.get("small_kv_bytes", 13 * 2**30),
                    mini_kv_bytes=config.get("mini_kv_bytes", 6 * 2**30),
                    receiver_max_model_len=config.get("receiver_max_model_len", 8192),
                ),
                root,
            )
        assert read(root / "profiles/262144/outcome.json")["status"] == "complete"
        backup(config)
        wait_priority(config)
        save(root / "status.json", dict(stage="queued_stock_compiled_controls"))
        with acquire(config, root):
            wait_priority(config)
            stock(
                dict(
                    config,
                    stock_case_count=2,
                    stock_full_answers=False,
                    stock_timing=True,
                    stock_container_prefix="inkling-query-rerank-stock",
                ),
                dict(length=262144),
                root,
                parent["natural"],
            )
        assert read(root / "stock-small/262144/outcome.json")["status"] == "complete"
        save(
            root / "complete.json",
            dict(
                complete=True,
                n=2,
                full_genuine_clocks=2,
                stock_controls=2,
                rerank_prompts=64,
                new_answers=0,
                declaration_sha256=digest(decl),
                confirmation_release_authority=False,
            ),
            exclusive=True,
        )
        save(root / "status.json", dict(stage="model_complete_archive_pending"))
        backup(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    c = read(a.config)
    try:
        run(c)
    except BaseException as e:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        backup(c)
        raise
