"""Independent stock4 replicate after post-request metadata failure; no candidate reruns."""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

from scripts import inkling_long_quality_stock as stock
from scripts import inkling_vllm_native_timing as native
from scripts.inkling_compact_timing_runner import save
from scripts.inkling_delta_screen import publish
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_selective_timing_runner import sha

PLAN = "9ec608be7ded69c0271aed0eddd3aa3207e1ef13c13e1db26c2a5dba1f83caf3"


def read(p):
    return json.loads(Path(p).read_text())


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def corrected_view(bundle):
    original = bundle["plan"]
    assert original["plan_sha256"] == PLAN == digest({k: v for k, v in original.items() if k != "plan_sha256"})
    assert len(original["items"]) == 4
    value = copy.deepcopy(bundle)
    for job, prior in zip(value["plan"]["items"], original["items"], strict=True):
        assert "source_task" not in prior and len(job["boundary"]["input_ids"]) < 32769
        job["source_task"] = job["uid"].split("@", 1)[0]
        assert {k: v for k, v in job.items() if k != "source_task"} == prior
    value["plan"]["metadata_only_stock_recovery_of"] = PLAN
    value["plan"]["plan_sha256"] = digest({k: v for k, v in value["plan"].items() if k != "plan_sha256"})
    return value


def check_origin(config):
    old = Path(config["original"])
    for name, pin in config["original_files"].items():
        assert sha(old / name) == pin, "immutable original changed: " + name
    assert read(old / "status.json")["stage"] == "terminal"
    assert read(old / "profiles/32768/outcome.json")["status"] == "complete"
    failure = read(old / "stock-small/32768/outcome.json")
    assert failure["status"] == "error" and failure["error"] == "KeyError('source_task')"
    jobs = read(old / "runtime-only.json")["plan"]["items"]
    attempts = list((old / "stock-small/32768").glob("*.intent.json"))
    assert len(attempts) == 1 and read(attempts[0])["uid"] == jobs[0]["uid"]
    assert 'POST /v1/completions HTTP/1.1" 200 OK' in (old / "stock-small/32768/server.log").read_text()
    assert not (old / "stock-small/32768/summary.json").exists()
    for name in ("scripts/inkling_long_quality_stock.py", "scripts/inkling_vllm_native_timing.py"):
        assert sha(Path(config["code"]) / name) == read(old / "config.json")["source_sha256"][name], (
            "original scientific helper changed"
        )
    return old


def prepare(config):
    old = check_origin(config)
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    assert not (root / "runtime-only.json").exists(), "recovery already frozen"
    view = corrected_view(read(old / "runtime-only.json"))
    save(root / "runtime-only.json", view)
    save(
        root / "declaration.json",
        dict(
            format="independent-stock4-recovery-v1",
            original_plan_sha256=PLAN,
            corrected_metadata_plan_sha256=view["plan"]["plan_sha256"],
            original_files=config["original_files"],
            previous_attempts=dict(
                stock_request_issued=1,
                response_saved=False,
                uid=view["plan"]["items"][0]["uid"],
                failure_stage="after stream and metrics, before raw persistence",
            ),
            recovery="new independent four-case stock replicate, not completion of prior zero-query attempt",
            model_requests=dict(stock_small_first_tokens=4, mini=0, delta=0, current_v2=0, quality_answers=0),
            sampling=dict(max_tokens=1, temperature=0, seed=42, n=1, ignore_eos=True, return_token_ids=True),
            metadata_only_change="source_task label plus distinct plan provenance; exact all original IDs/generation unchanged",
            automatic_retries=False,
            no_confirmation_authority=True,
        ),
    )


def actual_candidate(old):
    measure = old / "profiles/32768/measurements"
    bundle = read(old / "runtime-only.json")
    jobs = bundle["plan"]["items"]
    deployment = read(measure / "deployment.json")
    summary = read(measure / "summary.json")
    assert summary["complete"] and summary["mapped_requests"] == 16 and summary["plan_sha256"] == PLAN
    assert len(list(measure.glob("*.intent.json"))) == 16
    rows = []
    nonces = set()
    physical = 0
    for i, job in enumerate(jobs):
        records = {
            label: read(measure / f"{label}.json")
            for label in (f"parity-{i}-current", f"parity-{i}-delta", f"warm-{i}-current_v2", f"warm-{i}-delta")
        }
        expected = bundle["freeze"][job["uid"]]
        for label, r in records.items():
            assert (
                r["status"] == "ok"
                and r["uid"] == job["uid"]
                and r["original_input_ids_sha256"] == job["boundary"]["input_ids_sha256"]
            )
            assert (
                r["original_router"]["route"] == "transfer"
                and r["original_router"]["full_original_cpu_routing_ms"] >= 0
            )
            assert (
                r["selective"]["donor_input_ids_sha256"] == expected["donor"]
                and r["compact_input_ids_sha256"] == expected["receiver"]
            )
            assert (
                r["memory"]["native_evidence_spans"] == expected["spans"]
                and r["translation"]["mapper_sha256"] == deployment["adapter_id"]
            )
            assert r["nonce"] not in nonces
            nonces.add(r["nonce"])
            loads = r["terminal"]["load_receipts"]
            assert sorted(x["rank"] for x in loads) == list(range(8)) and all(x["prefill_complete"] for x in loads)
            if "delta" in label:
                assert r["target_arena_bytes"] == 1048576
                assert all(x["delta_restore"]["dynamic_rank_bytes"] == 131072 for x in loads)
                if label.startswith("parity"):
                    assert all(
                        x["delta_restore"]["physical_parity"]["all_six_states_bitwise_equal"]
                        and x["delta_restore"]["physical_parity"]["tensors"] == 288
                        for x in loads
                    )
                    physical += 2304
                else:
                    assert (
                        all(x["delta_restore"]["template_cache_hit"] for x in loads)
                        and r["native_head_capture"]["reused"]
                    )
        tokens = [r["token_ids"] for r in records.values()]
        assert all(t == tokens[0] for t in tokens) and len(tokens[0]) == 1
        current, delta = records[f"warm-{i}-current_v2"], records[f"warm-{i}-delta"]
        rows.append(
            dict(
                uid=job["uid"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                original_tokens=len(job["boundary"]["input_ids"]),
                first_token_ids=tokens[0],
                physical_tensor_comparisons=2304,
                physical_ranks=8,
                all_six_groups_bitwise_equal=True,
                warm_current_v2_ms=current["client_ttft_ms"],
                warm_delta_ms=delta["client_ttft_ms"],
                warm_current_over_delta=current["client_ttft_ms"] / delta["client_ttft_ms"],
                audited_delta_ms=records[f"parity-{i}-delta"]["client_ttft_ms"],
            )
        )
    assert physical == 9216 and len(nonces) == 16
    return dict(
        rows=rows,
        physical_cases=4,
        physical_rank_receipts=32,
        physical_tensor_comparisons=physical,
        warm_current_v2_total_ms=sum(r["warm_current_v2_ms"] for r in rows),
        warm_delta_total_ms=sum(r["warm_delta_ms"] for r in rows),
        cold_delta_setup_and_audit_ms=rows[0]["audited_delta_ms"],
        cold_definition="first delta request on already resident models; includes template setup/head/audit, not engine startup",
        first_token_only_not_full_answer_parity=True,
        hostname=deployment["small"]["hostname"],
    )


def summarize(config):
    old = check_origin(config)
    root = Path(config["output"])
    result = actual_candidate(old)
    result.update(
        scope="independent compiled-stock4 versus preserved exact-state delta/current dev4",
        original_candidate_requests_reused=16,
        new_candidate_requests=0,
        failed_original_stock_requests=1,
        failed_original_stock_response_missing=True,
        no_confirmation_authority=True,
        baseline="separate new compiled stock4 session; no substitution of historical clocks",
        stock_order="same four original cases, new engine session; first request not silently discarded",
        stock_vs_delta_scope="new ordered stock session versus preserved warm-template delta; not a claim of matched engine-cold timing",
        cold_delta_and_stock_startup_reported_separately=True,
    )
    directory = root / "stock-small/32768"
    outcome = read(directory / "outcome.json")
    result["stock_recovery_outcome"] = outcome
    if outcome["status"] == "complete":
        summary = read(directory / "summary.json")
        deployment = read(directory / "deployment.json")
        assert (
            summary["n"] == 4
            and deployment["hostname"].strip() == result["hostname"]
            and "--enforce-eager" not in deployment["command"]
        )
        prior = read(old / "stock-small/32768/deployment.json")
        assert (
            deployment["revision"] == prior["revision"]
            and deployment["model_config_sha256"] == prior["model_config_sha256"]
            and deployment["image"] == prior["image"]
        )
        assert deployment["command"] == prior["command"], "scientific stock command differs"
        jobs = {j["uid"]: j for j in read(root / "runtime-only.json")["plan"]["items"]}
        assert {r["uid"] for r in summary["rows"]} == set(jobs)
        native.configure_profile("small")
        for row in summary["rows"]:
            raw = read(directory / row["raw"])
            job = jobs[row["uid"]]
            assert (
                raw["status"] == "ok"
                and raw["actual_input_ids"] == job["boundary"]["input_ids"]
                and len(raw["first_token_ids"]) == 1
            )
            assert raw["plan_sha256"] == read(root / "runtime-only.json")["plan"]["plan_sha256"]
            stem = Path(row["raw"]).stem
            with gzip.open(directory / (stem + ".before.metrics.gz"), "rt") as f:
                before = native.metrics(f.read())
            with gzip.open(directory / (stem + ".after.metrics.gz"), "rt") as f:
                after = native.metrics(f.read())
            proof = native.metric_evidence(before, after, len(raw["actual_input_ids"]))
            assert proof["verified"]
            target = next(r for r in result["rows"] if r["uid"] == row["uid"])
            target.update(
                stock_client_ttft_ms=raw["ttft_ms"],
                stock_engine_prefill_ms=proof["engine_prefill_ms"],
                stock_over_warm_delta=raw["ttft_ms"] / target["warm_delta_ms"],
            )
        result["stock_total_client_ttft_ms"] = sum(r["stock_client_ttft_ms"] for r in result["rows"])
        result["stock_over_warm_delta_total"] = result["stock_total_client_ttft_ms"] / result["warm_delta_total_ms"]
    result["current_v2_over_delta_warm_total"] = result["warm_current_v2_total_ms"] / result["warm_delta_total_ms"]
    save(root / "summary.json", result)
    return result


def export(config):
    root = Path(config["output"])
    old = Path(config["original"])
    dest = Path(config["export"])
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    with tarfile.open(dest / "evidence.tar.gz", "w:gz") as tf:
        for name, pin in sorted(config["original_files"].items()):
            assert sha(old / name) == pin
            tf.add(old / name, arcname="original/" + name)
            files["original/" + name] = pin
        for p in sorted(root.rglob("*")):
            if (
                p.is_file()
                and "code" not in p.relative_to(root).parts
                and p.suffix in (".json", ".jsonl", ".log", ".gz")
            ):
                name = str(p.relative_to(root))
                tf.add(p, arcname=name)
                files[name] = sha(p)
    save(
        dest / "export-complete.json",
        dict(
            archive_sha256=sha(dest / "evidence.tar.gz"),
            files=files,
            original_candidate_unchanged=True,
            no_confirmation_authority=True,
        ),
    )


def run(config):
    root = Path(config["output"])
    check_origin(config)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (root / "declaration.json").exists()
        if (root / "recovery.intent.json").exists():
            raise RuntimeError("stock replicate already attempted; never automatically retry")
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        save(root / "status.json", dict(stage="queued_for_gpu_lease", new_stock_requests=4, new_candidate_requests=0))
        lease = acquire(config, root)
        try:
            check_origin(config)
            with (root / "recovery.intent.json").open("x") as f:
                json.dump(dict(new_stock_requests=4, independent_replicate=True, automatic_retry=False), f)
            save(root / "status.json", dict(stage="running_stock_replicate"))
            stock.run(config, dict(length=32768, native_max_model_len=32769), root, read(root / "runtime-only.json"))
        except Exception as error:
            save(root / "recovery-error.json", dict(error=repr(error)))
        finally:
            lease.close()
        try:
            summarize(config)
        except Exception as error:
            save(root / "verification-error.json", dict(error=repr(error)))
        save(root / "status.json", dict(stage="terminal", gpu_lease_released=True, new_candidate_requests=0))
        export(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "publish", "summarize"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    {"prepare": prepare, "run": run, "publish": publish, "summarize": summarize}[a.mode](read(a.config))
