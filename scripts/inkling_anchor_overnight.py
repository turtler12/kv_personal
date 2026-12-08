"""Finite anchor-v2 overnight raw timing: two lengths, no quality requests."""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import json
import subprocess as sp
import tarfile
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from scripts.inkling_compact_timing_runner import save
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_long_quality_stock import run as stock_run
from scripts.inkling_selective_timing_runner import run_profile, sha

UTC = timezone.utc  # noqa: UP017 -- remote Python3.10
LENGTHS = (524288, 1048575)
NOT_BEFORE = "2026-12-09T06:00:00+00:00"
SELECTOR = "f3f485d7a8a4f03099c6beeec56b4d6c1e27e708117278fc2652256b2582d0fe"


def read(path):
    return json.loads(Path(path).read_text())


def reason(config, now=None):
    now = now or datetime.now(UTC)
    if now < datetime.fromisoformat(NOT_BEFORE):
        return "waiting_overnight_window"
    predecessor = Path(config["predecessor_status"])
    if not predecessor.exists() or read(predecessor).get("stage") != "terminal":
        return "yielding_to_original_overnight_sweep"
    return None


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm import inkling_linked_anchors as anchor
    from kvt_vllm.inkling_anchor_overnight_runtime import implementation
    from kvt_vllm.inkling_compact_timing import raw_job
    from kvt_vllm.inkling_pilot import freeze_plan
    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_confirmation_release import CHECKPOINT_SHA256

    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "prepared.json").exists():
        raise ValueError("already frozen; never replace prepared inputs")
    if sha(Path(anchor.__file__)) != SELECTOR or sha(Path(config["checkpoint"]) / "index.json") != CHECKPOINT_SHA256:
        raise ValueError("frozen anchor selector/checkpoint changed")
    cfg = read(Path(config["models"]) / "Small/config.json")
    maximum = cfg.get("text_config", cfg)["model_max_length"]
    if maximum != 1048576 or any(n + 1 > maximum for n in LENGTHS):
        raise ValueError("true native context limit differs")
    wanted = {f"realtext-0-{n}": n for n in LENGTHS}
    selected = {}
    with Path(config["raw_inputs"]).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("id") in wanted:
                if row["id"] in selected or len(row["input_ids"]) != wanted[row["id"]]:
                    raise ValueError("raw input duplicate/length mismatch")
                selected[row["id"]] = row
    if set(selected) != set(wanted):
        raise ValueError("missing unchanged raw sweep rows")
    tok = Tokenizer.from_file(config["models"] + "/Mini/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    jobs = []
    frozen = {}
    for length in LENGTHS:
        raw = selected[f"realtext-0-{length}"]
        job = raw_job(raw["id"], raw["input_ids"])
        job.update(declared_window=length, source_task="raw-realtext-timing")
        actual = anchor.select(job, tok)
        if len(actual["boundary"]["input_ids"]) >= 8192 or len(actual["selective"]["donor_input_ids"]) > 1024:
            raise ValueError("frozen compact candidate capacity exceeded")
        jobs.append(job)
        frozen[job["uid"]] = dict(
            donor=digest(actual["selective"]["donor_input_ids"]),
            receiver=digest(actual["boundary"]["input_ids"]),
            spans=actual["memory"]["native_evidence_spans"],
            raw_source_row_sha256=digest(raw),
        )
    plan = freeze_plan(
        dict(
            kind="matched-latency",
            items=jobs,
            scope="raw timing only; no gradable questions",
            original_input_file_sha256=sha(config["raw_inputs"]),
        )
    )
    bundle = dict(plan=plan, freeze=frozen, selector_sha256=SELECTOR, policy=anchor.POLICY)
    for length in LENGTHS:
        out = root / str(length)
        out.mkdir(exist_ok=True)
        save(out / "runtime-only.json", bundle)
        save(out / "config.json", config)
        save(
            out / "quality-gate.json",
            dict(
                valid=True,
                timing_only=True,
                no_quality_claim=True,
                checkpoint_sha256=CHECKPOINT_SHA256,
                selector_sha256=SELECTOR,
                implementation_sha256=implementation(),
                source_bundle_sha256=sha(root / "code.tar.gz"),
                raw_input_file_sha256=sha(config["raw_inputs"]),
                plan_sha256=plan["plan_sha256"],
                freeze_sha256=digest(frozen),
                native_model_max_length=maximum,
                native_max_model_len=length + 1,
                compact_max_model_len=8192,
                donor_max_model_len=2049,
                not_before_utc=NOT_BEFORE,
                requests_per_length=dict(stock_small_firsttoken=1, mini=1, native_head=1, mapped_firsttoken=1),
                no_confirmation_authority=True,
                selector_unchanged=True,
            ),
        )
    save(
        root / "prepared.json",
        dict(
            complete=True,
            source_file_sha256=sha(config["raw_inputs"]),
            selected_ids=list(wanted),
            lengths=list(LENGTHS),
            model_limit=maximum,
            selected_original_ids_sha256={j["uid"]: j["boundary"]["input_ids_sha256"] for j in jobs},
            model_calls=0,
            no_quality_or_sealed_inputs=True,
        ),
    )


def phase(config, out, name, callback):
    outcome = out / (name + "-phase-outcome.json")
    if outcome.exists():
        return
    if (out / (name + "-phase-intent.json")).exists():
        save(outcome, dict(status="interrupted_previous_attempt", automatic_retry=False))
        return
    while True:
        why = reason(config)
        if why:
            save(Path(config["output"]) / "status.json", dict(stage=why, length=int(out.name), phase=name))
            time.sleep(30)
            continue
        lease = acquire(config, out)
        if reason(config) is None:
            break
        lease.close()
    try:
        with (out / (name + "-phase-intent.json")).open("x") as f:
            json.dump(dict(started_utc=datetime.now(UTC).isoformat(), automatic_retry=False), f)
        save(Path(config["output"]) / "status.json", dict(stage="running", length=int(out.name), phase=name))
        callback()
        save(outcome, dict(status="terminal", finished_utc=datetime.now(UTC).isoformat()))
    except Exception as error:
        save(outcome, dict(status="error", error=repr(error), automatic_retry=False))
    finally:
        lease.close()


def summarize(out, length):
    from scripts import inkling_vllm_native_timing as native

    job = next(j for j in read(out / "runtime-only.json")["plan"]["items"] if j["declared_window"] == length)
    stock = out / "stock-small" / str(length)
    candidate = out / "profiles" / str(length)
    summary = dict(
        length=length,
        uid=job["uid"],
        original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
        no_quality_claim=True,
        no_confirmation_authority=True,
        stock_complete=False,
        candidate_complete=False,
        native_model_limit=length + 1,
        first_request_cold=True,
    )
    if (stock / "outcome.json").exists():
        summary["stock_outcome"] = read(stock / "outcome.json")
    if (candidate / "outcome.json").exists():
        summary["candidate_outcome"] = read(candidate / "outcome.json")
    if summary.get("stock_outcome", {}).get("status") == "complete":
        [row] = read(stock / "summary.json")["rows"]
        raw = read(stock / row["raw"])
        if (
            raw["actual_input_ids"] != job["boundary"]["input_ids"]
            or "--enforce-eager" in read(stock / "deployment.json")["command"]
        ):
            raise ValueError("stock original IDs or compiled configuration differs")
        stem = Path(row["raw"]).stem
        with gzip.open(stock / (stem + ".before.metrics.gz"), "rt") as f:
            before = f.read()
        with gzip.open(stock / (stem + ".after.metrics.gz"), "rt") as f:
            after = f.read()
        native.configure_profile("small")
        evidence = native.metric_evidence(native.metrics(before), native.metrics(after), length)
        if not evidence["verified"]:
            raise ValueError("full uncached stock prompt not proven")
        summary.update(
            stock_complete=True,
            stock_client_ttft_ms=raw["ttft_ms"],
            stock_engine_prefill_ms=evidence["engine_prefill_ms"],
        )
    if summary.get("candidate_outcome", {}).get("status") == "complete":
        raw = read(candidate / "measurements/request.json")
        info = read(candidate / "measurements/summary.json")
        expected = read(out / "runtime-only.json")["freeze"][job["uid"]]
        loads = raw["terminal"]["load_receipts"]
        if (
            raw["status"] != "ok"
            or raw["original_input_ids_sha256"] != job["boundary"]["input_ids_sha256"]
            or raw["selective"]["donor_input_ids_sha256"] != expected["donor"]
            or raw["compact_input_ids_sha256"] != expected["receiver"]
            or sorted(r["rank"] for r in loads) != list(range(8))
            or not all(r["prefill_complete"] for r in loads)
        ):
            raise ValueError("actual overnight transfer proof failed")
        summary.update(
            candidate_complete=True,
            candidate_client_ttft_ms=raw["client_ttft_ms"],
            receiver_pure_engine_prefill_ms=raw.get("pure_engine_prefill_ms"),
            original_router=info["original_router"],
            forced_intervention=info["forced_intervention"],
            service_transfer=info["service_transfer"],
        )
    if summary["stock_complete"] and summary["candidate_complete"]:
        summary[
            "stock_over_forced_transfer_ttft" if summary["forced_intervention"] else "stock_over_routed_transfer_ttft"
        ] = summary["stock_client_ttft_ms"] / summary["candidate_client_ttft_ms"]
    save(out / "summary.json", summary)
    return summary


def export(config, out):
    dest = Path(config["export"]) / out.name
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    archive = dest / "evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(out.rglob("*")):
            if path.is_file() and "store" not in path.parts and path.suffix in (".json", ".jsonl", ".log", ".gz"):
                name = str(path.relative_to(out))
                stream.add(path, arcname=name)
                files[name] = sha(path)
        source = Path(config["output"]) / "code.tar.gz"
        stream.add(source, arcname="code.tar.gz")
        files["code.tar.gz"] = sha(source)
    save(
        dest / "export-complete.json",
        dict(
            archive_sha256=sha(archive),
            files=files,
            window=int(out.name),
            selector_sha256=SELECTOR,
            no_quality_or_confirmation_authority=True,
        ),
    )


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not read(root / "prepared.json")["complete"]:
            raise ValueError("CPU preparation incomplete")
        for name, pin in config["source_sha256"].items():
            if sha(Path(config["code"]) / name) != pin:
                raise ValueError("source changed " + name)
        for length in LENGTHS:
            out = root / str(length)
            local = copy.deepcopy(config)
            local.update(
                inputs=str(out / "runtime-only.json"),
                overnight_inputs=str(out / "runtime-only.json"),
                shared_directory="/result/store",
                panel_intent=dict(
                    planned_prompt_ids=[f"realtext-0-{length}"],
                    planned_native_controls=0,
                    planned_selective_requests=1,
                    planned_native_fallback_requests=0,
                    additional_native_head_captures=1,
                    bounded_donor_forwards=1,
                    max_donor_tokens=1024,
                    planned_candidate_arm="anchor-v2-transfer-or-explicit-forced-diagnostic",
                ),
            )
            spec = dict(
                length=length,
                receiver_max_model_len=8192,
                native_max_model_len=length + 1,
                small_kv_bytes=13 * (1 << 30),
                mini_kv_bytes=6 * (1 << 30),
            )
            phase(config, out, "stock", partial(stock_run, local, spec, out, read(out / "runtime-only.json")))
            phase(config, out, "candidate", partial(run_profile, local, spec, out))
            try:
                summarize(out, length)
            except Exception as error:
                save(out / "verification-error.json", dict(error=repr(error), verified=False))
            export(config, out)
        save(
            root / "status.json",
            dict(stage="terminal", lengths=list(LENGTHS), gpu_lease_released=True, quality_requests=0),
        )


def _publish(config):
    from scripts.inkling_anchor_speed_publish import publish_cell

    root = Path(config["output"])
    root.mkdir(exist_ok=True)
    for length in LENGTHS:
        out = root / str(length)
        out.mkdir(exist_ok=True)
        if (out / "publication.json").exists():
            continue
        while not (out / "export-complete.json").exists():
            result = sp.run(
                [
                    "rsync",
                    "-rt",
                    "--partial",
                    "-e",
                    config["ssh"],
                    config["source"].rstrip("/") + "/" + str(length) + "/",
                    str(out) + "/",
                ],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
            )
            (root / "last-pull.log").write_text(result.stdout)
            if result.returncode or not (out / "export-complete.json").exists():
                time.sleep(30)
        publish_cell(out, config["archive"].rstrip("/") + "/" + str(length))
    save(root / "status.json", dict(stage="complete", readback_verified=True, lengths=list(LENGTHS)))


def publish(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "publisher.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _publish(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "publish"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    {"prepare": prepare, "run": run, "publish": publish}[a.mode](read(a.config))
