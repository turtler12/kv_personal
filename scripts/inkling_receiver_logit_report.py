"""Independently audit actual receiver terminals and report domain/query strata."""

import argparse
import collections
import json
import math
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_logit_publish import kl, partition
from scripts.inkling_receiver_logit_fit import summarized


def read(path):
    return json.loads(path.read_text())


def audit_terminal(result, ids, teacher=None, prefix=0):
    assert result["input_ids_sha256"] == digest(ids) and result["prompt_tokens"] == len(ids)
    assert result["prefix_length"] == prefix and result["logprobs_mode"] == "raw_logprobs"
    assert len(result["sampled_ids"]) == 1
    assert len(result["support_ids"]) == len(set(result["support_ids"])) == 128
    partition(result["logprobs"])
    if not prefix:
        assert not result["load_receipts"]
        return None
    assert teacher is not None and result["support_ids"] == teacher["support_ids"]
    receipts = result["load_receipts"]
    assert len(receipts) == 8 and {r["rank"] for r in receipts} == set(range(8))
    for r in receipts:
        assert r["prefill_complete"] and r["prefix_length"] == prefix and r["prompt_length"] == len(ids)
        assert r["prefix_sha256"] == digest(ids[:prefix])
        assert (
            r["native_tokens_expected"]
            == r["native_tokens_scheduled"]
            == r["native_tokens_observed"]
            == len(ids) - prefix
        )
    return kl(teacher["logprobs"], result["logprobs"])


def audit(a):
    summary, contract = read(a.fit / "summary.json"), read(a.fit / "contract.json")
    manifest = read(a.prepared / "manifest.json")
    assert (
        summary["complete"]
        and manifest["complete"]
        and contract["prepared_manifest_sha256"] == file_digest(a.prepared / "manifest.json")
    )
    assert summary["gains_sha256"] == file_digest(a.fit / "gains.json")
    selected = read(a.fit / "gains.json")
    trace = read(a.fit / "trace.json")
    assert selected["fit_only"] and selected["steps"] == len(trace) == summary["steps"]
    assert selected["gains"] == trace[-1]["gains"]
    rows = {r["uid"]: r for r in manifest["records"]}
    data = {}
    for uid, row in rows.items():
        p = a.prepared / row["file"]
        assert file_digest(p) == row["sha256"]
        data[uid] = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
        assert data[uid]["original_ids_sha256"] == row["original_ids_sha256"]
    fit_ids = [r["uid"] for r in manifest["records"] if r["split"] == "fit"]
    generator = torch.Generator().manual_seed(contract["seed"])
    order = torch.randperm(len(fit_ids), generator=generator).tolist()
    used = []
    for i, entry in enumerate(trace):
        assert entry["step"] == i + 1 and entry["fit_ids"] == [fit_ids[j] for j in order[4 * i : 4 * (i + 1)]]
        used += entry["fit_ids"]
    assert len(used) == len(set(used)) == summary["fit_documents"]
    teachers = {}
    students = []
    native_canary = None
    calls = sorted((a.fit / "calls").glob("*.json"))
    assert len(calls) == summary["calls"]
    for path in calls:
        call = read(path)
        label, request, result = (call[k] for k in ("label", "request", "response"))
        uid = label["uid"]
        obj = data[uid]
        if label["phase"] == "compact_capture":
            assert request["input_ids"] == obj["compact_ids"] and len(result["rank_receipts"]) == 8
            continue
        if label["phase"] == "native_compact_reload_canary":
            audit_terminal(result, request["input_ids"])
            native_canary = result
            continue
        terminal = next(t for t in obj["terminals"] if t["kind"] == label["kind"])
        ids = obj["original_ids"][: terminal["length"]]
        assert label["split"] == obj["split"] and result["uid"] == uid
        if label["phase"] == "native_teacher":
            assert request["input_ids"] == ids
            audit_terminal(result, ids)
            key = (uid, label["kind"])
            assert key not in teachers
            teachers[key] = result
            continue
        assert label["phase"] == "student"
        physical = obj["compact_ids"] + ids[obj["prefix_length"] :]
        assert request["input_ids"] == physical and label["original_ids_sha256"] == digest(ids)
        teacher = native_canary if label["variant"] == "reload-canary" else teachers[uid, label["kind"]]
        assert request["support_ids"] == teacher["support_ids"]
        value = audit_terminal(result, physical, teacher, len(obj["compact_ids"]))
        row = dict(**label, kl=value, family=obj["family"], physical_ids_sha256=digest(physical), source_call=path.name)
        gold = terminal["next_gold_id"]
        if gold is not None and gold in teacher["support_ids"]:
            where = teacher["support_ids"].index(gold)
            row.update(
                gold_id=gold, native_gold_nll=-teacher["logprobs"][where], student_gold_nll=-result["logprobs"][where]
            )
        students.append(row)
    expected = {(uid, t["kind"]) for uid, obj in data.items() for t in obj["terminals"]}
    assert set(teachers) == expected
    fitted = [r for r in students if r["variant"].startswith("fit-")]
    expected_fit = {
        (uid, t["kind"], f"fit-{entry['step']}-{side}")
        for entry in trace
        for uid in entry["fit_ids"]
        for t in data[uid]["terminals"]
        for side in (0, 1)
    }
    assert {(r["uid"], r["kind"], r["variant"]) for r in fitted} == expected_fit
    assert len(fitted) == len(expected_fit) and all(r["split"] == "fit" for r in fitted)
    calibration = [r for r in students if r["variant"] in ("compressed-control", "frozen-map", "calibrated")]
    cal_keys = {(r["uid"], r["kind"], r["variant"]) for r in calibration}
    expected = {
        (uid, t["kind"], v)
        for uid, obj in data.items()
        if obj["split"] == "calibration"
        for t in obj["terminals"]
        for v in ("compressed-control", "frozen-map", "calibrated")
    }
    assert cal_keys == expected and len(calibration) == len(expected)
    assert len(students) == len(fitted) + len(calibration) + 1
    for row in calibration:
        assert row["split"] == "calibration"
        expected_gain = (
            selected["gains"]
            if row["variant"] == "calibrated"
            else [[0 if row["variant"] == "compressed-control" else 1] * 2] * 8
        )
        assert row["gains"] == expected_gain
    actual = summarized(calibration)
    for variant, metrics in actual.items():
        assert math.isclose(
            metrics["document_mean_kl"], summary["calibration"][variant]["document_mean_kl"], abs_tol=1e-9, rel_tol=1e-9
        )
    families = {
        family: summarized([r for r in calibration if r["family"] == family])
        for family in sorted({r["family"] for r in calibration})
    }
    counts = collections.Counter((rows[u]["split"], rows[u]["family"], kind) for u, kind in teachers)
    report = dict(
        verified=True,
        source_manifest_sha256=file_digest(a.prepared / "manifest.json"),
        summary_sha256=file_digest(a.fit / "summary.json"),
        gains_sha256=summary["gains_sha256"],
        fitted_steps=len(trace),
        fitted_documents=len(used),
        actual_native_terminals=len(teachers),
        actual_student_terminals=len(students),
        native_counts={"/".join(k): v for k, v in counts.items()},
        calibration=actual,
        by_family=families,
        raw_probabilities_recomputed_independently=True,
        all_original_and_physical_histories_verified=True,
        all_eight_load_receipts_verified=True,
        calibration_untouched_during_fitting=True,
        actual_generated_answer_quality="pending",
        end_to_end_latency="pending",
    )
    atomic_write(a.output, report)
    atomic_write(a.output.with_name(a.output.stem + "-per-terminal.json"), calibration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "prepared", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    audit(p.parse_args())
