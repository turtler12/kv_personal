"""Independent actual-logit and K/V attribution audit for the fixed content protocol."""

import argparse
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kvt_vllm.inkling_content_logit import content_terminals
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_content_logit_fit import diagnostic_gains, summarize
from scripts.inkling_receiver_logit_report import audit_terminal


def read(path):
    return json.loads(path.read_text())


def run(a):
    torch.set_num_threads(1)
    manifest = read(a.data / "manifest.json")
    contract = read(a.fit / "contract.json")
    summary = read(a.fit / "summary.json")
    assert (
        manifest["complete"] and manifest["contract"]["protocol"] == contract["protocol"] == "fixed-native-content-v3b"
    )
    assert summary["complete"] and contract["prepared_manifest_sha256"] == file_digest(a.data / "manifest.json")
    gain = read(a.fit / "gains.json")
    trace = read(a.fit / "trace.json")
    assert gain["fit_only"] and summary["steps"] == gain["steps"] == len(trace) and gain["gains"] == trace[-1]["gains"]
    assert summary["gains_sha256"] == file_digest(a.fit / "gains.json")
    capture_plan = read(a.capture / "plan.json")
    capture_summary = read(a.capture / "capture-summary.json")
    assert capture_summary["complete"] and capture_summary["n"] == 48
    assert manifest["contract"]["capture_summary_sha256"] == file_digest(a.capture / "capture-summary.json")
    assert manifest["contract"]["source_plan_sha256"] == capture_plan["plan_sha256"]
    assert file_digest(a.tokenizer / "tokenizer.json") == capture_plan["tokenizer_json_sha256"]
    tokenizer = Tokenizer.from_file(str(a.tokenizer / "tokenizer.json"))
    planned = {r["uid"]: r for r in capture_plan["items"]}
    captured = {r["uid"]: r for r in capture_summary["records"]}
    special = set(capture_plan["special_ids"])
    rows = manifest["records"]
    objects = {}
    for row in rows:
        p = a.data / row["file"]
        assert file_digest(p) == row["sha256"]
        obj = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
        assert obj["uid"] == row["uid"] and digest(obj["original_ids"]) == row["original_ids_sha256"]
        assert all(
            t["kind"].startswith("native_") and obj["original_ids"][t["length"]] == t["next_gold_id"]
            for t in obj["terminals"]
        )
        receipt = captured[row["uid"]]
        capture_path = a.capture / receipt["file"]
        assert file_digest(capture_path) == receipt["sha256"] == obj["teacher_continuation_receipt_sha256"]
        native = read(capture_path)
        item = planned[row["uid"]]
        generated = native["response"]["generated_ids"]
        assert obj["original_ids"] == item["input_ids"] + generated
        assert native["response"]["input_ids_sha256"] == item["input_ids_sha256"]
        assert native["response"]["generation"] == capture_plan["native_generation"]
        reconstructed = content_terminals(item["input_ids"], generated, tokenizer, special)
        assert reconstructed["eligible"] and reconstructed["terminals"] == obj["terminals"]
        assert all(t["next_gold_id"] not in special for t in obj["terminals"])
        objects[row["uid"]] = obj
    fit_ids = [r["uid"] for r in rows if r["split"] == "fit"]
    cal_ids = [r["uid"] for r in rows if r["split"] == "calibration"]
    assert len(fit_ids) == 32 and len(cal_ids) == 16
    generator = torch.Generator().manual_seed(contract["seed"])
    order = torch.randperm(32, generator=generator).tolist()
    for i, step in enumerate(trace):
        assert step["step"] == i + 1 and step["fit_ids"] == [fit_ids[x] for x in order[2 * i : 2 * i + 2]]
    assert summary["fit_documents"] == 2 * len(trace)
    calls = sorted((a.fit / "calls").glob("*.json"))
    assert len(calls) == summary["calls"]
    teachers = {}
    students = []
    canary = None
    for path in calls:
        call = read(path)
        label, request, result = [call[k] for k in ("label", "request", "response")]
        obj = objects[label["uid"]]
        if label["phase"] == "compact_capture":
            assert request["input_ids"] == obj["compact_ids"] and len(result["rank_receipts"]) == 8
            continue
        if label["phase"] == "native_compact_reload_canary":
            audit_terminal(result, request["input_ids"])
            canary = result
            continue
        terminal = next(t for t in obj["terminals"] if t["kind"] == label["kind"])
        ids = obj["original_ids"][: terminal["length"]]
        assert label["split"] == obj["split"] and result["uid"] == obj["uid"]
        if label["phase"] == "native_teacher":
            assert request["input_ids"] == ids
            audit_terminal(result, ids)
            key = (obj["uid"], label["kind"])
            assert key not in teachers
            teachers[key] = result
            continue
        assert label["phase"] == "student"
        physical = obj["compact_ids"] + ids[obj["prefix_length"] :]
        assert request["input_ids"] == physical and label["original_ids_sha256"] == digest(ids)
        teacher = canary if label["variant"] == "reload-canary" else teachers[obj["uid"], label["kind"]]
        assert request["support_ids"] == teacher["support_ids"]
        kl = audit_terminal(result, physical, teacher, len(obj["compact_ids"]))
        students.append(dict(**label, kl=kl, family=obj["family"], source_call=path.name))
    expected_teacher = {(uid, t["kind"]) for uid, obj in objects.items() for t in obj["terminals"]}
    assert set(teachers) == expected_teacher
    fit_rows = [r for r in students if r["variant"].startswith("fit-")]
    expected_fit = {
        (uid, t["kind"], f"fit-{step['step']}-{side}")
        for step in trace
        for uid in step["fit_ids"]
        for t in objects[uid]["terminals"]
        for side in (0, 1)
    }
    assert {(r["uid"], r["kind"], r["variant"]) for r in fit_rows} == expected_fit and len(fit_rows) == len(
        expected_fit
    )
    arms = {name: value.tolist() for name, value in diagnostic_gains(torch.tensor(gain["gains"]))}
    cal = [r for r in students if r["variant"] in arms]
    expected_cal = {(uid, t["kind"], arm) for uid in cal_ids for t in objects[uid]["terminals"] for arm in arms}
    assert {(r["uid"], r["kind"], r["variant"]) for r in cal} == expected_cal and len(cal) == len(expected_cal)
    for row in cal:
        assert row["split"] == "calibration" and row["gains"] == arms[row["variant"]]
    controls = [r for r in students if r["variant"] == "reload-canary"]
    assert len(controls) == 1 and controls[0]["kl"] < 1e-4
    assert len(students) == len(fit_rows) + len(cal) + 1
    actual = summarize(cal)
    for name, score in actual.items():
        assert math.isclose(
            score["document_mean_kl"], summary["calibration"][name]["document_mean_kl"], rel_tol=1e-9, abs_tol=1e-9
        )
    selected = actual["calibrated"]["document_mean_kl"] < 0.99 * min(
        actual[k]["document_mean_kl"] for k in ("compressed-control", "frozen-map")
    )
    assert selected == summary["nominated_for_development"]
    atomic_write(
        a.output,
        dict(
            verified=True,
            protocol="fixed-native-content-v3b",
            manifest_sha256=file_digest(a.data / "manifest.json"),
            summary_sha256=file_digest(a.fit / "summary.json"),
            gains_sha256=summary["gains_sha256"],
            fitted_documents=2 * len(trace),
            fitted_steps=len(trace),
            actual_native_content_decisions=len(teachers),
            actual_student_decisions=len(students),
            calibration=actual,
            nominated_for_development=selected,
            all_original_and_physical_histories_verified=True,
            native_content_positions_reconstructed_from_actual_generated_ids=True,
            structural_marker_targets=0,
            all_eight_load_receipts_verified=True,
            calibration_untouched_during_fitting=True,
            by_family={
                family: summarize([r for r in cal if r["family"] == family])
                for family in sorted({r["family"] for r in cal})
            },
            actual_answer_quality="pending",
            source_sha256=file_digest(Path(__file__)),
        ),
    )
    atomic_write(a.output.with_name(a.output.stem + "-terminals.json"), cal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fit", "output", "capture", "tokenizer"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
