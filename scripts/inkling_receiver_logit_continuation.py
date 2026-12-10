import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_map import _tensor_digest
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_receiver_logit_fit import Experiment, summarized
from scripts.inkling_receiver_logit_prepare import combine


def run(a):
    prior = json.loads((a.prior / "contract.json").read_text())
    args = argparse.Namespace(
        small_port=a.small_port,
        data=a.data,
        output=a.output,
        steps=prior["steps"],
        seed=prior["seed"],
        deadline_utc=a.deadline_utc,
        directory=a.directory,
    )
    torch.set_num_threads(1)
    e = Experiment(args)
    gain_data = json.loads((a.prior / "gains.json").read_text())
    trace = json.loads((a.prior / "trace.json").read_text())[: gain_data["steps"]]
    assert trace[-1]["gains"] == gain_data["gains"]
    gains = torch.tensor(gain_data["gains"])
    used = []
    excluded = []
    for p in sorted((a.prior / "calls").glob("*.json")):
        c = json.loads(p.read_text())
        label = c["label"]
        variant = label.get("variant", "")
        if variant.startswith("fit-") and int(variant.split("-")[1]) > len(trace):
            excluded.append(dict(path=str(p), sha256=file_digest(p)))
            continue
        e.calls.append(c)
        dest = a.output / "calls" / f"{len(e.calls):05d}.json"
        shutil.copyfile(p, dest)
        used.append(dict(original_path=str(p), sha256=file_digest(p), copied_name=dest.name))
        if label["phase"] == "native_teacher":
            e.teachers[label["uid"], label["kind"]] = c["response"]
    assert len(e.teachers) == 203
    for name in ("gains.json", "reload-canary.json"):
        shutil.copyfile(a.prior / name, a.output / name)
    atomic_write(a.output / "trace.json", trace)
    e.contract.update(
        continuation=dict(
            reason="freeze last completed fit-only checkpoint; verified pointwise/copy arithmetic at one CPU thread",
            prior_contract_sha256=file_digest(a.prior / "contract.json"),
            prior_path=str(a.prior),
            copied_calls=used,
            excluded_unfinished_fit_calls=excluded,
            source_sha256=file_digest(Path(__file__)),
            fit_stopping_rule_deviation="operational early stop before calibration; no calibration labels consulted",
            original_threads=16,
            calibration_threads=1,
            structural_question_terminal="all160 native teacher outputs are message_model token200001 with probability1; only9 held continuations informative",
        )
    )
    atomic_write(a.output / "contract.json", e.contract)
    parity = []
    for row in e.manifest["records"]:
        if row["split"] != "calibration":
            continue
        obj = e.load(row)
        torch.set_num_threads(16)
        ref = combine(obj["native"], obj["correction"], gains, obj["head_length"])
        torch.set_num_threads(1)
        actual = combine(obj["native"], obj["correction"], gains, obj["head_length"])
        assert torch.equal(ref, actual)
        parity.append(dict(uid=row["uid"], prediction_sha256=_tensor_digest(actual), exact=True))
    atomic_write(a.output / "cpu-thread-parity.json", dict(complete=True, n=len(parity), records=parity))
    for row in e.manifest["records"]:
        if row["split"] != "calibration":
            continue
        obj = e.load(row)
        with e.captured(obj) as source:
            for name, value in [
                ("compressed-control", torch.zeros(8, 2)),
                ("frozen-map", torch.ones(8, 2)),
                ("calibrated", gains),
            ]:
                e.calibration += e.trial(obj, source, value, name)
                atomic_write(a.output / "calibration.json", e.calibration)
    atomic_write(
        a.output / "summary.json",
        dict(
            complete=True,
            steps=len(trace),
            fit_documents=4 * len(trace),
            calibration=summarized(e.calibration),
            calls=len(e.calls),
            elapsed_seconds=time.monotonic() - e.began,
            gains_sha256=file_digest(a.output / "gains.json"),
            actual_generated_answer_quality="pending",
            serving_latency="pending",
            calibration_not_used_for_fitting=True,
            informative_calibration_documents=9,
            structural_question_control_documents=32,
            continuation=True,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("prior", "data", "output", "directory"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--small-port", type=int, required=True)
    p.add_argument("--deadline-utc", type=float, required=True)
    run(p.parse_args())
