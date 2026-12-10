"""CPU-only portable queue for trained quarter gaps with immutable answer controls."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_transfer import rank_paths
from scripts.inkling_dev_decoder_queue import stage
from scripts.inkling_official_inventory import read, save, sha


def controls(plan, native, quarter):
    assert quarter["complete"] and quarter["n"] == len(plan["items"]) == 12
    assert quarter["plan_sha256"] == plan["plan_sha256"]
    natives = {r["uid"]: r for r in native}
    quarters = {r["uid"]: r for r in quarter["rows"]}
    assert len(natives) == len(quarters) == 12
    rows = []
    for job in plan["items"]:
        uid = job["uid"]
        a, b = natives[uid], quarters[uid]
        expected = job["boundary"]["input_ids_sha256"]
        assert a["input_ids_sha256"] == b["response"]["original_input_ids_sha256"] == expected
        assert a["generation"] == b["response"]["generation"] == job["generation"]
        assert b["full_budget"] and b["variant"] == "blocks-quarter"
        assert sorted(r["rank"] for r in b["response"]["load_receipts"]) == list(range(8))
        rows.append(
            dict(
                uid=uid,
                original_input_ids_sha256=expected,
                generation=job["generation"],
                native_answers=a["answers"],
                quarter_score=b["scoring"],
                quarter_response=b["response"],
            )
        )
    return rows


def run(a):
    assert not torch.cuda.is_available(), "Package preparation must not expose GPUs"
    plan = read(a.candidate / "plan.json")
    name = "blocks-quarter-matched-readout"
    assert read(a.candidate / "mapping-complete.json") == dict(n=12, variants=[name])
    quarter = read(a.quarter)
    native = [json.loads(line) for line in a.native.read_text().splitlines()]
    paired = controls(plan, native, quarter)
    assert not a.output.exists()
    config = dict(
        cases=[
            dict(
                name=name,
                kind="mapped",
                plan=str(a.candidate / "plan.json"),
                plan_sha256=plan["plan_sha256"],
                variant=str(a.candidate / name),
                receiver=str(a.candidate / "small"),
            )
        ]
    )
    config_path = a.output.parent / (a.output.name + "-source-config.json")
    save(config_path, config)
    stage(SimpleNamespace(config=config_path, output=a.output))
    records = []
    mapping = read(a.output / "case-00" / name / "mapping.json")
    for row in mapping["items"].values():
        for rank in range(8):
            target, receipt = rank_paths(a.output / "small", row["artifact"], rank)
            source, _ = rank_paths(a.candidate / "small", row["artifact"], rank)
            expected = read(receipt)["sha256"]
            assert target.samefile(source) and sha(target) == expected
            records.append(
                dict(
                    path=str(target.relative_to(a.output)),
                    sha256=expected,
                    receipt=str(receipt.relative_to(a.output)),
                    receipt_sha256=sha(receipt),
                )
            )
    assert len(records) == 96
    save(a.output / "controls/paired.json", paired)
    shutil.copyfile(a.native, a.output / "controls/native-original.jsonl")
    shutil.copyfile(a.quarter, a.output / "controls/quarter-original-summary.json")
    save(a.output / "source-config.json", config)
    save(
        a.output / "READY.json",
        dict(
            complete=True,
            n=12,
            name=name,
            plan_sha256=plan["plan_sha256"],
            mapping_sha256=sha(a.output / "case-00" / name / "mapping.json"),
            queue_sha256=sha(a.output / "queue.json"),
            files=records,
            controls_sha256=sha(a.output / "controls/paired.json"),
            native_source_sha256=sha(a.native),
            quarter_source_sha256=sha(a.quarter),
            code_sha256=sha(Path(__file__)),
            gpu_used=False,
            controller_armed=False,
            portable_paths="queue and rank names are relative; source-config is provenance only",
            quality="pending actual candidate generation",
            latency="unmeasured",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "native", "quarter", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
