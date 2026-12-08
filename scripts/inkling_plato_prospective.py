"""Prepare and conditionally execute the existing unopened16 with frozen key scales.

prepare copies the original frozen plans without inspecting labels. run executes
five scored arms over16 questions using existing native/donor/receiver entrypoints.
The caller launches run only after reviewing the development result.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from scripts.inkling_confirmation_run import IMAGE, read, save, sha

BASE = Path("/home/ubuntu/inkling-mini-day1")


def prepare(a):
    if a.output.exists():
        raise ValueError("prospective output already exists")
    source = a.source
    if (source / "release-intent.json").exists() or (source / "candidate").exists():
        raise ValueError("original16 may already have run")
    cfg = read(source / "config.json")
    for name, expected in cfg["files"].items():
        if sha(source / name) != expected:
            raise ValueError("original frozen input changed: " + name)
    a.output.mkdir(parents=True)
    (a.output / "baseline").mkdir()
    for src, dst in [
        ("inputs/native-plan.json", "native-plan.json"),
        ("inputs/candidate-plan.json", "baseline/plan.json"),
        ("inputs/registration.json", "original-registration.json"),
    ]:
        shutil.copy2(source / src, a.output / dst)
    shutil.copy2(a.selection, a.output / "selection.json")
    config = dict(
        root=str(a.output),
        code=str(a.code),
        adapter=str(a.adapter),
        checkpoint=cfg["checkpoint"],
        source=str(source),
        image=IMAGE,
        files={
            n: sha(a.output / n)
            for n in ["native-plan.json", "baseline/plan.json", "selection.json", "original-registration.json"]
        },
        adapter_index_sha256=sha(a.adapter / "index.json"),
        model_queries=0,
        source_freeze_sha256=sha(source / "inputs/freeze-audit.json"),
        arms=["native_mini", "native_small", "baseline_mapped", "scaled_mapped", "passages_only"],
        n=16,
        conditional_on_development=True,
        service_variant="scale archived BF16 keys then BF16 round",
    )
    save(a.output / "config.json", config, exclusive=True)
    print(json.dumps(dict(prepared=True, model_queries=0, config_sha256=sha(a.output / "config.json"))))


def run(a):
    c = read(a.output / "config.json")
    for name, pin in c["files"].items():
        if sha(a.output / name) != pin:
            raise ValueError("frozen run input changed")
    if sha(Path(c["adapter"]) / "index.json") != c["adapter_index_sha256"]:
        raise ValueError("frozen adapter changed")
    save(a.output / "release-intent.json", dict(config_sha256=sha(a.output / "config.json")), exclusive=True)
    reg = read(a.output / "original-registration.json")

    def execute(phase, argv, gpu=None):
        cmd = [
            "sudo",
            "-n",
            "docker",
            "run",
            "--rm",
            "--ipc=host",
            "--cpus",
            "8",
            "-e",
            "OMP_NUM_THREADS=8",
            "-e",
            "PYTHONPATH=/code",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
        ]
        if gpu:
            cmd += ["--gpus", gpu]
        for host, target, ro in [
            (c["code"], "/code", True),
            (str(a.output), "/run", False),
            (str(BASE / "models"), "/models", True),
            (c["checkpoint"], "/checkpoint", True),
            (str(BASE / "selective-reference-head"), "/opening", True),
            (str(BASE / "day2-native-small/engine.json"), "/engine.json", True),
            (c["adapter"], "/adapter", True),
            (str(BASE / "day2-cross/kernel-cache"), "/root/.cache/flashinfer", False),
        ]:
            cmd += ["-v", host + ":" + target + (":ro" if ro else "")]
        cmd += ["--entrypoint", "python3", c["image"], "-P", *argv]
        save(a.output / "status.json", dict(phase=phase, stage="running"))
        with (a.output / (phase + ".log")).open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

    module = "kvt_vllm.inkling_linked_anchor_development"
    execute(
        "verify",
        [
            "-m",
            module,
            "verify",
            "--directory",
            "/run/baseline",
            "--native-plan",
            "/run/native-plan.json",
            "--tokenizer",
            "/models/Mini/tokenizer.json",
            "--opening",
            "/opening",
            "--checkpoint",
            "/checkpoint",
            "--expected-n",
            "16",
        ],
    )
    for label, arm, model, tp in [("native-mini", "small", "Mini", 1), ("native-small", "big", "Small", 8)]:
        execute(
            label,
            [
                "-m",
                "kvt_vllm.inkling_native_batch",
                "--plan",
                "/run/native-plan.json",
                "--directory",
                "/run/" + label,
                "--arm",
                arm,
                "--model",
                "/models/" + model,
                "--revision",
                reg["model_revisions"][model.lower()],
                "--tp",
                str(tp),
                "--batch-size",
                "8",
                "--batch-tokens",
                "1024",
                "--gpu-memory-utilization",
                ".85" if tp == 1 else ".96",
                "--engine-config",
                "/engine.json",
            ],
            "device=0" if tp == 1 else "all",
        )
    execute(
        "donor",
        [
            "-m",
            module,
            "capture",
            "--directory",
            "/run/baseline",
            "--model",
            "/models/Mini",
            "--revision",
            reg["model_revisions"]["mini"],
            "--tp",
            "1",
            "--engine-config",
            "/engine.json",
        ],
        "device=0",
    )
    execute("map", ["-m", module, "map", "--directory", "/run/baseline", "--checkpoint", "/checkpoint"])
    execute(
        "scale",
        [
            "-m",
            "scripts.inkling_plato_qa",
            "transform",
            "--source",
            "/run/baseline",
            "--adapter",
            "/adapter",
            "--selection",
            "/run/selection.json",
            "--output",
            "/run/scaled",
        ],
    )
    save(
        a.output / "round.json",
        [
            dict(directory="/run/baseline", arms=["mapped_replay", "evidence_only"], mapped_batch=8),
            dict(directory="/run/scaled", arms=["mapped_replay"], mapped_batch=8),
        ],
    )
    execute(
        "answers",
        [
            "-m",
            "kvt_vllm.inkling_quality_round",
            "--round",
            "/run/round.json",
            "--cache",
            "/run/receiver-cache",
            "--model",
            "/models/Small",
            "--revision",
            reg["model_revisions"]["small"],
            "--engine-config",
            "/engine.json",
        ],
        "all",
    )
    save(a.output / "status.json", dict(stage="generation_complete", n=16, arms=5, official_scoring_pending=True))


def audit(a):
    from kvt_vllm.inkling_linked_anchor_development import completion
    from kvt_vllm.inkling_transfer import digest, verify_ranks

    plan = read(a.output / "baseline/plan.json")
    completion(plan, a.output / "baseline", expected_n=16, posthoc=False)
    if plan != read(a.output / "scaled/plan.json"):
        raise ValueError("baseline/scaled prompts differ")
    for arm in ["baseline", "scaled"]:
        root = a.output / arm
        maps = read(root / "mapping.json")["items"]
        for job in plan["items"]:
            entry = maps[job["uid"]]
            n = job["prefix_length"]
            ids = job["boundary"]["input_ids"]
            refs = verify_ranks(
                root / "small", entry["artifact"], entry["translation"]["target_identity"], n, digest(ids[:n]), 8
            )
            record = read(root / "replay-responses/mapped_replay" / (digest(job["uid"]) + ".json"))
            if record["mapping_receipt"] != entry or refs != entry["rank_receipts"]:
                raise ValueError("mapping bytes or loaded receipt differs")
            loads = record["load_receipts"]
            if sorted(r["rank"] for r in loads) != list(range(8)):
                raise ValueError("incomplete rank loads")
            for row in loads:
                if (
                    row["rank_sha256"] != refs[row["rank"]]["sha256"]
                    or not row["prefill_complete"]
                    or row["prefix_length"] != n
                    or row["native_tokens_observed"] != len(ids) - n
                ):
                    raise ValueError("incorrect cache load or suffix prefill")
    paths = [
        p
        for p in a.output.rglob("*.json")
        if not p.is_symlink() and p.name != "audit.json" and "receiver-cache" not in p.parts
    ]
    save(
        a.output / "audit.json", dict(complete=True, n=16, files={str(p.relative_to(a.output)): sha(p) for p in paths})
    )


def score(a):
    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_paired_quality import summarize
    from scripts.inkling_score_candidate import export_records

    receipt = read(a.output / "audit.json")
    if not receipt["complete"] or receipt["n"] != 16:
        raise ValueError("missing physical audit")
    for name, pin in receipt["files"].items():
        if sha(a.output / name) != pin:
            raise ValueError("audited file changed: " + name)
    native = read(a.output / "native-plan.json")
    candidate = read(a.output / "baseline/plan.json")
    exported = {}
    for label, folder, variant, plan in [
        ("small", "native-mini/responses/small", "small", native),
        ("big", "native-small/responses/big", "big", native),
        ("baseline", "baseline/replay-responses/mapped_replay", "mapped_replay", candidate),
        ("mapped", "scaled/replay-responses/mapped_replay", "mapped_replay", candidate),
        ("evidence_only", "baseline/replay-responses/evidence_only", "evidence_only", candidate),
    ]:
        actual = {j["uid"]: read(a.output / folder / (digest(j["uid"]) + ".json")) for j in plan["items"]}
        rows = export_records(plan, actual, variant)
        if len(rows) != 16 or any(r["score_status"] != "scored" for r in rows):
            raise ValueError("incomplete scoring")
        exported[label] = {r["uid"]: r for r in rows}
    paired = []
    for job in native["items"]:
        uid = job["uid"]
        answers = {k: v[uid] for k, v in exported.items()}
        flags = []
        for label in ["big", "baseline", "evidence_only"]:
            delta = answers["mapped"]["score"] - answers[label]["score"]
            if delta:
                flags.append(("improves_" if delta > 0 else "hurts_") + label)
        paired.append(
            dict(
                uid=uid, question=answers["big"]["question"], gold=answers["big"]["gold"], answers=answers, flags=flags
            )
        )
    metrics = {}
    for label in ["baseline", "mapped", "evidence_only"]:
        rows = [
            dict(r["answers"][src], arm=dst)
            for r in paired
            for src, dst in [("small", "small"), ("big", "big"), (label, "mapped")]
        ]
        metrics[label] = summarize(native["quality"]["manifest"], rows)
    save(
        a.output / "scored.json",
        dict(
            n=16,
            arms=5,
            mean_score={k: sum(v["score"] for v in rows.values()) / 16 for k, rows in exported.items()},
            metrics=metrics,
            paired=paired,
        ),
    )
    print(json.dumps({k: sum(v["score"] for v in rows.values()) / 16 for k, rows in exported.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "audit", "score"])
    for name in ["source", "output", "code", "adapter", "selection"]:
        p.add_argument("--" + name, type=Path, required=name == "output")
    a = p.parse_args()
    {"prepare": prepare, "run": run, "audit": audit, "score": score}[a.mode](a)


if __name__ == "__main__":
    main()
