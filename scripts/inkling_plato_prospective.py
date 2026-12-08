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
            (str(BASE / "inputs/gate-engine.json"), "/engine.json", True),
            (c["adapter"], "/adapter", True),
            (str(BASE / "kernel-cache"), "/root/.cache/flashinfer", False),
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    for name in ["source", "output", "code", "adapter", "selection"]:
        p.add_argument("--" + name, type=Path, required=name == "output")
    a = p.parse_args()
    (prepare if a.mode == "prepare" else run)(a)


if __name__ == "__main__":
    main()
