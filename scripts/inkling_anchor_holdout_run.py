"""Independent once-only prospective anchor16; never opens the original confirmation panel."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import tarfile
import time
from pathlib import Path

from scripts.inkling_anchor_holdout_prepare import CHECKPOINT, DEV_PLAN, MAPPER
from scripts.inkling_confirmation_linked import verified_directory
from scripts.inkling_confirmation_run import Runner, publish_file, read, save, sha
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import plan_digest


def gate(source, registration):
    receipt = read(source / "verified.json")
    verified_directory(source, sha(source / "verified.json"))
    complete = read(source / "completion-audit.json")
    if not (
        complete["complete"]
        and complete["n"] == 32
        and complete["answers"] == 64
        and complete["plan_sha256"] == DEV_PLAN
    ):
        raise ValueError("source32 actual model work incomplete")
    rows = [json.loads(s) for s in (source / "all-long-paired.jsonl").read_text().splitlines()]
    source_summary = read(source / "summary.json")
    for arm in ("linked-anchor-v2-replay-long32", "linked-anchor-v2-control-long32"):
        verified_directory(source.parent / arm, source_summary["source_receipt_sha256"][arm])
    originals = read(source.parent / "linked-anchor-v2-replay-long32/archive/plan.json")
    if (
        originals["plan_sha256"] != DEV_PLAN
        or plan_digest({k: v for k, v in originals.items() if k != "plan_sha256"}) != DEV_PLAN
        or len(rows) != 32
        or {r["uid"] for r in rows} != {j["uid"] for j in originals["items"]}
    ):
        raise ValueError("genuine development population differs")
    manifest = originals["quality"]["manifest"]
    manifest = dict(manifest, items=[i for i in manifest["items"] if i["uid"] in {r["uid"] for r in rows}])
    for row in rows:
        a = row["answers"]
        if not all(a[k]["score_status"] == "scored" for k in ("small", "big", "mapped", "evidence_only")):
            raise ValueError("partial official source scoring")
        if (
            a["mapped"]["source_plan_sha256"] != DEV_PLAN
            or a["evidence_only"]["source_plan_sha256"] != DEV_PLAN
            or a["mapped"]["runtime_attempt"]["mapping_receipt"]["translation"]["mapper_sha256"] != MAPPER
        ):
            raise ValueError("different source candidate")
    metric = summarize(manifest, [r["answers"][a] for r in rows for a in ("small", "big", "mapped")])
    policy = registration["conditional_launch"]
    native = metric["native_small_full_credit"]
    retained = metric["native_small_full_credit_retained"]
    passed = (
        metric["candidate_minus_small_pp"] >= policy["macro_gap_min_pp"]
        and native >= policy["native_full_credit_min"]
        and retained >= policy["native_full_credit_retention_min"]
    )
    return dict(
        passed=passed,
        source_receipt_sha256=sha(source / "verified.json"),
        source_all_long_sha256=receipt["files"]["all-long-paired.jsonl"],
        genuine_n=32,
        quality=metric,
        mapped_minus_passage_mean_pp=100
        * sum(r["answers"]["mapped"]["score"] - r["answers"]["evidence_only"]["score"] for r in rows)
        / 32,
        original_global_confirmation_consumed=False,
    )


class HoldoutRunner(Runner):
    def remote(self, suffix):
        return self.config["archive"].rstrip("/") + "/" + suffix

    def execute_heldout(self):
        root = self.root
        cfg = self.config
        registration = read(root / "inputs/registration.json")
        if (
            digest({k: v for k, v in registration.items() if k != "registration_sha256"})
            != registration["registration_sha256"]
        ):
            raise ValueError("prospective registration changed")
        for name, pin in cfg["files"].items():
            if sha(root / name) != pin:
                raise ValueError("prospective frozen byte changed: " + name)
        if sha(Path(cfg["checkpoint"]) / "index.json") != CHECKPOINT:
            raise ValueError("ridge changed")
        source = Path(cfg["development_quality"])
        self.status("waiting_complete_genuine_anchor32", model_queries=0, original_sealed_access=False)
        while not (source / "status.json").exists() or read(source / "status.json").get("stage") != "complete":
            time.sleep(30)
        decision = gate(source, registration)
        save(root / "qualification.json", decision, exclusive=True)
        publish_file(root / "qualification.json", self.remote("qualification.json"))
        if not decision["passed"]:
            self.status("rejected_complete_development", model_queries=0, original_sealed_access=False)
            return
        freeze = dict(
            registration_sha256=registration["registration_sha256"],
            qualification=decision,
            inputs=cfg["files"],
            candidate_plan_sha256=read(root / "inputs/candidate-plan.json")["plan_sha256"],
            independent_panel=True,
            original_global_confirmation_consumed=False,
        )
        freeze["freeze_sha256"] = digest(freeze)
        self.freeze = freeze
        save(root / "release-intent.json", freeze, exclusive=True)
        publish_file(root / "release-intent.json", self.remote("release-intent.json"))
        for folder in ("candidate", "native-mini", "native-small"):
            (root / folder).mkdir(exist_ok=True)
        shutil.copy2(root / "inputs/candidate-plan.json", root / "candidate/plan.json")
        shutil.copy2(root / "inputs/native-plan.json", root / "native-plan.json")
        module = "kvt_vllm.inkling_linked_anchor_development"
        self.container(
            "anchor16-verify",
            [
                "-m",
                module,
                "verify",
                "--directory",
                "/run/candidate",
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
                "--prospective",
            ],
        )
        for phase, arm, model, tp, memory in [
            ("native-mini", "small", "Mini", 1, ".85"),
            ("native-small", "big", "Small", 8, ".96"),
        ]:
            self.container(
                "anchor16-" + phase,
                [
                    "-m",
                    "kvt_vllm.inkling_native_batch",
                    "--plan",
                    "/run/native-plan.json",
                    "--directory",
                    "/run/" + phase,
                    "--arm",
                    arm,
                    "--model",
                    "/models/" + model,
                    "--revision",
                    registration["model_revisions"][model.lower()],
                    "--tp",
                    str(tp),
                    "--batch-size",
                    "8",
                    "--batch-tokens",
                    "1024",
                    "--gpu-memory-utilization",
                    memory,
                    "--engine-config",
                    "/engine.json",
                ],
                gpu="device=0" if tp == 1 else "all",
            )
        self.container(
            "anchor16-donor",
            [
                "-m",
                module,
                "capture",
                "--directory",
                "/run/candidate",
                "--model",
                "/models/Mini",
                "--revision",
                registration["model_revisions"]["mini"],
                "--tp",
                "1",
                "--engine-config",
                "/engine.json",
            ],
            gpu="device=0",
        )
        self.container(
            "anchor16-map", ["-m", module, "map", "--directory", "/run/candidate", "--checkpoint", "/checkpoint"]
        )
        save(
            root / "round.json",
            [dict(directory="/run/candidate", arms=["mapped_replay", "evidence_only"], mapped_batch=8)],
        )
        self.container(
            "anchor16-receiver",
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
                registration["model_revisions"]["small"],
                "--engine-config",
                "/engine.json",
            ],
            gpu="all",
        )
        self.container(
            "anchor16-completion",
            ["-m", module, "completion", "--directory", "/run/candidate", "--expected-n", "16", "--prospective"],
        )
        self.status("model_work_complete_gpu_released", n=16, answers=64, original_sealed_access=False)
        archive = root / "raw-evidence.tgz"
        files = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix in {".json", ".jsonl", ".log"}
            and not p.is_relative_to(root / "code")
            and p != root / "status.json"
        ]
        with tarfile.open(archive, "w:gz") as tf:
            for p in sorted(files):
                tf.add(p, arcname=p.relative_to(root))
        publish_file(archive, self.remote("raw-evidence.tgz"))
        save(
            root / "model-verified.json",
            dict(
                readback_verified=True,
                archive_sha256=sha(archive),
                files={str(p.relative_to(root)): sha(p) for p in files},
                n=16,
                answers=64,
                original_sealed_access=False,
            ),
        )
        publish_file(root / "model-verified.json", self.remote("model-verified.json"))
        self.status(
            "complete_model_archive", n=16, answers=64, official_scoring_pending=True, original_sealed_access=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    cfg = read(a.config)
    root = Path(cfg["root"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            HoldoutRunner(root, cfg).execute_heldout()
        except BaseException as error:
            save(
                root / "status.json",
                dict(stage="failed", error=repr(error), automatic_retry=False, original_sealed_access=False),
            )
            raise
