"""One isolated guarded full-vector fit and genuinely new locked tribunal.

No public-answer or sealed-input entrypoint exists. Historical excluded six are
never requested. Source artifacts are read-only, and each trial is once-only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import torch

from kvt_vllm import inkling_full_kl as base
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_question_pipeline as basis
from kvt_vllm import inkling_selective_donor as donor
from kvt_vllm.inkling_linked_evidence import POLICY
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_full_kl_guarded_policy import KEYS, SETTINGS, SETTINGS_SHA, feasible, objective, qualified
from scripts.inkling_full_kl_policy import update


def configure():
    # This is an isolated new process/namespace, never an in-flight engine. The
    # unchanged artifact and request machinery picks up the new receipt identity.
    base.SETTINGS, base.SETTINGS_SHA = SETTINGS, SETTINGS_SHA


def initialize(args):
    root, previous = args.directory, args.previous
    root.mkdir(parents=True, exist_ok=True)
    verdict = base.read(previous / "geometry-verdict.json")
    _require(
        verdict["passed"] and verdict["protocol"]["geometry_matched_kl_limit"] == 1e-5,
        "strict prior native geometry proof required",
    )
    _require(base.read(previous / "parity.json")["passed"], "prior zero/native proof failed")
    vectors = []
    for name, expected in verdict["physical_requests"].items():
        _require(file_digest(previous / name) == expected, "geometry request receipt changed")
        record = base.read(previous / name)
        path = previous / "geometry-projections" / (record["label"] + "-vectors.pt")
        _require(
            file_digest(path) == record["projection_ranks"][0]["zero_validation_sha256"],
            "geometry full-vector physical SHA changed",
        )
        vectors.append(torch.load(path, weights_only=True, map_location="cpu"))
    _require(
        len(vectors) == 2
        and torch.equal(vectors[0]["logits"], vectors[1]["logits"])
        and vectors[0]["targets"] == vectors[1]["targets"],
        "reused native/restore vectors not bitwise equal",
    )
    from scripts.inkling_full_kl_guarded_policy import metrics

    native = metrics(vectors[0]["logits"], vectors[1]["logits"], vectors[0]["targets"])
    _require(
        native["mean_kl"] == 0 and native["teacher_margin_shortfall"] == 0 and native["top1_disagreement"] == 0,
        "new objective failed actual identity-vector control",
    )
    base.immutable(
        root / "objective-native-identity.json",
        dict(
            metrics=native,
            model_requests=0,
            physical_requests=verdict["physical_requests"],
            settings_sha256=SETTINGS_SHA,
        ),
    )
    del vectors
    base.initialize(args)
    plan = basis.checked_plan(root)
    teachers = {}
    for uid in plan["declaration"]["split"]["fit"] + plan["declaration"]["split"]["tune"]:
        record = base.read(previous / "requests" / (digest([uid, "teacher"]) + ".json"))
        expected = next(
            j["distillation"]["teacher_ids"] for j in base.read(root / "prior-plan.json")["items"] if j["uid"] == uid
        )
        _require(
            record["status"] == "ok" and record["actual_input_ids"] == expected,
            "teacher reuse must match original full IDs",
        )
        tensor = previous / "teachers" / (digest(uid) + ".pt")
        _require(file_digest(tensor) == record["projection_ranks"][0]["teacher_sha256"], "teacher tensor SHA changed")
        for extension in (".pt", ".json"):
            base.clone_file(
                previous / "teachers" / (digest(uid) + extension), root / "teachers" / (digest(uid) + extension)
            )
        teachers[uid] = dict(record=record, sha256=file_digest(tensor))
    base.immutable(root / "teacher-reuse.json", dict(records=teachers, source=str(previous), new_teacher_requests=0))
    for name in ("geometry-verdict.json", "parity.json", "historical-parity.json"):
        base.clone_file(previous / name, root / "lineage" / name)
    fresh = root / "tribunal"
    fresh.mkdir(exist_ok=True)
    for name in ("plan.json", "prior-plan.json", "declaration.json"):
        base.clone_file(args.tribunal / name, fresh / name)
    fresh_plan = base.read(fresh / "plan.json")
    pilot.check_plan(fresh_plan)
    _require(
        len(fresh_plan["items"]) == 6
        and not ({j["uid"] for j in fresh_plan["items"]} & {j["uid"] for j in plan["items"]}),
        "fresh tribunal must be disjoint",
    )
    fresh_old = {row["uid"]: row["distillation"] for row in base.read(fresh / "prior-plan.json")["items"]}
    _require(set(fresh_old) == {job["uid"] for job in fresh_plan["items"]}, "tribunal source population differs")
    for job in fresh_plan["items"]:
        ids = fresh_old[job["uid"]]["teacher_ids"]
        _require(
            len(ids) == 4160
            and fresh_old[job["uid"]]["continuation_extension"] == ids[4096:]
            and job["replay"]["original_boundary"]["input_ids"] == ids[:4096],
            "fresh donor/evidence may not see continuation labels",
        )
    for path in (root / "adapter").iterdir():
        base.clone_file(path, fresh / "adapter" / path.name)
    for name, active in (("fit-registration.json", plan), ("tribunal/fit-registration.json", fresh_plan)):
        base.immutable(
            root / name,
            dict(
                settings_sha256=SETTINGS_SHA,
                plan_sha256=active["plan_sha256"],
                basis_index_sha256=file_digest(root / "adapter/index.json"),
                fresh_manifest_sha256=file_digest(fresh / "declaration.json"),
                old_excluded_reused=False,
                public_qa_authorized=False,
            ),
        )


class GuardedExperiment(base.Experiment):
    def __init__(self, args):
        self.root, self.args = args.directory, args
        self.plan = base.read(self.root / "plan.json")
        pilot.check_plan(self.plan)
        self.jobs = {j["uid"]: j for j in self.plan["items"]}
        self.old = {j["uid"]: j["distillation"] for j in base.read(self.root / "prior-plan.json")["items"]}
        registration = base.read(self.root / "fit-registration.json")
        _require(
            registration["settings_sha256"] == SETTINGS_SHA
            and registration["plan_sha256"] == self.plan["plan_sha256"]
            and registration["basis_index_sha256"] == file_digest(self.root / "adapter/index.json"),
            "registration changed",
        )
        pilot.WORKER_EXTENSION = "kvt_vllm.inkling_full_kl_guarded_worker.GuardedKLWorker"
        args.role, args.tp, args.max_model_len = "small", 8, 8192
        self.llm, self.info = pilot.open_engine(args, self.root / "small", self.plan)

    def evaluate(self, uids, theta, label):
        rows = [self.request(uid, label, theta=theta) for uid in uids]
        _require(
            all(all(r["guarded_settings_sha256"] == SETTINGS_SHA for r in row["projection_ranks"]) for row in rows),
            "worker objective identity mismatch",
        )
        result = {key: fmean(r["metrics"][key] for r in rows) for key in KEYS}
        result["objective"] = objective(result)
        return result

    def training(self):
        split = self.plan["declaration"]["split"]
        path = self.root / "guarded-optimizer.json"
        if path.exists():
            state = base.read(path)
        else:
            zero = self.evaluate(split["tune"], [0.0] * 16, "guarded-tune0")
            state = dict(
                step=0, theta=[0.0] * 16, best_theta=[0.0] * 16, best_step=0, baseline=zero, best=zero, history=[]
            )
        generator = torch.Generator().manual_seed(SETTINGS["seed"])
        directions = [torch.randint(0, 2, (16,), generator=generator).mul(2).sub(1).tolist() for _ in range(18)]
        for step in range(state["step"] + 1, 19):
            theta, direction = state["theta"], directions[step - 1]
            uids = split["fit"][((step - 1) % 3) * 6 : ((step - 1) % 3 + 1) * 6]
            perturb = [[a + sign * 0.1 * d for a, d in zip(theta, direction, strict=True)] for sign in (1, -1)]
            plus = self.evaluate(uids, perturb[0], f"guarded-fit{step}-plus")
            minus = self.evaluate(uids, perturb[1], f"guarded-fit{step}-minus")
            state["theta"] = update(theta, plus["objective"], minus["objective"], direction, step)
            state["history"].append(dict(step=step, plus=plus, minus=minus, direction=direction))
            if step in SETTINGS["tune_steps"]:
                score = self.evaluate(split["tune"], state["theta"], f"guarded-tune{step}")
                state["history"][-1].update(tune=score, feasible=feasible(score, state["baseline"]))
                if feasible(score, state["baseline"]) and score["objective"] < state["best"]["objective"]:
                    state.update(best=score, best_theta=state["theta"][:], best_step=step)
            state["step"] = step
            atomic_write(path, state)
        base.immutable(
            self.root / "locked-coefficients.json",
            dict(
                coefficients=state["best_theta"],
                selected_step=state["best_step"],
                settings_sha256=SETTINGS_SHA,
                basis_index_sha256=file_digest(self.root / "adapter/index.json"),
            ),
        )
        atomic_write(
            self.root / "tune-verdict.json",
            dict(
                passed=qualified(state["baseline"], state["best"]),
                baseline=state["baseline"],
                candidate=state["best"],
                old_excluded_requests=0,
                public_requests=0,
            ),
        )

    def tribunal(self, locked):
        uids = [j["uid"] for j in self.plan["items"]]
        for uid in uids:
            self.request(uid, "guarded-fresh-teacher", teacher=True)
        baseline = self.evaluate(uids, [0.0] * 16, "guarded-fresh-baseline")
        candidate = self.evaluate(uids, locked["coefficients"], "guarded-fresh-candidate")
        atomic_write(
            self.root / "verdict.json",
            dict(
                passed=qualified(baseline, candidate),
                baseline=baseline,
                candidate=candidate,
                n=6,
                fresh_manifest_sha256=file_digest(self.root / "declaration.json"),
                public_promotion_authorized=False,
                old_excluded_requests=0,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["init", "fit", "fresh-donor", "fresh-head", "fresh-map", "tribunal"])
    for name in ("directory", "basis", "prior", "previous", "tribunal", "checkpoint", "engine-config"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    args = p.parse_args()
    configure()
    root = args.directory
    if args.phase == "init":
        initialize(args)
    elif args.phase == "fit":
        GuardedExperiment(args).training()
    else:
        _require(base.read(root / "tune-verdict.json")["passed"], "fresh tribunal remains unread until tune gate")
        args.directory = root / "tribunal"
        plan = base.read(args.directory / "plan.json")
        if args.phase == "fresh-donor":
            args.role, args.tp, args.max_model_len = "mini", 1, 2048
            donor.capture(args, plan, args.directory)
        elif args.phase == "fresh-head":
            args.role, args.tp, args.max_model_len = "small", 8, 8192
            pilot.capture_stage(args, plan, args.directory)
        elif args.phase == "fresh-map":
            donor.map_memory(args, plan, args.directory, policy=POLICY)
            basis.features(args.directory, args.checkpoint, plan)
        else:
            GuardedExperiment(args).tribunal(base.read(root / "locked-coefficients.json"))


if __name__ == "__main__":
    main()
