"""Finite native multi-token full-KL fit; private nonbenchmark training only."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from statistics import fmean

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_question_pipeline as basis
from kvt_vllm.inkling_question_capture import VISITS
from kvt_vllm.inkling_transfer import (
    atomic_write,
    digest,
    file_digest,
    load_rank,
    save_rank,
    verify_ranks,
    wait_capture_receipts,
)
from kvt_vllm.inkling_worker import _require
from scripts.inkling_full_kl_policy import SETTINGS, SETTINGS_SHA, qualified, update


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if path.exists():
        _require(read(path) == value, "immutable JSON changed: " + str(path))
    else:
        atomic_write(path, value)


def clone_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)
    _require(file_digest(source) == file_digest(target), "physical source copy differs")


def initialize(args):
    root, source = args.directory, args.basis
    plan = basis.checked_plan(source)
    models = basis.load_models(source / "adapter")
    _require(set(models) == set(VISITS), "missing real fitted basis")
    _require(
        any(
            bool((m.output != 0).any()) or bool((m.bias != 0).any()) for pair in models.values() for m in pair.values()
        ),
        "all fitted residual directions are zero; no meaningful black-box search",
    )
    for relative in ("plan.json", "mapping.json", "features/index.json", "small/engine.json", "adapter/index.json"):
        clone_file(source / relative, root / relative)
    fi, maps = read(source / "features/index.json"), read(source / "mapping.json")
    _require(fi["complete"] and fi["plan_sha256"] == maps["plan_sha256"] == basis.PLAN, "incomplete real features")
    for ref in fi["records"].values():
        _require(file_digest(source / "features" / ref["file"]) == ref["sha256"], "feature SHA differs")
        clone_file(source / "features" / ref["file"], root / "features" / ref["file"])
    for ref in read(source / "adapter/index.json")["records"].values():
        clone_file(source / "adapter" / ref["file"], root / "adapter" / ref["file"])
    for entry in maps["items"].values():
        for rank in entry["rank_receipts"]:
            load_rank(source / "small", entry["artifact"], rank)
            for extension in (".pt", ".json"):
                name = entry["artifact"] + f".rank{rank['rank']}" + extension
                clone_file(source / "small" / name, root / "small" / name)
    prior = read(args.prior / "plan.json")
    pilot.check_plan(prior)
    _require(prior["plan_sha256"] == basis.PRIOR_PLAN, "wrong continuation source")
    immutable(root / "prior-plan.json", prior)
    declaration = dict(
        settings=SETTINGS,
        settings_sha256=SETTINGS_SHA,
        plan_sha256=basis.PLAN,
        basis_index_sha256=file_digest(root / "adapter/index.json"),
        feature_index_sha256=file_digest(root / "features/index.json"),
        mapping_sha256=file_digest(root / "mapping.json"),
        prior_plan_sha256=prior["plan_sha256"],
        split=plan["declaration"]["split"],
        old_public_trigger_not_used_for_training=True,
        sealed_access=False,
    )
    immutable(root / "registration.json", declaration)


def corrected(root, plan, job, theta):
    """Only genuine mapped32 global rows change; preserve every other BF16 byte."""
    _require(len(theta) == 16 and all(abs(x) <= 1.1000001 for x in theta), "coefficient budget")
    baseline, fi = read(root / "mapping.json"), read(root / "features/index.json")
    entry = baseline["items"][job["uid"]]
    adapter_sha = file_digest(root / "adapter/index.json")
    identity = digest([SETTINGS_SHA, adapter_sha, theta])
    artifact = "fullkl-" + digest([entry["artifact"], identity])
    path = root / "artifacts" / (artifact + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = read(path)
        verify_ranks(
            root / "small",
            artifact,
            read(root / "small/engine.json")["identity"],
            job["prefix_length"],
            digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
            8,
        )
        return saved
    models = basis.load_models(root / "adapter")
    ref = fi["records"][job["uid"]]
    features = basis.checked_tensor(root / "features" / ref["file"], ref["sha256"])["maps"]
    delta = {}
    with torch.inference_mode():
        for i, visit in enumerate(VISITS):
            for s, state in enumerate(("cached_k", "cached_v")):
                f, model = features[f"{visit}.{state}"], models[visit][state]
                raw = model(f["features"][None], f["question"][None], f["baseline"][None])[0]
                delta[visit, state] = ((raw - f["baseline"].float()) * theta[i * 2 + s]).reshape(32, 8, -1)
    translation = {
        **entry["translation"],
        "mapper_sha256": identity,
        "full_kl": dict(
            settings_sha256=SETTINGS_SHA,
            basis_index_sha256=adapter_sha,
            coefficients=theta,
            training_objective=SETTINGS["objective"],
            changed_rows=[12, 44],
            changed_visits=list(VISITS),
            original_source_ids_sha256=digest(job["selective"]["donor_input_ids"]),
        ),
    }
    ranks, preservation = [], []
    for ref in entry["rank_receipts"]:
        snap = load_rank(root / "small", entry["artifact"], ref)
        before = {}
        for visit, record in enumerate(snap["states"]):
            for state, value in record["groups"].items():
                unchanged = value[:12] if (visit, state) in delta else value
                before[f"{visit}.{state}"] = mapping._tensor_digest(unchanged)
                if (visit, state) in delta:
                    _require(len(value) == 44, "wrong native12+virtual32 layout")
                    changed = value.clone()
                    changed[12:] = (
                        value[12:].float() + delta[visit, state][:, ref["rank"]].reshape_as(value[12:])
                    ).bfloat16()
                    _require(torch.isfinite(changed).all(), "nonfinite corrected cache")
                    if not any(theta):
                        _require(torch.equal(changed, value), "zero coefficients changed BF16 baseline")
                    record["groups"][state] = changed
        after = {
            f"{v}.{s}": mapping._tensor_digest(x[:12] if (v, s) in delta else x)
            for v, record in enumerate(snap["states"])
            for s, x in record["groups"].items()
        }
        _require(before == after, "head/local/convolution state changed")
        preservation.append(dict(rank=ref["rank"], unchanged=before))
        snap["request_id"], snap["translation"] = artifact, translation
        ranks.append(
            save_rank(root / "small", artifact, snap, ref["identity"], digest(job["boundary"]["input_ids"][:44]))
        )
    value = {
        **entry,
        "artifact": artifact,
        "rank_receipts": ranks,
        "translation": translation,
        "state_preservation": preservation,
    }
    atomic_write(path, value)
    return value


def extended(job, continuation):
    job = copy.deepcopy(job)
    ids = job["boundary"]["input_ids"] + continuation
    job["boundary"].update(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        prompt_tokens=len(ids),
        native_suffix_tokens=len(ids) - job["prefix_length"],
    )
    return job


class Experiment:
    def __init__(self, args):
        self.root, self.args = args.directory, args
        self.plan = basis.checked_plan(self.root)
        self.jobs = {j["uid"]: j for j in self.plan["items"]}
        self.old = {j["uid"]: j["distillation"] for j in read(self.root / "prior-plan.json")["items"]}
        registration = read(self.root / "registration.json")
        _require(
            registration["settings_sha256"] == SETTINGS_SHA
            and registration["basis_index_sha256"] == file_digest(self.root / "adapter/index.json"),
            "registration changed",
        )
        pilot.WORKER_EXTENSION = "kvt_vllm.inkling_full_kl_worker.FullKLWorker"
        args.role, args.tp, args.max_model_len = "small", 8, 8192
        self.llm, self.info = pilot.open_engine(args, self.root / "small", self.plan)

    def request(self, uid, label, *, teacher=False, theta=None, entry=None, job=None):
        path = self.root / "requests" / (digest([uid, label]) + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            record = read(path)
            _require(
                record["status"] == "ok"
                and record["label"] == label
                and record["uid"] == uid
                and record["theta"] == theta
                and record["settings_sha256"] == SETTINGS_SHA
                and record["basis_index_sha256"] == file_digest(self.root / "adapter/index.json")
                and record["actual_input_ids"]
                == (
                    self.old[uid]["teacher_ids"]
                    if teacher
                    else (job or extended(self.jobs[uid], self.old[uid]["continuation_extension"]))["boundary"][
                        "input_ids"
                    ]
                ),
                "attempt already started/changed; no blind retry",
            )
            if teacher:
                _require(
                    file_digest(self.root / "teachers" / (digest(uid) + ".pt"))
                    == record["projection_ranks"][0]["teacher_sha256"],
                    "resumed teacher SHA changed",
                )
            else:
                _require(
                    sorted(r["rank"] for r in record["loads"]) == list(range(8)), "resumed request lacks eight loads"
                )
            return record
        old = self.old[uid]
        _require(
            len(old["teacher_ids"]) == 4160 and len(old["continuation_extension"]) == 64, "real64 continuation required"
        )
        base = self.jobs[uid]
        job = job or extended(base, old["continuation_extension"])
        ids = old["teacher_ids"] if teacher else job["boundary"]["input_ids"]
        start = len(ids) - 65
        _require(ids[-64:] == old["continuation_extension"], "changed teacher-forced continuation")
        nonce = digest([SETTINGS_SHA, uid, label, theta])
        spec = dict(uid=uid, nonce=nonce, input_ids_sha256=digest(ids), length=len(ids), start=start, stop=start + 64)
        teacher_path = self.root / "teachers" / (digest(uid) + ".pt")
        teacher_ref = self.root / "teachers" / (digest(uid) + ".json")
        teacher_ref.parent.mkdir(parents=True, exist_ok=True)
        teacher_sha = None if teacher else read(teacher_ref)["sha256"]
        if not teacher and entry is None:
            entry = corrected(self.root, self.plan, base, theta)
        transfer = (
            None
            if teacher
            else dict(
                inkling_action="load", inkling_artifact=entry["artifact"], inkling_prefix_length=job["prefix_length"]
            )
        )
        record = dict(
            status="attempting",
            uid=uid,
            label=label,
            nonce=nonce,
            theta=theta,
            spec=spec,
            actual_input_ids=ids,
            identity=self.info["identity"],
            settings_sha256=SETTINGS_SHA,
            basis_index_sha256=file_digest(self.root / "adapter/index.json"),
            original_continuation_ids=old["continuation_extension"],
            teacher_sha256=teacher_sha,
        )
        atomic_write(path, record)
        ns, began = time.time_ns(), time.perf_counter()
        try:
            armed = self.llm.collective_rpc("inkling_full_kl_begin", args=(spec,))
            _require(sorted(r["rank"] for r in armed) == list(range(8)), "missing armed rank")
            output = pilot.native_generate(self.llm, ids, {}, transfer=transfer, capture=True)
            ranks = self.llm.collective_rpc(
                "inkling_full_kl_end",
                args=(
                    str(teacher_path),
                    teacher_sha,
                    teacher,
                    old["continuation_extension"],
                    str(self.root / "validation/zero-baseline.pt") if label in ("zero-baseline", "zero-copy") else None,
                    label == "zero-baseline",
                ),
            )
            _require(
                sorted(r["rank"] for r in ranks) == list(range(8))
                and all(r["nonce"] == nonce and r["positions"] == list(range(start, start + 64)) for r in ranks),
                "projection receipt mismatch",
            )
            ranks.sort(key=lambda r: r["rank"])
            projection = ranks[0]
            record.update(
                status="ok",
                projection_ranks=ranks,
                metrics=projection["metrics"],
                request_id=output.request_id,
                native_prefill_tokens=len(ids) - (0 if teacher else job["prefix_length"]),
                discarded_terminal_tokens=list(output.outputs[0].token_ids),
            )
            if teacher:
                atomic_write(
                    teacher_ref,
                    dict(sha256=projection["teacher_sha256"], input_ids_sha256=digest(ids), request_nonce=nonce),
                )
            else:
                internal = pilot.loaded_request_id(output, entry["artifact"], job["prefix_length"], len(ids))
                record["loads"] = pilot.verify_loaded(
                    self.root / "small", entry["artifact"], entry["rank_receipts"], job, internal, ns
                )
                record["mapping_receipt"] = entry
        except BaseException as error:
            record.update(status="error", error=repr(error))
            raise
        finally:
            record["wall_seconds"] = time.perf_counter() - began
            atomic_write(path, record)
        return record

    def evaluate(self, uids, theta, label):
        rows = [self.request(u, label, theta=theta) for u in uids]
        return {
            key: fmean(r["metrics"][key] for r in rows) for key in ("mean_kl", "top1_disagreement", "continuation_nll")
        }

    def parity(self):
        u = self.plan["declaration"]["split"]["fit"][0]
        self.request(u, "teacher", teacher=True)
        ids = self.old[u]["teacher_ids"]
        artifact = "fullkl-native-parity-" + digest(u)
        intent = self.root / "native-parity-capture.json"
        if not intent.exists():
            atomic_write(intent, dict(status="attempting", prefix_ids=ids[:4095]))
            out = pilot.native_generate(
                self.llm,
                ids[:4095],
                {},
                capture=True,
                transfer=dict(inkling_action="capture", inkling_artifact=artifact),
            )
            wait_capture_receipts(self.root / "small", artifact, 8)
            atomic_write(intent, dict(status="ok", prefix_ids=ids[:4095], request_id=out.request_id))
        _require(read(intent)["status"] == "ok", "interrupted native parity capture")
        ranks = verify_ranks(self.root / "small", artifact, self.info["identity"], 4095, digest(ids[:4095]), 8)
        job = copy.deepcopy(self.jobs[u])
        job["prefix_length"] = 4095
        job["boundary"].update(
            input_ids=ids, input_ids_sha256=digest(ids), prompt_tokens=len(ids), native_suffix_tokens=65
        )
        loaded = self.request(u, "native-loaded-parity", entry=dict(artifact=artifact, rank_receipts=ranks), job=job)
        baseline = self.request(
            u, "zero-baseline", theta=[0.0] * 16, entry=read(self.root / "mapping.json")["items"][u]
        )
        zero = self.request(u, "zero-copy", theta=[0.0] * 16)
        # Chunk shape changes can alter BF16 kernel reductions. Tight distribution
        # parity, plus exact zero-cache tensor equality, are independently required.
        lm, bm, zm = loaded["metrics"], baseline["metrics"], zero["metrics"]
        passed = (
            lm["mean_kl"] <= 1e-5
            and lm["top1_disagreement"] == 0
            and zero["projection_ranks"][0]["zero_validation"]["max_logit_absolute_error"] == 0
        )
        atomic_write(
            self.root / "parity.json",
            dict(
                passed=passed,
                native_loaded=lm,
                zero_baseline=bm,
                zero_copy=zm,
                zero_cache_bitwise_checked=True,
                native_kl_limit=1e-5,
                zero_full_vectors_bitwise_required=True,
            ),
        )
        _require(passed, "native/load or zero identity parity failed; no fitting")

    def training(self):
        _require(read(self.root / "parity.json")["passed"], "parity must pass before fitting")
        split = self.plan["declaration"]["split"]
        for u in split["fit"] + split["tune"] + split["excluded"]:
            self.request(u, "teacher", teacher=True)
        state_path = self.root / "optimizer.json"
        state = (
            read(state_path)
            if state_path.exists()
            else dict(
                step=0,
                theta=[0.0] * 16,
                best_theta=[0.0] * 16,
                best_step=0,
                best=self.evaluate(split["tune"], [0.0] * 16, "tune0"),
                history=[],
            )
        )
        generator = torch.Generator().manual_seed(SETTINGS["seed"])
        directions = [torch.randint(0, 2, (16,), generator=generator).mul(2).sub(1).tolist() for _ in range(18)]
        for step in range(state["step"] + 1, 19):
            theta, direction = state["theta"], directions[step - 1]
            uids = split["fit"][((step - 1) % 3) * 6 : ((step - 1) % 3 + 1) * 6]
            perturb = [[a + sign * 0.1 * d for a, d in zip(theta, direction, strict=True)] for sign in (1, -1)]
            plus = self.evaluate(uids, perturb[0], f"fit{step}-plus")
            minus = self.evaluate(uids, perturb[1], f"fit{step}-minus")
            state["theta"] = update(theta, plus["mean_kl"], minus["mean_kl"], direction, step)
            state["history"].append(dict(step=step, plus=plus, minus=minus, direction=direction))
            if step in SETTINGS["tune_steps"]:
                score = self.evaluate(split["tune"], state["theta"], f"tune{step}")
                state["history"][-1]["tune"] = score
                if score["mean_kl"] < state["best"]["mean_kl"]:
                    state.update(best=score, best_theta=state["theta"][:], best_step=step)
            state["step"] = step
            atomic_write(state_path, state)
        immutable(
            self.root / "locked-coefficients.json",
            dict(
                coefficients=state["best_theta"],
                selected_step=state["best_step"],
                settings_sha256=SETTINGS_SHA,
                basis_index_sha256=file_digest(self.root / "adapter/index.json"),
            ),
        )

    def excluded(self):
        split = self.plan["declaration"]["split"]["excluded"]
        locked = read(self.root / "locked-coefficients.json")
        baseline = self.evaluate(split, [0.0] * 16, "excluded-baseline")
        candidate = self.evaluate(split, locked["coefficients"], "excluded-candidate")
        atomic_write(
            self.root / "excluded-verdict.json",
            dict(
                passed=qualified(baseline, candidate),
                baseline=baseline,
                candidate=candidate,
                n=6,
                locked_sha256=file_digest(self.root / "locked-coefficients.json"),
                public_qa_permitted=qualified(baseline, candidate),
                no_promotion_without_public_qa=True,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["init", "parity", "fit", "excluded", "qa-prepare", "qa", "qa-check"])
    for name in ("directory", "basis", "prior", "checkpoint", "engine-config", "linked"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    args = p.parse_args()
    if args.phase == "init":
        initialize(args)
    elif args.phase in ("parity", "fit", "excluded"):
        experiment = Experiment(args)
        {"parity": experiment.parity, "fit": experiment.training, "excluded": experiment.excluded}[args.phase]()
    else:
        from kvt_vllm.inkling_full_kl_qa import run

        run(args)


if __name__ == "__main__":
    main()
