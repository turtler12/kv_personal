"""Finite guarded followup after existing priorities; private receipt-last backup."""

import argparse
import fcntl
import hashlib
import subprocess as sp
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts import inkling_full_kl_run as previous_runner
from scripts.inkling_dense_hidden_run import save
from scripts.inkling_full_kl_geometry_run import under_lease
from scripts.inkling_full_kl_guarded_policy import SETTINGS, SETTINGS_SHA
from scripts.inkling_question_residual_run import publish, read, sha

ORIGINAL_COMMAND = previous_runner.command


def command(config, phase, gpu):
    cmd = ORIGINAL_COMMAND(config, "fit", gpu)
    cmd = cmd[: cmd.index("--entrypoint")]
    cmd += ["-v", config["previous"] + ":/previous:ro", "-v", config["tribunal"] + ":/tribunal:ro"]
    model = "Mini" if phase == "fresh-donor" else "Small"
    cmd += ["--entrypoint", "python3", config["image"], "-P", "-m", "kvt_vllm.inkling_full_kl_guarded", phase]
    for key, value in dict(
        directory="/run/results",
        basis="/basis",
        prior="/prior",
        previous="/previous",
        tribunal="/tribunal",
        checkpoint="/checkpoint",
        engine_config="/engine.json",
        model="/models/" + model,
        revision=config[model.lower() + "_revision"],
    ).items():
        cmd += ["--" + key.replace("_", "-"), value]
    return cmd


def predecessor_receipt(config):
    previous = Path(config["predecessor"])
    with (previous / "supervisor.lock").open("a") as lock:
        # A stopped supervisor still owns its lock. Require the retired process
        # to exit before this distinct registration can advance.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (previous / "fit-intent.json").exists() or any((previous / "results/requests").glob("*.json")):
            raise ValueError("predecessor model work exists; no pre-GPU recovery authority")
        if read(previous / "config.json")["source_revision"] != config["predecessor_source_revision"]:
            raise ValueError("wrong predecessor deployment")
        receipt = read(previous / "freeze-verified.json")
        if not receipt["readback_verified"] or receipt["sha256"] != sha(previous / "preregistration.json"):
            raise ValueError("predecessor immutable registration receipt differs")
        files = [
            "config.json",
            "preregistration.json",
            "freeze-verified.json",
            "init-outcome.json",
            "results/objective-native-identity.json",
        ]
        if read(previous / "init-outcome.json")["exit_code"] != 0:
            raise ValueError("predecessor CPU initialization did not finish")
        return dict(
            previous_root=str(previous),
            files={name: sha(previous / name) for name in files},
            reason="teacher top1 tie semantics aligned to argmax before any model trial",
            predecessor_new_model_requests=0,
            original_registration_unchanged=True,
        )


def freeze(config):
    root = Path(config["root"])
    for name, expected in config["source_sha256"].items():
        if sha(Path(config["code"]) / name) != expected:
            raise ValueError("source pin changed: " + name)
    historical = read(Path(config["previous"]).parent / "config.json")
    if historical["image"] != config["image"] or historical["small_revision"] != config["small_revision"]:
        raise ValueError("previous geometry runtime/model changed")
    for name, expected in config["reuse_source_sha256"].items():
        if historical["source_sha256"].get(name) != expected or sha(Path(config["code"]) / name) != expected:
            raise ValueError("reused teacher/geometry forward or restore code changed: " + name)
    for name, expected in config["tribunal_sha256"].items():
        if sha(Path(config["tribunal"]) / name) != expected:
            raise ValueError("fresh tribunal was changed after freeze")
    manifest = read(Path(config["tribunal"]) / "declaration.json")
    if manifest["settings_sha256"] != SETTINGS_SHA or len(manifest["selected"]) != 6:
        raise ValueError("wrong prespecified independent tribunal")
    if not read(Path(config["previous"]) / "geometry-verdict.json").get("passed"):
        # config.previous is the previous results root.
        raise ValueError("previous strict physical geometry did not pass")
    lineage = predecessor_receipt(config)
    save(root / "pre-gpu-recovery.json", lineage)
    value = dict(
        pre_gpu_recovery=lineage,
        settings=SETTINGS,
        settings_sha256=SETTINGS_SHA,
        source_revision=config["source_revision"],
        source_sha256=config["source_sha256"],
        tribunal_sha256=config["tribunal_sha256"],
        previous=config["previous"],
        public_requests=0,
        sealed_access=False,
    )
    path = root / "preregistration.json"
    if path.exists() and read(path) != value:
        raise ValueError("followup preregistration changed")
    save(path, value)
    target = config["archive"].rstrip("/") + "/freeze/preregistration.json"
    sp.run(["rclone", "copyto", "--immutable", str(path), target], check=True)
    if hashlib.sha256(sp.check_output(["rclone", "cat", target])).hexdigest() != sha(path):
        raise ValueError("registration private readback mismatch")
    save(root / "freeze-verified.json", dict(readback_verified=True, sha256=sha(path), archive=target))


def audit_completed(config, fresh=False):
    root = Path(config["root"]) / "results"
    phases = [(root, 240)] + ([(root / "tribunal", 18)] if fresh else [])
    count = 0
    nonces = set()
    physical = {}
    for directory, expected_count in phases:
        rows = [read(path) for path in (directory / "requests").glob("*.json")]
        if len(rows) != expected_count:
            raise ValueError("finite objective request count differs")
        labels = Counter(r["label"] for r in rows)
        expected = {f"guarded-fit{step}-{side}": 6 for step in range(1, 19) for side in ("plus", "minus")}
        expected.update({f"guarded-tune{step}": 6 for step in (0, 6, 12, 18)})
        if directory != root:
            expected = {"guarded-fresh-" + side: 6 for side in ("teacher", "baseline", "candidate")}
        if dict(labels) != expected:
            raise ValueError("unexpected objective population or extra evaluation")
        for row in rows:
            if row["status"] != "ok" or row["settings_sha256"] != SETTINGS_SHA or row["nonce"] in nonces:
                raise ValueError("failed, foreign or replayed trial")
            nonces.add(row["nonce"])
            ranks = row["projection_ranks"]
            if sorted(r["rank"] for r in ranks) != list(range(8)) or any(
                r["guarded_settings_sha256"] != SETTINGS_SHA
                or r["nonce"] != row["nonce"]
                or r["positions"] != list(range(row["spec"]["start"], row["spec"]["stop"]))
                for r in ranks
            ):
                raise ValueError("rank objective/position proof differs")
            m = row["metrics"]
            if m != sorted(ranks, key=lambda r: r["rank"])[0]["metrics"] or m["rows"] != 64:
                raise ValueError("host objective differs from real64-row projection")
            if abs(fmean(m["row_continuation_nll"]) - m["continuation_nll"]) > 1e-5:
                raise ValueError("actual row NLL does not reconcile")
            if not row["label"].endswith("teacher") and (
                sorted(r["rank"] for r in row["loads"]) != list(range(8))
                or not all(r["prefill_complete"] for r in row["loads"])
            ):
                raise ValueError("missing actual restored state receipt")
            count += 1
        physical.update({str(p.relative_to(root)): sha(p) for p in (directory / "requests").glob("*.json")})
    result = dict(
        objective_requests=count,
        all64_causal_rows_and8ranks=True,
        fresh_tribunal_scored=fresh,
        teacher_vectors_reused=24,
        old_excluded_requests=0,
        public_requests=0,
        trusted_worker_full_vector_math=True,
        independent_logit_replay=False,
        files=physical,
    )
    save(root / "followup-audit.json", result)
    return result


def run(config):
    root = Path(config["root"])
    root.mkdir(exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(config)
        # Reuse the mature once-only container/timeout/receipt loop in this
        # dedicated host process; it never invokes the old objective entrypoint.
        previous_runner.command = command
        previous_runner.SETTINGS_SHA = SETTINGS_SHA
        previous_runner.phase(config, "init", False)
        for name in ("fit", "fresh-donor", "fresh-head", "fresh-map", "tribunal"):
            if name == "fresh-map":
                previous_runner.phase(config, name, False)
            else:
                under_lease(config, name, lambda name=name: previous_runner.phase(config, name, True))
            if name == "fit" and not read(root / "results/tune-verdict.json")["passed"]:
                save(
                    root / "status.json",
                    dict(
                        stage="negative_stop",
                        gate="constrained_tune",
                        fresh_model_requests=0,
                        public_requests=0,
                        old_excluded_requests=0,
                    ),
                )
                audit_completed(config)
                publish(config)
                return
        verdict = read(root / "results/tribunal/verdict.json")
        save(
            root / "status.json",
            dict(
                stage="model_complete" if verdict["passed"] else "negative_stop",
                gate="fresh_tribunal",
                passed=verdict["passed"],
                public_requests=0,
                old_excluded_requests=0,
                no_promotion_without_later_public_validation=True,
            ),
        )
        audit_completed(config, fresh=True)
        publish(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    try:
        run(cfg)
    except BaseException as error:
        save(Path(cfg["root"]) / "status.json", dict(stage="failed", error=repr(error), no_automatic_retry=True))
        raise
