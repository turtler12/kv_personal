"""Detached natural6 diagnostic gated only by verified RULER length receipts.

Routed coverage is frozen at zero. Forced bounded transfer is reported as a
separate intervention, never substituted into service or release evidence.
"""

import argparse
import fcntl
import json
import time
from pathlib import Path

from scripts import inkling_long_quality_runner as common
from scripts.inkling_compact_timing_runner import save
from scripts.inkling_long_quality_stock import run as stock
from scripts.inkling_selective_timing_runner import run_profile, sha

PLAN = "cee328332bc32351b3d693fd2bf0a0aa4e2417e0f9781755fab6e70e6906c03f"
MODULE = "kvt_vllm.inkling_natural_quality_runtime"


def qualification(directory, length):
    directory = Path(directory)
    if not all((directory / name).exists() for name in ("qualification.json", "verified.json", "status.json")):
        return None
    status = json.loads((directory / "status.json").read_text())
    if status.get("stage") != "complete":
        return None
    receipt = json.loads((directory / "verified.json").read_text())
    value = json.loads((directory / "qualification.json").read_text())
    if receipt.get("readback_verified") is not True or receipt["files"]["qualification.json"] != sha(
        directory / "qualification.json"
    ):
        raise ValueError("RULER qualification missing physical readback proof")
    if type(value.get("qualified")) is not bool or value["declared_window"] != length:
        raise ValueError("foreign or malformed RULER qualification")
    return dict(
        qualified=value["qualified"],
        declared_window=length,
        record=value,
        qualification_sha256=sha(directory / "qualification.json"),
        verified_sha256=sha(directory / "verified.json"),
    )


def prepare(config, root):
    frozen = Path(config["frozen_inputs"])
    manifest = json.loads((frozen / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if Path(name).name != name or sha(frozen / name) != expected:
            raise ValueError("natural frozen bytes changed")
    bundle = {
        key: json.loads((frozen / name).read_text())
        for key, name in [
            ("plan", "runtime-plan.json"),
            ("routes", "routes.json"),
            ("index", "index.json"),
            ("predeclaration", "predeclaration.json"),
        ]
    }
    if bundle["plan"]["plan_sha256"] != PLAN or len(bundle["plan"]["items"]) != 6:
        raise ValueError("wrong natural six")
    if any(r["route"] != "native" for r in bundle["routes"]["routes"].values()):
        raise ValueError("predeclared zero transfer coverage changed")
    inputs = root / "runtime-only.json"
    if inputs.exists():
        if json.loads(inputs.read_text()) != bundle:
            raise ValueError("runtime natural plan changed")
    else:
        save(inputs, bundle)
    save(
        root / "quality-gate.json",
        dict(
            input_manifest_sha256=sha(frozen / "manifest.json"),
            plan_sha256=PLAN,
            service_transfer_coverage=dict(transferred=0, total=6),
            forced_diagnostic_is_service=False,
            confirmation_release_authority=False,
            generated_before_answers=True,
        ),
    )
    return inputs, bundle


def main(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs, bundle = prepare(config, root)
        config = dict(
            config,
            inputs=str(inputs),
            backend_module=MODULE,
            separate_profile_stores=True,
            native_case_count=2,
            stock_case_count=2,
            stock_full_answers=True,
            stock_container_prefix="inkling-natural-stock-small",
        )
        save(root / "status.json", dict(stage="waiting_for_ruler_and_existing_bulk_work"))
        while True:
            complete = True
            for path in config["predecessor_statuses"]:
                file = Path(path)
                complete &= file.exists() and json.loads(file.read_text()).get("stage") in {
                    "complete",
                    "failed",
                    "error",
                }
            if complete:
                break
            time.sleep(15)
        gates = {}
        for spec in config["profiles"]:
            length = spec["length"]
            directory = Path(config["qualification_root"]) / ("qualification-" + str(length))
            save(root / "status.json", dict(stage="waiting_for_verified_ruler_length", length=length))
            while True:
                gate = qualification(directory, length)
                if gate is not None:
                    break
                time.sleep(15)
            gates[str(length)] = gate
            save(root / "length-gates.json", gates)
            if not gate["qualified"]:
                continue
            jobs = [j for j in bundle["plan"]["items"] if j["declared_window"] == length]
            config["panel_intent"] = dict(
                planned_prompt_ids=[j["uid"] for j in jobs],
                planned_native_controls=2,
                planned_candidate_arm="frozen-native-fallback",
                diagnostic_arm="forced-bounded-diagnostic",
                planned_routed_timing_requests=2,
                planned_native_fallback_requests=2,
                planned_selective_requests=0,
                planned_forced_bounded_timing_diagnostics=2,
                planned_forced_bounded_answers=2,
                bounded_donor_forwards=4,
                additional_native_head_captures=4,
                source_full_original_prompt_forwards=0,
                service_transfer_coverage=dict(transferred=0, total=2),
                original_plan_sha256=PLAN,
                reference_sidecar_not_mounted=True,
                forced_diagnostic_qualifies_router=False,
            )
            for phase in ("native-mini", "native-small", "stock-small", "paired"):
                save(root / "status.json", dict(stage="waiting_for_gpu_lease", length=length, phase=phase))
                with common.acquire(config, root):
                    save(root / "status.json", dict(stage="running", length=length, phase=phase))
                    if phase == "stock-small":
                        stock(config, spec, root, bundle)
                    elif phase == "paired":
                        run_profile(config, spec, root)
                        outcome = json.loads((root / "profiles" / str(length) / "outcome.json").read_text())
                        if outcome["status"] != "complete":
                            raise RuntimeError(outcome)
                    else:
                        common.standalone(config, spec, root, phase.removeprefix("native-"))
                save(root / "status.json", dict(stage="yielding_between_phases", length=length, phase=phase))
                time.sleep(30)
        save(
            root / "status.json",
            dict(
                stage="all_eligible_model_requests_complete_gpu_released",
                eligible_lengths=[int(k) for k, v in gates.items() if v["qualified"]],
            ),
        )
        common.publish(config, root)
        save(
            root / "status.json",
            dict(
                stage="complete",
                readback_verified=True,
                eligible_lengths=[int(k) for k, v in gates.items() if v["qualified"]],
                service_transfer_coverage=dict(transferred=0, total=6),
                forced_diagnostic_is_service=False,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    a = parser.parse_args()
    config = json.loads(a.config.read_text())
    try:
        main(config)
    except BaseException as e:
        save(Path(config["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
