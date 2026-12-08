"""Detached CPU selection under the pre-answer frozen lexical release rule."""

from __future__ import annotations

import argparse
import fcntl
import time
from pathlib import Path

from scripts.inkling_confirmation_lexical import GLOBAL_RELEASE, qualify
from scripts.inkling_confirmation_run import R2, publish_file, read, save, sha
from scripts.inkling_quality import digest

POLICY_SHA = "a8f7ab4b4511a34fb6e5cd0fc24b02b6e74e20cbafb2fcacf9dc4d10ca555480"
INPUT_MANIFEST = "23e8f0b571f9eca0081e8913c32ad7857aeb1aaa048660adef4c9208c4209454"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bindings", type=Path, required=True)
    a = p.parse_args()
    lock = (a.root / "selection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if sha(a.root / "selection-policy.json") != POLICY_SHA:
        raise ValueError("pre-answer selection rule changed")
    policy = read(a.root / "selection-policy.json")
    bindings = read(a.bindings)
    runtime = read(a.root / "runtime-config.json")
    if bindings["runtime_config_sha256"] != digest(runtime):
        raise ValueError("selection runtime changed")
    save(
        a.root / "selection-bindings-freeze.json",
        dict(bindings=bindings, bindings_sha256=sha(a.bindings), selection_policy_sha256=POLICY_SHA),
        exclusive=True,
    )
    rejected = []
    for name in policy["priority"]:
        if GLOBAL_RELEASE.exists() or (a.root / "release-request.json").exists():
            raise ValueError("another release/request already exists")
        name = str(name)
        if name == "matched_development_panel":
            roots = [Path(bindings["panel_timing_directory"]), Path(bindings["standalone_directory"])]
        else:
            roots = [Path(bindings["long_timing_directory"]), Path(bindings["long_quality_directory"])]
        while not all((r / "verified.json").exists() for r in roots):
            if GLOBAL_RELEASE.exists() or (a.root / "release-request.json").exists():
                raise ValueError("another release/request already exists")
            failed = [
                r
                for r in roots
                if (r / "status.json").exists()
                and read(r / "status.json").get("stage") in ("failed", "timing_failed_no_complete_comparison")
            ]
            if failed:
                break
            save(
                a.root / "selection-status.json",
                dict(
                    stage="waiting_pinned_complete_candidate_evidence",
                    candidate=name,
                    rejected=rejected,
                    sealed_payloads_read=False,
                    new_model_queries=0,
                ),
            )
            time.sleep(30)
        else:
            try:
                # Construct only this candidate, avoiding reads of later optional sources.
                base = dict(
                    runtime_config_sha256=digest(runtime),
                    selection_policy_sha256=POLICY_SHA,
                    development_directory=bindings["development_directory"],
                    development_receipt_sha256=policy["development_receipt_sha256"],
                )
                if name == "matched_development_panel":
                    request = dict(
                        base,
                        timing_claim_scope="frozen_development_panel",
                        timing_directory=str(roots[0]),
                        timing_receipt_sha256=sha(roots[0] / "verified.json"),
                        standalone_directory=str(roots[1]),
                        standalone_receipt_sha256=sha(roots[1] / "verified.json"),
                    )
                else:
                    request = dict(
                        base,
                        timing_claim_scope="frozen_question_bearing_length",
                        timing_window=int(name),
                        timing_directory=str(roots[0]),
                        timing_receipt_sha256=sha(roots[0] / "verified.json"),
                        long_quality_directory=str(roots[1]),
                        long_quality_receipt_sha256=sha(roots[1] / "verified.json"),
                        long_context_plan_sha256=policy["long_context_plan_sha256"],
                        long_context_route_sha256=policy["long_context_route_sha256"],
                        long_context_input_manifest_sha256=INPUT_MANIFEST,
                    )
                freeze = qualify(request, runtime)
            except (ValueError, KeyError) as exc:
                rejected.append(dict(candidate=name, error=repr(exc)))
                save(
                    a.root / "selection-status.json",
                    dict(
                        stage="candidate_did_not_qualify", candidate=name, rejected=rejected, sealed_payloads_read=False
                    ),
                )
                continue
            save(a.root / "selected-qualification.json", freeze, exclusive=True)
            publish_file(
                a.root / "selected-qualification.json", R2 + "/confirmation/lexical/selected-qualification.json"
            )
            # The separate runner recomputes every gate, then claims the shared guard.
            save(a.root / "release-request.json", request, exclusive=True)
            save(
                a.root / "selection-status.json",
                dict(
                    stage="qualified_request_released_to_once_only_runner",
                    candidate=name,
                    freeze_sha256=freeze["freeze_sha256"],
                    rejected=rejected,
                ),
            )
            return
        rejected.append(dict(candidate=name, error="source failed before complete verified evidence"))
    save(
        a.root / "selection-status.json",
        dict(stage="no_candidate_qualified", rejected=rejected, sealed_payloads_read=False, new_model_queries=0),
    )


if __name__ == "__main__":
    main()
