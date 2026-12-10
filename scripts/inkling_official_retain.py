"""Retain a bounded predeclared exposed regression subset without changing its run.

Hard links are created only after genuine capture phases complete. The primary
runner may remove its own temporary names; retained bytes and provenance stay.
New Math/DevEval confirmation cases are forbidden from this tuning inventory.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import time
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_score_candidate import plan_digest

ALLOWED = {"arc_chat@off", "hellaswag@off", "piqa@off", "zebralogic@off", "quality_chat@off", "ruler@off"}


def preserve(root, folder, job, output, remaining):
    paths = {folder / "plan.json", folder / "mini/engine.json", folder / "small/engine.json"}
    for role, artifact in [("mini", job["source_artifact"]), ("small", job["head_artifact"])]:
        if "/" in artifact:
            raise ValueError("invalid cache artifact name")
        paths.update((folder / role).glob(artifact + ".*"))
    cap_path = folder / "aux" / (plan_digest(job["uid"]) + ".json")
    cap = read(cap_path)
    paths.add(cap_path)
    for ref in cap["ranks"]:
        paths.add(root / Path(ref["path"]).relative_to("/result"))
    if sum(p.suffix == ".pt" for p in paths) < 25:
        raise ValueError("incomplete genuine Mini/head/auxiliary capture inventory")
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("capture was removed before retention")
    new = [p for p in paths if not (output / "files" / p.relative_to(root)).exists()]
    added = sum(p.stat().st_size for p in new)
    if added > remaining:
        return dict(status="skipped_budget", required_new_bytes=added), 0
    refs = []
    for source in sorted(paths):
        dest = output / "files" / source.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(source, dest)
        if dest.stat().st_ino != source.stat().st_ino:
            raise ValueError("retained file is not the same immutable captured inode")
        refs.append(dict(path=str(dest.relative_to(output)), bytes=dest.stat().st_size, sha256=sha(dest)))
    record = dict(
        status="retained",
        uid=job["uid"],
        job=job,
        capture=cap,
        files=refs,
        original_capture_root=str(root),
        source_plan_sha256=sha(folder / "plan.json"),
        purpose="historically exposed regression reuse, not untouched confirmation",
    )
    save(output / "records" / (plan_digest(job["uid"]) + ".json"), record)
    return record, added


def run(args):
    selection = read(args.selection)
    if any(row["dataset"] not in ALLOWED for row in selection["items"]):
        raise ValueError("retention cannot include a fresh confirmation task")
    selected = {r["uid"] for r in selection["items"]}
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "retention.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = args.output / "inventory.json"
    state = read(state_path) if state_path.exists() else dict(selection_sha256=sha(args.selection), bytes=0, items={})
    if state["selection_sha256"] != sha(args.selection):
        raise ValueError("retention membership changed")
    state["bytes"] = sum(p.stat().st_size for p in (args.output / "files").rglob("*") if p.is_file())
    limit = args.limit_gib * 1024**3
    while time.time() < args.deadline_epoch and selected - set(state["items"]):
        for part in read(args.run / "prepared.json")["chunks"]:
            folder = args.run / part["directory"]
            if not all((folder / (stage + ".done.json")).exists() for stage in ["auxiliary", "capture"]):
                continue
            for job in read(folder / "plan.json")["items"]:
                uid = job["uid"]
                if uid not in selected or uid in state["items"]:
                    continue
                try:
                    record, added = preserve(args.run, folder, job, args.output, limit - state["bytes"])
                except FileNotFoundError as exc:
                    record, added = dict(status="unavailable_after_cleanup", error=str(exc)), 0
                state["items"][uid] = dict(status=record["status"], added_bytes=added)
                state["bytes"] = sum(p.stat().st_size for p in (args.output / "files").rglob("*") if p.is_file())
                save(state_path, state)
                print(uid, record["status"], added, flush=True)
        time.sleep(5)
    state.update(complete=selected == set(state["items"]), requested=len(selected), limit_bytes=limit)
    save(state_path, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "output", "selection"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--limit-gib", type=int, default=16)
    p.add_argument("--deadline-epoch", type=float, required=True)
    a = p.parse_args()
    if a.limit_gib <= 0:
        raise ValueError("positive retention limit required")
    run(a)


if __name__ == "__main__":
    main()
