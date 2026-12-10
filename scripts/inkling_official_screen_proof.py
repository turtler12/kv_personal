"""Package frozen disk targets as reference tensors for a fresh live-state gate."""

import argparse
import copy
import os
from pathlib import Path

from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_score_candidate import plan_digest


def package(screen, exports, variant, receiver, output):
    output.mkdir(parents=True, exist_ok=False)
    plan = read(screen / "plan.json")
    mapping = read(screen / variant / "mapping.json")
    original = {r["uid"]: r for r in read(exports)["records"]}
    subset = copy.deepcopy(plan)
    subset.pop("plan_sha256")
    subset["items"] = subset["items"][:2]
    subset["parent_plan_sha256"] = plan["plan_sha256"]
    subset["plan_sha256"] = plan_digest(subset)
    save(output / "plan.json", subset)
    records = []
    for job in subset["items"]:
        uid = job["uid"]
        row = copy.deepcopy(original[uid])
        entry = mapping["items"][uid]
        row["translation"] = entry["translation"]
        folder = output / ("transfer-" + plan_digest(uid))
        folder.mkdir()

        def link(path, expected, folder=folder):
            if sha(path) != expected:
                raise ValueError("reference capture or mapped tensor changed")
            target = folder / path.name
            os.link(path, target)
            return dict(path=str(target), sha256=expected, bytes=target.stat().st_size)

        for role in ("source", "head"):
            row["state_snapshots"][role] = [link(Path(r["path"]), r["sha256"]) for r in row["state_snapshots"][role]]
        ref = row["state_snapshots"]["embeddings"]
        row["state_snapshots"]["embeddings"] = link(Path(ref["path"]), ref["sha256"])
        row["state_snapshots"]["target"] = [
            link(receiver / f"{entry['artifact']}.rank{r['rank']}.pt", r["sha256"]) for r in entry["rank_receipts"]
        ]
        records.append(row)
    save(
        output / "summary.json",
        dict(
            complete=True,
            records=records,
            scope="frozen-disk-reference-not-a-live-parity-result",
            mapping_sha256=sha(screen / variant / "mapping.json"),
            source_exports_sha256=sha(exports),
            source_plan_sha256=sha(screen / "plan.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("screen", "exports", "receiver", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--variant", required=True)
    a = p.parse_args()
    package(a.screen, a.exports, a.variant, a.receiver, a.output)
