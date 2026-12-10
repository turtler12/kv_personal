"""Join disjoint, verified CPU global-base shards without making them decode-ready."""

import argparse
import os
from pathlib import Path

from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    count = len(a.shards)
    plan = read(a.shards[0] / "plan.json")
    recipes = []
    mapping = dict(plan_sha256=plan["plan_sha256"], items={})
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "small").mkdir(exist_ok=True)
    for shard, root in enumerate(a.shards):
        recipe = read(root / "recipe.json")
        complete = read(root / "global-base-complete.json")
        current = read(root / "base6/mapping.json")
        assert read(root / "plan.json") == plan and recipe["global_only"] and recipe["native_terminal_required"]
        assert recipe["shard"] == complete["shard"] == [shard, count]
        expected = {j["uid"] for j in plan["items"][shard::count]}
        assert set(current["items"]) == expected and complete["n"] == len(expected)
        assert not (set(mapping["items"]) & expected)
        if shard:
            assert {k: v for k, v in recipe.items() if k != "shard"} == recipes[0]
            assert current["mapper_digest"] == mapping["mapper_digest"]
        else:
            mapping["mapper_digest"] = current["mapper_digest"]
        recipes.append({k: v for k, v in recipe.items() if k != "shard"})
        for uid, row in current["items"].items():
            assert row["translation"]["native_terminal_required"] and row["translation"]["preterminal_not_decodable"]
            assert [r["rank"] for r in row["rank_receipts"]] == list(range(8))
            for rank in row["rank_receipts"]:
                stem = f"{row['artifact']}.rank{rank['rank']}"
                tensor = root / "small" / (stem + ".pt")
                assert tensor.stat().st_size == rank["bytes"] and sha(tensor) == rank["sha256"]
                for extension in (".pt", ".json"):
                    source, target = root / "small" / (stem + extension), a.output / "small" / (stem + extension)
                    if target.exists():
                        assert target.samefile(source)
                    else:
                        os.link(source, target)
            mapping["items"][uid] = row
    assert len(mapping["items"]) == 100
    save(a.output / "plan.json", plan)
    save(a.output / "base6/mapping.json", mapping)
    save(a.output / "recipe.json", recipes[0])
    save(a.output / "batches.json", read(a.shards[0] / "batches.json"))
    save(
        a.output / "global-base-complete.json",
        dict(
            n=100,
            complete=True,
            native_terminal_required=True,
            preterminal_not_decodable=True,
            mapping_sha256=sha(a.output / "base6/mapping.json"),
            recipe_digest=digest(recipes[0]),
            shards=[dict(path=str(r), summary_sha256=sha(r / "preparation-summary.json")) for r in a.shards],
            all_input_ids_and_generation_unchanged=True,
            actual_gpu_calls=0,
            bytes=sum(r["bytes"] for row in mapping["items"].values() for r in row["rank_receipts"]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
