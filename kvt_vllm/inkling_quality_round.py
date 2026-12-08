"""Run frozen candidate plans sequentially on one warm native Small, with per-variant cache files and Q/A."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_replay_batch as batch
from kvt_vllm.inkling_worker import _require


def mount_variant(cache, root):
    # The vLLM connector resolves its directory once. Keep that directory fixed
    # and atomically switch immutable rank-file links between completed batches.
    store = (root / "small").resolve()
    link = cache / "active"
    temp = cache / "next-active"
    temp.symlink_to(store, target_is_directory=True)
    os.replace(temp, link)
    for ref in json.loads((root / "mapping.json").read_text())["items"].values():
        artifact = ref["artifact"]
        for rank in ref["rank_receipts"]:
            name = f"{artifact}.rank{rank['rank']}"
            for suffix in (".json", ".pt"):
                key = name + suffix
                _require((store / key).is_file(), "missing candidate rank file")
                path = cache / key
                if not path.is_symlink():
                    path.symlink_to(Path("active") / key)
                _require(path.readlink() == Path("active") / key, "unexpected cache file alias")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--engine-config", type=Path, required=True)
    args = p.parse_args()
    jobs = json.loads(args.round.read_text())
    plans = [json.loads((Path(j["directory"]) / "plan.json").read_text()) for j in jobs]
    for plan in plans:
        pilot.check_plan(plan)
    maximum = max(
        len(item["boundary"]["input_ids"]) + item["generation"]["max_tokens"]
        for plan in plans
        for item in plan["items"]
    )
    args.cache.mkdir(exist_ok=True, parents=True)
    cfg = SimpleNamespace(
        model=args.model,
        revision=args.revision,
        tp=8,
        batch_tokens=1024,
        gpu_memory_utilization=0.96,
        max_model_len=maximum,
        quality_batch=8,
        arm="big",
        engine_config=args.engine_config,
    )
    engine = pilot.open_engine(cfg, args.cache, plans[0])
    for job, plan in zip(jobs, plans, strict=True):
        root = Path(job["directory"])
        if job.get("patch_source"):
            from kvt_vllm.inkling_patch_memory import build

            build(args.cache, root, Path(job["patch_source"]), engine)
        mount_variant(args.cache, root)
        cfg.directory = root
        cfg.plan = root / "plan.json"
        cfg.arms = job["arms"]
        cfg.mapped_batch = job.get("mapped_batch",cfg.quality_batch)
        print("BEGIN", str(root), cfg.arms, flush=True)
        if plan["kind"] == "selection":
            cfg.arm = "mapped"
            pilot.generate_stage(cfg, plan, root, engine=engine, receiver_root=args.cache)
        else:
            batch.run(cfg, engine=engine, receiver_root=args.cache)
            if job.get("verify_each_load"):
                for arm in cfg.arms:
                    parent = root / ("responses" if arm == "mapped" else "replay-responses") / arm
                    for item in plan["items"]:
                        record = json.loads((parent / (pilot.digest(item["uid"]) + ".json")).read_text())
                        _require(record["status"] == "ok" and len(record["load_receipts"]) == cfg.tp,
                                 "physical smoke did not prove a completed load on every target rank")
        print("END", str(root), flush=True)


if __name__ == "__main__":
    main()
