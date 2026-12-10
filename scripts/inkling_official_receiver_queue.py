"""A leased persistent receiver for a separately frozen second official candidate.

CPU staging preserves native groups, original inputs and immutable mapped
buffers. It never starts a model. GPU execution keeps one Small engine across
plans; native-only mixed rows explicitly bypass cache injection.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import time
from pathlib import Path
from types import SimpleNamespace

from kvt_vllm import inkling_chart100_choice as choice
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_replay_batch as replay
from kvt_vllm.inkling_transfer import artifact_name, digest, rank_paths, verify_ranks
from scripts.inkling_official_dispatch import check_gpu_lease
from scripts.inkling_official_inventory import read, save, sha


def require(value, message):
    if not value:
        raise ValueError(message)


def code_pins():
    root = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root)): sha(p)
            for name in ("scripts", "kvt_vllm", "kvt") for p in (root / name).rglob("*.py")}


def check_groups(plan, membership, width, declared=None):
    uids = [job["uid"] for job in plan["items"]]
    actual = [uids[i:i + width] for i in range(0, len(uids), width)]
    if membership is not None:
        expected, seen = [], set()
        for uid in uids:
            group = membership[uid]["historical_native_batch_uids"]
            if uid not in seen:
                expected.append(group)
                seen.update(group)
        require(actual == expected, "native groups were split, reordered or regrouped")
    else:
        require(actual == declared, "development gate lacks its frozen reference groups")
    return actual


def check_recipe(mapping, config):
    recipe = mapping["recipe"]
    actual = digest({k: v for k, v in recipe.items() if k != "recipe_digest"})
    require(actual == recipe["recipe_digest"] == config["recipe_digest"], "candidate recipe differs")
    require(recipe.get("route_policy") == config.get("route_policy"), "recipe route policy differs")
    for entry in mapping["items"].values():
        if entry.get("route") != "native_small":
            require(entry["translation"]["recipe_digest"] == actual, "target belongs to another recipe")


def stage(config_path, output):
    config_path, output = Path(config_path), Path(output)
    config = read(config_path)
    require(not output.exists(), "queue output already exists")
    require(config["purpose"] in ("official_evaluation", "development_gate"), "explicit queue purpose required")
    require(config["tp"] == 8 and config["batch_tokens"] == 2048, "unvalidated receiver geometry")
    width = config["quality_batch"]
    require(width == 8 if config["purpose"] == "official_evaluation" else width in (1, 2, 4, 8), "invalid batch protocol")
    membership = read(config["membership"]) if config["purpose"] == "official_evaluation" else None
    if membership is not None:
        require(sha(Path(config["membership"])) == config["membership_sha256"], "membership changed")
    common = output / "small"
    common.mkdir(parents=True)
    save(output / "config.json", config)
    rows, seen, total = [], set(), 0
    geometry = None
    for number, spec in enumerate(config["jobs"]):
        require(spec["kind"] in ("generate", "choice"), "unknown receiver job")
        plan = read(spec["plan"])
        pilot.check_plan(plan)
        require(plan["plan_sha256"] == spec["plan_sha256"], "plan differs from queue declaration")
        require(plan["quality"]["config"]["arms"]["big"]["revision"] == config["revision"], "wrong native Small revision")
        mapping = read(spec["mapping"])
        require(sha(Path(spec["mapping"])) == spec["mapping_sha256"], "mapping changed before staging")
        require(mapping["plan_sha256"] == plan["plan_sha256"], "mapping is for another plan")
        check_recipe(mapping, config)
        native = replay.validate_route_policy(plan, mapping, config.get("route_policy"))
        require(spec["kind"] != "choice" or not native, "native-only choices must use their separately audited native controls")
        for job in plan["items"]:
            uid = job["uid"]
            require(uid not in seen, "duplicate question across persistent jobs")
            seen.add(uid)
            ids = job["boundary"]["input_ids"]
            require(digest(ids) == job["boundary"]["input_ids_sha256"], "input digest differs")
            require(len(ids) + job["generation"]["max_tokens"] <= config["max_model_len"], "receiver context would truncate")
            if membership is not None:
                original = membership[uid]
                require(original["original_input_ids_sha256"] == digest(ids)
                        and original["generation"] == job["generation"], "official input or answer budget changed")
        groups = check_groups(plan, membership, width, spec.get("native_groups")) if spec["kind"] == "generate" else None
        receiver = Path(spec["receiver"])
        info = read(receiver / "engine.json")
        require(info["identity"]["model_revision"] == config["revision"] and info["identity"]["world"] == 8,
                "receiver feature identity differs")
        geometry = info if geometry is None else geometry
        require(info == geometry, "mixed receiver layouts in persistent queue")
        for job in plan["items"]:
            if job["uid"] in native:
                continue
            entry = mapping["items"][job["uid"]]
            artifact = artifact_name({"inkling_artifact": entry["artifact"]})
            verify_ranks(receiver, artifact, info["identity"], job["prefix_length"],
                         digest(job["boundary"]["input_ids"][:job["prefix_length"]]), 8)
            for rank in range(8):
                for src in rank_paths(receiver, artifact, rank):
                    dest = common / src.name
                    if dest.exists():
                        require(dest.samefile(src) or sha(dest) == sha(src), "artifact name collision")
                    else:
                        if src.suffix == ".pt":
                            total += src.stat().st_size
                            require(total <= config["target_cache_limit_gib"] * 1024**3, "target cache budget exceeded")
                        os.link(src, dest)
        folder = output / "jobs" / f"{number:03d}"
        save(folder / "plan.json", plan)
        save(folder / "mapping.json", mapping)
        if spec["kind"] == "choice":
            require(sha(Path(spec["options"])) == spec["options_sha256"], "choice options changed")
            save(folder / "options.json", read(spec["options"]))
        rows.append(dict(directory=str(folder.relative_to(output)), kind=spec["kind"], n=len(plan["items"]),
                         native_only=len(native), native_groups=groups,
                         files={p.name: sha(p) for p in folder.glob("*.json")}))
    require(bool(rows), "empty receiver queue")
    save(common / "engine.json", geometry)
    save(output / "prepared.json", dict(config_sha256=sha(output / "config.json"), jobs=rows,
                                        code_pins=code_pins(), target_cache_bytes=total,
                                        engine_config_sha256=sha(Path(config["engine_config"])),
                                        purpose=config["purpose"]))


def validate(output):
    config, prepared = read(output / "config.json"), read(output / "prepared.json")
    require(prepared["config_sha256"] == sha(output / "config.json"), "queue config changed")
    require(prepared["code_pins"] == code_pins(), "frozen receiver runtime changed")
    require(prepared["engine_config_sha256"] == sha(Path(config["engine_config"])), "engine settings changed")
    for job in prepared["jobs"]:
        for name, expected in job["files"].items():
            require(sha(output / job["directory"] / name) == expected, "staged job changed")
    return config, prepared


def run(output):
    output = Path(output)
    config, prepared = validate(output)
    check_gpu_lease(config, output)
    with Path(config["gpu_lock"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_lease(config, output)
        common = output / "small"
        engine_args = SimpleNamespace(arm="big", role="small", model=config["model"], revision=config["revision"],
                                      tp=8, batch_tokens=2048, gpu_memory_utilization=config["gpu_memory_utilization"],
                                      quality_batch=config["quality_batch"], max_model_len=config["max_model_len"],
                                      engine_config=Path(config["engine_config"]))
        engine = None
        for job in prepared["jobs"]:
            check_gpu_lease(config, output)
            folder = output / job["directory"]
            done = folder / "receiver-complete.json"
            if done.exists():
                for name, expected in read(done)["answers"].items():
                    require(sha(folder / name) == expected, "completed answer changed")
                continue
            if engine is None:
                engine = pilot.open_engine(engine_args, common, read(folder / "plan.json"))
            args = SimpleNamespace(**vars(engine_args), plan=folder / "plan.json")
            if job["kind"] == "generate":
                args.directory, args.arms, args.preserve_batches = folder, ["mapped"], True
                replay.run(args, engine=engine, receiver_root=common, route_policy=config.get("route_policy"))
                paths = list((folder / "responses/mapped").glob("*.json"))
                require(len(paths) == job["n"] and all(read(p)["status"] == "ok" for p in paths), "incomplete generated batch")
            else:
                args.options, args.mapping = folder / "options.json", folder / "mapping.json"
                args.engine_root, args.output, args.direct_letters, args.quality_batch = common, folder / "choice", False, 1
                choice.run(args, engine=engine)
                paths = list(args.output.glob("*.json"))
                require(len(paths) == job["n"], "incomplete forced-choice batch")
            save(done, dict(utc=time.time(), n=job["n"], native_only=job["native_only"],
                            answers={str(p.relative_to(folder)): sha(p) for p in paths},
                            scope="actual quality outputs; not serving latency"))
        save(output / "receiver-complete.json", dict(utc=time.time(), complete=True,
                                                     n=sum(j["n"] for j in prepared["jobs"]),
                                                     config_sha256=sha(output / "config.json")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("stage", "validate", "run"))
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "stage":
        require(args.config is not None, "staging requires a queue configuration")
        stage(args.config, args.output)
    elif args.mode == "validate":
        validate(args.output)
    else:
        run(args.output)


if __name__ == "__main__":
    main()
