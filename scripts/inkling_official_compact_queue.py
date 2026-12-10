"""Stage and decode a separately declared compact-grid official candidate.

Original benchmark inputs, physical receiver inputs and native-full fallbacks
have separate provenance. This never changes the full-position primary runner.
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
from kvt_vllm.inkling_compact_protocol import require
from kvt_vllm.inkling_compact_protocol import validate as validate_inputs
from kvt_vllm.inkling_transfer import artifact_name, digest, rank_paths, verify_ranks
from scripts.inkling_official_dispatch import check_gpu_lease
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_official_receiver_queue import check_groups, code_pins


def candidate_identity(config):
    identity = {key: config[key] for key in ("mapper_policy", "route_policy", "model_revisions")}
    require(digest(identity) == config["candidate_digest"], "compact candidate identity changed")
    require(
        config["mapper_policy"]["model_code_sha256"] == sha(Path(config["mapper_source"])),
        "compact mapper source changed",
    )
    require(
        not config["mapper_policy"].get("source_student_index_sha256"),
        "distilled compact candidate needs its distinct route",
    )
    weight_index = config["mapper_policy"]["train_weights_sha256"]
    if weight_index is not None:
        path = Path(config["weights_index"])
        require(sha(path) == weight_index, "compact checkpoint index changed")
        metadata = read(path)
        require(
            metadata["complete"] and sha(path.parent / "weights.pt") == metadata["weights_sha256"],
            "compact weights changed",
        )
    if config.get("projection_equivalence"):
        require(weight_index is not None, "projection reuse requires a learned compact mapper")
        from kvt_vllm.inkling_projection_equivalence import validate as validate_projection

        proof = Path(config["projection_equivalence"])
        require(sha(proof) == config["projection_equivalence_sha256"], "projection equivalence file changed")
        validate_projection(config["projection_source_index"], config["weights_index"], read(proof))
    return identity


def check_mapper(config, source, physical, mapping):
    learned = config["mapper_policy"]["train_weights_sha256"] is not None
    for job in physical["items"]:
        entry = mapping["items"][job["uid"]]
        if entry.get("route") == "native_small":
            continue
        recipe = entry["recipe"]
        common = {k: v for k, v in recipe.items() if k not in ("plan_sha256", "original_plan_sha256")}
        require(
            common == config["mapper_policy"] and digest(recipe) == mapping["mapper_digest"],
            "compact state recipe differs",
        )
        require(
            recipe["plan_sha256"] == physical["plan_sha256"]
            and recipe["original_plan_sha256"] == source["plan_sha256"],
            "compact recipe parent differs",
        )
        t = entry["translation"]
        require(
            t["target_identity"]["model_revision"] == config["model_revisions"]["big"]
            and t["target_identity"]["world"] == 8,
            "compact receiver model differs",
        )
        expected_source = config["model_revisions"]["small" if learned else "big"]
        require(
            t["source_identity"]["model_revision"] == expected_source
            and t["source_identity"]["world"] == 8
            and t["mini_projected_tokens"] == (job["original_prefix_length"] if learned else 0),
            "compact donor provenance differs",
        )


def check_capture_manifest(config, source, physical, mapping, manifest, verify_files=True, capture_plan=None):
    """Bind the mapped tensors to real full-prefix Mini and compressed Small calls."""
    capture_plan = source if capture_plan is None else capture_plan
    pilot.check_plan(capture_plan)
    if capture_plan["plan_sha256"] != source["plan_sha256"]:
        require(
            capture_plan["parent_plan_sha256"] == source["plan_sha256"]
            and capture_plan["quality"]["manifest"] == source["quality"]["manifest"],
            "compact capture subset parent differs",
        )
        originals = {j["uid"]: j for j in source["items"]}
        require(
            all(j == originals[j["uid"]] for j in capture_plan["items"]),
            "compact capture subset changed source prompts",
        )
    require(
        manifest["complete"] and manifest["plan_sha256"] == capture_plan["plan_sha256"],
        "compact capture plan incomplete or foreign",
    )
    require(
        manifest["mini"]["identity"]["model_revision"] == config["model_revisions"]["small"]
        and manifest["small"]["identity"]["model_revision"] == config["model_revisions"]["big"],
        "compact capture models differ",
    )
    depth = manifest["source_visit_limit"]
    require(
        depth == 6 if config["purpose"] == "official_evaluation" else depth in (6, 48),
        "unvalidated compact donor depth",
    )
    if config["purpose"] == "official_evaluation":
        require(
            manifest["source_evaluation_only"] and manifest["small_full_original_prefill"] is False,
            "official compact capture must not prefill full original Small",
        )
        captured_index = manifest["checkpoint_index_sha256"]
        target_index = config["mapper_policy"]["train_weights_sha256"]
        if captured_index != target_index:
            require(
                bool(config.get("projection_equivalence")),
                "compact projected source uses another checkpoint without exact projection proof",
            )
            from kvt_vllm.inkling_projection_equivalence import validate as validate_projection

            proof_path = Path(config["projection_equivalence"])
            require(sha(proof_path) == config["projection_equivalence_sha256"], "projection equivalence file changed")
            proof = validate_projection(config["projection_source_index"], config["weights_index"], read(proof_path))
            require(
                proof["source_index_sha256"] == captured_index and proof["target_index_sha256"] == target_index,
                "projection equivalence describes different capture or mapper",
            )
    records = {r["uid"]: r for r in manifest["records"]}
    required = {j["uid"] for j in physical["items"] if mapping["items"][j["uid"]].get("route") != "native_small"}
    require(
        set(records) == required
        and len(records) == len(manifest["records"])
        and {j["uid"] for j in capture_plan["items"]} == required,
        "compact capture membership differs",
    )
    for job in physical["items"]:
        uid = job["uid"]
        if uid not in required:
            continue
        row, translation = records[uid], mapping["items"][uid]["translation"]
        n, m = job["original_prefix_length"], job["prefix_length"]
        require(row["input_ids_sha256"] == job["original_input_ids_sha256"], "compact source full input changed")
        donor, aux = row["donor_capture"], row["periodic_auxiliary"]
        traces = donor["donor_step_trace"]
        require(
            len(traces) == 8
            and all(sum(s["tokens"] for s in rank) == n and all(s["visits"] == depth for s in rank) for rank in traces),
            "compact actual Mini depth or tokens differ",
        )
        for capture, length, checksum in (
            (donor, n, translation["original_prefix_sha256"]),
            (aux["capture"], m, translation["compact_prefix_sha256"]),
        ):
            refs = capture["rank_receipts"]
            require(
                len(refs) == 8
                and {r["rank"] for r in refs} == set(range(8))
                and all(r["prefix_length"] == length and r["prefix_sha256"] == checksum for r in refs),
                "compact capture rank receipts differ",
            )
        require(
            translation["donor_capture_sha256"] == digest(donor)
            and translation["compact_small_capture_sha256"] == digest(aux["capture"])
            and translation["compact_small_rank_sha256"] == [r["sha256"] for r in aux["native_ranks"]],
            "compact map references another capture",
        )
        require(
            len(aux["native_ranks"]) == 8 and [r["rank"] for r in aux["native_ranks"]] == list(range(8)),
            "compact native state ranks incomplete",
        )
        projected = row.get("projected_mini")
        require(translation["projected_mini_ref"] == projected, "compact projected source reference differs")
        base = Path(projected["path"] if projected else row["state_snapshots"]["embeddings"]["path"]).parent
        if verify_files:
            if projected:
                require(sha(Path(projected["path"])) == projected["sha256"], "projected Mini feature bytes changed")
            else:
                refs = [row["state_snapshots"]["embeddings"], *row["state_snapshots"]["source"]]
                require(all(sha(Path(r["path"])) == r["sha256"] for r in refs), "development Mini source bytes changed")
            require(
                all(sha(base / r["file"]) == r["sha256"] for r in [aux, *aux["native_ranks"]]),
                "native compact capture bytes changed",
            )


def stage(config_path, output):
    config_path, output = Path(config_path), Path(output)
    config = read(config_path)
    require(not output.exists(), "compact queue already exists")
    require(config["purpose"] in ("official_evaluation", "development_gate"), "explicit compact queue purpose required")
    require(config["tp"] == 8 and config["batch_tokens"] == 2048, "unvalidated compact receiver geometry")
    width = config["quality_batch"]
    require(
        width == 8 if config["purpose"] == "official_evaluation" else width in (1, 2, 4, 8),
        "wrong compact batch protocol",
    )
    identity = candidate_identity(config)
    membership = read(config["membership"]) if config["purpose"] == "official_evaluation" else None
    if membership is not None:
        require(sha(Path(config["membership"])) == config["membership_sha256"], "official membership changed")
    if membership is not None:
        require(
            sha(Path(config["route_manifest"])) == config["route_manifest_sha256"], "compact route manifest changed"
        )
        routes = read(config["route_manifest"])
        require(
            routes["membership_sha256"] == config["membership_sha256"]
            and routes["route_policy"] == config["route_policy"]
            and set(routes["items"]) == set(membership),
            "compact route manifest differs from official suite",
        )
        require(
            len(config.get("reuse_native_uids", [])) == len(set(config.get("reuse_native_uids", []))),
            "duplicate cached native selection",
        )
        require(
            all(routes["items"][u]["route"] == "native_small" for u in config.get("reuse_native_uids", [])),
            "cache reuse would replace actual transfer",
        )
    common = output / "small"
    common.mkdir(parents=True)
    save(output / "config.json", config)
    if config.get("projection_equivalence"):
        save(output / "projection-equivalence.json", read(config["projection_equivalence"]))
    if membership is not None:
        save(output / "route-manifest.json", routes)
    rows, seen, total, geometry = [], set(), 0, None
    for number, spec in enumerate(config["jobs"]):
        require(spec["kind"] in ("generate", "choice"), "unknown compact receiver job")
        source, physical, mapping = (read(spec[key]) for key in ("source_plan", "plan", "mapping"))
        for key in ("source_plan", "plan", "mapping", "receiver_geometry"):
            require(sha(Path(spec[key])) == spec[key + "_sha256"], "compact queue input file changed")
        audit = validate_inputs(source, physical, mapping, config["route_policy"])
        check_mapper(config, source, physical, mapping)
        native = {uid for uid, row in audit.items() if row["route"] == "native_small"}
        require(
            spec["kind"] != "choice" or not native, "native-only choices must reuse audited native controls separately"
        )
        for original, job in zip(source["items"], physical["items"], strict=True):
            uid = job["uid"]
            require(uid not in seen, "duplicate compact question across jobs")
            seen.add(uid)
            require(uid not in config.get("reuse_native_uids", []), "fresh compact job duplicates cached native answer")
            if membership is not None:
                registered = routes["items"][uid]
                require(
                    registered["route"] == audit[uid]["route"]
                    and registered["original_input_ids_sha256"] == audit[uid]["original_input_ids_sha256"],
                    "actual compact route differs from registered route",
                )
            require(
                len(job["boundary"]["input_ids"]) + job["generation"]["max_tokens"] <= config["max_model_len"],
                "compact receiver would truncate",
            )
            if membership is not None:
                expected = membership[uid]
                require(
                    audit[uid]["original_input_ids_sha256"] == expected["original_input_ids_sha256"]
                    and original["generation"] == expected["generation"],
                    "compact original benchmark input or budget changed",
                )
        groups = (
            check_groups(source, membership, width, spec.get("native_groups")) if spec["kind"] == "generate" else None
        )
        folder = output / "jobs" / f"{number:03d}"
        for name, value in (("source-plan", source), ("plan", physical), ("mapping", mapping), ("input-audit", audit)):
            save(folder / (name + ".json"), value)
        receiver = Path(spec["receiver"])
        info = read(spec["receiver_geometry"])
        require(
            info["identity"]["model_revision"] == config["model_revisions"]["big"] and info["identity"]["world"] == 8,
            "compact receiver identity changed",
        )
        require(config["model"] == info["identity"]["model"],
                "receiver model path differs from captured deployment identity; bind the pinned weights at that path")
        geometry = info if geometry is None else geometry
        require(info == geometry, "mixed compact receiver layouts")
        for job in physical["items"]:
            if job["uid"] in native:
                continue
            entry = mapping["items"][job["uid"]]
            artifact = artifact_name({"inkling_artifact": entry["artifact"]})
            refs = verify_ranks(
                receiver,
                artifact,
                info["identity"],
                job["prefix_length"],
                digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
                8,
            )
            require(refs == entry["rank_receipts"], "compact mapping references different target bytes")
            for rank in range(8):
                for src in rank_paths(receiver, artifact, rank):
                    dest = common / src.name
                    if dest.exists():
                        require(dest.samefile(src) or sha(dest) == sha(src), "compact artifact collision")
                    else:
                        if src.suffix == ".pt":
                            total += src.stat().st_size
                            require(
                                total <= config["target_cache_limit_gib"] * 1024**3, "compact target budget exceeded"
                            )
                        os.link(src, dest)
        if config["mapper_policy"]["train_weights_sha256"] is not None:
            require(
                sha(Path(spec["capture_manifest"])) == spec["capture_manifest_sha256"],
                "learned compact capture manifest changed",
            )
            manifest = read(spec["capture_manifest"])
            capture_plan = None
            if spec.get("capture_plan"):
                require(
                    sha(Path(spec["capture_plan"])) == spec["capture_plan_sha256"],
                    "compact genuine-only capture plan changed",
                )
                capture_plan = read(spec["capture_plan"])
                save(folder / "capture-plan.json", capture_plan)
            check_capture_manifest(config, source, physical, mapping, manifest, capture_plan=capture_plan)
            save(folder / "capture-manifest.json", manifest)
        if spec["kind"] == "choice":
            require(sha(Path(spec["options"])) == spec["options_sha256"], "compact original options changed")
            save(folder / "options.json", read(spec["options"]))
        rows.append(
            dict(
                directory=str(folder.relative_to(output)),
                kind=spec["kind"],
                n=len(physical["items"]),
                native_only=len(native),
                native_groups=groups,
                files={p.name: sha(p) for p in folder.glob("*.json")},
            )
        )
    require(bool(rows), "empty compact queue")
    save(common / "engine.json", geometry)
    save(
        output / "prepared.json",
        dict(
            config_sha256=sha(output / "config.json"),
            candidate=identity,
            jobs=rows,
            code_pins=code_pins(),
            target_cache_bytes=total,
            projection_equivalence_sha256=sha(output / "projection-equivalence.json")
            if config.get("projection_equivalence")
            else None,
            route_manifest_sha256=sha(output / "route-manifest.json") if membership is not None else None,
            engine_config_sha256=sha(Path(config["engine_config"])),
        ),
    )


def validate(output):
    output = Path(output)
    config, prepared = read(output / "config.json"), read(output / "prepared.json")
    require(sha(output / "config.json") == prepared["config_sha256"], "compact queue config changed")
    require(
        code_pins() == prepared["code_pins"] and candidate_identity(config) == prepared["candidate"],
        "compact runtime changed",
    )
    require(sha(Path(config["engine_config"])) == prepared["engine_config_sha256"], "compact engine config changed")
    if prepared.get("projection_equivalence_sha256"):
        require(
            sha(output / "projection-equivalence.json") == prepared["projection_equivalence_sha256"],
            "staged projection proof changed",
        )
    if prepared.get("route_manifest_sha256"):
        require(
            sha(output / "route-manifest.json") == prepared["route_manifest_sha256"], "staged compact routes changed"
        )
    for job in prepared["jobs"]:
        for name, checksum in job["files"].items():
            require(sha(output / job["directory"] / name) == checksum, "staged compact input changed")
    return config, prepared


def run(output):
    output = Path(output)
    config, prepared = validate(output)
    check_gpu_lease(config, output)
    with Path(config["gpu_lock"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_lease(config, output)
        engine = None
        common = output / "small"
        settings = dict(
            arm="big",
            role="small",
            model=config["model"],
            revision=config["model_revisions"]["big"],
            tp=8,
            batch_tokens=2048,
            quality_batch=config["quality_batch"],
            gpu_memory_utilization=config["gpu_memory_utilization"],
            max_model_len=config["max_model_len"],
            engine_config=Path(config["engine_config"]),
        )
        for job in prepared["jobs"]:
            check_gpu_lease(config, output)
            folder = output / job["directory"]
            done = folder / "receiver-complete.json"
            if done.exists():
                require(
                    all(sha(folder / name) == value for name, value in read(done)["answers"].items()),
                    "completed compact answer changed",
                )
                continue
            physical, source = read(folder / "plan.json"), read(folder / "source-plan.json")
            if engine is None:
                engine = pilot.open_engine(SimpleNamespace(**settings), common, physical)
            args = SimpleNamespace(**settings, plan=folder / "plan.json")
            if job["kind"] == "generate":
                args.directory, args.arms, args.preserve_batches = folder, ["mapped"], True
                replay.run(
                    args,
                    engine=engine,
                    receiver_root=common,
                    route_policy=config["route_policy"],
                    compact_source_plan=source,
                )
                paths = list((folder / "responses/mapped").glob("*.json"))
                require(
                    len(paths) == job["n"] and all(read(p)["status"] == "ok" for p in paths),
                    "incomplete compact generations",
                )
            else:
                args.options, args.mapping, args.engine_root = folder / "options.json", folder / "mapping.json", common
                args.output, args.direct_letters, args.quality_batch = folder / "choice", False, 1
                choice.run(args, engine=engine)
                paths = list(args.output.glob("*.json"))
                require(len(paths) == job["n"], "incomplete compact forced choices")
            save(
                done,
                dict(
                    utc=time.time(),
                    n=job["n"],
                    answers={str(p.relative_to(folder)): sha(p) for p in paths},
                    scope="actual compact quality outputs; not serving latency",
                ),
            )
        save(
            output / "receiver-complete.json",
            dict(utc=time.time(), complete=True, n=sum(j["n"] for j in prepared["jobs"])),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("stage", "validate", "run"))
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "stage":
        require(a.config is not None, "staging requires configuration")
        stage(a.config, a.output)
    elif a.mode == "validate":
        validate(a.output)
    else:
        run(a.output)


if __name__ == "__main__":
    main()
