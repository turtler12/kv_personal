"""Run the frozen chart panel with full-state transfer and a fixed native tail.

Prepare and score execute inside the pinned CPU container. GPU work starts only
with ``run``. Each completed chunk is audited and backed up before its owned
tensor scratch is removed. Native answers are reused only with matching frozen
prompt, revision, generation and option provenance.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean

from scripts.inkling_confirmation_run import IMAGE, read, save, sha
from scripts.inkling_score_candidate import plan_digest as digest


def chunks(jobs, token_budget, batch_width=1):
    """Bound simultaneous full-prefix artifacts without truncating a question."""
    group, tokens = [], 0
    for start in range(0, len(jobs), batch_width):
        batch = jobs[start : start + batch_width]
        size = sum(job["prefix_length"] for job in batch)
        if size > token_budget:
            raise ValueError("one prefix or native batch exceeds the configured chunk token budget")
        if group and tokens + size > token_budget:
            yield group
            group, tokens = [], 0
        group.extend(batch)
        tokens += size
    if group:
        yield group


def docker(config, root, command, gpu=None):
    cmd = ["sudo", "-n", "docker", "run", "--rm", "--ipc=host"]
    if not gpu:
        cmd += ["--cpus", "4", "--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += ["--label", "inkling.fixed_tail_chart.owner=" + root.name]
    cmd += ["-e", "OMP_NUM_THREADS=8", "-e", "PYTHONPATH=/code:/scorer_packages", "-e", "HF_HUB_OFFLINE=1"]
    if gpu:
        cmd += ["--gpus", gpu]
    mounts = [(str(root), "/run", False)]
    if config.get("aux_checkpoint"):
        mounts.append((str(root), "/result", False))
    for key, target in {
        "code": "/code",
        "native": "/native",
        "native_extra": "/native-extra",
        "index": "/index.json",
        "models": "/models",
        "checkpoint": "/ridge",
        "aux_checkpoint": "/auxiliary",
        "adapter": "/joint",
        "attention_adapter": "/local",
        "engine": "/engine.json",
        "kernel_cache": "/root/.cache/flashinfer",
        "scorer_packages": "/scorer_packages",
        "scorer_harness": "/scorer-harness",
    }.items():
        if config.get(key):
            mounts.append((config[key], target, key not in {"kernel_cache", "scorer_harness"}))
    for source, target, readonly in mounts:
        cmd += ["-v", str(source) + ":" + target + (":ro" if readonly else "")]
    return cmd + ["--entrypoint", "python3", IMAGE, *command]


def execute(config, root, label, command, gpu=None):
    if gpu and config.get("official_gpu_lease"):
        from scripts.inkling_official_dispatch import check_gpu_lease

        check_gpu_lease(config, root)
    with (root / (label + ".log")).open("a") as log:
        subprocess.run(docker(config, root, command, gpu), stdout=log, stderr=subprocess.STDOUT, check=True)


def native_rows(source, plan, options, scoring=None):
    from scripts.inkling_chart100_score import choice_rows
    from scripts.inkling_official_scoring import finish_harness_rows
    from scripts.inkling_score_candidate import export_records

    result = {}
    for label, folder in [("small", "native-mini"), ("big", "native-small")]:
        path = source / folder / ("choice" if options else "responses/" + label)
        records = {j["uid"]: read(path / (digest(j["uid"]) + ".json")) for j in plan["items"]}
        rows = choice_rows(plan, records, options, label) if options else export_records(plan, records, label)
        if scoring:
            rows = finish_harness_rows(plan, rows, scoring)
        if any(r["score_status"] != "scored" or r["status"] != "ok" for r in rows):
            raise ValueError("native panel has missing or unscored answers")
        result[label] = {r["uid"]: r for r in rows}
    return result


def prepare_internal(root):
    from kvt_vllm.inkling_pilot import check_plan, freeze_plan
    from scripts.inkling_chart100_run import heads
    from scripts.inkling_window_repair import window_plan

    config = read(root / "config.json")
    index = read(Path("/index.json"))
    requested = config["tasks"]
    pins = {p["task"]: p for p in index["plans"] if p["extra_tail"] == config["tail"]}
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(pins):
        raise ValueError("tasks must be an explicit unique subset of the frozen panel")
    sources = {}
    source_paths = list(Path("/native").glob("*/native-plan.json"))
    if config.get("native_extra"):
        source_paths += list(Path("/native-extra").glob("*/native-plan.json"))
    for path in sorted(source_paths):
        plan = read(path)
        sources.setdefault(plan["plan_sha256"], []).append(path.parent)
    tasks, all_jobs = {}, []
    for name in requested:
        pin = pins[name]
        candidates = sources[pin["parent_sha256"]]
        source = next((path for path in candidates if path.name == name), candidates[0])
        native = read(source / "native-plan.json")
        check_plan(native)
        plan = window_plan(native, window=config["tail"], fraction=0.5, per_eval=100)
        if plan["plan_sha256"] != pin["plan_sha256"] or len(plan["items"]) != pin["n"]:
            raise ValueError("reconstructed deterministic plan differs from registered input")
        target = root / "tasks" / name
        target.mkdir(parents=True)
        options = read(source / "options.json") if (source / "options.json").exists() else None
        save(target / "native-plan.json", native)
        save(target / "plan.json", plan)
        if options:
            save(target / "options.json", options)
        save(target / "native-answers.json", native_rows(source, native, options, config.get("scoring")))
        if not options:
            groups = []
            for start in range(0, len(native["items"]), 8):
                expected = [j["uid"] for j in native["items"][start : start + 8]]
                for arm, folder in (("small", "native-mini"), ("big", "native-small")):
                    intent = read(source / folder / "batch-intents" / f"{arm}-{start:03d}.json")
                    if intent["uids"] != expected or intent["plan_sha256"] != native["plan_sha256"]:
                        raise ValueError("native batch grouping differs from frozen plan order")
                groups.append(expected)
            save(target / "native-batches.json", groups)
        parts = []
        for number, jobs in enumerate(chunks(plan["items"], config["chunk_tokens"], 1 if options else 8)):
            rel = f"tasks/{name}/chunks/{number:03d}"
            chunk_root = root / rel
            part = freeze_plan({**{k: v for k, v in plan.items() if k != "plan_sha256"}, "items": jobs})
            save(chunk_root / "plan.json", part)
            # Previous chart runs contain native openings for both raw-choice
            # prompts and chat prompts. Verify the original IDs and all ranks.
            for job in jobs:
                openings = [p for p in source.glob("*/small") if (p / (job["head_artifact"] + ".rank0.json")).exists()]
                if not openings:
                    raise ValueError("missing original native opening for " + job["uid"])
                heads(dict(items=[job]), openings[0], chunk_root / "small")
            parts.append(rel)
            all_jobs.append(dict(directory=rel, n=len(jobs), prefix_tokens=sum(j["prefix_length"] for j in jobs)))
        tasks[name] = dict(n=len(plan["items"]), chunks=parts, plan_sha256=plan["plan_sha256"])
    pins = {str(p.relative_to(root)): sha(p) for p in root.rglob("*.json") if p.name != "prepared.json"}
    checkpoint_pins = {"checkpoint": sha(Path("/ridge/index.json"))}
    for field, path in [("adapter", "/joint"), ("attention_adapter", "/local"), ("aux_checkpoint", "/auxiliary")]:
        if config.get(field):
            checkpoint_pins[field] = sha(Path(path) / "index.json")
    code_pins = {
        str(p.relative_to("/code")): sha(p)
        for group in ("kvt", "kvt_vllm", "scripts")
        for p in (Path("/code") / group).rglob("*.py")
    }
    scorer_pins = {
        str(p.relative_to("/scorer_packages")): sha(p)
        for p in Path("/scorer_packages").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    composite_recipe = None
    if config.get("aux_checkpoint"):
        from kvt_vllm.inkling_official_recipe import recipe

        composite_recipe = recipe(
            Path("/ridge"),
            Path("/auxiliary"),
            capture_early=config.get("aux_early_states", False),
            document_tail=config["tail"],
            base_map_batch_rows=config["map_batch_rows"],
            attention=config.get("aux_attention", False),
        )
    save(
        root / "prepared.json",
        dict(
            tasks=tasks,
            chunks=all_jobs,
            files=pins,
            checkpoint_pins=checkpoint_pins,
            code_pins=code_pins,
            scorer_pins=scorer_pins,
            composite_recipe=composite_recipe,
        ),
    )


def preflight(root, config):
    prepared = read(root / "prepared.json")
    if config.get("mini_tp", 1) not in (1, 8) or config.get("map_dtype", "float32") not in ("float32", "bfloat16"):
        raise ValueError("unsupported official capture TP or mapper dtype")
    if type(config.get("map_batch_rows", 512)) is not int or config.get("map_batch_rows", 512) <= 0:
        raise ValueError("map_batch_rows must be a positive integer")
    for path, pin in prepared["files"].items():
        if sha(root / path) != pin:
            raise ValueError("frozen run input changed: " + path)
    for key, pin in prepared["checkpoint_pins"].items():
        if sha(Path(config[key]) / "index.json") != pin:
            raise ValueError("mapper checkpoint changed: " + key)
    for path, pin in prepared["code_pins"].items():
        if sha(Path(config["code"]) / path) != pin:
            raise ValueError("frozen runner/runtime changed: " + path)
    for path, pin in prepared.get("scorer_pins", {}).items():
        if sha(Path(config["scorer_packages"]) / path) != pin:
            raise ValueError("frozen scorer package changed: " + path)
    if config.get("aux_temporal"):
        raise ValueError("temporal auxiliary requires a separately pinned and parity-validated official recipe")
    if type(config.get("aux_attention", False)) is not bool or (
        config.get("aux_attention") and not config.get("aux_checkpoint")
    ):
        raise ValueError("attention correction requires an explicit auxiliary checkpoint")
    if config.get("aux_checkpoint"):
        from kvt_vllm.inkling_official_recipe import recipe

        if config.get("adapter") or config.get("attention_adapter"):
            raise ValueError("auxiliary must compose with a single folded base checkpoint")
        if (
            config.get("map_dtype") != "bfloat16"
            or config.get("map_batch_rows") not in (4096, 8192)
            or config.get("mini_tp") != 8
            or type(config.get("aux_early_states", False)) is not bool
        ):
            raise ValueError("auxiliary numerical/capture contract differs")
        actual = recipe(
            Path(config["checkpoint"]),
            Path(config["aux_checkpoint"]),
            capture_early=config.get("aux_early_states", False),
            document_tail=config["tail"],
            base_map_batch_rows=config["map_batch_rows"],
            attention=config.get("aux_attention", False),
        )
        if actual != prepared.get("composite_recipe"):
            raise ValueError("frozen composite checkpoint or policy changed")
    if config.get("attention_adapter") and not config.get("adapter"):
        raise ValueError("attention correction requires its joint base")
    # 128 KiB/token conservatively covers both global caches, donor embeddings,
    # fixed local/conv tails and serialization slack at the pinned geometry.
    estimates = [128 * 1024 * x["prefix_tokens"] + 512 * 1024**2 * x["n"] for x in prepared["chunks"]]
    peak = max(estimates)
    if peak > config["scratch_gib"] * 1024**3:
        raise ValueError("chunk estimate exceeds scratch budget; lower chunk_tokens")
    if shutil.disk_usage(root).free < peak + config["reserve_gib"] * 1024**3:
        raise ValueError("insufficient free disk for the next full-state chunk")
    return dict(
        questions=sum(t["n"] for t in prepared["tasks"].values()),
        tasks=len(prepared["tasks"]),
        chunks=len(estimates),
        estimated_peak_scratch_bytes=peak,
    )


def score_internal(root, relative):
    from kvt_vllm.inkling_pilot import recomputed_context_tokens
    from kvt_vllm.inkling_transfer import verify_ranks
    from scripts.inkling_chart100_score import check_loads, choice_rows, choice_suffix_lengths, output_flags
    from scripts.inkling_score_candidate import export_records

    folder = root / relative
    task = folder.parent.parent
    plan, mapping = read(folder / "plan.json"), read(folder / "mapping.json")
    options = read(task / "options.json") if (task / "options.json").exists() else None
    if mapping["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("foreign full-state mapping")
    composition = read(root / "prepared.json").get("composite_recipe")
    if composition and mapping.get("recipe") != composition:
        raise ValueError("scored mapping uses a different composite recipe")
    location = folder / ("choice" if options else "responses/mapped")
    records = {j["uid"]: read(location / (digest(j["uid"]) + ".json")) for j in plan["items"]}
    originals = {j["uid"]: j["boundary"] for j in read(task / "native-plan.json")["items"]}
    for j in plan["items"]:
        n, ids = j["prefix_length"], j["boundary"]["input_ids"]
        entry, record = mapping["items"][j["uid"]], records[j["uid"]]
        if composition:
            from kvt_vllm.inkling_official_auxiliary import check_capture
            from kvt_vllm.inkling_official_recipe import check_attention_receipt

            if (
                entry.get("recipe") != composition
                or entry["translation"].get("recipe_digest") != composition["recipe_digest"]
            ):
                raise ValueError("mapped answer recipe differs")
            check_attention_receipt(composition, entry["translation"]["auxiliary"], n)
            check_capture(
                entry["auxiliary_capture"],
                j,
                composition["auxiliary_anchor_visit"],
                composition["auxiliary_capture_early"],
            )
        if entry["translation"]["mapper_sha256"] != mapping["mapper_digest"]:
            raise ValueError("mapper identity differs")
        refs = verify_ranks(
            folder / "small", entry["artifact"], entry["translation"]["target_identity"], n, digest(ids[:n]), 8
        )
        if refs != entry["rank_receipts"]:
            raise ValueError("physical translated cache differs from recorded cache")
        recomputed_context_tokens(j["boundary"], originals[j["uid"]], mapping_entry=entry)
        if options:
            if record["mapper_sha256"] != mapping["mapper_digest"]:
                raise ValueError("choice evaluated a different mapper")
            lengths = choice_suffix_lengths(options[j["uid"]], record["choices"])
            for extra, choice in zip(lengths, record["choices"], strict=True):
                if choice.get("score_path") == "teacher_forced":
                    for i, token in enumerate(choice["tokens"]):
                        check_loads(token["load_receipts"], refs, n, len(ids) + i - n)
                else:
                    check_loads(choice["load_receipts"], refs, n, len(ids) + extra - n)
        else:
            if record["mapping_receipt"] != entry:
                raise ValueError("generated answer used a different mapping")
            native_group = next(group for group in read(task / "native-batches.json") if j["uid"] in group)
            if record.get("native_batch_uids") != native_group:
                raise ValueError("generated answer changed frozen native batch membership")
            if not record.get("batching_exception") and record["batch_uids"] != native_group:
                raise ValueError("generated answer changed native batch without an explicit collision")
            check_loads(record["load_receipts"], refs, n, len(ids) - n)
    mapped = choice_rows(plan, records, options, "mapped") if options else export_records(plan, records, "mapped")
    scoring = read(root / "config.json").get("scoring", {})
    if scoring:
        from scripts.inkling_official_scoring import finish_harness_rows

        mapped = finish_harness_rows(plan, mapped, scoring)
    native = read(task / "native-answers.json")
    paired = []
    for row in mapped:
        uid = row["uid"]
        answers = {arm: native[arm][uid] for arm in ("small", "big")}
        answers["mapped"] = row
        if any(a["status"] != "ok" or a["score_status"] != "scored" for a in answers.values()):
            raise ValueError("missing or unscored answer")
        flags = output_flags(answers)
        for arm in ("small", "big"):
            a, b = row["score"], answers[arm]["score"]
            if a != b:
                flags.append("mapped_" + ("improves_" if a > b else "hurts_") + arm)
            if b == 1 and a < 1:
                flags.append("mapped_lost_" + arm + "_full_credit")
        paired.append(
            dict(
                uid=uid,
                benchmark=row["benchmark"],
                doc=row["doc"],
                question=row["question"],
                gold=row["gold"],
                answers=answers,
                flags=flags,
            )
        )
    out = folder / "scored"
    out.mkdir(exist_ok=True)
    for name, rows in [("questions-and-answers", paired), ("interesting", [r for r in paired if r["flags"]])]:
        (out / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    save(
        out / "complete.json",
        dict(
            n=len(paired),
            mapper_digest=mapping["mapper_digest"],
            plan_sha256=plan["plan_sha256"],
            qa_sha256=sha(out / "questions-and-answers.jsonl"),
        ),
    )


def run(root, config):
    preflight(root, config)
    prepared = read(root / "prepared.json")
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in prepared["chunks"]:
            relative = entry["directory"]
            folder = root / relative
            if (folder / "backed-up.json").exists():
                receipt = read(folder / "backed-up.json")
                if receipt["qa_sha256"] != sha(folder / "scored/questions-and-answers.jsonl"):
                    raise ValueError("completed answers changed")
                continue
            preflight(root, config)
            plan = read(folder / "plan.json")
            stem = "/run/" + relative
            args = ["--plan", stem + "/plan.json", "--directory", stem]
            revisions = plan["quality"]["config"]["arms"]
            for phase in (("auxiliary",) if config.get("aux_checkpoint") else ()) + (
                "capture",
                "map",
                "generate",
                "score",
            ):
                done = folder / (phase + ".done.json")
                if done.exists():
                    continue
                save(root / "status.json", dict(stage=phase, chunk=relative, time=time.time()))
                if phase == "auxiliary":
                    command = [
                        "-m",
                        "kvt_vllm.inkling_official_auxiliary",
                        "capture",
                        *args,
                        "--aux-checkpoint",
                        "/auxiliary",
                        "--model",
                        "/models/Small",
                        "--revision",
                        revisions["big"]["revision"],
                        "--tp",
                        "8",
                        "--batch-tokens",
                        str(config.get("target_batch_tokens", 1024)),
                        "--engine-config",
                        "/engine.json",
                    ]
                    if config.get("aux_early_states"):
                        command += ["--aux-early-states"]
                    gpu = "all"
                elif phase == "capture":
                    command = [
                        "-m",
                        "kvt_vllm.inkling_pilot",
                        "capture",
                        *args,
                        "--role",
                        "mini",
                        "--tp",
                        str(config.get("mini_tp", 1)),
                        "--batch-tokens",
                        str(config.get("mini_batch_tokens", 1024)),
                        "--model",
                        "/models/Mini",
                        "--revision",
                        revisions["small"]["revision"],
                        "--engine-config",
                        "/engine.json",
                    ]
                    gpu = "all" if config.get("mini_tp", 1) == 8 else "device=" + str(config.get("mini_gpu", 0))
                elif phase == "map":
                    command = [
                        "-m",
                        "kvt_vllm.inkling_pilot",
                        "map",
                        *args,
                        "--checkpoint",
                        "/ridge",
                        "--device",
                        "cuda:0",
                        "--resident",
                        "--map-dtype",
                        config.get("map_dtype", "float32"),
                        "--batch-rows",
                        str(config.get("map_batch_rows", 512)),
                    ]
                    if config.get("aux_checkpoint"):
                        command = [
                            "-m",
                            "kvt_vllm.inkling_official_auxiliary",
                            "map",
                            *args,
                            "--checkpoint",
                            "/ridge",
                            "--aux-checkpoint",
                            "/auxiliary",
                            "--device",
                            "cuda:0",
                            "--map-dtype",
                            config["map_dtype"],
                            "--batch-rows",
                            str(config["map_batch_rows"]),
                            "--document-tail",
                            str(config["tail"]),
                        ]
                        if config.get("aux_early_states"):
                            command += ["--aux-early-states"]
                        if config.get("aux_attention"):
                            command += ["--aux-attention"]
                    if config.get("adapter"):
                        command += ["--adapter", "/joint"]
                    if config.get("attention_adapter"):
                        command += ["--attention-adapter", "/local"]
                    gpu = "device=" + str(config.get("mini_gpu", 0))
                elif phase == "generate":
                    options = folder.parent.parent / "options.json"
                    common = [
                        "--model",
                        "/models/Small",
                        "--revision",
                        revisions["big"]["revision"],
                        "--tp",
                        "8",
                        "--engine-config",
                        "/engine.json",
                        "--gpu-memory-utilization",
                        ".96",
                        "--batch-tokens",
                        str(config.get("target_batch_tokens", 1024)),
                    ]
                    if options.exists():
                        command = [
                            "-m",
                            "kvt_vllm.inkling_chart100_choice",
                            "--plan",
                            stem + "/plan.json",
                            "--options",
                            "/run/" + str(options.relative_to(root)),
                            "--mapping",
                            stem + "/mapping.json",
                            "--engine-root",
                            stem + "/small",
                            "--output",
                            stem + "/choice",
                            "--role",
                            "small",
                            "--quality-batch",
                            "1",
                            *common,
                        ]
                    else:
                        native_plan = read(folder.parent.parent / "native-plan.json")
                        maximum = max(
                            len(j["boundary"]["input_ids"]) + j["generation"]["max_tokens"]
                            for j in native_plan["items"]
                        )
                        command = [
                            "-m",
                            "kvt_vllm.inkling_replay_batch",
                            *args,
                            "--arms",
                            "mapped",
                            "--quality-batch",
                            "8",
                            "--preserve-batches",
                            "--max-model-len",
                            str(maximum),
                            *common,
                        ]
                    gpu = "all"
                else:
                    command = [
                        "-m",
                        "scripts.inkling_fixed_tail_chart",
                        "internal-score",
                        "--root",
                        "/run",
                        "--chunk",
                        relative,
                    ]
                    gpu = None
                execute(config, root, relative.replace("/", "-") + "-" + phase, command, gpu)
                if gpu:
                    subprocess.run(
                        ["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(folder)], check=True
                    )
                save(done, dict(command=command, config_sha256=sha(root / "config.json")))
            remote = config["remote"].rstrip("/") + "/" + relative
            filters = ["--exclude", "**/*.pt"]
            for action in ("copy", "check"):
                subprocess.run(
                    [
                        config.get("rclone", "rclone"),
                        action,
                        str(folder),
                        remote,
                        *filters,
                        *(["--download", "--one-way"] if action == "check" else []),
                    ],
                    check=True,
                )
            save(
                folder / "backed-up.json",
                dict(remote=remote, qa_sha256=sha(folder / "scored/questions-and-answers.jsonl")),
            )
            # These are disposable captures created under this run's pinned chunk.
            for role in ("mini", "small"):
                for path in (folder / role).glob("*.pt"):
                    if not path.name.startswith("head-"):
                        path.unlink()
            if config.get("aux_checkpoint"):
                for path in (folder / "aux/shards").rglob("*.pt"):
                    path.unlink()
            task = folder.parent.parent
            parts = prepared["tasks"][task.name]["chunks"]
            if all((root / p / "backed-up.json").exists() for p in parts):
                summarize_task(root, task, parts)
        # Preserve the shared native answers, selected policy and source pins.
        for task_name, task in prepared["tasks"].items():
            if not (root / "tasks" / task_name / "scored/summary.json").exists():
                summarize_task(root, root / "tasks" / task_name, task["chunks"])
        save(
            root / "status.json",
            dict(stage="complete", questions=sum(x["n"] for x in prepared["tasks"].values()), time=time.time()),
        )
        for action in ("copy", "check"):
            subprocess.run(
                [
                    config.get("rclone", "rclone"),
                    action,
                    str(root),
                    config["remote"],
                    "--exclude",
                    "**/*.pt",
                    "--exclude",
                    "*.log",
                    "--exclude",
                    "run.lock",
                    *(["--download", "--one-way"] if action == "check" else []),
                ],
                check=True,
            )

        save(
            root / "archive-verified.json",
            dict(
                complete=True,
                remote=config["remote"],
                config_sha256=sha(root / "config.json"),
                prepared_sha256=sha(root / "prepared.json"),
            ),
        )
        subprocess.run(
            [
                config.get("rclone", "rclone"),
                "copyto",
                str(root / "archive-verified.json"),
                config["remote"].rstrip("/") + "/archive-verified.json",
            ],
            check=True,
        )


def summarize_task(root, task, parts):
    from scripts.inkling_paired_quality import summarize

    rows = [
        json.loads(line)
        for part in parts
        for line in (root / part / "scored/questions-and-answers.jsonl").read_text().splitlines()
    ]
    native = read(task / "native-plan.json")
    if {r["uid"] for r in rows} != {j["uid"] for j in native["items"]} or len(rows) != len(native["items"]):
        raise ValueError("task has missing or repeated questions")
    manifest = dict(items=[dict(uid=r["uid"], doc=r["doc"], eval_id=r["benchmark"]) for r in rows])
    metric = summarize(manifest, [dict(a, arm=arm) for r in rows for arm, a in r["answers"].items()])
    save(
        task / "scored/summary.json",
        dict(
            complete=True,
            n=len(rows),
            metrics=metric,
            mean_score={arm: mean(r["answers"][arm]["score"] for r in rows) for arm in ("small", "big", "mapped")},
        ),
    )
    for name, selected in [("questions-and-answers", rows), ("interesting", [r for r in rows if r["flags"]])]:
        (task / "scored" / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in selected))


def finalize(roots, output):
    from scripts.inkling_paired_quality import summarize

    groups, seen, rows = {}, set(), []
    first = read(roots[0] / "prepared.json")
    first_config = read(roots[0] / "config.json")
    for root in roots:
        prepared = read(root / "prepared.json")
        config = read(root / "config.json")
        if (
            prepared["checkpoint_pins"] != first["checkpoint_pins"]
            or prepared["code_pins"] != first["code_pins"]
            or config["tail"] != first_config["tail"]
        ):
            raise ValueError("final shards must use the same mapper, tail and runtime")
        for chunk in prepared["chunks"]:
            folder = root / chunk["directory"]
            receipt = read(folder / "backed-up.json")
            path = folder / "scored/questions-and-answers.jsonl"
            if sha(path) != receipt["qa_sha256"]:
                raise ValueError("final QA archive differs from verified chunk")
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["uid"] in seen or set(row["answers"]) != {"small", "big", "mapped"}:
                    raise ValueError("repeated question or missing arm")
                seen.add(row["uid"])
                row["source_benchmark"] = row["benchmark"]
                row["benchmark"] = "bamboo@off" if row["benchmark"] == "bamboo4k@off" else row["benchmark"]
                groups.setdefault(row["benchmark"], []).append(row)
                rows.append(row)
    if len(groups) != 11 or len(rows) != 1100 or any(len(group) != 100 for group in groups.values()):
        raise ValueError("final panel requires exactly 11 benchmarks with 100 questions each")
    summaries = {}
    for task, group in groups.items():
        manifest = dict(items=[dict(uid=r["uid"], doc=r["doc"], eval_id=task) for r in group])
        metric = summarize(manifest, [dict(a, arm=arm) for r in group for arm, a in r["answers"].items()])
        summaries[task] = dict(
            n=100,
            metrics=metric,
            mean_score={arm: mean(r["answers"][arm]["score"] for r in group) for arm in ("small", "big", "mapped")},
        )
    output.mkdir(parents=True, exist_ok=True)
    save(output / "summary.json", dict(complete=True, questions=1100, answers=3300, benchmarks=summaries))
    for name, selected in [("questions-and-answers", rows), ("interesting", [r for r in rows if r["flags"]])]:
        (output / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in selected))


def supervise(root):
    """Wait for earlier work, acquire its GPU lease, then archive and merge shards."""
    config = read(root / "config.json")
    save(root / "supervisor-pid.json", dict(pid=os.getpid()))
    predecessor = config.get("predecessor")
    if predecessor:
        save(root / "status.json", dict(stage="waiting_for_predecessor", predecessor=predecessor))
        while read(Path(predecessor)).get("stage") not in ("complete", "error", "failed"):
            time.sleep(15)
    with Path(config["gpu_lock"]).open("a") as lease:
        save(root / "status.json", dict(stage="waiting_for_gpu_lease"))
        while True:
            fcntl.flock(lease, fcntl.LOCK_EX)
            if not subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
            ).strip():
                break
            fcntl.flock(lease, fcntl.LOCK_UN)
            time.sleep(15)
        run(root, config)
    if not config.get("peer_remote"):
        return
    rclone = config.get("rclone", "rclone")
    peer = root.parent / "peer-shard"
    peer.mkdir(exist_ok=True)
    while subprocess.run(
        [
            rclone,
            "copyto",
            config["peer_remote"].rstrip("/") + "/archive-verified.json",
            str(peer / "archive-verified.json"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode:
        save(root / "merge-status.json", dict(stage="waiting_for_peer_archive", time=time.time()))
        time.sleep(60)
    for action in ("copy", "check"):
        subprocess.run(
            [
                rclone,
                action,
                config["peer_remote"],
                str(peer),
                *(["--download", "--one-way"] if action == "check" else []),
            ],
            check=True,
        )
    output = root.parent / "final"
    finalize([root, peer], output)
    for action in ("copy", "check"):
        subprocess.run(
            [
                rclone,
                action,
                str(output),
                config["final_remote"],
                *(["--download", "--one-way"] if action == "check" else []),
            ],
            check=True,
        )
    save(
        root / "merge-status.json",
        dict(
            stage="complete",
            questions=1100,
            answers=3300,
            final_remote=config["final_remote"],
            summary_sha256=sha(output / "summary.json"),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["prepare", "preflight", "run", "supervise", "internal-prepare", "internal-score", "finalize"]
    )
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--chunk")
    p.add_argument("--other-root", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        config = read(a.config)
        if config["tail"] not in (0, 64, 1024) or any(
            type(config[k]) is not int or config[k] <= 0 for k in ("chunk_tokens", "scratch_gib", "reserve_gib")
        ):
            raise ValueError("choose a registered tail and positive disk/token budgets")
        for key in ("code", "native", "index", "models", "checkpoint", "engine"):
            if not Path(config[key]).exists():
                raise FileNotFoundError(config[key])
        for key in ("index", "engine"):
            if not Path(config[key]).is_file():
                raise ValueError(key + " must reference a file")
        for key in ("adapter", "attention_adapter", "aux_checkpoint"):
            if config.get(key) and not (Path(config[key]) / "index.json").is_file():
                raise FileNotFoundError(config[key])
        a.root.mkdir(parents=True, exist_ok=False)
        save(a.root / "config.json", config)
        execute(
            config, a.root, "prepare", ["-m", "scripts.inkling_fixed_tail_chart", "internal-prepare", "--root", "/run"]
        )
    elif a.mode == "internal-prepare":
        prepare_internal(a.root)
    elif a.mode == "internal-score":
        score_internal(a.root, a.chunk)
    elif a.mode == "finalize":
        finalize([a.root, *a.other_root], a.output)
    elif a.mode == "supervise":
        try:
            supervise(a.root)
        except BaseException as exc:
            save(a.root / "status.json", dict(stage="failed", error=repr(exc), time=time.time()))
            raise
    elif a.mode == "preflight":
        print(json.dumps(preflight(a.root, read(a.root / "config.json")), indent=2))
    else:
        run(a.root, read(a.root / "config.json"))


if __name__ == "__main__":
    main()
