"""Prepare and execute frozen generated-answer benchmark plans with physical KV receipts.

Native plans contain at most100 items each. Long contexts use the existing
repeated-phrase policy; short contexts use the existing quarter-prefix compact
policy. Every eligible item uses a translated cache, with passages-only control.
"""

import argparse
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from scripts.inkling_confirmation_run import IMAGE, read, save, sha


def subset(plan, jobs):
    from kvt_vllm.inkling_pilot import freeze_plan

    return freeze_plan({**{k: v for k, v in plan.items() if k != "plan_sha256"}, "items": jobs})


def heads(plan, opening, destination):
    from kvt_vllm.inkling_transfer import digest, verify_ranks

    destination.mkdir(parents=True, exist_ok=True)
    info = read(opening / "engine.json")
    shutil.copy2(opening / "engine.json", destination / "engine.json")
    for job in plan["items"]:
        n = job["boundary"]["native_head_tokens"]
        refs = verify_ranks(
            opening, job["head_artifact"], info["identity"], n, digest(job["boundary"]["input_ids"][:n]), 8
        )
        for r in refs:
            for ext in (".pt", ".json"):
                name = job["head_artifact"] + f".rank{r['rank']}" + ext
                dest = destination / name
                if not dest.exists():
                    shutil.copy2(opening / name, dest)
                assert sha(dest) == sha(opening / name)


def prepare(a):
    from tokenizers import Tokenizer

    from kvt_vllm import inkling_linked_anchors as selector
    from kvt_vllm import inkling_pilot as pilot
    from kvt_vllm.inkling_compact_memory import compact_job

    p = read(a.plan)
    pilot.check_plan(p)
    assert 0 < len(p["items"]) <= 100
    if a.output.exists():
        raise ValueError("use a fresh benchmark directory")
    a.output.mkdir(parents=True)
    save(a.output / "native-plan.json", p)
    if a.options:
        shutil.copy2(a.options, a.output / "options.json")
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    groups = {"long": [], "short": []}
    for j in p["items"]:
        length = j["boundary"]["mapped_context_tokens"]
        if length < 2:
            raise ValueError(f"no transferable context for {j['uid']}")
        groups["long" if length >= 1024 else "short"].append(j)
    counts = {}
    for group, jobs in groups.items():
        if not jobs:
            continue
        native = subset(p, jobs)
        save(a.output / (group + "-native.json"), native)
        mapped = [
            selector.select(j, tok)
            if group == "long"
            else compact_job(j, tok, slots=32, budget=3072, short_fraction=0.75)
            for j in jobs
        ]
        candidate = pilot.freeze_plan(
            dict(
                kind="quality",
                items=mapped,
                quality=p["quality"],
                source_plan_sha256=native["plan_sha256"],
                selective_policy=selector.POLICY if group == "long" else None,
                selector_sha256=sha(Path(selector.__file__)),
            )
        )
        save(a.output / group / "plan.json", candidate)
        if a.options:
            from kvt_vllm.inkling_evidence_replay import generation_job

            save(
                a.output / group / "control-plan.json",
                subset(candidate, [generation_job(j, "evidence_only") for j in candidate["items"]]),
            )
        if a.opening:
            heads(candidate, a.opening, a.output / group / "small")
        counts[group] = len(jobs)
    save(
        a.output / "prepared.json",
        dict(
            n=len(p["items"]),
            groups=counts,
            source_sha256=sha(a.plan),
            plans={str(x.relative_to(a.output)): sha(x) for x in a.output.rglob("*plan.json")},
            short_recipe="leading quarter compressed; remaining75% replayed",
            long_recipe=selector.POLICY,
        ),
    )


def internal(a):
    from kvt_vllm import inkling_pilot as pilot
    from kvt_vllm.inkling_compact_memory import compact_map

    root = a.output
    plan = read(root / "plan.json")
    native = read(root.parent / ("short-native.json" if root.name == "short" else "long-native.json"))
    if a.action == "capture-short":
        a.role, a.revision, a.tp = "mini", native["quality"]["config"]["arms"]["small"]["revision"], 1
        a.batch_tokens, a.gpu_memory_utilization, a.max_model_len = 1024, 0.85, None
        a.model, a.engine_config = "/models/Mini", Path("/engine.json")
        pilot.capture_stage(a, native, root)
    elif a.action == "heads":
        a.role, a.revision, a.tp = "small", native["quality"]["config"]["arms"]["big"]["revision"], 8
        a.batch_tokens, a.gpu_memory_utilization, a.max_model_len = 1024, 0.96, None
        a.model, a.engine_config = "/models/Small", Path("/engine.json")
        pilot.capture_stage(a, plan, root)
    elif a.action == "map-short":
        compact_map(
            SimpleNamespace(
                directory=root,
                plan=root / "plan.json",
                checkpoint=Path("/checkpoint"),
                device="cpu",
                zero=False,
                sparse=False,
            )
        )
    else:
        from kvt_vllm.inkling_transfer import digest, load_rank, save_rank, verify_ranks

        scale = read(a.selection)
        target = root.parent / (root.name + "-scaled")
        if target.exists():
            raise ValueError("scaled output already exists")
        target.mkdir()
        save(target / "plan.json", plan)
        shutil.copytree(root / "small", target / "small")
        mapping = read(root / "mapping.json")
        for j in plan["items"]:
            entry = mapping["items"][j["uid"]]
            ident = entry["translation"]["target_identity"]
            n, h = j["prefix_length"], j["boundary"]["native_head_tokens"]
            tokenhash = digest(j["boundary"]["input_ids"][:n])
            refs = verify_ranks(root / "small", entry["artifact"], ident, n, tokenhash, 8)
            artifact = "mapped-" + digest([entry["artifact"], scale])
            translation = dict(entry["translation"], plato_scale=scale)
            receipt = []
            for ref in refs:
                snap = load_rank(root / "small", entry["artifact"], ref)
                for v in range(5, 48, 6):
                    k = snap["states"][v]["groups"]["cached_k"]
                    k[h:n].copy_((k[h:n].float() * scale[str(v)]["scale"]).bfloat16())
                snap.update(request_id=artifact, translation=translation)
                receipt.append(save_rank(target / "small", artifact, snap, ident, tokenhash))
            mapping["items"][j["uid"]] = dict(entry, artifact=artifact, translation=translation, rank_receipts=receipt)
        save(target / "mapping.json", mapping)


def run(a):
    c = read(a.config)
    root = a.output
    prepared = read(root / "prepared.json")
    for rel, pin in prepared["plans"].items():
        assert sha(root / rel) == pin
    p = read(root / "native-plan.json")
    cfg = p["quality"]["config"]

    def execute(label, args, gpu=None):
        done = root / (label + ".done.json")
        if done.exists():
            return
        cmd = [
            "sudo",
            "-n",
            "docker",
            "run",
            "--rm",
            "--ipc=host",
            "--cpus",
            "8",
            "-e",
            "OMP_NUM_THREADS=8",
            "-e",
            "PYTHONPATH=/code",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
        ]
        if gpu:
            cmd += ["--gpus", gpu]
        for host, target, ro in [
            (c["code"], "/code", True),
            (str(root), "/run", False),
            (c["models"], "/models", True),
            (c["checkpoint"], "/checkpoint", True),
            (c["engine"], "/engine.json", True),
            (c["kernel_cache"], "/root/.cache/flashinfer", False),
        ]:
            cmd += ["-v", host + ":" + target + (":ro" if ro else "")]
        if "kvt_vllm.inkling_chart100_choice" in args:
            args += [
                "--quality-batch",
                "8" if "--mapping" in args else "1",
                "--batch-tokens",
                "128",
                "--direct-letters",
            ]
            if "--gpu-memory-utilization" in args:
                args[args.index("--gpu-memory-utilization") + 1] = ".85"
            else:
                args += ["--gpu-memory-utilization", ".85"]
        cmd += ["--entrypoint", "python3", IMAGE, "-P", *args]
        save(root / "status.json", dict(phase=label, stage="running"))
        with (root / (label + ".log")).open("a") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        save(done, dict(complete=True, command=cmd))

    for label, arm, model, tp in [("native-mini", "small", "Mini", 1), ("native-small", "big", "Small", 8)]:
        if (root / "options.json").exists():
            execute(
                label,
                [
                    "-m",
                    "kvt_vllm.inkling_chart100_choice",
                    "--plan",
                    "/run/native-plan.json",
                    "--options",
                    "/run/options.json",
                    "--engine-root",
                    "/run/" + label + "/engine",
                    "--output",
                    "/run/" + label + "/choice",
                    "--model",
                    "/models/" + model,
                    "--revision",
                    cfg["arms"][arm]["revision"],
                    "--role",
                    "mini" if tp == 1 else "small",
                    "--tp",
                    str(tp),
                    "--engine-config",
                    "/engine.json",
                    "--gpu-memory-utilization",
                    ".85" if tp == 1 else ".96",
                ],
                "device=0" if tp == 1 else "all",
            )
            continue
        execute(
            label,
            [
                "-m",
                "kvt_vllm.inkling_native_batch",
                "--plan",
                "/run/native-plan.json",
                "--directory",
                "/run/" + label,
                "--arm",
                arm,
                "--model",
                "/models/" + model,
                "--revision",
                cfg["arms"][arm]["revision"],
                "--tp",
                str(tp),
                "--batch-size",
                "8",
                "--batch-tokens",
                "1024",
                "--gpu-memory-utilization",
                ".85" if tp == 1 else ".96",
                "--engine-config",
                "/engine.json",
            ],
            "device=0" if tp == 1 else "all",
        )
    rounds = []
    for group in prepared["groups"]:
        if not (root / group / "small" / "engine.json").exists():
            execute(
                "heads-" + group,
                ["-m", "scripts.inkling_chart100_run", "internal", "--action", "heads", "--output", "/run/" + group],
                "all",
            )
        if group == "long":
            module = "kvt_vllm.inkling_linked_anchor_development"
            execute(
                "donor-long",
                [
                    "-m",
                    module,
                    "capture",
                    "--directory",
                    "/run/long",
                    "--model",
                    "/models/Mini",
                    "--revision",
                    cfg["arms"]["small"]["revision"],
                    "--tp",
                    "1",
                    "--engine-config",
                    "/engine.json",
                ],
                "device=0",
            )
            execute("map-long", ["-m", module, "map", "--directory", "/run/long", "--checkpoint", "/checkpoint"])
        else:
            for phase in ["capture-short", "map-short"]:
                execute(
                    phase,
                    ["-m", "scripts.inkling_chart100_run", "internal", "--action", phase, "--output", "/run/short"],
                    "device=0" if phase == "capture-short" else None,
                )
        rounds.append(dict(directory="/run/" + group, arms=["mapped_replay", "evidence_only"], mapped_batch=8))
        if c.get("scaled"):
            shutil.copy2(c["selection"], root / "selection.json")
            execute(
                "scale-" + group,
                [
                    "-m",
                    "scripts.inkling_chart100_run",
                    "internal",
                    "--action",
                    "scale",
                    "--output",
                    "/run/" + group,
                    "--selection",
                    "/run/selection.json",
                ],
            )
            rounds.append(dict(directory="/run/" + group + "-scaled", arms=["mapped_replay"], mapped_batch=8))
    save(root / "round.json", rounds)
    if (root / "options.json").exists():
        for row in rounds:
            folder = Path(row["directory"]).name
            execute(
                "choice-" + folder,
                [
                    "-m",
                    "kvt_vllm.inkling_chart100_choice",
                    "--plan",
                    row["directory"] + "/plan.json",
                    "--options",
                    "/run/options.json",
                    "--engine-root",
                    row["directory"] + "/small",
                    "--mapping",
                    row["directory"] + "/mapping.json",
                    "--output",
                    row["directory"] + "/choice",
                    "--model",
                    "/models/Small",
                    "--revision",
                    cfg["arms"]["big"]["revision"],
                    "--role",
                    "small",
                    "--tp",
                    "8",
                    "--engine-config",
                    "/engine.json",
                ],
                "all",
            )
        for group in prepared["groups"]:
            execute(
                "choice-control-" + group,
                [
                    "-m",
                    "kvt_vllm.inkling_chart100_choice",
                    "--plan",
                    "/run/" + group + "/control-plan.json",
                    "--options",
                    "/run/options.json",
                    "--engine-root",
                    "/run/" + group + "/control-engine",
                    "--output",
                    "/run/" + group + "/choice-control",
                    "--model",
                    "/models/Small",
                    "--revision",
                    cfg["arms"]["big"]["revision"],
                    "--role",
                    "small",
                    "--tp",
                    "8",
                    "--engine-config",
                    "/engine.json",
                ],
                "all",
            )
        save(root / "status.json", dict(stage="generation_complete", n=prepared["n"], protocol="choice"))
        return
    execute(
        "answers",
        [
            "-m",
            "kvt_vllm.inkling_quality_round",
            "--round",
            "/run/round.json",
            "--cache",
            "/run/receiver-cache",
            "--model",
            "/models/Small",
            "--revision",
            cfg["arms"]["big"]["revision"],
            "--engine-config",
            "/engine.json",
        ],
        "all",
    )
    save(root / "status.json", dict(stage="generation_complete", n=prepared["n"], groups=prepared["groups"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "internal"])
    for n in ["plan", "tokenizer", "opening", "output", "config", "selection", "options"]:
        p.add_argument("--" + n, type=Path, required=n == "output")
    p.add_argument("--action", choices=["capture-short", "map-short", "scale", "heads"])
    a = p.parse_args()
    {"prepare": prepare, "run": run, "internal": internal}[a.mode](a)


if __name__ == "__main__":
    main()
