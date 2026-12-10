"""Run a leased, hard-bounded teacher capture window; never stop unrelated jobs."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
OWNER = "inkling.realtext.owner=20261210-v3"
DOCKER = ["sudo", "-n", "docker"]


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def stop_owned(owner=OWNER):
    ids = subprocess.check_output([*DOCKER, "ps", "-q", "--filter", "label=" + owner], text=True).split()
    if ids:
        subprocess.run([*DOCKER, "stop", "-t", "10", *ids], check=False, timeout=30)


def processes():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"], text=True
    ).strip()


def guard(root, deadline, owner=OWNER):
    while time.time() < deadline and not (root / "gpu-released.json").exists():
        time.sleep(min(1, max(0, deadline - time.time())))
    if not (root / "gpu-released.json").exists():
        write(root / "deadline-hit.json", dict(deadline=deadline, observed=time.time()))
        stop_owned(owner)


def ready(port, deadline, root, role):
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as response:
                metadata = json.load(response)
            assert metadata["role"] == role
            write(root / f"{role}-ready.json", metadata)
            return
        except (OSError, ValueError):
            time.sleep(1)
    raise TimeoutError(f"{role} startup exceeded lease budget")


def run(a):
    root = a.root.resolve()
    data = (a.data_root or root).resolve()
    assert (root / "LEASE_GRANTED").exists(), "explicit host handoff marker required"
    assert not processes(), "another GPU workload is still running"
    pins = json.loads((root / "runtime-manifest.json").read_text())
    for rel, sha in pins["files"].items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == sha, rel
    stamp = str(int(time.time()))
    dev_plan = data / "tail1024-plan.json"
    combined = dev_plan.exists()
    owner = a.owner
    hidden = combined and (data / "hidden5-request.json").exists()
    started = time.time()
    deadline = min(started + (1200 if combined else 900), a.until or float("inf"))
    if deadline - started < 150:
        raise RuntimeError("insufficient lease for teacher startup")
    (root / "gpu-released.json").unlink(missing_ok=True)
    store = "/dev/shm/" + data.name
    common = [
        *DOCKER,
        "run",
        "--ipc=host",
        "--uts=host",
        "--network=host",
        "--label",
        owner,
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "OMP_NUM_THREADS=4",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        f"INKLING_DONOR_VISITS={48 if combined else 12}",
        "-v",
        f"{root / 'code'}:/work:ro",
        "-v",
        f"{data}:/result",
        "-v",
        f"{root}:{root}",
        "-v",
        f"{a.models}:/models:ro",
        "-v",
        f"{a.cache}:/root/.cache",
        "-w",
        "/work",
        "--gpus",
        "all",
    ]
    if data != root:
        common += ["-v", f"{data}:{data}"]
    watchdog = subprocess.Popen(
        [sys.executable, __file__, "--root", str(root), "--guard", str(deadline), "--owner", owner],
        start_new_session=True,
    )
    write(root / "window.json", dict(started=started, deadline=deadline, guard_pid=watchdog.pid, image=IMAGE))
    names, outcome = [], dict(status="starting")
    try:
        for role, module, revision, chunk, kv, util, port in [
            (
                "small",
                ("inkling_hidden5_service" if hidden else "inkling_small_aux_service")
                if combined
                else "inkling_teacher_probe",
                "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
                2048,
                4831838208,
                0.77,
                a.small_port,
            ),
            (
                "mini",
                "inkling_depth_transfer",
                "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
                8192,
                7516192768,
                0.13,
                a.mini_port,
            ),
        ]:
            name = f"inkling-realtext-{role}-{stamp}"
            names.append(name)
            cmd = [
                *common,
                "-d",
                "--name",
                name,
                "--entrypoint",
                "python3",
                IMAGE,
                "-m",
                "kvt_vllm." + module,
                "serve",
                "--role",
                role,
                "--tp",
                "8",
                "--model",
                "/models/" + role.title(),
                "--revision",
                revision,
                "--max-model-len",
                "65537",
                "--kv-bytes",
                str(kv),
                "--gpu-memory-utilization",
                str(util),
                "--batch-tokens",
                str(chunk),
                "--port",
                str(port),
                "--directory",
                store,
            ]
            write(root / (role + "-command.json"), cmd)
            subprocess.run(cmd, check=True, timeout=30)
            hidden_failure = None
            try:
                ready(port, min(deadline - 90, time.time() + (180 if role == "small" and hidden else 300)), root, role)
            except TimeoutError as error:
                if role != "small" or not hidden:
                    raise
                hidden_failure = str(error)
            if role == "small" and hidden:
                probe_name = f"inkling-reading-hidden-gate-{stamp}"
                names.append(probe_name)
                probe = [
                    *common,
                    "--name",
                    probe_name,
                    "--entrypoint",
                    "python3",
                    IMAGE,
                    "-m",
                    "scripts.inkling_hidden5_gate",
                    "--small-port",
                    str(port),
                    "--directory",
                    store,
                    "--plan",
                    "/result/inputs/capture-plan.json",
                    "--output",
                    str(root / "hidden5-gate.json"),
                ]
                if hidden_failure is None:
                    try:
                        with (root / "hidden5-gate.log").open("w") as logfile:
                            test = subprocess.run(probe, stdout=logfile, stderr=subprocess.STDOUT, timeout=90)
                        if test.returncode:
                            hidden_failure = f"gate exit {test.returncode}"
                    except subprocess.TimeoutExpired:
                        hidden_failure = "gate exceeded 90s"
                        subprocess.run([*DOCKER, "stop", "-t", "2", probe_name], check=False, timeout=15)
                if hidden_failure:
                    hidden = False
                    write(root / "hidden5-disabled.json", dict(reason=hidden_failure, observed=time.time()))
                    subprocess.run([*DOCKER, "stop", "-t", "4", name], check=True, timeout=20)
                    fallback = cmd.copy()
                    new_name = name + "-base"
                    names.append(new_name)
                    fallback[fallback.index(name)] = new_name
                    fallback[fallback.index("kvt_vllm.inkling_hidden5_service")] = "kvt_vllm.inkling_small_aux_service"
                    write(root / "small-fallback-command.json", fallback)
                    subprocess.run(fallback, check=True, timeout=30)
                    ready(port, min(deadline - 90, time.time() + 300), root, role)
        previous_export = data / "dev12-exports" / "summary.json"
        reuse_export = False
        if combined and previous_export.is_file():
            prev = json.loads(previous_export.read_text())
            plan = json.loads(dev_plan.read_text())
            reuse_export = (
                prev.get("complete")
                and prev.get("source_visit_limit") == 48
                and prev.get("plan_sha256") == plan["plan_sha256"]
                and [r["uid"] for r in prev["records"]] == [j["uid"] for j in plan["items"]]
            )
        if combined and not reuse_export:
            name = f"inkling-reading-dev-export-{stamp}"
            names.append(name)
            cmd = [
                *common,
                "--name",
                name,
                "--entrypoint",
                "python3",
                IMAGE,
                "-m",
                "scripts.inkling_aux_dev_exports",
                "--plan",
                "/result/tail1024-plan.json",
                "--fresh-aux",
                "--source-visits",
                "48",
                "--directory",
                store,
                "--output",
                str(data / "dev12-exports"),
                "--mini-port",
                str(a.mini_port),
                "--small-port",
                str(a.small_port),
            ]
            if hidden:
                cmd.append("--capture-hidden")
            if a.periodic_aux:
                cmd.append("--periodic-aux")
            write(root / "dev-export-command.json", cmd)
            with (root / "dev-export.log").open("a") as log:
                subprocess.run(
                    cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=max(1, deadline - time.time() - 60)
                )
        name = f"inkling-realtext-collector-{stamp}"
        names.append(name)
        cmd = [
            *common,
            "--name",
            name,
            "--entrypoint",
            "python3",
            IMAGE,
            "-m",
            "kvt_vllm.inkling_realtext_collect",
            "--inputs",
            "/result/inputs",
            "--output",
            "/result/captures",
            "--directory",
            store,
            "--mini-port",
            str(a.mini_port),
            "--small-port",
            str(a.small_port),
            "--samples",
            "512",
            "--stop-at",
            str(deadline - 45),
            "--collection-depth",
            "48" if combined else "12",
        ]
        if hidden:
            cmd.append("--capture-hidden")
        if a.periodic_aux:
            cmd.append("--periodic-aux")
        if (root / "resume-contract.json").is_file():
            cmd.extend(["--resume-contract", str(root / "resume-contract.json")])
        if (data / "oracle4-plan.json").exists():
            cmd.extend(["--oracle-plan", "/result/oracle4-plan.json"])
        write(root / "capture-command.json", cmd)
        with (root / "capture.log").open("a") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            code = child.wait(timeout=max(1, deadline - time.time() - 20))
            outcome = dict(status="finished" if code == 0 else "failed", returncode=code)
    except BaseException as error:
        outcome = dict(status="failed", error=repr(error))
        raise
    finally:
        stop_owned(owner)
        for name in names:
            with (root / (name + ".log")).open("w") as log:
                subprocess.run([*DOCKER, "logs", name], stdout=log, stderr=subprocess.STDOUT, check=False, timeout=15)
        for _ in range(20):
            if not processes():
                break
            time.sleep(1)
        write(
            root / "gpu-released.json",
            dict(**outcome, started=started, ended=time.time(), remaining_gpu_processes=processes()),
        )
        watchdog.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, help="Continue an existing corpus with independent attempt metadata")
    p.add_argument("--models", type=Path, default=Path("/home/ubuntu/inkling-mini-day1/models"))
    p.add_argument("--cache", type=Path, default=Path("/home/ubuntu/inkling-mini-day1/kernel-cache"))
    p.add_argument("--mini-port", type=int, default=19640)
    p.add_argument("--small-port", type=int, default=19641)
    p.add_argument("--guard", type=float)
    p.add_argument("--periodic-aux", action="store_true")
    p.add_argument("--until", type=float, help="Explicit lease end as UTC epoch")
    p.add_argument("--owner", default=OWNER)
    args = p.parse_args()
    guard(args.root, args.guard, args.owner) if args.guard else run(args)
