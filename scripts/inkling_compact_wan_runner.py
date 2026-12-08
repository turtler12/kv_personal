"""Bounded dual-host timing owner; quality first, primary then donor lease.

The SSH key must be forced to this file's worker command and permit only the
loopback Mini port forward. Worker accepts start/status/stop of ONE fixed
configured container, never arbitrary shell commands or Docker arguments.
EOF, timeout and failures stop only owned container IDs before releasing locks.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import hashlib
import json
import os
import re
import select
import signal
import subprocess as sp
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, predecessor_running, ready, save


def receive(stream, timeout):
    if not select.select([stream], [], [], max(0, timeout))[0]:
        raise TimeoutError("bounded lease control timeout")
    line = stream.readline(65537)
    if not line or len(line) > 65536 or not line.endswith("\n"):
        raise ValueError("lease control ended or exceeded bound")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("lease control must be an object")
    return value


def send(stream, value):
    stream.write(json.dumps(value) + "\n")
    stream.flush()


def own_stop(cid, directory, role):
    if not re.fullmatch(r"[0-9a-f]{64}", cid):
        raise ValueError("invalid owned Docker ID")
    sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], capture_output=True, timeout=40)
    with (directory / (role + ".log")).open("w") as stream:
        sp.run(["sudo", "-n", "docker", "logs", cid], stdout=stream, stderr=sp.STDOUT, timeout=30)
    with (directory / (role + "-inspect.json")).open("w") as stream:
        sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=stream, stderr=sp.STDOUT, timeout=30)


def lease_worker(config_path):
    config = json.loads(config_path.read_text())
    request = receive(sys.stdin, 15)
    run_id = request.get("run_id", "")
    if request.get("action") != "lease" or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid lease request")
    if predecessor_running(config["wait_sessions"]) or not gpu_idle():
        send(sys.stdout, {"status": "busy", "reason": "donor quality or active GPUs"})
        return
    with Path(config["gpu_lock"]).open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            send(sys.stdout, {"status": "busy", "reason": "donor lease held"})
            return
        if predecessor_running(config["wait_sessions"]) or not gpu_idle():
            send(sys.stdout, {"status": "busy", "reason": "donor changed during lease acquisition"})
            return
        directory = Path(config["output"]) / run_id
        directory.mkdir(parents=True, exist_ok=False)
        save(directory / "lease.json", {"run_id": run_id, "pid": os.getpid(), "hostname": os.uname().nodename,
                                        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()})
        send(sys.stdout, {"status": "leased", "run_id": run_id, "hostname": os.uname().nodename})
        cid = None
        deadline = time.monotonic() + config.get("lease_seconds", 7200)
        try:
            while time.monotonic() < deadline:
                command = receive(sys.stdin, min(120, deadline - time.monotonic()))
                action = command.get("action")
                if action == "start":
                    if cid is not None or not gpu_idle() or predecessor_running(config["wait_sessions"]):
                        raise ValueError("donor changed or repeated start")
                    cid = sp.check_output(config["mini_command"], text=True, timeout=90).strip()
                    if not re.fullmatch(r"[0-9a-f]{64}", cid):
                        raise ValueError("Docker returned invalid ID")
                    save(directory / "mini-launch.json", {"command": config["mini_command"], "container_id": cid})
                    send(sys.stdout, {"status": "started", "container_id": cid})
                elif action == "status":
                    state = json.loads(sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True, timeout=20)) if cid else None
                    send(sys.stdout, {"status": "alive", "container": state})
                elif action == "finish":
                    if cid:
                        own_stop(cid, directory, "mini")
                    files = {name: (directory / name).stat().st_size for name in ("mini.log", "mini-inspect.json") if (directory / name).exists()}
                    send(sys.stdout, {"status": "stopped", "files": files})
                elif action == "log":
                    name, offset = command.get("name"), command.get("offset")
                    if name not in {"mini.log", "mini-inspect.json"} or type(offset) is not int or offset < 0:
                        raise ValueError("invalid owned log request")
                    with (directory / name).open("rb") as stream:
                        stream.seek(offset)
                        chunk = stream.read(16384)
                    send(sys.stdout, {"status": "log", "name": name, "offset": offset, "data": base64.b64encode(chunk).decode()})
                elif action == "stop":
                    break
                else:
                    raise ValueError("worker only permits fixed start/status/stop")
        finally:
            if cid:
                own_stop(cid, directory, "mini")
            save(directory / "released.json", {"owned_container": cid, "released_unix": time.time()})
        send(sys.stdout, {"status": "released", "run_id": run_id})


def tcp_counters(text, pid):
    """One dedicated SSH socket, actual Linux TCP payload counters."""
    lines = text.splitlines()
    matches = []
    for index, line in enumerate(lines):
        if re.search(r"\bpid=" + str(pid) + r"[,)]", line):
            detail = lines[index + 1] if index + 1 < len(lines) else ""
            counters = {name: int(value) for name, value in re.findall(r"\b(bytes_sent|bytes_received|bytes_retrans):(\d+)", detail)}
            if {"bytes_sent", "bytes_received"} <= counters.keys():
                matches.append(counters)
    if len(matches) != 1:
        raise ValueError("expected exactly one owned SSH TCP counter record")
    return {**matches[0], "pid": pid, "scope": "dedicated SSH connection encrypted TCP payload bytes; excludes TCP/IP/link headers"}


def observe_tcp(pid):
    return tcp_counters(sp.check_output(["ss", "-tinp"], text=True, timeout=10), pid)


def counter_server(pid, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path != "/counters":
                    raise ValueError("unknown counter route")
                value = observe_tcp(pid)
                self.send_response(200)
            except Exception as exc:
                value = {"error": repr(exc)}
                self.send_response(503)
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())
        def log_message(self, *_):
            pass
    server = HTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def remote_call(process, action, timeout=30):
    send(process.stdin, {"action": action})
    return receive(process.stdout, timeout)


def wait_remote_ready(config, process, deadline):
    while time.monotonic() < deadline:
        state = remote_call(process, "status")
        if state["container"] and not state["container"]["Running"]:
            raise RuntimeError("owned donor exited before readiness")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{config['mini_port']}/ready", timeout=3) as response:
                return json.load(response)
        except OSError:
            time.sleep(2)
    raise TimeoutError("donor readiness deadline")


def run_leased(config, process, root, run_id):
    directory = root / "profiles/32768"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "intent.json").exists():
        raise ValueError("32K attempt already reserved; never duplicate it")
    save(directory / "intent.json", {"run_id": run_id, "planned_ids": [f"realtext-{i}-32768" for i in range(3)],
                                    "arms": ["native-small", "compact-wide"], "max_output_tokens": 1})
    created, observer = [], None
    outcome = {"status": "error", "run_id": run_id, "started_unix": time.time()}
    deadline = time.monotonic() + config.get("profile_timeout_seconds", 5400)
    try:
        # Counter support is checked BEFORE any model/container start.
        observe_tcp(process.pid)
        observer = counter_server(process.pid, config["counter_port"])
        donor = remote_call(process, "start", 120)
        save(directory / "mini-launch.json", donor)
        small = sp.check_output(config["small_command"], text=True, timeout=90).strip()
        created.append(("small", small))
        save(directory / "small-launch.json", {"command": config["small_command"], "container_id": small})
        # Heartbeats keep the donor lease alive while both models initialize.
        small_deadline = min(deadline, time.monotonic() + 900)
        while time.monotonic() < small_deadline:
            remote_call(process, "status")
            try:
                metadata = ready(config["small_port"], small, time.monotonic() + 5)
                break
            except TimeoutError:
                pass
        else:
            raise TimeoutError("Small readiness deadline")
        save(directory / "small-ready.json", metadata)
        save(directory / "mini-ready.json", wait_remote_ready(config, process, min(deadline, time.monotonic() + 900)))
        measure = sp.check_output(config["measure_command"], text=True, timeout=90).strip()
        created.append(("measurement", measure))
        save(directory / "measurement-launch.json", {"command": config["measure_command"], "container_id": measure})
        last_ping = 0
        while time.monotonic() < deadline:
            # Operational SSH keepalives/status bytes are deliberately included
            # in the measured dedicated-connection counters.
            if time.monotonic() - last_ping > 60:
                remote_call(process, "status")
                last_ping = time.monotonic()
            state = json.loads(sp.check_output(["sudo", "-n", "docker", "inspect", measure, "--format", "{{json .State}}"], text=True, timeout=20))
            if not state["Running"]:
                if state["ExitCode"]:
                    raise RuntimeError(f"measurement exited {state['ExitCode']}")
                outcome.update(status="complete", summary=json.loads((directory / "measurements/summary.json").read_text()))
                break
            time.sleep(5)
        else:
            raise TimeoutError("bounded two-host profile timeout")
    except Exception as exc:
        outcome["error"] = repr(exc)
    finally:
        for role, cid in reversed(created):
            try:
                own_stop(cid, directory, role)
            except Exception as exc:
                outcome.setdefault("cleanup_errors", []).append({"role": role, "container_id": cid, "error": repr(exc)})
        try:
            finished = remote_call(process, "finish", 120)
            for name, size in finished.get("files", {}).items():
                if name not in {"mini.log", "mini-inspect.json"} or not 0 <= size <= 64 * 1024 * 1024:
                    raise ValueError("unexpected donor log extent")
                with (directory / ("donor-" + name)).open("wb") as output:
                    for offset in range(0, size, 16384):
                        send(process.stdin, {"action": "log", "name": name, "offset": offset})
                        reply = receive(process.stdout, 30)
                        data = base64.b64decode(reply["data"], validate=True)
                        if reply["name"] != name or reply["offset"] != offset or len(data) != min(16384, size - offset):
                            raise ValueError("donor log reply differs")
                        output.write(data)
        except Exception as exc:
            outcome["donor_cleanup_or_logs_error"] = repr(exc)
        if observer:
            observer.shutdown()
            observer.server_close()
        outcome["finished_unix"] = time.time()
        outcome["owned_local_container_ids"] = [cid for _, cid in created]
        save(directory / "outcome.json", outcome)


def control(config_path):
    initial = json.loads(config_path.read_text())
    root = Path(initial["root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as owned:
        fcntl.flock(owned, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "profiles/32768/intent.json").exists() and not (root / "profiles/32768/outcome.json").exists():
            save(root / "profiles/32768/outcome.json", {"status": "interrupted_previous_attempt", "repeated": False})
        while not (root / "profiles/32768/outcome.json").exists():
            config = json.loads(config_path.read_text())
            prerequisite = Path(config["single_host_outcome"])
            if not prerequisite.exists() or predecessor_running(config["wait_sessions"]):
                save(root / "status.json", {"stage": "waiting_for_single_host_and_quality", "pid": os.getpid()})
                time.sleep(30)
                continue
            evidence = json.loads(prerequisite.read_text())
            if evidence.get("summary", {}).get("arms", {}).get("compact-wide", {}).get("successful", 0) == 0:
                save(root / "status.json", {"stage": "blocked_single_host_not_verified", "pid": os.getpid()})
                return
            with Path(config["gpu_lock"]).open("a") as primary:
                try:
                    fcntl.flock(primary, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    save(root / "status.json", {"stage": "waiting_for_primary_lease", "pid": os.getpid()})
                    time.sleep(10)
                    continue
                if not gpu_idle() or predecessor_running(config["wait_sessions"]):
                    time.sleep(5)
                    continue
                run_id = uuid.uuid4().hex
                process = None
                try:
                    process = sp.Popen(config["ssh_command"], stdin=sp.PIPE, stdout=sp.PIPE,
                                       stderr=(root / "ssh.log").open("a"), text=True, bufsize=1)
                    send(process.stdin, {"action": "lease", "run_id": run_id})
                    reply = receive(process.stdout, 20)
                    if reply.get("status") != "leased":
                        save(root / "status.json", {"stage": "yielding_to_donor_quality_or_lease", "reply": reply, "pid": os.getpid()})
                    elif gpu_idle() and not predecessor_running(config["wait_sessions"]):
                        save(root / "status.json", {"stage": "running", "run_id": run_id, "pid": os.getpid(), "ssh_pid": process.pid})
                        run_leased(config, process, root, run_id)
                except Exception as exc:
                    save(root / "status.json", {"stage": "lease_or_transport_retry", "error": repr(exc), "pid": os.getpid()})
                finally:
                    if process:
                        try:
                            remote_call(process, "stop", 90)
                        except Exception:
                            pass
                        with contextlib.suppress(BrokenPipeError, OSError):
                            process.stdin.close()
                        try:
                            process.wait(timeout=120)
                        except sp.TimeoutExpired:
                            process.terminate()
                            process.wait(timeout=30)
            # Never reserve the primary while waiting for the donor.
            time.sleep(30)
        save(root / "status.json", {"stage": "complete", "pid": os.getpid()})


def main():
    def terminate(*_):
        raise SystemExit("owned runner received termination")
    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["worker", "control"])
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    lease_worker(args.config) if args.mode == "worker" else control(args.config)


if __name__ == "__main__":
    main()
