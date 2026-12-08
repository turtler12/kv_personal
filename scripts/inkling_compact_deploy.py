"""Authorized deployment bootstrap for separate compact timing assets.

Run on the authenticated workstation with --assets pointing at the prepared
hash manifest. Creates only named experiment directories, dedicated restricted
SSH credentials and owned tmux sessions. Never stops any model container or
unowned GPU job. Model launchers wait on quality, first-fast proof and leases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess as sp
import tempfile
from pathlib import Path

PRIMARY = "ubuntu@68.209.106.122"
DONOR = "ubuntu@209.20.157.40"


def remote(host, args, *, check=True):
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes", "--", host, shlex.join(args)]
    return sp.run(command, text=True, capture_output=True, check=check, timeout=180)


def upload(path, host, destination):
    sp.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes",
            str(path), host + ":" + destination], check=True, timeout=240)


def put_json(host, destination, value):
    with tempfile.TemporaryDirectory(prefix="inkling-deploy-json-") as temporary:
        path = Path(temporary) / "value.json"
        path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        upload(path, host, destination + ".next")
        remote(host, ["mv", destination + ".next", destination])


def install(assets, manifest, name):
    entry = manifest["installs"][name]
    host, root = entry["host"], entry["root"]
    receipt_path = root + "/installed.json"
    existing = remote(host, ["cat", receipt_path], check=False)
    if existing.returncode not in (0, 1):
        raise RuntimeError(existing.stderr.strip() or "cannot inspect deployment receipt")
    expected = {"bundle_sha256": manifest["files"][entry["bundle"]], "config_sha256": manifest["files"][entry["config"]]}
    if existing.returncode == 0:
        if json.loads(existing.stdout) != expected:
            raise ValueError("existing separate deployment pin differs: " + name)
        return
    remote(host, ["mkdir", "-p", root + "/code", root + "/profiles"])
    upload(assets / entry["bundle"], host, root + "/code.tar.gz")
    observed = remote(host, ["sha256sum", root + "/code.tar.gz"]).stdout.split()[0]
    if observed != expected["bundle_sha256"]:
        raise ValueError("uploaded code digest differs")
    remote(host, ["tar", "-xzf", root + "/code.tar.gz", "-C", root + "/code"])
    upload(assets / entry["config"], host, root + "/config.json")
    if remote(host, ["sha256sum", root + "/config.json"]).stdout.split()[0] != expected["config_sha256"]:
        raise ValueError("uploaded config digest differs")
    if entry.get("cli"):
        remote(host, ["sudo", "-n", "docker", "run", "--rm", "--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void",
                      "-v", root + "/code:/work:ro", "-e", "PYTHONPATH=/work", "-w", "/work",
                      "--entrypoint", "python3", manifest["image"], "-m", entry["cli"], "--help"])
    put_json(host, receipt_path, expected)


def start_tmux(host, name, command, *, replace_cpu_publisher=False):
    checked = remote(host, ["tmux", "has-session", "-t", name], check=False)
    if checked.returncode not in (0, 1):
        raise RuntimeError(checked.stderr.strip() or "cannot inspect tmux owner")
    exists = checked.returncode == 0
    if exists and replace_cpu_publisher:
        old = remote(host, ["tmux", "display-message", "-p", "-t", name, "#{pane_start_command}"]).stdout
        if "inkling_compact_timing_publish.py" not in old:
            raise ValueError("refusing to replace an unrecognized tmux owner")
        remote(host, ["tmux", "kill-session", "-t", name])
        exists = False
    if not exists:
        remote(host, ["tmux", "new-session", "-d", "-s", name, command])
    print(host, name, "detached")


def publisher(assets, manifest):
    for host, root, name, mode in [(PRIMARY, "/home/ubuntu/inkling-day2/compact-timing-publish", "compact-timing-export", "export"),
                                    (DONOR, "/home/ubuntu/inkling-mini-day1/compact-timing-publish", "compact-timing-publish", "publish")]:
        config_path = root + "/config.json"
        config = json.loads(remote(host, ["cat", config_path]).stdout)
        if mode == "export":
            config["runs"].update(manifest["publication_roots"])
        else:
            config.update(manifest["standalone_reference"])
            config.setdefault("scheduled_profiles", {}).update(manifest["scheduled_profiles"])
        put_json(host, config_path, config)
        upload(assets / "inkling_compact_timing_publish.py", host, root + "/inkling_compact_timing_publish.py.next")
        remote(host, ["mv", root + "/inkling_compact_timing_publish.py.next", root + "/inkling_compact_timing_publish.py"])
        command = shlex.join(["python3", root + "/inkling_compact_timing_publish.py", mode, "--config", config_path])
        command += " >> " + shlex.quote(root + "/supervisor.log") + " 2>&1"
        start_tmux(host, name, command, replace_cpu_publisher=True)


def provision_link(manifest):
    primary = manifest["installs"]["wan-primary"]["root"]
    donor = manifest["installs"]["wan-donor"]["root"]
    key = primary + "/lease-key"
    if remote(PRIMARY, ["test", "-f", key], check=False).returncode:
        remote(PRIMARY, ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "inkling-compact-wan-restricted", "-f", key])
    remote(PRIMARY, ["chmod", "600", key])
    public = remote(PRIMARY, ["cat", key + ".pub"]).stdout.strip()
    if not public.startswith("ssh-ed25519 "):
        raise ValueError("unexpected public key type")
    forced = shlex.join(["/usr/bin/env", "PYTHONPATH=" + donor + "/code", "/usr/bin/python3", "-m",
                         "scripts.inkling_compact_wan_runner", "worker", "--config", donor + "/config.json"])
    if '"' in forced or "\\" in forced:
        raise ValueError("unexpected forced-command quoting")
    line = ('restrict,port-forwarding,permitopen="127.0.0.1:18640",permitlisten="127.0.0.1:18640",command="' + forced + '" ' + public)
    append = """import pathlib,sys
p=pathlib.Path('/home/ubuntu/.ssh/authorized_keys')
s=p.read_text() if p.exists() else ''
line=sys.argv[1]
if line not in s.splitlines():
 with p.open('a') as f: f.write(('\\n' if s and not s.endswith('\\n') else '')+line+'\\n')
p.chmod(0o600)
"""
    remote(DONOR, ["python3", "-c", append, line])
    # Read through the already authenticated workstation connection, rather
    # than trusting an unauthenticated ssh-keyscan result.
    host_key = remote(DONOR, ["cat", "/etc/ssh/ssh_host_ed25519_key.pub"]).stdout.split()
    with tempfile.TemporaryDirectory(prefix="inkling-public-hostkey-") as temporary:
        path = Path(temporary) / "known-hosts"
        path.write_text("209.20.157.40 " + " ".join(host_key[:2]) + "\n")
        upload(path, PRIMARY, primary + "/donor-hostkey")
    print("Dedicated forced-command/loopback-forward key installed; private key stayed on primary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--scope", choices=["sweep", "wan", "all", "profile"], default="all")
    args = parser.parse_args()
    manifest = json.loads((args.assets / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if hashlib.sha256((args.assets / name).read_bytes()).hexdigest() != expected:
            raise ValueError("local deployment asset changed: " + name)
    if args.scope == "profile":
        install(args.assets, manifest, "profile")
        entry = manifest["installs"]["profile"]
        command = shlex.join(["python3", entry["root"] + "/code/scripts/inkling_compact_timing_runner.py", "--config", entry["root"] + "/config.json"])
        command += " >> " + shlex.quote(entry["root"] + "/supervisor.log") + " 2>&1"
        start_tmux(entry["host"], entry["session"], command)
    if args.scope in {"sweep", "all"}:
        install(args.assets, manifest, "sweep")
        entry = manifest["installs"]["sweep"]
        command = shlex.join(["python3", entry["root"] + "/code/scripts/inkling_compact_timing_runner.py", "--config", entry["root"] + "/config.json"])
        command += " >> " + shlex.quote(entry["root"] + "/supervisor.log") + " 2>&1"
        start_tmux(PRIMARY, "compact-full-depth-sweep", command)
    if args.scope in {"wan", "all"}:
        install(args.assets, manifest, "wan-primary")
        install(args.assets, manifest, "wan-donor")
        provision_link(manifest)
        root = manifest["installs"]["wan-primary"]["root"]
        command = shlex.join(["env", "PYTHONPATH=" + root + "/code", "python3", "-m", "scripts.inkling_compact_wan_runner", "control", "--config", root + "/config.json"])
        command += " >> " + shlex.quote(root + "/supervisor.log") + " 2>&1"
        start_tmux(PRIMARY, "compact-wan-profile", command)
    publisher(args.assets, manifest)
    print("Deployment complete. GPU work remains gated by quality sessions, first-fast proof, shared leases and actual idle checks.")


if __name__ == "__main__":
    main()
