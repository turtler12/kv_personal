#!/usr/bin/env python3
"""Install the KV backup queue for the current macOS login."""

import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import requests  # noqa: F401  -- checked here before installing the worker

LABEL = "com.kvpersonal.completed-runs"
HOME = Path.home()
STATE = HOME / "Library/Application Support/KV Personal Backup"
BIN = STATE / "bin"
LOGS = HOME / "Library/Logs/KV Personal Backup"


def replace(path, data, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
        temp = Path(handle.name)
    temp.chmod(mode)
    temp.replace(path)


def main():
    if sys.platform != "darwin":
        sys.exit(
            "The scheduled login worker requires macOS. Use backup_run.py on Linux."
        )
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    BIN.mkdir(mode=0o700, exist_ok=True)
    LOGS.mkdir(mode=0o700, parents=True, exist_ok=True)
    here = Path(__file__).parent
    for script in (
        "backup_run.py",
        "backup_queue.py",
        "completed_runs.py",
        "remote_backup.py",
    ):
        replace(BIN / script, (here / script).read_bytes(), 0o700)
    wrapper = HOME / ".local/bin/kv-save"
    if wrapper.exists() and b"KV Personal Backup" not in wrapper.read_bytes():
        sys.exit(f"An existing executable already has this name: {wrapper}")
    import shlex

    command = (
        "exec " + shlex.join([sys.executable, str(BIN / "backup_queue.py")]) + ' "$@"'
    )
    replace(wrapper, ("#!/bin/sh\n" + command + "\n").encode(), 0o700)
    agents = HOME / "Library/LaunchAgents"
    plist = agents / (LABEL + ".plist")
    config = {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, str(BIN / "backup_queue.py"), "drain"],
        "EnvironmentVariables": {
            "PATH": os.pathsep.join(
                dict.fromkeys(
                    [
                        str(Path(shutil.which("git") or "/usr/bin/git").parent),
                        "/opt/homebrew/bin",
                        "/usr/local/bin",
                        "/usr/bin",
                        "/bin",
                    ]
                )
            )
        },
        "StartInterval": 900,
        "RunAtLoad": True,
        "StandardOutPath": str(LOGS / "queue.log"),
        "StandardErrorPath": str(LOGS / "errors.log"),
    }
    data = plistlib.dumps(config)
    domain = "gui/" + str(os.getuid())
    active = (
        subprocess.run(
            ["launchctl", "print", domain + "/" + LABEL],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if active and plist.is_file() and plist.read_bytes() != data:
        sys.exit(
            "An installed worker has a different configuration. Let active uploads finish before replacing it."
        )
    replace(plist, data, 0o600)
    if not active:
        subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
    print(
        f"Installed {wrapper}. The login worker retries queued jobs every 15 minutes."
    )


if __name__ == "__main__":
    main()
