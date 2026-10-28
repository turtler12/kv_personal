#!/usr/bin/env python3
"""Lead-VM board of every pipeline run: one ssh per run reads its ``runs/<p>/status.json`` (stdlib only).

  python3 scripts/board.py [--watch N] [--alerts] [--brief] [--html FILE]

~/.config/kvt/pods: ``<name> <ssh args...> [reserved=<owner>] [banned[=why]]`` per line (tags shown in the header);
~/.config/kvt/runs: ``<pod> <pipeline.toml> <hot root> [checkout dir]`` per line ('#' comments). Each run also shows
its hot root's lease (``_hot/LEASE``). ``--alerts`` prints only alert lines (with ``--watch``: only new ones).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import podguard  # noqa: E402, I001 - stdlib only (scripts/)
from kvt.pipeline import status as S  # noqa: E402 - stdlib only: kvt.paths + this module

CONF = Path.home() / ".config" / "kvt"
DURABLE = "/workspace/kvt"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2", "-o", "StrictHostKeyChecking=accept-new", "-o", "ControlMaster=auto",
            "-o", f"ControlPath={Path.home()}/.ssh/cm-%r@%h:%p", "-o", "ControlPersist=10m"]
# Runs on the pod (any python3): the lease (argv[1]), the first readable status file, pid liveness, the pod's clock.
REMOTE = """import json, os, sys, time
def alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except PermissionError:
        return True
    except (TypeError, ValueError, OSError):
        return False
try:
    lease = json.load(open(sys.argv[1])); lease["pid_ok"] = alive(lease.get("pid"))
except (OSError, ValueError, AttributeError):
    lease = None
for f in sys.argv[2:]:
    try:
        s = json.load(open(f))
    except (OSError, ValueError):
        continue
    print(json.dumps({"snap": s, "now": time.time(), "pid_ok": alive(s.get("runner_pid")), "where": f,
                      "lease": lease}))
    break
else:
    print(json.dumps({"error": "no status.json (no runner has written one)", "lease": lease, "now": time.time()}))
"""


def table_file(name: str) -> list[list[str]]:
    try:
        text = (CONF / name).read_text()
    except OSError:
        return []
    return [r for r in (shlex.split(ln, comments=True) for ln in text.splitlines()) if r]


def remote_cmd(pipeline: str, hot: str) -> str:
    rel = f"runs/{Path(pipeline).stem}/status.json"
    files = " ".join(shlex.quote(f) for f in (f"{hot}/_hot/LEASE", *(f"{root}/{rel}" for root in (hot, DURABLE))))
    return f"timeout 30 python3 -c {shlex.quote(REMOTE)} {files}"


def fetch(pods: dict[str, list[str]], run: list[str]) -> dict:
    pod, pipeline, hot = run[0], run[1], run[2]
    base = {"pod": pod, "run": f"{pod}/{Path(pipeline).stem}"}
    if pod not in pods:
        return {**base, "error": f"pod {pod!r} not in {CONF / 'pods'}"}
    argv = ["ssh", *SSH_OPTS, *[os.path.expanduser(a) for a in pods[pod]], remote_cmd(pipeline, hot)]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    except subprocess.TimeoutExpired:
        return {**base, "error": "ssh timed out (60 s)"}
    if r.returncode == 255:
        return {**base, "error": f"unreachable: {(r.stderr.strip().splitlines() or ['ssh failed'])[-1]}"}
    try:
        got = json.loads(r.stdout)
    except ValueError:
        return {**base, "error": f"status read rc {r.returncode}: "
                                 f"{(r.stderr.strip().splitlines() or ['no output'])[-1]}"}
    lease = lease_line(got.get("lease"), got.get("now"))
    if "error" in got:
        return {**base, "error": got["error"], "lease": lease}
    where = "hot" if got["where"].startswith(hot) else "durable"
    return {**base, "snap": S.checked(got["snap"], where, now=got["now"], pid_ok=got["pid_ok"]), "lease": lease}


def lease_line(lease: object, now: object) -> str | None:
    """``lease: <owner> <pipelines> pid N alive|gone, heartbeat Xs ago[, ETA]`` (None without a lease)."""
    if not isinstance(lease, dict):
        return None
    hb = lease.get("heartbeat")
    age = f"{S._dur(float(now) - float(hb))} ago" if isinstance(hb, int | float) and isinstance(now, int | float) \
        else "?"
    eta = lease.get("eta_s")
    return (f"lease: {lease.get('owner') or '(no owner)'} | {','.join(map(str, lease.get('pipelines') or []))} | "
            f"{lease.get('checkout')} | pid {lease.get('pid')} {'alive' if lease.get('pid_ok') else 'gone'} | "
            f"heartbeat {age}" + (f" | ETA {S._dur(eta)}" if isinstance(eta, int | float) else ""))


def alerts_of(res: dict) -> list[str]:
    if "error" in res:
        return [f"{res['run']}: {res['error']}"]
    return [f"{res['run']}: {a}" for a in res["snap"].get("alerts") or []]


def board_lines(res: dict, brief: bool) -> list[str]:
    lease = [f"  {res['lease']}"] if res.get("lease") else []
    if "error" in res:
        return [f"{res['run']}: ERROR {res['error']}", *lease]
    out = S.lines(res["snap"], title=res["run"], table=not brief)
    return [out[0], *lease, *out[1:]]


def write_html(path: str, text: str, alerts: list[str], every: int) -> None:
    body = "".join(f'<div class="a">{html.escape(a)}</div>' for a in alerts)
    page = (f'<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="{every}">'
            '<meta name="viewport" content="width=device-width"><title>kvt board</title><style>'
            ':root{--bg:#fff;--fg:#111;--alert:#b00020}'
            '@media (prefers-color-scheme: dark){:root{--bg:#111;--fg:#ddd;--alert:#ff6b6b}}'
            'body{font:13px monospace;margin:16px;background:var(--bg);color:var(--fg)}.a{color:var(--alert)}'
            f'pre{{white-space:pre;overflow-x:auto}}</style></head><body>{body}<pre>{html.escape(text)}</pre>'
            f'<p>{time.strftime("%Y-%m-%d %H:%M:%S")}</p></body></html>')
    tmp = f"{path}.tmp"
    Path(tmp).write_text(page)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--watch", type=int, metavar="N", help="refresh every N seconds")
    ap.add_argument("--alerts", action="store_true", help="print only alert lines (with --watch: new ones)")
    ap.add_argument("--brief", action="store_true", help="leave out each run's eval x arm grid")
    ap.add_argument("--html", metavar="FILE", help="also write a static auto-refreshing HTML page")
    a = ap.parse_args(argv)
    tagged = podguard.pods(CONF)
    pods = {name: ssh for name, (ssh, _) in tagged.items()}
    tags = "  ".join(f"{n} " + " ".join(f"{k}={v}" if v else k for k, v in sorted(t.items()))
                     for n, (_, t) in tagged.items() if t)
    runs = [r for r in table_file("runs") if len(r) >= 3]
    if not runs:
        print(f"no runs in {CONF / 'runs'} (lines: <pod> <pipeline.toml> <hot root> [checkout dir])", file=sys.stderr)
        return 2
    seen: set[str] = set()
    while True:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda r: fetch(pods, r), runs))
        alerts = [x for r in results for x in alerts_of(r)]
        text = "\n\n".join("\n".join(board_lines(r, a.brief)) for r in results)
        if a.html:
            write_html(a.html, text, alerts, a.watch or 60)
        if a.alerts:
            stamp = time.strftime("%H:%M:%S")
            keys = {re.sub(r"\d+(\.\d+)?", "#", x): x for x in alerts}
            new = [x for k, x in keys.items() if k not in seen] if a.watch else alerts
            seen = set(keys)
            for x in new:
                print(f"{stamp} ALERT {x}", flush=True)
        else:
            if a.watch:
                print("\033[H\033[2J", end="")
            head = f"kvt board {time.strftime('%Y-%m-%d %H:%M:%S')}" + (f"\npods: {tags}" if tags else "")
            print(f"{head}\n\n{text}", flush=True)
        if not a.watch:
            return 1 if alerts and a.alerts else 0
        time.sleep(a.watch)


if __name__ == "__main__":
    raise SystemExit(main())
