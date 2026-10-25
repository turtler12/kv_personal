#!/usr/bin/env python3
"""Lead-VM board of every pipeline run: one ssh per run fetches its ``kvt status --json`` (stdlib only).

  python3 scripts/board.py [--watch N] [--alerts] [--table] [--html FILE]

~/.config/kvt/pods: ``<name> <ssh args...>`` per line; ~/.config/kvt/runs: ``<pod> <pipeline.toml> <hot root>
[checkout dir]`` per line ('#' comments). ``--alerts`` prints only alert lines (with ``--watch``: only new ones, for a
Monitor tool).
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

CONF = Path.home() / ".config" / "kvt"
CHECKOUT = "/root/kvc"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/cm-%r@%h:%p", "-o", "ControlPersist=10m"]


def table_file(name: str) -> list[list[str]]:
    try:
        text = (CONF / name).read_text()
    except OSError:
        return []
    return [shlex.split(ln, comments=True) for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def remote_cmd(pipeline: str, hot: str, checkout: str) -> str:
    q = shlex.quote
    return (f"cd {q(checkout)} && export KVT_HOT={q(hot)} KVT_DURABLE=${{KVT_DURABLE:-/workspace/kvt}} && "
            f"PY={q(hot)}/_hot/venv/bin/python; [ -x \"$PY\" ] || PY=/root/kvt/_hot/venv/bin/python; "
            f"[ -x \"$PY\" ] || PY=python3; timeout 30 \"$PY\" -m kvt status {q(pipeline)} --json")


def fetch(pods: dict[str, list[str]], run: list[str]) -> dict:
    pod, pipeline, hot = run[0], run[1], run[2]
    checkout = run[3] if len(run) > 3 else CHECKOUT
    base = {"pod": pod, "run": f"{pod}/{Path(pipeline).stem}", "hot": hot}
    if pod not in pods:
        return {**base, "error": f"pod {pod!r} not in {CONF / 'pods'}"}
    argv = ["ssh", *SSH_OPTS, *[os.path.expanduser(a) for a in pods[pod]], remote_cmd(pipeline, hot, checkout)]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    except subprocess.TimeoutExpired:
        return {**base, "error": "ssh timed out (60 s)"}
    if r.returncode == 255:
        return {**base, "error": f"unreachable: {(r.stderr.strip().splitlines() or ['ssh failed'])[-1]}"}
    try:
        return {**base, "snap": json.loads(r.stdout)}
    except ValueError:
        return {**base, "error": f"kvt status rc {r.returncode}: {(r.stderr.strip().splitlines() or ['no output'])[-1]}"}


def dur(s: object) -> str:
    if not isinstance(s, int | float):
        return "-"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def alerts_of(res: dict) -> list[str]:
    if "error" in res:
        return [f"{res['run']}: {res['error']}"]
    return [f"{res['run']}: {a}" for a in res["snap"].get("alerts") or []]


def board_lines(res: dict, table: bool) -> list[str]:
    if "error" in res:
        return [f"== {res['run']}  ERROR {res['error']}"]
    s = res["snap"]
    c = s.get("counts") or {}
    runner = "alive" if s.get("runner_alive") else "exited" if s.get("final") else "NOT RUNNING"
    out = [f"== {res['run']}  {c.get('done', 0)}/{s.get('total') or sum(c.values())} done  runner {runner}  "
           f"status {dur(s.get('age_s'))} old  " + " ".join(f"{k}={v}" for k, v in sorted(c.items()) if k != "done")]
    smi = (s.get("gpus") or {}).get("smi") or []
    if smi:
        out.append("   GPU " + "  ".join(f"{g['index']}:{g['util']}% {g['mem_used_gb']:.0f}/{g['mem_total_gb']:.0f}G"
                                         for g in smi))
    for st in s.get("steps") or []:
        if st["status"] == "running":
            bits = [st["key"], f"gpus={st.get('gpus')}", dur(st.get("elapsed_s"))]
            if st.get("rows_total") is not None:
                bits.append(f"rows {st['rows_done']}/{st['rows_total']}")
            if st.get("stage2_step") is not None:
                bits.append(f"stage-2 {st['stage2_step']}/{st['stage2_steps']} KL {st['heldout_kl']}")
            if st.get("eta_s") is not None:
                bits.append(f"eta {dur(st['eta_s'])}")
            out.append("   run   " + "  ".join(bits))
        elif st["status"] == "failed":
            out.append(f"   FAIL  {st['key']}: {st.get('last') or st.get('error')}")
    if table:
        for t in sorted(s.get("table") or [], key=lambda t: (t["eval"], t["who"], t["arm"])):
            mean = "-" if t["mean"] is None else f"{t['mean']:.3f}"
            out.append(f"   {t['eval']:<14} {t['who']:<28} {t['arm']:<22} {t['rows']:>4}/{t['n']:<4} {mean:>6}  "
                       f"{t['state']}")
    out += [f"   ALERT {a}" for a in s.get("alerts") or []]
    return out


def write_html(path: str, text: str, alerts: list[str], every: int) -> None:
    body = "".join(f'<div class="a">{html.escape(a)}</div>' for a in alerts)
    page = (f'<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="{every}">'
            '<meta name="viewport" content="width=device-width"><title>kvt board</title><style>'
            'body{font:13px monospace;margin:16px;background:#fff;color:#111}.a{color:#b00020}'
            '@media (prefers-color-scheme: dark){body{background:#111;color:#ddd}.a{color:#ff6b6b}}'
            f'pre{{white-space:pre-wrap}}</style></head><body>{body}<pre>{html.escape(text)}</pre>'
            f'<p>{time.strftime("%Y-%m-%d %H:%M:%S")}</p></body></html>')
    tmp = f"{path}.tmp"
    Path(tmp).write_text(page)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--watch", type=int, metavar="N", help="refresh every N seconds")
    ap.add_argument("--alerts", action="store_true", help="print only alert lines (with --watch: new ones)")
    ap.add_argument("--table", action="store_true", help="also print each run's eval x arm table")
    ap.add_argument("--html", metavar="FILE", help="also write a static auto-refreshing HTML page")
    a = ap.parse_args(argv)
    pods = {r[0]: r[1:] for r in table_file("pods") if len(r) > 1}
    runs = [r for r in table_file("runs") if len(r) >= 3]
    if not runs:
        print(f"no runs in {CONF / 'runs'} (lines: <pod> <pipeline.toml> <hot root> [checkout dir])", file=sys.stderr)
        return 2
    seen: set[str] = set()
    while True:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda r: fetch(pods, r), runs))
        alerts = [x for r in results for x in alerts_of(r)]
        text = "\n".join(ln for r in results for ln in board_lines(r, a.table))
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
            print(f"kvt board {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}", flush=True)
        if not a.watch:
            return 1 if alerts and a.alerts else 0
        time.sleep(a.watch)


if __name__ == "__main__":
    raise SystemExit(main())
