#!/usr/bin/env python3
"""Lead-VM pod guard for scripts/pod.sh and scripts/board.py (stdlib only): pod tags, owners, the lease decision.

  podguard.py owner  --pod P [--pipeline X ...]       this session's owner ($KVT_OWNER, else the runs-registry comment)
  podguard.py probe  --hot DIR                         the coreutils command pod.sh runs over ssh (lease + kvt procs)
  podguard.py decide --pod P --action A --checkout DIR [--pipeline X ...] [--force]   (stdin: the probe's output)

~/.config/kvt/pods lines may carry ``reserved=<owner>`` and ``banned[=<why>]`` after the name; runs-registry comments
read ``# <owner>: <note>`` (no ':' -> the whole comment is the owner). decide exits 3 on a refusal.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

CONF = Path.home() / ".config" / "kvt"
FRESH_S = 300.0   # kvt/pipeline/lease.py FRESH_S: a lease younger than this holds the pod even with its pid gone
READ_ONLY = frozenset({"status", "logs", "plots", "wait"})
PROBED = frozenset({"setup", "deploy", "up"})
MUTATING = frozenset({"setup", "deploy", "up", "stop"})
EXIT_REFUSED = 3


def split_tags(args: list[str]) -> tuple[list[str], dict[str, str]]:
    """(ssh args, tags) of one pods-file line after its name."""
    ssh, tags = [], {}
    for a in args:
        key, _, val = a.partition("=")
        if key == "banned" or (key == "reserved" and val):
            tags[key] = val
        else:
            ssh.append(a)
    return ssh, tags


def pods(conf: Path = CONF) -> dict[str, tuple[list[str], dict[str, str]]]:
    try:
        text = (conf / "pods").read_text()
    except OSError:
        return {}
    rows = [r for r in (shlex.split(ln, comments=True) for ln in text.splitlines()) if len(r) > 1]
    return {r[0]: split_tags(r[1:]) for r in rows}


def runs(conf: Path = CONF) -> list[tuple[list[str], str]]:
    """(fields, owner) per runs-registry line."""
    try:
        text = (conf / "runs").read_text()
    except OSError:
        return []
    out = []
    for ln in text.splitlines():
        body, _, comment = ln.partition("#")
        fields = body.split()
        if len(fields) >= 3:
            head, sep, _ = comment.partition(":")
            out.append((fields, (head if sep else comment).strip()))
    return out


def _same_pipeline(entry: str, want: str) -> bool:
    return entry == want or Path(entry).stem == Path(want).stem


def owner(pod: str, pipelines: list[str], conf: Path = CONF, env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    if env.get("KVT_OWNER", "").strip():
        return env["KVT_OWNER"].strip()
    for fields, who in runs(conf):
        if fields[0] == pod and any(_same_pipeline(fields[1], p) for p in pipelines) and who:
            return who
    return ""


def probe_cmd(hot: str) -> str:
    """Prints ``now <epoch>``, ``lease <json>`` and ``proc <pid> <cwd>\\t<cmdline>`` per kvt run / step / up process
    (the patterns are bracketed so the probe's own command line never matches)."""
    lease = shlex.quote(f"{hot}/_hot/LEASE")
    return (f'echo "now $(date +%s)"; [ -f {lease} ] && echo "lease $(head -c 65536 {lease} | tr -d \'\\n\')"; '
            'for d in /proc/[0-9]*; do a=$({ tr "\\0" " " < $d/cmdline; } 2>/dev/null) || continue; case "$a" in '
            '*"-m kvt "[r]"un "*|*"-m kvt "[s]"tep "*|*"-m kvt "[u]"p "*) '
            'printf "proc %s %s\\t%s\\n" "${d#/proc/}" "$(readlink $d/cwd)" "$a" ;; esac; done; true')


def parse_probe(text: str) -> dict[str, object] | None:
    """{now, lease, procs: [(pid, cwd, cmdline)]}; None when the probe did not run (no ``now`` line)."""
    got: dict[str, object] = {"now": None, "lease": None, "procs": []}
    for ln in text.splitlines():
        tag, _, rest = ln.partition(" ")
        if tag == "now":
            try:
                got["now"] = float(rest)
            except ValueError:
                pass
        elif tag == "lease":
            try:
                got["lease"] = json.loads(rest)
            except ValueError:
                got["lease"] = {"unreadable": rest[:200]}
        elif tag == "proc":
            head, _, cmd = rest.partition("\t")
            pid, _, cwd = head.partition(" ")
            if pid.isdigit():
                got["procs"].append((int(pid), cwd.rstrip("/") or "/", cmd.strip()))   # type: ignore[attr-defined]
    return got if got["now"] is not None else None


def _ago(s: float) -> str:
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h"


def reasons(action: str, *, pod: str, tags: dict[str, str], probe: dict[str, object] | None, checkout: str,
            me: str) -> list[str]:
    """Why ``action`` must not run (empty: it may)."""
    out = []
    if "banned" in tags and action not in READ_ONLY:
        out.append(f"pod {pod} is banned in {CONF / 'pods'}" + (f" ({tags['banned']})" if tags["banned"] else ""))
    res = tags.get("reserved")
    if res and action in MUTATING and res.lower() != me.lower():
        out.append(f"pod {pod} is reserved for {res!r} in {CONF / 'pods'} (you: {me or 'unknown: set KVT_OWNER'})")
    if action not in PROBED:
        return out
    if probe is None:
        return [*out, f"could not read the lease on {pod} (ssh / probe failed)"]
    co = checkout.rstrip("/") or "/"
    procs: list[tuple[int, str, str]] = probe["procs"]   # type: ignore[assignment]
    here = sorted((pid, cmd) for pid, cwd, cmd in procs if cwd == co)
    if here:   # the runner (if any) first: "kvt run" sorts before "kvt step"
        pid, cmd = min(here, key=lambda x: ("-m kvt run " not in x[1], x[0]))
        verb = "a runner already runs" if action == "up" else f"{action} would change the code under it"
        more = f" (+{len(here) - 1} more kvt processes)" if len(here) > 1 else ""
        out.append(f"live pid {pid} runs from {co}: {cmd[:160]}{more} ({verb}; its owner stops it with kvt stop, "
                   f"or use another --checkout)")
    lease: dict[str, object] | None = probe["lease"]   # type: ignore[assignment]
    if lease:
        who = str(lease.get("owner") or "")
        hb = lease.get("heartbeat")
        age = float(probe["now"]) - float(hb) if isinstance(hb, int | float) else None   # type: ignore[arg-type]
        alive = any(pid == lease.get("pid") for pid, _, _ in procs)
        fresh = age is not None and age < FRESH_S
        lease_co = str(lease.get("checkout") or "").rstrip("/") or "/"
        # deploy changes one checkout's code: another checkout's lease does not hold it (setup / up start a runner,
        # one per hot root, so any foreign lease holds them)
        held = action != "deploy" or lease_co == co
        if (alive or fresh) and held and (not who or who.lower() != me.lower()):
            eta = lease.get("eta_s")
            out.append(f"pod {pod} is leased by {who or 'an unnamed session'!r}: pipelines "
                       f"{','.join(map(str, lease.get('pipelines') or [])) or '?'}, checkout {lease.get('checkout')}, "
                       f"pid {lease.get('pid')} {'alive' if alive else 'gone'}, heartbeat "
                       f"{'?' if age is None else _ago(age)} ago"
                       + (f", ETA {_ago(float(eta))}" if isinstance(eta, int | float) else "")   # type: ignore[arg-type]
                       + f" (you: {me or 'unknown: set KVT_OWNER'}; coordinate with its owner)")
        if alive and lease_co == co and not any(cwd == co for _, cwd, _ in procs):
            out.append(f"the lease's live runner pid {lease.get('pid')} uses {co}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("owner", "probe", "decide"))
    ap.add_argument("--pod", default="")
    ap.add_argument("--pipeline", action="append", default=[])
    ap.add_argument("--hot", default="/root/kvt")
    ap.add_argument("--action", default="")
    ap.add_argument("--checkout", default="/root/kvc")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "probe":
        print(probe_cmd(a.hot))
        return 0
    me = owner(a.pod, a.pipeline)
    if a.what == "owner":
        print(me)
        return 0
    tags = pods().get(a.pod, ([], {}))[1]
    probe = parse_probe(sys.stdin.read()) if a.action in PROBED else None
    why = reasons(a.action, pod=a.pod, tags=tags, probe=probe, checkout=a.checkout, me=me)
    if not why:
        return 0
    head = "--force: going ahead although" if a.force else f"REFUSED {a.action} on {a.pod}:"
    print("\n".join([f"pod.sh: {head}", *(f"  - {w}" for w in why)]
                    + ([] if a.force else ["  (--force overrides)"])), file=sys.stderr)
    return 0 if a.force else EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
