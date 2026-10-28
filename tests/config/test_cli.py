"""kvt.cli: every subcommand parses and dispatch is lazy."""

from __future__ import annotations

import subprocess
import sys

import pytest

from kvt.cli import build_parser, main

COMMANDS = {"run", "up", "status", "wait", "stop", "step", "weights", "fit", "score", "plot", "compare", "push", "restore",
            "gc", "smoke", "perf", "show", "list"}


def test_every_command_parses() -> None:
    p = build_parser()
    sub = next(a for a in p._actions if a.dest == "command")
    assert set(sub.choices) == COMMANDS
    a = p.parse_args(["run", "x.toml", "--plan"])
    assert a.plan and not a.takeover and [str(x) for x in a.pipelines] == ["x.toml"]
    assert p.parse_args(["stop", "fit-*", "--pause"]).mode == "pause"
    assert p.parse_args(["stop", "fit-*"]).mode == "pause"                           # pause by default
    assert p.parse_args(["score", "x.toml", "--lenient"]).lenient and main(["score", "x.toml"]) == 2
    assert [str(x) for x in p.parse_args(["up", "a.toml", "b.toml"]).pipelines] == ["a.toml", "b.toml"]
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0


def test_help_loads_no_torch() -> None:
    code = "import sys; import kvt.cli as c; c.build_parser(); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
