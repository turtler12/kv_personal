"""kvt.cli skeleton: every subcommand parses, dispatch is lazy, unwired commands raise a clear NotImplementedError."""

from __future__ import annotations

import subprocess
import sys

import pytest

from kvt.cli import build_parser, main

COMMANDS = {"run", "status", "stop", "step", "weights", "answers", "fit", "eval", "score", "plot", "push", "restore",
            "smoke", "bench", "migrate"}


def test_every_command_parses() -> None:
    p = build_parser()
    sub = next(a for a in p._actions if a.dest == "command")
    assert set(sub.choices) == COMMANDS
    a = p.parse_args(["run", "x.toml", "--plan"])
    assert a.plan and not a.takeover and str(a.pipeline) == "x.toml"
    assert p.parse_args(["stop", "fit-*", "--pause"]).mode == "pause"
    with pytest.raises(SystemExit):
        p.parse_args(["stop", "fit-*"])                                               # mode required
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0


@pytest.mark.parametrize("argv, owner", [
    (["weights", "--model", "qwen3-8b"], "phase 3"),
    (["answers", "build", "--pair", "p"], "phase 3"),
    (["eval", "--pair", "p", "--arm", "map:sup1k", "--eval", "zebralogic"], "phase 3"),
    (["score", "--pair", "p", "--arm", "map:sup1k", "--eval", "zebralogic"], "phase 3"),
    (["migrate", "plan"], "agent K"),
    (["restore", "--pipeline", "x.toml"], "phase 3"),
])
def test_unwired_commands(argv: list[str], owner: str) -> None:
    with pytest.raises(NotImplementedError, match=owner):
        main(argv)


def test_lazy_dispatch_reaches_owner_stub() -> None:
    with pytest.raises(NotImplementedError, match="steps"):
        main(["step", "fit-0123456789abcdef"])


def test_help_loads_no_torch() -> None:
    code = "import sys; import kvt.cli as c; c.build_parser(); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
