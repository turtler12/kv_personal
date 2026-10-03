"""Additive completion verifier repair for the published GH200 coverage run.

The frozen v1 verifier omitted the producer's ``training_epochs`` terminal field.
Keep the original verifier byte-exact and reuse all of its physical/lifecycle
checks with the exact producer schema repaired in both local and remote checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess

import verify_remote_completion as base


ROOT = Path(__file__).resolve().parent


def _remote_code(protocol: dict[str, object], expected_command: list[str]) -> str:
    code = base._remote_code(protocol, expected_command)
    needle = "'training_arms':1,'dev_cases_per_candidate':64,"
    replacement = "'training_arms':1,'training_epochs':1,'dev_cases_per_candidate':64,"
    if code.count(needle) != 1:
        raise ValueError("frozen remote terminal schema changed")
    return code.replace(needle, replacement)


def main() -> None:
    protocol_path = ROOT / "protocol-gh200-v1.json"
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    if base.sha(protocol_path) != base.PROTOCOL_SHA or base.sha(archive_path) != base.ARCHIVE_SHA:
        raise ValueError("final protocol or archive changed")
    protocol = json.loads(protocol_path.read_text())
    expected_command = [
        base.PYTHON,
        "-u",
        protocol["code"]["driver"]["path"],
        "--protocol",
        str(Path(protocol["code"]["driver"]["path"]).parent / "protocol-gh200-v1.json"),
        "--protocol-sha256",
        base.PROTOCOL_SHA,
    ]
    result = subprocess.run(
        [
            "ssh",
            *base.OPTS,
            base.REMOTE,
            "python3 -c " + shlex.quote(_remote_code(protocol, expected_command)),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    observed = json.loads(result.stdout)
    output = ROOT / "completion-observations-v1.json"
    with output.open("x") as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(observed, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
