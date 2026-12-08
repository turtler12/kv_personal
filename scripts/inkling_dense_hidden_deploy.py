"""Install only the declared dense-hidden experiment and its CPU archive worker."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from scripts.inkling_compact_deploy import install, start_tmux
from scripts.inkling_dense_hidden_run import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((a.assets / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if sha(a.assets / name) != expected:
            raise ValueError("deployment asset changed: " + name)
    for key, module, session in [
        ("primary", "scripts.inkling_dense_hidden_run", "dense-hidden-local32k"),
        ("archive", "scripts.inkling_dense_hidden_publish", "dense-hidden-local32k-archive"),
    ]:
        install(a.assets, manifest, key)
        entry = manifest["installs"][key]
        root = entry["root"]
        command = shlex.join(
            ["env", "PYTHONPATH=" + root + "/code", "python3", "-m", module, "--config", root + "/config.json"]
        )
        command += " >> " + shlex.quote(root + "/supervisor.log") + " 2>&1"
        start_tmux(entry["host"], session, command)


if __name__ == "__main__":
    main()
