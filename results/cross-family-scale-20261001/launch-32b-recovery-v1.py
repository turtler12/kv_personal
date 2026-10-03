"""Launch the durable allocator-only 32B recovery supervisor."""

import json
from pathlib import Path
import subprocess
import time


ROOT = Path("/home/ubuntu/cross-family-scale-20261001")
CAMPAIGN = "campaign-32b-recovery-v1"
SUPERVISOR = ROOT / "supervise-32b-recovery-v1.py"


def main() -> None:
    if not SUPERVISOR.exists():
        raise FileNotFoundError(SUPERVISOR)
    if (ROOT / CAMPAIGN).exists():
        raise FileExistsError(ROOT / CAMPAIGN)
    argv = ["python3", str(SUPERVISOR), "--campaign", CAMPAIGN]
    with (ROOT / f"{CAMPAIGN}.log").open("x") as log:
        process = subprocess.Popen(
            argv,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    record = {
        "time": time.time(),
        "pid": process.pid,
        "argv": argv,
        "campaign": str(ROOT / CAMPAIGN),
    }
    (ROOT / f"{CAMPAIGN}-launch.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
