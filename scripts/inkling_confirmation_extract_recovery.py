"""Resume a claimed anchor release only when extraction failed before all phases."""

import fcntl
from pathlib import Path

from scripts.inkling_confirmation_anchor import AnchorRunner
from scripts.inkling_confirmation_lexical import GLOBAL_RELEASE
from scripts.inkling_confirmation_run import BASE, extract_released, publish_file, read, save, sha, verify_runtime
from scripts.inkling_quality import digest


def main():
    root = BASE / "confirmation-anchor"
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze = read(root / "freeze.json")
        pin = freeze["freeze_sha256"]
        config = read(root / "runtime-config.json")
        global_claim = read(GLOBAL_RELEASE)
        if (
            digest({k: v for k, v in freeze.items() if k != "freeze_sha256"}) != pin
            or global_claim["freeze_sha256"] != pin
            or global_claim["run_root"] != str(root)
            or read(root / "release-intent.json")["freeze_sha256"] != pin
            or config != freeze["runtime_config"]
            or freeze["request"] != read(root / "release-request.json")
        ):
            raise ValueError("original claim differs")
        if any((root / p).exists() for p in ("sealed", "intents", "containers", "native-plan.json", "candidate")):
            raise ValueError("a phase may already have started")
        verify_runtime(freeze["request"], config)
        runner = AnchorRunner(root, config)
        runner.freeze = freeze
        archive = root / "sealed-panels.tar.gz"
        extract_released(archive, root / "sealed", freeze)
        receipt = root / "extraction-recovery.json"
        save(
            receipt,
            dict(
                freeze_sha256=pin,
                archive_sha256=sha(archive),
                files={p.name: sha(p) for p in (root / "sealed").iterdir()},
                supervisor_sha256=sha(Path(__file__)),
                preexisting_model_intents=0,
            ),
            exclusive=True,
        )
        publish_file(receipt, runner.remote(receipt.name))
        runner.run_phases()


if __name__ == "__main__":
    main()
