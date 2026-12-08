"""Export verified learned weights and the functional prefix screen independently."""

import argparse
import json
import shutil
import time
from pathlib import Path

from scripts.inkling_dense_hidden_run import save, sha


def export(root, destination, stage):
    adapter = root / "adapter"
    index = json.loads((adapter / "index.json").read_text())
    if not index["complete"] or index["weights"].get("path") != "weights.pt":
        raise ValueError("incomplete or unrecognized adapter")
    if stage == "adapter":
        if sha(adapter / "weights.pt") != index["weights"]["sha256"]:
            raise ValueError("adapter weight digest mismatch")
        paths = [adapter / name for name in ("weights.pt", "index.json", "declaration.json", "selection.json")]
        paths += [root / name for name in ("config.json", "fit-outcome.json", "teacher/index.json")]
    else:
        screen = root / "screen"
        result = json.loads((screen / "screen.json").read_text())
        if not (
            result["complete"]
            and result["lower36_genuine_ridge"]
            and result["all_continuations_full_depth"]
            and len(result["arms"]) == 4
            and all(r["status"] == "ok" for r in result["arms"].values())
        ):
            raise ValueError("incomplete four-arm learned screen")
        paths = [
            screen / name
            for name in ("screen.json", "plan.json", "mini/capture.json", "mini/engine.json", "small/engine.json")
        ]
    manifest = {}
    for path in paths:
        relative = path.relative_to(root)
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output)
        manifest[str(relative)] = dict(bytes=output.stat().st_size, sha256=sha(output))
    save(
        destination / "complete.json",
        dict(stage=stage, adapter_index_sha256=sha(adapter / "index.json"), files=manifest),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("stage", choices=["adapter", "screen"])
    args = parser.parse_args()
    signal = args.root / ("fit-outcome.json" if args.stage == "adapter" else "small-outcome.json")
    deadline = time.monotonic() + 86400
    while not signal.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("learned stage has not completed")
        time.sleep(20)
    if json.loads(signal.read_text())["exit_code"] != 0:
        raise RuntimeError("learned stage failed")
    export(args.root, args.destination, args.stage)
