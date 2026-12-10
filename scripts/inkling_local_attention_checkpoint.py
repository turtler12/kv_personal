"""Build a local-visit-only ablation from the published full-state attention correction."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from scripts.inkling_lexical_adapter import read
from scripts.inkling_ridge_fit import atomic_save, file_digest


def export_local(source: Path, output: Path):
    parent = source / "index.json"
    index = read(parent)
    keys = {f"{visit}.cached_{state}" for visit in range(48) for state in ("k", "v")}
    if not index["complete"] or index["format"] != "inkling-attention-distilled-v1" or set(index["weights"]) != keys:
        raise ValueError("expected a complete 48-visit attention correction")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        rows = sorted((r for r in index["visits"] if r["visit"] % 6 != 5), key=lambda r: r["visit"])
        if [r["visit"] for r in rows] != [v for v in range(48) if v % 6 != 5]:
            raise ValueError("missing or duplicate local visit")
        active = {}
        for row in rows:
            for state in ("k", "v"):
                key = f"{row['visit']}.cached_{state}"
                ref = index["weights"][key]
                if row["weights"][key] != ref or ref["path"] != f"{key}.pt":
                    raise ValueError(f"inconsistent checkpoint entry for {key}")
                dest = stage / ref["path"]
                copyfile(source / ref["path"], dest)
                if file_digest(dest) != ref["sha256"]:
                    raise ValueError(f"weight digest mismatch for {key}")
                active[key] = ref
        atomic_save(
            stage / "index.json",
            dict(index, weights=active, visits=rows, scope="local", parent_index_sha256=file_digest(parent)),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_local(args.source, args.output)
