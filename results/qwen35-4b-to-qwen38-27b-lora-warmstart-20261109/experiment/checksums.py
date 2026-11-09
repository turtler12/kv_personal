from __future__ import annotations

import argparse
from pathlib import Path

from .io import write_checksums


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_checksums(args.root, args.output)


if __name__ == "__main__":
    main()
