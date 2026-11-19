"""Restore and execute an argv hidden from ``torchrun``'s argument parser."""

from __future__ import annotations

import base64
import json
import os
import sys


def main() -> None:
    """Replace this rank with the command encoded in the sole command-line argument."""
    argv = json.loads(base64.urlsafe_b64decode(sys.argv[1]).decode())
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
