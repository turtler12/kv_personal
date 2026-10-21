"""PAIRS: every resolved eval spec (plain) and suite of the tree, for the dataset x think parity check."""
import json
import sys
from pathlib import Path

from kvt.config.keys import plain
from kvt.config.load import load_evals

reg = load_evals()
out = {"evals": {k: {**plain(v), "protocol": v.protocol()} for k, v in reg.evals.items()},
       "suites": {k: list(v) for k, v in reg.suites.items()}}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True))
print(len(out["evals"]), "evals", len(out["suites"]), "suites")
