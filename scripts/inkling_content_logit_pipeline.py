"""One leased service: native content references, CPU materialization, then gain fit."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_transfer import atomic_write
from scripts.inkling_content_logit_capture import collect
from scripts.inkling_content_logit_fit import ContentExperiment, materialize


def run(a):
    torch.set_num_threads(1)
    assert time.time() < a.deadline_utc - 180
    stage = a.output / "pipeline-progress.json"
    common = dict(prepared=a.original, tokenizer=a.tokenizer, port=a.small_port, deadline_utc=a.deadline_utc)
    atomic_write(stage, dict(stage="native_content_collection", started=time.time()))
    collect(SimpleNamespace(output=a.output / "reference", **common))
    atomic_write(stage, dict(stage="CPU_materialization", started=time.time()))
    materialize(
        SimpleNamespace(
            capture=a.output / "reference", original=a.original, tokenizer=a.tokenizer, output=a.output / "prepared"
        )
    )
    assert time.time() < a.deadline_utc - 180, (
        "insufficient time for fit+complete calibration; preserve native reference"
    )
    atomic_write(stage, dict(stage="fit_and_calibration", started=time.time()))
    experiment = ContentExperiment(
        SimpleNamespace(
            small_port=a.small_port,
            data=a.output / "prepared",
            output=a.output / "fit",
            steps=16,
            seed=121010,
            deadline_utc=a.deadline_utc,
            directory=a.directory,
        )
    )
    experiment.run()
    atomic_write(stage, dict(stage="complete", completed=time.time()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "original", "tokenizer", "directory"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--small-port", type=int, required=True)
    p.add_argument("--deadline-utc", type=float, required=True)
    run(p.parse_args())
