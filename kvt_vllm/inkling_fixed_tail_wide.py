"""The full-state shared-memory path with an explicit 8K prefill chunk ceiling."""

from pathlib import Path

import torch

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_fixed_tail_fast import FastMapper as FastMapper
from kvt_vllm.inkling_fixed_tail_fast import create_arena as create_arena
from kvt_vllm.inkling_fixed_tail_fast import reference_check as reference_check
from kvt_vllm.inkling_transfer import digest, file_digest
from scripts.inkling_ridge_apply import ResidentRidge


def implementation_digest():
    return digest({"fast": fast.implementation_digest(), "wide": file_digest(Path(__file__))})


class Service(fast.Service):
    max_chunk_tokens = 8192

    def implementation_digest(self):
        return implementation_digest()


def resident_factory(checkpoint, provenance, *, device):
    return ResidentRidge(checkpoint, provenance, device=device, dtype=torch.bfloat16)


def measure(args):
    return fast.measure(args, implementation=implementation_digest, resident_class=resident_factory)


if __name__ == "__main__":
    fast.main(service=Service, measurement=measure)
