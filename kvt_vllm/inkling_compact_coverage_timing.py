"""Optional measured mass80 evidence policy; no extra source forward or slots.

Staged only. Uses the same GPU-pooled transport, native opening and cold clock
as compact-wide. The four-visit measured salience expands native evidence via
the frozen development policy; there is no gold-answer or label dependency.
"""
from functools import partial
from pathlib import Path

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_attention_coverage import change

SCOPE = fast.SCOPE + "-coverage80"
POLICY = dict(name="wide-coverage-v1", target=0.8, cap=16384, max_fraction=0.75)


def implementation_sha():
    return digest({"fast": fast.implementation_sha(), "variant": file_digest(__file__),
                   "policy": file_digest(Path(__file__).parent.parent / "scripts/inkling_attention_coverage.py")})


class Service(fast.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_sha()


def measure(args):
    _require(str(args.directory).startswith("/dev/shm/"), "coverage backend requires same-host /dev/shm storage")
    measured = partial(fast.measure_one, job_transform=change, scope=SCOPE, evidence_policy=POLICY)
    return base.measure(args, mapper_class=fast.ResidentPooled, measure_fn=measured, scope=SCOPE,
                        implementation=implementation_sha)


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
