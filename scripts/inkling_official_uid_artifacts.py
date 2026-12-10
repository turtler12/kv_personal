"""Run the frozen auxiliary mapper with collision-free per-question file names.

Only its artifact-name digest is changed. Tensor operations, source captures,
weights, numerical settings and per-question auxiliary receipts are unchanged.
The extra execution source is explicitly recorded alongside the frozen base.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ArtifactDigest:
    def __init__(self, original, jobs, recipe, identity):
        self.original = original
        self.jobs = jobs
        self.recipe = recipe
        self.identity = identity
        self.count = 0

    def __call__(self, value):
        if (isinstance(value, list) and len(value) == 3
                and value[0] == self.recipe and value[2] == self.identity):
            if self.count >= len(self.jobs):
                raise ValueError("extra artifact-name digest in frozen mapper")
            job = self.jobs[self.count]
            if value[1] != job["boundary"]["input_ids"][:job["prefix_length"]]:
                raise ValueError("artifact-name order differs from frozen question order")
            self.count += 1
            return self.original([*value, {"item_uid": job["uid"]}])
        return self.original(value)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from kvt_vllm import inkling_official_auxiliary as base

    frozen_map = base.map_stage

    def map_with_uid(args, plan, root):
        original = base.digest
        if getattr(args, "aux_attention", False):
            raise ValueError("artifact-name patch is scoped to the frozen affine mapper")
        contract = base.recipe(args.checkpoint, args.aux_checkpoint,
                               capture_early=args.aux_early_states,
                               document_tail=args.document_tail,
                               base_map_batch_rows=args.batch_rows)
        identity = json.loads((root / "small/engine.json").read_text())["identity"]
        names = ArtifactDigest(original, plan["items"], contract["recipe_digest"], identity)
        base.digest = names
        try:
            frozen_map(args, plan, root)
        finally:
            base.digest = original
        if names.count != len(plan["items"]):
            raise ValueError("not every question received an independent artifact identity")
        provenance = dict(format="inkling-uid-artifact-identity-v1",
                          wrapper_sha256=file_sha(__file__),
                          frozen_base_sha256=file_sha(base.__file__),
                          scope="File identity only; tensor computation and per-UID captures unchanged")
        path = root / "mapping.json"
        report = json.loads(path.read_text())
        if set(report["items"]) != {job["uid"] for job in plan["items"]}:
            raise ValueError("incomplete per-question mapping receipts")
        report["artifact_identity_execution"] = provenance
        for entry in report["items"].values():
            entry["translation"]["artifact_identity_execution"] = provenance
        base.atomic_write(path, report)

    base.map_stage = map_with_uid
    base.main()


if __name__ == "__main__":
    main()
