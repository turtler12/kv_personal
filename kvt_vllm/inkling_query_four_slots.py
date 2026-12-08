"""Exactly four mean-pooled global slots, unchanged frozen likelihood evidence."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_query_likelihood_budget_runtime as budget
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_query_likelihood import POLICY as ORIGINAL_POLICY
from kvt_vllm.inkling_selective_donor import validate_job
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

POLICY = dict(ORIGINAL_POLICY, name="frozen-query-likelihood-four-global-slots-v1", slots=4)
SCOPE = "natural-query-likelihood-four-slots2048-v1"


def repack(original, tokenizer):
    validate_job(original)
    _require(
        original["selective"]["policy"] == ORIGINAL_POLICY and original["boundary"]["mapped_context_tokens"] == 32,
        "four-slot parent must be the exact frozen likelihood selection",
    )
    job = copy.deepcopy(original)
    h = job["boundary"]["native_head_tokens"]
    a, b = job["selective"]["donor_context"]
    donor = job["selective"]["donor_input_ids"]
    edges = [a + (b - a) * i // 4 for i in range(5)]
    bins = [list(x) for x in zip(edges[:-1], edges[1:], strict=True)]
    placeholders = [donor[y - 1] for x, y in bins]
    oldids = job["boundary"]["input_ids"]
    ids = oldids[:h] + placeholders + oldids[h + 32 :]
    boundary = dict(
        job["boundary"],
        input_ids=ids,
        input_ids_sha256=digest(ids),
        prompt_tokens=len(ids),
        mapped_context_tokens=4,
        prompt_sha256=digest([job["boundary"]["prompt_sha256"], POLICY, ids]),
        rendered_prompt_sha256=hashlib.sha256(tokenizer.decode(ids, skip_special_tokens=False).encode()).hexdigest(),
    )
    job.update(pilot._job(job["uid"], boundary, dict(max_tokens=2048, temperature=0, seed=42)))
    job["memory"].update(
        bins=bins,
        virtual_slot_ids=placeholders,
        pooling="4 length-balanced arithmetic means over unchanged selective donor; no question rows",
    )
    job["selective"]["policy"] = POLICY
    for row in job["selective"]["evidence_position_ledger"]:
        row["receiver"] = [x - 28 for x in row["receiver"]]
    job["four_slot_parent"] = dict(
        parent_ids_sha256=digest(oldids),
        parent_prefix_tokens=h + 32,
        native_head_ids_sha256=digest(ids[:h]),
        unchanged_suffix_ids_sha256=digest(ids[h + 4 :]),
        unchanged_control_ids_sha256=digest(job["replay"]["compressed_input_ids"]),
        bins=bins,
        prefix_tokens=h + 4,
        no_new_selection=True,
    )
    validate_job(job)
    _require(
        ids[:h] + ids[h + 4 :] == original["replay"]["compressed_input_ids"]
        and ids[h + 4 :] == oldids[h + 32 :]
        and donor == original["selective"]["donor_input_ids"],
        "four-slot edit changed original native or donor inputs",
    )
    return job


def implementation():
    return digest(
        [
            budget.original.implementation(),
            file_digest(Path(__file__)),
            file_digest(Path(selective.validate_job.__code__.co_filename)),
            POLICY,
        ]
    )


class Service(budget.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


class FourMapper(selective.ResidentSelective):
    def translate_pooled(self, job, source, heads, directory):
        _require(job["selective"]["policy"] == POLICY and len(job["memory"]["bins"]) == 4, "foreign four-slot policy")
        arena, receipt = super().translate_pooled(job, source, heads, directory)
        # Audit actual shared tensors before any receiver forward, including
        # native opening and the baseline zero local/convolution virtual state.
        mapping = selective.base.mapping
        h = job["boundary"]["native_head_tokens"]
        length = job["prefix_length"]
        _require(h == 12 and length == 16, "wrong four-slot compressed positions")
        features = {k: source.tensor(k).to(self.device) for k in source.slots}
        audited = []
        for visit, spec in enumerate(self.target):
            for state in STATES:
                start = mapping._start(spec, state, length)
                width = mapping._width(spec, state)
                pred = None
                if (visit, state) in self.weights:
                    neighbors, weights = self.weights[visit, state]
                    rows = [
                        features[f"source/{r}/{v}/{state}"]
                        for v in neighbors
                        for r in range(self.mini["identity"]["world"])
                    ]
                    pred = (torch.cat(rows + [features["embeddings"]], 1) @ weights).bfloat16().cpu()
                    _require(pred.shape[0] == 4, "global projection not four rows")
                for rank in range(self.small["identity"]["world"]):
                    actual = arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                    expected = torch.zeros_like(actual)
                    if start < h:
                        expected[: h - start].copy_(
                            mapping._slice([heads[rank]], visit, state, start, h, "cpu", replicate=True)
                        )
                    if pred is not None:
                        expected[h - start :].copy_(pred[:, rank * width : (rank + 1) * width])
                    _require(torch.equal(actual, expected), "physical four-slot state/head/history mismatch")
                    audited.append(
                        dict(
                            rank=rank,
                            visit=visit,
                            state=state,
                            start=start,
                            rows=len(actual),
                            native_head_rows=max(0, h - start),
                            virtual_kind="ridge_global" if pred is not None else "baseline_zero",
                            sha256=hashlib.sha256(actual.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                        )
                    )
        _require(len(audited) == 8 * 48 * 6, "missing physical state audits")
        receipt["four_slot_physical_audit"] = dict(
            complete=True,
            checks=audited,
            bins=job["memory"]["bins"],
            prefix_length=16,
            prefix_sha256=digest(job["boundary"]["input_ids"][:16]),
            original_parent=job["four_slot_parent"],
            local_conv_scope="baseline zero virtual rows; copied native head where retained",
        )
        return arena, receipt


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    jobs, _ = budget.jobs_with_budget(bundle["natural"], args.length)

    def select(job, tokenizer):
        chosen = bundle["selected_jobs"][job["uid"]]
        validate_job(chosen)
        _require(chosen["generation"] == job["generation"], "generation changed")
        return chosen

    budget.original.linked.measure(
        args,
        windows=(65536, 131072, 262144),
        scope=SCOPE,
        identity=implementation,
        requests={(j["uid"], "mapped") for j in jobs},
        extra_bundle_keys=("policy", "selected_jobs"),
        selector=select,
        policy=POLICY,
        bundle_validator=budget.jobs_with_budget,
        mapper_factory=FourMapper,
    )
    summary = json.loads((args.output / "summary.json").read_text())
    for item in summary["records"]:
        p = args.output / item["file"]
        r = json.loads(p.read_text())
        r.update(
            generation=dict(max_tokens=2048, temperature=0, seed=42),
            new_selection_model_queries=0,
            four_slot_frozen_manifest_sha256=file_digest(args.inputs),
        )
        atomic_write(p, r)
    summary.update(
        generation_budget=2048, virtual_slots=4, new_selection_model_queries=0, new_control_or_native_queries=0
    )
    atomic_write(args.output / "summary.json", summary)


if __name__ == "__main__":
    budget.original.linked.base.main(service_class=Service, measure_fn=measure, description=__doc__)
