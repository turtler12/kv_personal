"""Unchanged FP32 ridge GEMMs, fresh BF16 global rows only across the process boundary."""

import torch

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_delta_state import DELTA_FORMAT, DeltaArena, template_spec
from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from kvt_vllm.inkling_worker import _require


class ResidentDelta(fast.ResidentPooled):
    @torch.inference_mode()
    def translate_pooled(self, job, source, heads, directory):
        ids = job["replay"]["original_boundary"]["input_ids"]
        bins, head = job["memory"]["bins"], job["boundary"]["native_head_tokens"]
        _require(head == 12 and len(bins) == 32, "delta supports the frozen12+32 template only")
        source.verified(self.mini["identity"], base.signature(self.mini), ids, bins)
        packed = torch.frombuffer(source.buffer, dtype=torch.float32, count=source.config["bytes"] // 4).to(
            self.device, copy=True
        )
        _require(bool(torch.isfinite(packed).all()), "nonfinite pooled feature")
        features = {
            key: packed[s["offset"] // 4 : s["offset"] // 4 + s["count"]].view(s["shape"])
            for key, s in source.slots.items()
        }
        predictions, offsets, cursor = [], {}, 0
        for visit, _spec in enumerate(self.target):
            for state in STATES:
                if (visit, state) not in self.weights:
                    continue
                neighbors, weights = self.weights[visit, state]
                _require(neighbors == self.source_neighbors(visit), "source visit mismatch")
                rows = [
                    features[f"source/{rank}/{v}/{state}"]
                    for v in neighbors
                    for rank in range(self.mini["identity"]["world"])
                ]
                value = (torch.cat(rows + [features["embeddings"]], 1) @ weights).bfloat16()
                offsets[visit, state] = (cursor, value.numel(), tuple(value.shape))
                cursor += value.numel()
                predictions.append(value.flatten())
        projected = torch.cat(predictions)
        _require(bool(torch.isfinite(projected).all()), "nonfinite global projection")
        returned = projected.cpu()
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        spec = template_spec(self.small["identity"], self.target, prefix[:head], self.small["deployment_sha256"])
        reference = None
        if getattr(self, "audit_physical", False):
            # Same actual pooled features/head; this is transport equivalence,
            # not a second model forward or a new learned approximation.
            baseline = object.__new__(fast.ResidentPooled)
            baseline.__dict__ = self.__dict__.copy()
            fresh = Arena(directory.parent / self.audit_head_reference["artifact"])
            fresh_heads = []
            try:
                fresh_heads = fresh.envelopes("source")
                _require(
                    self.audit_head_reference["rank_receipts"]
                    == [fresh.ready("source", r) for r in range(self.small["identity"]["world"])],
                    "fresh baseline head receipt changed",
                )
                reference, _ = baseline.translate_pooled(
                    job, source, fresh_heads, directory.with_name(directory.name + "-reference")
                )
            finally:
                fresh_heads.clear()
                fresh.close()
        try:
            target = DeltaArena.create(
                directory,
                spec,
                prefix,
                self.head_reference,
                reference_artifact=reference.directory.name if reference is not None else None,
            )
            for rank in range(self.small["identity"]["world"]):
                target.claim("target", rank)
                for (visit, state), (offset, count, shape) in offsets.items():
                    pred = returned[offset : offset + count].view(shape)
                    width = base.mapping._width(self.target[visit], state)
                    target.tensor(f"target/{rank}/{visit}/{state}").flatten(1).copy_(
                        pred[:, rank * width : (rank + 1) * width]
                    )
                target.publish("target", rank, source.config["generation"])
        finally:
            if reference is not None:
                reference.close()
        return target, dict(
            format=DELTA_FORMAT,
            mapper_sha256=self.adapter_id,
            source_identity=self.mini["identity"],
            target_identity=self.small["identity"],
            memory=job["memory"],
            target_input_ids_sha256=digest(prefix),
            active_projections=len(self.weights),
            zero_memory_control=False,
            source_generation=source.config["generation"],
            target_generation=target.config["generation"],
            pooled_dtype="float32",
            target_storage_dtype="bfloat16",
            tensor_serialization=False,
            tensor_hashing=False,
            dynamic_bytes=target.config["bytes"],
            fresh_projection_every_request=True,
            template_key=target.config["template_key"],
            source_capture_scope="actual native pooled donor K/V",
            physical_parity_requested=getattr(self, "audit_physical", False),
        )


class ResidentSelectiveDelta(selective.ResidentSelective, ResidentDelta):
    pass
