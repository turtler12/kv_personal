"""Opt-in cold compact mapper: one FP32 upload, one BF16 projected return.

Every GEMM retains the baseline operand layout, dtype, order and BF16 cast.
Unwritten local/conv memory remains the guaranteed zero contents of a fresh
exclusive target-only allocation. Native opening rows are copied verbatim.
"""

from __future__ import annotations

import time

import torch

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_compact_target import TargetArena
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from kvt_vllm.inkling_worker import _require


class ResidentBulk(fast.ResidentPooled):
    @torch.inference_mode()
    def translate_pooled(self, job, source, heads, directory):
        ids = job["replay"]["original_boundary"]["input_ids"]
        bins, head = job["memory"]["bins"], job["boundary"]["native_head_tokens"]
        source.verified(self.mini["identity"], base.signature(self.mini), ids, bins)
        if head:
            _, signature, heads = base.mapping._checked(heads, ids[:head], expected_identity=self.small["identity"])
            _require(signature == self.target, "native opening geometry differs")
        # This is the entire existing, validated FP32 pooled layout, not a
        # recast/reordered feature bundle. All subsequent views remain on GPU.
        packed = torch.frombuffer(source.buffer, dtype=torch.float32, count=source.config["bytes"] // 4).to(
            self.device, copy=True
        )
        _require(bool(torch.isfinite(packed).all()), "nonfinite pooled feature")
        features = {
            key: packed[s["offset"] // 4 : s["offset"] // 4 + s["count"]].view(s["shape"])
            for key, s in source.slots.items()
        }
        predictions = []
        offsets = {}
        cursor = 0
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
        _require(bool(torch.isfinite(projected).all()), "nonfinite compact projection")
        returned = projected.cpu()
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        target = TargetArena.create(directory, self.small["identity"], self.target, len(prefix), digest(prefix))
        world = self.small["identity"]["world"]
        for rank in range(world):
            target.claim("target", rank)
        for visit, spec in enumerate(self.target):
            for state in STATES:
                start, width = base.mapping._start(spec, state, len(prefix)), base.mapping._width(spec, state)
                pred = None
                if (visit, state) in offsets:
                    offset, count, shape = offsets[visit, state]
                    pred = returned[offset : offset + count].view(shape)
                for rank in range(world):
                    value = target.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                    if start < head:
                        native = heads[rank]["snapshot"]["states"][visit]
                        native_start = native["kv_start" if state in STATES[:2] else "conv_start"]
                        _require(
                            native_start <= start < head <= native_start + len(native["groups"][state]),
                            "native head extent differs",
                        )
                        value[: head - start].copy_(
                            native["groups"][state].flatten(1)[start - native_start : head - native_start]
                        )
                    if pred is not None:
                        _require(
                            start == 0 and len(value) - head == len(pred), "global compact prediction extent differs"
                        )
                        value[head:].copy_(pred[:, rank * width : (rank + 1) * width])
        del value
        for rank in range(world):
            target.publish("target", rank, source.config["generation"])
        return target, dict(
            format=fast.SCOPE,
            mapper_sha256=self.adapter_id,
            source_identity=self.mini["identity"],
            target_identity=self.small["identity"],
            memory=job["memory"],
            source_full_prompt_sha256=digest(ids),
            target_input_ids_sha256=digest(prefix),
            active_projections=len(self.weights),
            zero_memory_control=False,
            source_capture_scope="actual native global K/V pooled on GPU before HMA pages released",
            pooled_dtype="float32",
            reduction_device="source GPU",
            target_storage_dtype="bfloat16",
            tensor_serialization=False,
            tensor_hashing=False,
            source_generation=source.config["generation"],
            target_generation=target.config["generation"],
            cold_bulk=dict(
                pooled_h2d_copies=int(self.device.type == "cuda"),
                projected_d2h_copies=int(self.device.type == "cuda"),
                pooled_bytes=source.config["bytes"],
                projected_bytes=returned.numel() * returned.element_size(),
                target_only_storage=True,
                fresh_file_zero_guarantee=True,
                gemm_unchanged=True,
            ),
        )


class ResidentSelectiveBulk(selective.ResidentSelective, ResidentBulk):
    # Selective's cost/causal receipt wrapper delegates through super() to
    # ResidentBulk, keeping the same bounded source IDs and trained adapter ID.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_next = True

    def translate_pooled(self, job, source, heads, directory):
        actual, receipt = super().translate_pooled(job, source, heads, directory)
        if self.audit_next:
            self.audit_next = False
            began = time.perf_counter()
            baseline = object.__new__(selective.ResidentSelective)
            baseline.__dict__ = self.__dict__.copy()
            reference, _ = baseline.translate_pooled(
                job, source, heads, directory.with_name(directory.name + "-parity")
            )
            checked = elements = 0
            try:
                for key in actual.slots:
                    left, right = reference.tensor(key), actual.tensor(key)
                    _require(
                        torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)),
                        "actual first-transfer BF16 parity failed: " + key,
                    )
                    checked += 1
                    elements += left.numel()
                del left, right
            finally:
                left = right = None
                reference.close()
            receipt["cold_bulk"]["first_actual_transfer_parity"] = dict(
                all_states_all_ranks_bitwise_equal=True,
                checked_state_tensors=checked,
                checked_elements=elements,
                wall_ms=1000 * (time.perf_counter() - began),
                charged_inside_cold_clock=True,
                additional_model_requests=0,
            )
        return actual, receipt
