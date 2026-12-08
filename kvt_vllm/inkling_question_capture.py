"""Dedicated TP8 native readouts for the frozen question-residual experiment.

Collect head zero of each rank's one KV head, on the final64 aligned tokens.
Targets are actual kernel outputs with the native sink factor, before output gate.
Student exports include actual post-convolution K/V and sheared kernel bias.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import VERSION, _require, verify_source

VISITS = (5, 11, 17, 23, 29, 35, 41, 47)


def unshear_bias(relative, rows, past, query_length, key_length):
    """Read exact H100 prologue bias, following pinned attention_sm90.py."""
    keys = torch.arange(key_length, device=relative.device)
    extent = relative.shape[-1] - 256
    tile_end = ((rows // 128 + 1) * 128).clamp(max=query_length)
    base = ((past + tile_end + 127) // 128) * 128 - relative.shape[-1]
    columns = keys[None] - base[:, None]
    distance = (past + rows)[:, None] - keys[None]
    visible = distance >= 0
    inside = visible & (distance < extent)
    result = relative[rows[:, None], 0, columns.clamp(0, relative.shape[-1] - 1)].float()
    return result.masked_fill(~inside, 0).masked_fill(~visible, float("-inf"))


class ResidualReadouts(InklingRPCWorkerExtension):
    def inkling_residual_begin(self, uid, input_hash, length, student):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        verify_source(importlib.metadata.distribution("vllm").locate_file("vllm"), VERSION)
        model = self.model_runner.get_model()
        _require(
            type(model).__name__ == "Inkling2ForConditionalGeneration" and get_tensor_model_parallel_world_size() == 8,
            "requires pinned Small TP8",
        )
        _require(getattr(self, "residual_spec", None) is None, "capture already armed")
        self.residual_rank = get_tensor_model_parallel_rank()
        self.residual_spec = dict(uid=uid, input_ids_sha256=input_hash, length=length, student=student)
        self.residual_rows = {}
        if getattr(self, "residual_installed", False):
            return
        for visit in VISITS:
            att = model.model.layers[visit].attn
            _require(not att.is_local and att.num_kv_heads == 1, "expected one global KV head per rank")

            def install(att, visit):
                original, kernel = att._attention, att._fa4_attention
                current = {}

                def pre(positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx=0):
                    if self.residual_spec is not None:
                        current["positions"] = positions
                        current["sinks"] = sinks.reshape(len(positions), -1)[:, 0]
                    return original(positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx)

                def collect(md, cache, q, rel, out, lse, splits, scheduler, decodes):
                    result = kernel(md, cache, q, rel, out, lse, splits, scheduler, decodes)
                    spec = self.residual_spec
                    if spec is None:
                        return result
                    with gpu_sync_allowed():
                        _require(decodes == 0 and len(md.seq_lens) == 1, "one prefill request, no decode")
                        stop, n = int(md.seq_lens[0]), md.num_actual_tokens
                        positions = current["positions"][:n]
                        _require(
                            torch.equal(positions, torch.arange(stop - n, stop, device=positions.device)),
                            "unexpected scheduler positions",
                        )
                        rows = torch.where(positions >= spec["length"] - 64)[0]
                        if not len(rows):
                            return result
                        _require(stop <= spec["length"], "capture exceeded frozen prompt")
                        sink = current["sinks"][rows].float()
                        record = dict(
                            positions=positions[rows].cpu(),
                            q=q[rows, 0].cpu(),
                            sinks=sink.cpu(),
                            raw_kernel_output=out[rows, 0].cpu(),
                            lse=lse[0, rows].cpu(),
                        )
                        record["target"] = (out[rows, 0].float() * torch.sigmoid(lse[0, rows] - sink)[:, None]).cpu()
                        if spec["student"]:
                            record["bias"] = unshear_bias(rel, rows, stop - n, n, stop).cpu()
                            key, value = att._split_kv_cache(cache)
                            pos = torch.arange(stop, device=key.device)
                            blocks = md.block_table[0, pos // key.shape[1]].long()
                            _require(bool((blocks > 0).all()), "missing real student cache page")
                            record["key"] = key[blocks, pos % key.shape[1], 0].cpu()
                            record["value"] = value[blocks, pos % value.shape[1], 0].cpu()
                        self.residual_rows.setdefault(visit, []).append(record)
                    return result

                att._attention, att._fa4_attention = pre, collect

            install(att, visit)
        self.residual_installed = True

    def inkling_residual_end(self, root):
        spec, self.residual_spec = self.residual_spec, None
        _require(set(self.residual_rows) == set(VISITS), "missing native attention visit")
        visits = {}
        for visit, chunks in self.residual_rows.items():
            positions = torch.cat([c["positions"] for c in chunks])
            _require(
                torch.equal(positions, torch.arange(spec["length"] - 64, spec["length"])),
                "missing/replayed native suffix positions",
            )
            row = {
                k: torch.cat([c[k] for c in chunks])
                for k in ("positions", "q", "sinks", "raw_kernel_output", "lse", "target")
            }
            if spec["student"]:
                # A final64 may cross a chunk boundary. Pad only masked future columns.
                row["bias"] = torch.cat(
                    [
                        torch.nn.functional.pad(
                            c["bias"], (0, spec["length"] - c["bias"].shape[1]), value=float("-inf")
                        )
                        for c in chunks
                    ]
                )
                row["key"], row["value"] = chunks[-1]["key"], chunks[-1]["value"]
            _require(all(torch.isfinite(row[k]).all() for k in ("q", "sinks", "target", "lse")), "nonfinite readout")
            visits[visit] = row
        path = Path(root) / (digest(spec["uid"]) + f".rank{self.residual_rank}.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        _require(not path.exists(), "readout file already exists")
        atomic_write(
            path,
            dict(
                **spec,
                rank=self.residual_rank,
                visits=visits,
                target_semantics="actual_native_kernel_output_times_native_sink_factor_before_gate",
            ),
            tensor=True,
        )
        return dict(rank=self.residual_rank, file=path.name, sha256=file_digest(path), bytes=path.stat().st_size)
