"""Diagnostic-only native query/readout capture on explicit original prompt rows."""

import importlib.metadata
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import VERSION, _require, verify_source

GLOBAL_VISITS = (5, 11, 17, 23, 29, 35, 41, 47)


def compact_bias(rows, origins, positions, key_positions):
    """Unshear actual kernel bias rows at arbitrary original key positions."""
    columns = key_positions[None] - origins[:, None]
    distance = positions[:, None] - key_positions[None]
    visible = distance >= 0
    inside = visible & (distance < rows.shape[-1] - 256)
    selected = rows.gather(-1, columns[:, None].expand(-1, rows.shape[1], -1).clamp(0, rows.shape[-1] - 1))
    return selected.float().masked_fill(~inside[:, None], 0).masked_fill(~visible[:, None], -torch.inf)


class TailQueryMixin:
    """Mix into the pinned Small TP8 worker; ordinary requests stay unarmed."""

    def inkling_begin_tail_queries(self, uid, prompt_length, query_positions, purpose="train", input_ids_sha256=None):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        verify_source(importlib.metadata.distribution("vllm").locate_file("vllm"), VERSION)
        _require(purpose in {"train", "oracle"}, "query capture is diagnostic only")
        _require(type(prompt_length) is int and prompt_length > 1, "invalid prompt extent")
        _require(
            0 < len(query_positions) <= 32
            and query_positions == sorted(set(query_positions))
            and all(type(p) is int and 0 <= p < prompt_length for p in query_positions),
            "require up to32 unique original query positions",
        )
        _require(getattr(self, "tail_query_spec", None) is None, "query capture already armed")
        model = self.model_runner.get_model()
        _require(
            type(model).__name__ == "Inkling2ForConditionalGeneration" and get_tensor_model_parallel_world_size() == 8,
            "requires native Small TP8",
        )
        self.tail_query_rank = get_tensor_model_parallel_rank()
        self.tail_query_spec = dict(
            uid=uid,
            prompt_length=prompt_length,
            query_positions=query_positions,
            purpose=purpose,
            input_ids_sha256=input_ids_sha256,
        )
        self.tail_query_records = {}
        if getattr(self, "tail_queries_installed", False):
            return
        for visit in GLOBAL_VISITS:
            att = model.model.layers[visit].attn
            _require(not att.is_local and att.num_kv_heads == 1, "expected one global KV head perrank")

            def install(att, visit):
                original, kernel = att._attention, att._fa4_attention
                current = {}

                def before(positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx=0):
                    if self.tail_query_spec is not None:
                        current.update(positions=positions, sinks=sinks.reshape(len(positions), -1))
                    return original(positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx)

                def after(md, cache, q, rel, out, lse, splits, scheduler, decodes):
                    result = kernel(md, cache, q, rel, out, lse, splits, scheduler, decodes)
                    spec = self.tail_query_spec
                    if spec is None:
                        return result
                    with gpu_sync_allowed():
                        _require(decodes == 0 and len(md.seq_lens) == 1, "one native prefill only")
                        stop, n = int(md.seq_lens[0]), md.num_actual_tokens
                        positions = current["positions"][:n]
                        _require(
                            stop <= spec["prompt_length"]
                            and torch.equal(positions, torch.arange(stop - n, stop, device=positions.device)),
                            "query positions differ",
                        )
                        wanted = torch.tensor(spec["query_positions"], device=positions.device)
                        rows = torch.where(torch.isin(positions, wanted))[0]
                        if not len(rows):
                            return result
                        sinks = current["sinks"][rows].float()
                        logsumexp = lse[:, rows].T.float()
                        _require(sinks.shape == logsumexp.shape == q[rows].shape[:2], "queryhead geometry differs")
                        tile_end = ((rows // 128 + 1) * 128).clamp(max=n)
                        origins = ((stop - n + tile_end + 127) // 128) * 128 - rel.shape[-1]
                        keys = origins[:, None] + torch.arange(rel.shape[-1], device=origins.device)[None]
                        distance = positions[rows, None] - keys
                        meaningful = (keys >= 0) & (distance >= 0) & (distance < rel.shape[-1] - 256)
                        stored_bias = rel[rows].masked_fill(~meaningful[:, None], 0)
                        record = dict(
                            positions=positions[rows].cpu(),
                            q=q[rows].cpu(),
                            sinks=sinks.cpu(),
                            raw_kernel_output=out[rows].cpu(),
                            lse=logsumexp.cpu(),
                            target=(out[rows].float() * torch.sigmoid(logsumexp - sinks)[..., None]).cpu(),
                            bias_rows=stored_bias.cpu(),
                            bias_key_origins=origins.cpu(),
                        )
                        self.tail_query_records.setdefault(visit, []).append(record)
                    return result

                att._attention, att._fa4_attention = before, after

            install(att, visit)
        self.tail_queries_installed = True

    def inkling_end_tail_queries(self, output_dir):
        spec, self.tail_query_spec = self.tail_query_spec, None
        _require(spec is not None and set(self.tail_query_records) == set(GLOBAL_VISITS), "missing native query visits")
        visits = {}
        for visit, chunks in self.tail_query_records.items():
            row = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
            _require(
                torch.equal(row["positions"], torch.tensor(spec["query_positions"])), "missing/repeated query positions"
            )
            _require(
                all(torch.isfinite(row[k]).all() for k in ("q", "sinks", "target", "lse", "bias_rows")),
                "nonfinite query/readout capture",
            )
            visits[visit] = row
        path = Path(output_dir) / (digest(spec["uid"]) + f".rank{self.tail_query_rank}.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        _require(not path.exists(), "query artifact already exists")
        atomic_write(
            path,
            dict(
                **spec,
                rank=self.tail_query_rank,
                visits=visits,
                all_query_heads=True,
                model_revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c",
                source_sha256=file_digest(Path(__file__)),
                target_semantics="actual_native_kernel_output_times_native_sink_factor_before_gate",
            ),
            tensor=True,
        )
        self.tail_query_records = {}
        return dict(rank=self.tail_query_rank, file=path.name, sha256=file_digest(path), bytes=path.stat().st_size)
