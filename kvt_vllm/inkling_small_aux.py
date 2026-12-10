"""Native Small auxiliary through global visit5 or11 KV construction.

Stop before the last global attention readout. Earlier native blocks and their
persistent states remain exact. Ordinary unarmed requests remain full Small.
"""

import hashlib
import inspect
from pathlib import Path

import torch

from kvt_vllm.inkling_layer_stitch import MODEL_SHA
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import InklingWorkerState, _require, from_model


class AuxKVComplete(Exception):
    pass


class SmallAuxMixin:
    def inkling_aux_begin(
        self, uid, length, ids_sha256, truncate=True, capture=True, anchor_visit=5, capture_early=False
    ):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        _require(getattr(self, "small_aux_spec", None) is None, "auxiliary already armed")
        _require(type(length) is int and length > 0 and anchor_visit in (5, 11, 17), "invalid auxiliary extent")
        model = self.model_runner.get_model().model
        _require(
            type(model).__name__ == "Inkling2Model" and not model.aux_hidden_state_layers,
            "auxiliary requires ordinary Small",
        )
        _require(
            hashlib.sha256(Path(inspect.getfile(type(model))).read_bytes()).hexdigest() == MODEL_SHA,
            "native Small source changed",
        )
        self.small_aux_spec = dict(
            uid=uid,
            length=length,
            input_ids_sha256=ids_sha256,
            truncate=bool(truncate),
            capture=bool(capture),
            anchor_visit=anchor_visit,
            capture_early=bool(capture_early),
        )
        self.small_aux_rank = get_tensor_model_parallel_rank()
        self.small_aux_world = get_tensor_model_parallel_world_size()
        self.small_aux_chunks = {v: [] for v in range(5, anchor_visit + 1, 6)}
        self.small_aux_trace, self.small_aux_early = [], None
        if getattr(self, "small_aux_installed", False):
            return
        native = model.forward
        current = {}
        for i, layer in enumerate(model.layers):

            def pre(module, args, kwargs, visit=i):
                if self.small_aux_spec is not None:
                    self.small_aux_current_visits.append(visit)

            layer.attn.register_forward_pre_hook(pre, with_kwargs=True)

        def capture_boundary(visit, md, cache):
            spec = self.small_aux_spec
            if spec is None or visit > spec["anchor_visit"]:
                return
            with gpu_sync_allowed():
                _require(len(md.seq_lens) == 1, "auxiliary must be one prompt")
                n, stop = md.num_actual_tokens, int(md.seq_lens[0])
                start = stop - n
                _require(stop <= spec["length"] and start == current["start"], "auxiliary original positions changed")
                _require(
                    self.small_aux_current_visits == list(range(visit + 1)), "unexpected auxiliary layer traversal"
                )
                if spec["capture"]:
                    blocks, slots = InklingWorkerState._slots(cache, md.block_table[0], start, stop)
                    rows = cache[blocks, :, slots, :].detach().cpu()
                    _require(rows.shape[-1] == 256, "unexpected global key/value width")
                    self.small_aux_chunks[visit].append(
                        dict(start=start, stop=stop, k=rows[..., :128].clone(), v=rows[..., 128:].clone())
                    )
                if visit == spec["anchor_visit"]:
                    self.small_aux_trace.append(
                        dict(
                            start=start,
                            stop=stop,
                            complete_blocks=visit,
                            complete_local_blocks=visit - visit // 6,
                            completed_global_attention_visits=list(range(5, visit, 6)),
                            constructed_global_kv_visit=visit,
                            final_global_attention_executed=not spec["truncate"],
                        )
                    )
                    if spec["capture_early"] and stop == spec["length"]:
                        from vllm.forward_context import get_forward_context

                        bridge = from_model(self.model_runner.get_model())
                        early = InklingWorkerState(bridge.visits[:visit], rank=bridge.rank, world=bridge.world)
                        metadata = get_forward_context().attn_metadata
                        names = [name for v in early.visits for name in (v.attention_name, v.convolution_name)]
                        tables = {name: metadata[name].block_table[0] for name in names}
                        self.small_aux_early = early.export_request(tables, stop, request_id=spec["uid"])
            if visit == spec["anchor_visit"] and spec["truncate"]:
                raise AuxKVComplete()

        def install(visit):
            att = model.layers[visit].attn
            _require(not att.is_local, "auxiliary boundary must be global")
            kernel, decode = att._fa4_attention, att._decode_attention

            def boundary(md, cache, *args, **kwargs):
                capture_boundary(visit, md, cache)
                return kernel(md, cache, *args, **kwargs)

            def decode_boundary(md, cache, *args, **kwargs):
                # A final one-token prefill chunk uses the native decode kernel.
                capture_boundary(visit, md, cache)
                return decode(md, cache, *args, **kwargs)

            att._fa4_attention, att._decode_attention = boundary, decode_boundary

        for visit in (5, 11, 17):
            install(visit)

        def forward(positions, inputs_embeds):
            spec = self.small_aux_spec
            if spec is None:
                return native(positions, inputs_embeds)
            self.small_aux_current_visits = []
            with gpu_sync_allowed():
                start = sum(row["stop"] - row["start"] for row in self.small_aux_trace)
                _require(
                    torch.equal(positions, torch.arange(start, start + len(positions), device=positions.device)),
                    "auxiliary positions are not contiguous",
                )
                current["start"] = start
            try:
                result = native(positions, inputs_embeds)
            except AuxKVComplete:
                _require(spec["truncate"], "unexpected auxiliary exit")
                result = inputs_embeds
            expected = list(range(spec["anchor_visit"] + 1 if spec["truncate"] else 48))
            _require(self.small_aux_current_visits == expected, "auxiliary executed unexpected layers")
            return result

        model.forward = forward
        self.small_aux_installed = True

    def inkling_aux_end(self, directory):
        spec, self.small_aux_spec = self.small_aux_spec, None
        _require(
            spec is not None and sum(r["stop"] - r["start"] for r in self.small_aux_trace) == spec["length"],
            "auxiliary omitted original tokens",
        )
        result = dict(
            **spec,
            rank=self.small_aux_rank,
            world=self.small_aux_world,
            trace=self.small_aux_trace,
            source_sha256=file_digest(Path(__file__)),
        )
        if spec["capture"]:
            banks = {
                v: {key: torch.cat([r[key] for r in chunks]) for key in ("k", "v")}
                for v, chunks in self.small_aux_chunks.items()
            }
            _require(
                all(
                    len(t) == spec["length"] and torch.isfinite(t).all()
                    for bank in banks.values()
                    for t in bank.values()
                ),
                "invalid native auxiliary K/V",
            )
            _require(not spec["capture_early"] or self.small_aux_early is not None, "missing native early state")
            p = Path(directory) / (digest(spec["uid"]) + f".rank{self.small_aux_rank}.pt")
            p.parent.mkdir(parents=True, exist_ok=True)
            _require(not p.exists(), "auxiliary output exists")
            atomic_write(
                p, dict(**result, **banks[5], global_banks=banks, early_states=self.small_aux_early), tensor=True
            )
            result.update(path=str(p), sha256=file_digest(p), bytes=p.stat().st_size)
        self.small_aux_chunks, self.small_aux_trace, self.small_aux_early = {}, [], None
        return result
