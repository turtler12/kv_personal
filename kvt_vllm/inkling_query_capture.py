"""Collect sampled native Small queries from the released H100 attention kernel in a dedicated teacher process."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import VERSION, _require, verify_source


class TeacherQueries(InklingRPCWorkerExtension):
    def inkling_begin_queries(self, uid, length, stride):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        verify_source(importlib.metadata.distribution("vllm").locate_file("vllm"), VERSION)
        model = self.model_runner.get_model()
        _require(
            type(model).__name__ == "Inkling2ForConditionalGeneration" and get_tensor_model_parallel_world_size() == 8,
            "query probes require native Small TP8",
        )
        self.query_rank = get_tensor_model_parallel_rank()
        self.query_capture = (uid, length, stride, {})
        if getattr(self, "query_wrapped", False):
            return
        self.query_wrapped = True
        for visit, layer in enumerate(model.model.layers):
            att = layer.attn

            def install(att, visit):
                original = att._attention
                fa4 = att._fa4_attention
                current = {}

                def pre(positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output, pass_idx=0):
                    capture = self.query_capture
                    if capture is not None:
                        n = len(positions)
                        with gpu_sync_allowed():
                            rows = torch.where(positions % stride == 0)[0]
                            pos = positions[rows].long()
                            head = ((pos // stride + visit) % att.num_heads).long()
                            raw = r.view(n, att.num_heads, att.d_rel)[rows, head].float() * att.r_scale[head].float()
                            raw = raw * (att.rel_clip / (raw.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
                            if tau is not None:
                                raw = raw.bfloat16().float() * tau.reshape(n, -1)[rows, :1]
                            current.update(
                                rows=rows,
                                head=head,
                                positions=pos.cpu(),
                                relative=raw.bfloat16().cpu(),
                                sinks=sinks.reshape(n, -1)[rows, head].cpu(),
                            )
                    return original(positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output, pass_idx)

                def after(md, cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
                    if self.query_capture is not None:
                        _require(num_decodes == 0, "teacher probe accepts prefill only")
                        with gpu_sync_allowed():
                            entry = dict(
                                positions=current["positions"],
                                relative=current["relative"],
                                sinks=current["sinks"],
                                q=q[current["rows"], current["head"]].cpu(),
                            )
                            self.query_capture[3].setdefault(visit, []).append(entry)
                    return fa4(md, cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)

                att._attention = pre
                att._fa4_attention = after

            install(att, visit)

    def inkling_end_queries(self, root):
        uid, length, stride, rows = self.query_capture
        self.query_capture = None
        _require(len(rows) == 48, "missed target attention visit")
        model = self.model_runner.get_model()
        combined = {}
        for visit, chunks in rows.items():
            record = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
            _require(
                torch.equal(record["positions"], torch.arange(0, length, stride)),
                "native teacher sample extent mismatch",
            )
            _require(
                all(torch.isfinite(record[k]).all() for k in ("q", "relative", "sinks")), "nonfinite teacher query"
            )
            combined[visit] = record
        bases = [layer.attn.rel_logits_proj.detach().cpu() for layer in model.model.layers]
        path = Path(root) / (digest(uid) + f".rank{self.query_rank}.pt")
        atomic_write(
            path,
            dict(uid=uid, rank=self.query_rank, length=length, stride=stride, visits=combined, bases=bases),
            tensor=True,
        )
        return dict(rank=self.query_rank, bytes=path.stat().st_size)


def main():
    import vllm
    from vllm.inputs import TokensPrompt

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("documents", "output", "model"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--stride", type=int, default=64)
    args = p.parse_args()
    docs = [json.loads(x) for x in args.documents.read_text().splitlines()]
    _require(
        len({d["id"] for d in docs}) == len(docs) and all(len(d["input_ids"]) >= args.length for d in docs),
        "invalid documents",
    )
    args.output.mkdir(exist_ok=True, parents=True)
    engine = vllm.LLM(
        model=str(args.model),
        revision=args.revision,
        tensor_parallel_size=8,
        worker_extension_cls="kvt_vllm.inkling_query_capture.TeacherQueries",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        max_num_seqs=1,
        max_model_len=args.length + 1,
        max_num_batched_tokens=1024,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.96,
        language_model_only=True,
        seed=42,
    )
    for doc in docs:
        marker = args.output / (digest(doc["id"]) + ".json")
        ids = doc["input_ids"][: args.length]
        if marker.exists():
            _require(json.loads(marker.read_text())["prompt_sha256"] == digest(ids), "incompatible prior capture")
            continue
        engine.collective_rpc("inkling_begin_queries", args=(doc["id"], len(ids), args.stride))
        engine.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            vllm.SamplingParams(max_tokens=1, temperature=0, detokenize=False),
            use_tqdm=False,
        )
        ranks = engine.collective_rpc("inkling_end_queries", args=(str(args.output),))
        _require(sorted(x["rank"] for x in ranks) == list(range(8)), "missing teacher rank")
        atomic_write(
            marker,
            dict(uid=doc["id"], split=doc["split"], revision=args.revision, prompt_sha256=digest(ids), ranks=ranks),
        )
        print(doc["id"], flush=True)


if __name__ == "__main__":
    main()
