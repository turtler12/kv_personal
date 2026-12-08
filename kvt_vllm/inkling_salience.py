"""Rank source chunks with query-conditioned Mini global Q·K during its original full-prompt prefill."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require, from_model


def chunk_mass(q, k, chunk):
    """Mean conditional content-attention mass among document tokens, head-balanced."""
    nt, hkv, width = k.shape
    groups = q.shape[1] // hkv
    assert q.shape[1] == groups * hkv and nt > 0
    blocks = (nt + chunk - 1) // chunk
    total = torch.zeros(blocks, device=q.device)
    for window in q.split(8):
        logits = torch.einsum("qhrd,nhd->qhrn", window.reshape(-1, hkv, groups, width).float(), k.float()) * width**-0.5
        probs = logits.softmax(-1).mean((1, 2)).sum(0)
        total += torch.nn.functional.pad(probs, (0, blocks * chunk - nt)).reshape(blocks, chunk).sum(1)
    return total


class SalienceWorker(InklingRPCWorkerExtension):
    allowed_tensor_parallel_worlds = (1,)

    def probe_visits(self, global_visits):
        return global_visits[-4:]

    def inkling_salience_start(self, spec):
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        self.salience_spec = spec
        self.salience_parts = {}
        self.salience_kv_samples = {}
        if getattr(self, "salience_installed", False):
            return
        model = self.model_runner.get_model()
        geometry = from_model(model)
        _require(
            geometry.world in self.allowed_tensor_parallel_worlds and type(model).__name__ == "Inkling2LoopForConditionalGeneration",
            "unsupported pinned Mini tensor-parallel layout",
        )
        chosen = self.probe_visits(sorted(v.logical_visit for v in geometry.visits if v.window is None))
        self.salience_visits = chosen
        for physical, layer in enumerate(model.model.layers):
            visits = model.text_config.layer_visit_ids(physical)
            if not set(visits).intersection(chosen):
                continue

            def install(att, visits):
                old = att._fa4_attention

                def collect(md, cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes):
                    result = old(md, cache, q, rel_logits, out, lse, num_splits, use_scheduler, num_decodes)
                    spec = self.salience_spec
                    if spec is None:
                        return result
                    with gpu_sync_allowed():
                        stop = int(md.seq_lens[0])
                        begin = stop - md.num_actual_tokens
                        positions = [i for i in spec["q_positions"] if begin <= i < stop]
                        if not positions:
                            return result
                        which = next(
                            v for pi, v in enumerate(visits) if att._pass_cache(pi)[1].data_ptr() == cache.data_ptr()
                        )
                        if which not in self.salience_visits:
                            return result
                        _require(
                            md.num_actual_tokens == len(q) and num_decodes == 0, "expected single genuine Mini prefill"
                        )
                        key, value = att._split_kv_cache(cache)
                        pos = torch.arange(spec["head"], spec["end"], device=key.device)
                        page = key.shape[1]
                        blocks = md.block_table[0, (pos // page).long()].long()
                        _require(bool((blocks > 0).all()), "document global cache page missing")
                        if spec.get("verify_feature_samples") and which not in self.salience_kv_samples:
                            offsets = torch.linspace(0, len(pos) - 1, min(17, len(pos)), device=key.device).long()
                            rows = (blocks[offsets], pos[offsets] % page)
                            self.salience_kv_samples[which] = {
                                name: hashlib.sha256(t[rows].contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                                for name, t in (("k", key), ("v", value))
                            }
                        values = key[blocks, pos % page]
                        mass = chunk_mass(q[[i - begin for i in positions]], values, spec["chunk"])
                        self.salience_parts.setdefault(which, []).append((positions, mass.cpu()))
                    return result

                att._fa4_attention = collect

            install(layer.attn, visits)
        self.salience_installed = True

    def inkling_salience_end(self):
        spec = self.salience_spec
        self.salience_spec = None
        rows = []
        for visit in self.salience_visits:
            records = self.salience_parts[visit]
            _require(
                [p for positions, _ in records for p in positions] == spec["q_positions"], "missed query positions"
            )
            mass = sum(m for _, m in records) / len(spec["q_positions"])
            _require(abs(float(mass.sum()) - 1) < 1e-4, "invalid attention mass")
            rows.append(mass.tolist())
        result = {"visits": self.salience_visits, "mass": rows, **spec}
        if spec.get("verify_feature_samples"):
            _require(set(self.salience_kv_samples) == set(self.salience_visits), "missing physical donor samples")
            result["sampled_kv_sha256"] = self.salience_kv_samples
        return result


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    jobs = [j for j in plan["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    args = dict(
        model=str(a.model),
        revision=a.revision,
        worker_extension_cls="kvt_vllm.inkling_salience.SalienceWorker",
        tensor_parallel_size=1,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        max_num_batched_tokens=1024,
        enable_chunked_prefill=True,
        max_num_seqs=1,
        max_model_len=max(len(j["boundary"]["input_ids"]) for j in jobs) + 1,
        gpu_memory_utilization=0.85,
        language_model_only=True,
    )
    llm = LLM(**args)
    results = {}
    for j in jobs:
        b = j["boundary"]
        ids = b["input_ids"]
        end = j["prefix_length"]
        # Bound work for long choice lists, retain both early question tokens and the final query.
        n = len(ids) - end
        offsets = sorted(set(range(min(n, 32))) | set(range(max(0, n - 32), n)))
        positions = [end + o for o in offsets]
        spec = dict(
            head=b["native_head_tokens"], end=end, q_positions=positions, chunk=256, original_ids_sha256=digest(ids)
        )
        llm.collective_rpc("inkling_salience_start", args=(spec,))
        llm.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            SamplingParams(temperature=0, max_tokens=1, detokenize=False),
            use_tqdm=False,
        )
        results[j["uid"]] = llm.collective_rpc("inkling_salience_end")[0]
        atomic_write(a.output, dict(plan_sha256=plan["plan_sha256"], source_revision=a.revision, items=results))
        print(j["uid"], flush=True)


if __name__ == "__main__":
    main()
