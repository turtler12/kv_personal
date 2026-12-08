"""Use Mini as a feature extractor; stop after 24 verified visits and discard the unused sampler output."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_salience import SalienceWorker
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


class EndOfFeatures(Exception):
    pass


class EarlyWorker(SalienceWorker):
    def probe_visits(self, global_visits):
        _require(global_visits[:4] == [5, 11, 17, 23], "unexpected Mini early global visits")
        return global_visits[:4]

    def inkling_early_mode(self, cut):
        model = self.model_runner.get_model()
        inner = model.model
        if not getattr(self, "early_installed", False):
            _require(
                type(inner).__name__ == "Inkling2LoopModel"
                and not inner.aux_hidden_state_layers
                and hashlib.sha256(Path(inspect.getfile(type(inner))).read_bytes()).hexdigest()
                == "56ee5d67f7db0a585566eb508633756d2842fa6fb575ecc3c90c3b5acc040ae6",
                "unknown donor loop",
            )
            native_forward = inner.forward
            native_visit = inner._run_layer

            def visit(i, p, *args, **kwargs):
                logical = model.text_config.layer_visit_ids(i)[p]
                _require(logical == len(self.current_visits), "donor visit order changed")
                out = native_visit(i, p, *args, **kwargs)
                self.current_visits.append(logical)
                if self.early_cut and logical == 23:
                    raise EndOfFeatures()
                return out

            def forward(positions, inputs_embeds):
                self.current_visits = []
                try:
                    result = native_forward(positions, inputs_embeds)
                except EndOfFeatures:
                    # vLLM expects a return tensor. The sampler token from this feature-only request is discarded.
                    result = inputs_embeds
                expected = 24 if self.early_cut else 48
                _require(self.current_visits == list(range(expected)), "unverified donor depth")
                self.early_steps.append(dict(tokens=len(positions), visits=expected))
                return result

            inner._run_layer = visit
            inner.forward = forward
            self.early_installed = True
        self.early_steps = []
        self.early_cut = bool(cut)

    def inkling_early_steps(self):
        return self.early_steps


def run(a):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    jobs = [j for j in plan["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    llm = LLM(
        model=str(a.model),
        revision=a.revision,
        tensor_parallel_size=1,
        worker_extension_cls="kvt_vllm.inkling_early_donor.EarlyWorker",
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

    def extract(job, cut):
        b = job["boundary"]
        ids = b["input_ids"]
        end = job["prefix_length"]
        n = len(ids) - end
        off = sorted(set(range(min(32, n))) | set(range(max(0, n - 32), n)))
        spec = dict(
            head=b["native_head_tokens"],
            end=end,
            q_positions=[end + i for i in off],
            chunk=256,
            verify_feature_samples=job["uid"] == jobs[0]["uid"],
            original_ids_sha256=digest(ids),
        )
        llm.collective_rpc("inkling_early_mode", args=(cut,))
        llm.collective_rpc("inkling_salience_start", args=(spec,))
        result = llm.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            SamplingParams(temperature=0, max_tokens=1, detokenize=False),
            use_tqdm=False,
        )[0]
        _require(result.finished and list(result.prompt_token_ids) == ids, "different feature input")
        steps = llm.collective_rpc("inkling_early_steps")[0]
        _require(sum(v["tokens"] for v in steps) == len(ids), "feature prefill omitted or repeated input positions")
        o = llm.collective_rpc("inkling_salience_end")[0]
        return dict(o, actual_steps=steps)

    reference = extract(jobs[0], False)
    rows = {}
    for j in jobs:
        o = extract(j, True)
        if not rows:
            dif = max(
                abs(x - y)
                for xrow, yrow in zip(reference["mass"], o["mass"], strict=True)
                for x, y in zip(xrow, yrow, strict=True)
            )
            _require(dif < 1e-5, "early attention differs from same first 24 native visits")
            _require(reference["sampled_kv_sha256"] == o["sampled_kv_sha256"], "early physical K/V differs from native")
            parity = dict(
                sampled_kv_sha256=o["sampled_kv_sha256"],
                uid=j["uid"],
                max_attention_mass_error=dif,
                full_steps=reference["actual_steps"],
                truncated_steps=o["actual_steps"],
            )
        rows[j["uid"]] = o
        atomic_write(
            a.output,
            dict(
                source_revision=a.revision,
                plan_sha256=plan["plan_sha256"],
                items=rows,
                donor_policy="first24-feature-only",
                parity=parity,
            ),
        )
        print(j["uid"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "plan", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--revision", required=True)
    run(p.parse_args())
