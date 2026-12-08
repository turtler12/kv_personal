"""Make a bounded Mini proposal from the full original question in the public final-text channel."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--tokens", type=int, default=32)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    jobs = plan["items"]
    _require(
        a.revision == plan["quality"]["config"]["arms"]["small"]["revision"] and 0 < a.tokens <= 128, "bad donor config"
    )
    llm = LLM(
        model=str(a.model),
        revision=a.revision,
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        async_scheduling=False,
        gpu_memory_utilization=0.85,
        max_num_seqs=8,
        max_model_len=max(len(j["boundary"]["input_ids"]) for j in jobs) + a.tokens + 2,
        max_num_batched_tokens=1024,
        enforce_eager=True,
        enable_chunked_prefill=True,
        language_model_only=True,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        seed=42,
    )
    tok = llm.get_tokenizer()
    reserved = [tok.convert_tokens_to_ids(s) for s in ["<|message_model|>", "<|content_text|>", "<|end_message|>"]]
    _require(reserved == [200001, 200004, 200010], "unexpected pinned Inkling channel IDs")
    a.output.mkdir(exist_ok=True, parents=True)
    sp = SamplingParams(max_tokens=a.tokens, temperature=0, seed=42, stop_token_ids=[reserved[-1]], detokenize=False)
    for off in range(0, len(jobs), 8):
        group = jobs[off : off + 8]
        req = []
        for job in group:
            ids = job["boundary"]["input_ids"]
            _require(ids[-1] == reserved[-1], "original prompt must close its user turn")
            req.append(ids + reserved[:2])
        outputs = llm.generate([TokensPrompt(prompt_token_ids=i) for i in req], sp, use_tqdm=False)
        for j, ids, result in zip(group, req, outputs, strict=True):
            _require(result.finished and list(result.prompt_token_ids) == ids, "different donor request")
            out = result.outputs[0]
            row = dict(
                uid=j["uid"],
                source_revision=a.revision,
                prompt_sha256=j["boundary"]["input_ids_sha256"],
                donor_input_ids_sha256=digest(ids),
                appended_channel_ids=reserved[:2],
                request_id=result.request_id,
                token_ids=list(out.token_ids),
                limit=a.tokens,
                finish_reason=out.finish_reason,
                text=tok.decode(list(out.token_ids), skip_special_tokens=True),
            )
            atomic_write(a.output / (digest(j["uid"]) + ".json"), row)
        print(off + len(group), flush=True)
    atomic_write(a.output / "complete.json", dict(n=len(jobs), plan_sha256=plan["plan_sha256"], limit=a.tokens))


if __name__ == "__main__":
    main()
