"""Decode the same native opening and suffix with the translated document removed."""

import argparse
import copy
from pathlib import Path
from types import SimpleNamespace

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_fixed_tail_quality import score
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save


def shorten(job):
    boundary = job["boundary"]
    ids = boundary["input_ids"]
    h, end = boundary["native_head_tokens"], job["prefix_length"]
    assert 0 < h < end < len(ids) and digest(ids) == boundary["input_ids_sha256"]
    short = ids[:h] + ids[end:]
    result = copy.deepcopy(job)
    result["boundary"].update(
        input_ids=short,
        input_ids_sha256=digest(short),
        mapped_context_tokens=0,
        prompt_tokens=len(short),
        prompt_sha256=digest({"source": boundary["prompt_sha256"], "kept": [[0, h], [end, len(ids)]]}),
    )
    return result, [[0, h], [end, len(ids)]]


def run(engine, plan, output, revision, *, full=False, width=4):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    llm, info = engine
    pilot.check_plan(plan)
    assert info["identity"]["model_revision"] == revision and not output.exists()
    jobs = plan["items"]
    assert jobs and width in (4, 8)
    inputs, kept, params = [], [], []
    for j in jobs:
        sj, ranges = (j, [[0, len(j["boundary"]["input_ids"])]]) if full else shorten(j)
        inputs.append(sj)
        kept.append(ranges)
        opts = dict(j["generation"])
        assert opts.pop("chat_template_kwargs", None) in (None, {"reasoning_effort": "none"})
        assert opts.pop("reasoning_effort", None) in (None, "none")
        params.append(SamplingParams(**opts, skip_special_tokens=False, spaces_between_special_tokens=False))
    prompts = [TokensPrompt(prompt_token_ids=x["boundary"]["input_ids"]) for x in inputs]
    returned = []
    batch_sizes = []
    for start in range(0, len(jobs), width):
        batch = prompts[start : start + width]
        returned.extend(llm.generate(batch, params[start : start + width], use_tqdm=False))
        batch_sizes.append(len(batch))
    rows = []
    for orig, small, ranges, result in zip(jobs, inputs, kept, returned, strict=True):
        ids = small["boundary"]["input_ids"]
        assert result.finished and list(result.prompt_token_ids) == ids and len(result.outputs) == 1
        parsed = pilot.parsed_quality(llm, small, result.outputs[0], revision)
        # The input was assembled directly from token IDs. Record its actual decoded text.
        rendered = llm.get_tokenizer().decode(ids, skip_special_tokens=False)
        import hashlib

        parsed["rendered_prompt_sha256"] = hashlib.sha256(rendered.encode()).hexdigest()
        rec = dict(
            uid=orig["uid"],
            original_input_ids_sha256=orig["boundary"]["input_ids_sha256"],
            original_prompt_tokens=len(orig["boundary"]["input_ids"]),
            actual_input_ids=ids,
            actual_input_ids_sha256=digest(ids),
            kept_original_ranges=ranges,
            middle_tokens_removed=0 if full else ranges[1][0] - ranges[0][1],
            response=parsed,
            generation=orig["generation"],
            model_revision=revision,
            request_id=result.request_id,
        )
        rec["scoring"] = score(plan, orig, rec, full_budget=True)
        assert rec["scoring"]["score_status"] == "scored"
        rows.append(rec)
    save(
        output,
        dict(
            complete=True,
            scope="native Small complete original prompt"
            if full
            else "native Small fixed opening and suffix only, compressed positions",
            plan_sha256=plan["plan_sha256"],
            fixed_policy=plan["repair_policy"],
            submitted_batch_sizes=batch_sizes,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "engine-config", "model", "receiver-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    a = p.parse_args()
    s = SimpleNamespace(
        arm="big",
        tp=8,
        batch_tokens=2048,
        gpu_memory_utilization=0.96,
        quality_batch=4,
        model=str(a.model),
        revision=a.revision,
        engine_config=a.engine_config,
        max_model_len=None,
    )
    plan = read(a.plan)
    run(pilot.open_engine(s, a.receiver_root, plan), plan, a.output, a.revision)
