"""Score frozen option continuations under the native or translated Inkling cache."""

import argparse
import json
import math
import time
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import atomic_write, digest, verify_ranks


def score_option(ids, start, result):
    if not result.finished or list(result.prompt_token_ids) != ids:
        raise ValueError("choice prompt changed or did not finish")
    values = result.prompt_logprobs
    if len(values) != len(ids) or start < 1 or start >= len(ids):
        raise ValueError("missing frozen option continuation")
    probabilities = []
    for pos in range(start, len(ids)):
        if values[pos] is None or ids[pos] not in values[pos]:
            raise ValueError("option token missing from prompt logprobs")
        value = float(values[pos][ids[pos]].logprob)
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError("invalid option log probability")
        probabilities.append(value)
    return -sum(probabilities) / len(probabilities)


def score_mapped_group(args, llm, identity, mapping, group):
    """Teacher-force options with output logprobs; prompt logprobs disable external KV in pinned vLLM."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prepared = []
    for job, base, spec, scores in group:
        entry = mapping["items"][job["uid"]]
        artifact = entry["artifact"]
        n = job["prefix_length"]
        refs = verify_ranks(args.engine_root, artifact, identity, n, digest(base[:n]), args.tp)
        nodes = {}
        for opt in spec["option_ids"]:
            for pos, token in enumerate(opt):
                nodes.setdefault(tuple(opt[:pos]), set()).add(token)
        prepared.append((base, spec, scores, artifact, n, refs, list(nodes.items()), {}))

    # Distinct UIDs can share a prompt prefix/cache on some benchmarks. An
    # artifact gets one live request at a time so its worker receipt is unambiguous.
    seen = set()
    for item in prepared:
        if item[3] in seen:
            if len(group) == 1:
                raise ValueError("duplicate cache artifact")
            for single in group:
                score_mapped_group(args, llm, identity, mapping, [single])
            return
        seen.add(item[3])
    for step in range(max(len(item[6]) for item in prepared)):
        jobs, prompts, params = [], [], []
        for base, _, _, artifact, n, refs, nodes, results in prepared:
            if step >= len(nodes):
                continue
            prefix, tokens = nodes[step]
            ids = base + list(prefix)
            transfer = dict(inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=n)
            params.append(
                SamplingParams(
                    temperature=1.0,
                    seed=42,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=1,
                    detokenize=False,
                    logprob_token_ids=sorted(tokens),
                    extra_args={"kv_transfer_params": transfer},
                )
            )
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            jobs.append((ids, prefix, tokens, artifact, n, refs, results))
        started = time.time_ns()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        for (ids, prefix, tokens, artifact, n, refs, results), output in zip(jobs, outputs, strict=True):
            if not output.finished or list(output.prompt_token_ids) != ids:
                raise ValueError("incorrect teacher-forced prompt")
            internal = pilot.loaded_request_id(output, artifact, n, len(ids))
            proof = pilot.verify_loaded(
                args.engine_root, artifact, refs, dict(prefix_length=n, boundary=dict(input_ids=ids)), internal, started
            )
            values = output.outputs[0].logprobs[0]
            for token in tokens:
                lp = float(values[token].logprob)
                if not math.isfinite(lp) or lp > 1e-5:
                    raise ValueError("invalid next-token log probability")
                results[prefix, token] = dict(
                    token_id=token, logprob=lp, request_id=output.request_id, load_receipts=proof
                )
    for _, spec, scores, _, _, _, _, results in prepared:
        for opt in spec["option_ids"]:
            tokens = [results[tuple(opt[:i]), t] for i, t in enumerate(opt)]
            scores.append(
                dict(
                    mean_token_nll=-sum(t["logprob"] for t in tokens) / len(tokens),
                    score_path="teacher_forced",
                    tokens=tokens,
                )
            )


def run(args, engine=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    plan = json.loads(args.plan.read_text())
    options = json.loads(args.options.read_text())
    jobs = plan["items"]
    if len({j["uid"] for j in jobs}) != len(jobs) or any(j["uid"] not in options for j in jobs):
        raise ValueError("choice inputs disagree")
    transfers = None
    if args.mapping:
        transfers = json.loads(args.mapping.read_text())
        if transfers["plan_sha256"] != plan["plan_sha256"]:
            raise ValueError("foreign mapped plan")
    records = []
    for j in jobs:
        uid = j["uid"]
        spec = options[uid]
        ids = j["boundary"]["input_ids"]
        opts = spec["option_ids"]
        if len(opts) < 2 or any(not o for o in opts) or not 0 <= spec["gold_index"] < len(opts):
            raise ValueError("invalid option set")
        if spec["format"] == "letters" and any(len(o) != 1 for o in opts):
            raise ValueError("letter continuation must be one token")
        if spec["format"] not in ("letters", "option_nll"):
            raise ValueError("unsupported choice protocol")
        records.append((j, ids, spec, []))
    required_model_len = max(
        max(len(p) + max(map(len, s["option_ids"])) + 1, len(p) + j["generation"]["max_tokens"])
        for j, p, s, _ in records
    )
    if engine is None:
        args.max_model_len = required_model_len
        llm, info = pilot.open_engine(args, args.engine_root, plan)
    else:
        if not getattr(args, "max_model_len", None) or args.max_model_len < required_model_len:
            raise ValueError("shared receiver would truncate an option or original answer budget")
        llm, info = engine
    args.output.mkdir(exist_ok=True, parents=True)
    for offset in range(0, len(records), args.quality_batch):
        group = records[offset : offset + args.quality_batch]
        # Only one load of an artifact may be in flight when matching rank receipts.
        if transfers:
            score_mapped_group(args, llm, info["identity"], transfers, group)
        else:
            direct = args.direct_letters and all(s["format"] == "letters" for _, _, s, _ in group)
            for idx in range(1 if direct else max(len(s["option_ids"]) for _, _, s, _ in group)):
                tasks, prompts, params = [], [], []
                for _job, base, spec, scores in group:
                    if idx >= len(spec["option_ids"]):
                        continue
                    ids = base if direct else base + spec["option_ids"][idx]
                    requested = [o[0] for o in spec["option_ids"]] if direct else None
                    settings = (
                        dict(logprob_token_ids=requested, temperature=1.0, seed=42, top_p=1.0, top_k=-1)
                        if direct
                        else dict(prompt_logprobs=0, prompt_logprob_start=len(base) - 1, temperature=0)
                    )
                    params.append(
                        SamplingParams(max_tokens=1, detokenize=False, skip_reading_prefix_cache=True, **settings)
                    )
                    prompts.append(TokensPrompt(prompt_token_ids=ids))
                    tasks.append((base, scores, ids, requested))
                time.time_ns()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                for (base, scores, ids, requested), output in zip(tasks, outputs, strict=True):
                    if not output.finished or list(output.prompt_token_ids) != ids:
                        raise ValueError("choice prompt changed or did not finish")
                    row = {"request_id": output.request_id}
                    if requested is None:
                        scores.append(dict(row, mean_token_nll=score_option(ids, len(base), output)))
                    else:
                        next_logp = output.outputs[0].logprobs[0]
                        for token in requested:
                            nll = -float(next_logp[token].logprob)
                            if not math.isfinite(nll) or nll < -1e-5:
                                raise ValueError("invalid next-token log probability")
                            scores.append(
                                dict(row, mean_token_nll=nll, score_path="next_token", logprob_token_id=token)
                            )
        for j, base, spec, scores in group:
            best = min(range(len(scores)), key=lambda i: scores[i]["mean_token_nll"])
            row = dict(
                uid=j["uid"],
                format=spec["format"],
                plan_sha256=plan["plan_sha256"],
                model_revision=args.revision,
                input_ids_sha256=digest(base),
                options_sha256=digest(spec["option_ids"]),
                choices=scores,
                prediction_index=best,
                gold_index=spec["gold_index"],
                score=int(best == spec["gold_index"]),
                mapper_sha256=transfers["mapper_digest"] if transfers else None,
            )
            atomic_write(args.output / (digest(j["uid"]) + ".json"), row)
        print("scored", offset + len(group), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "options", "engine-root", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--mapping", type=Path)
    p.add_argument("--direct-letters", action="store_true")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--role", choices=["mini", "small"], required=True)
    p.add_argument("--engine-config", type=Path)
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--quality-batch", type=int, default=8)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    run(p.parse_args())
