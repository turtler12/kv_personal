"""Launch a DEDICATED pinned-vLLM native cache self-handoff gate (allocates GPUs).

Example, parent/operator only; never point at a running server::

    CUDA_VISIBLE_DEVICES=0 python -m kvt_vllm.inkling_gate \
      --model /models/Inkling-2-Mini --revision MODEL_COMMIT --tp 1 \
      --tokens prompt-ids.json --directory /results/mini-self-gate --length 16

For Small use the SAME command with --model Small --tp 8 and all 8 devices.
After the short gate, repeat in a fresh directory with --length 1023 --length
1024 --length 1025 to cross the local window. --engine-config accepts a JSON
object for build-specific kernel settings, but cannot override gate safeguards.

Each case compares native prefix+ONE forced decode token against restored
prefix+the SAME native token. Full-vocabulary log probabilities are compared by
default; --logprobs limits validation to the reported top-k and labels it so.
A separate unsplit-prefill comparison measures ordinary kernel-path variation.
Every rank must produce verified save/load receipts and exactly one scheduled
native token. This tool is correctness-only; its synchronous copies/disk IO are
not suitable for latency claims. Exit 0 requires all cases to pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from kvt_vllm.inkling_transfer import atomic_write, digest, verify_ranks
from kvt_vllm.inkling_worker import _require


def compare_logprobs(reference, actual, *, atol):
    left = {int(key): float(value.logprob) for key, value in reference.items()}
    right = {int(key): float(value.logprob) for key, value in actual.items()}
    _require(left and right and all(math.isfinite(x) for x in (*left.values(), *right.values())),
             "missing/nonfinite continuation log probabilities")
    common = set(left) & set(right)
    error = max((abs(left[token] - right[token]) for token in common), default=float("inf"))
    same_top = max(left, key=left.get) == max(right, key=right.get)
    return {"pass": set(left) == set(right) and same_top and error <= atol, "compared_tokens": len(common),
            "same_support": set(left) == set(right), "top1_same": same_top, "max_abs_logprob_error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--tokens", type=Path, required=True, help="JSON integer list, or object with input_ids")
    parser.add_argument("--directory", type=Path, required=True, help="fresh directory shared by all TP ranks")
    parser.add_argument("--length", action="append", type=int, dest="lengths")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--batch-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--logprobs", type=int, default=-1)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--engine-config", type=Path)
    args = parser.parse_args()
    _require(args.logprobs == -1 or args.logprobs > 0, "logprobs must be -1 or positive")
    _require(math.isfinite(args.atol) and args.atol >= 0 and math.isfinite(args.timeout)
             and args.timeout > 0 and args.tp > 0, "invalid gate tolerance/timeout/TP")
    tokens = json.loads(args.tokens.read_text())
    if isinstance(tokens, dict):
        tokens = tokens["input_ids"]
    _require(isinstance(tokens, list) and all(type(x) is int and x >= 0 for x in tokens), "tokens must be an integer vector")
    lengths = args.lengths or [16]
    _require(len(set(lengths)) == len(lengths) and all(0 < n < len(tokens) and n + 2 <= args.max_model_len for n in lengths),
             "prefix lengths need one tail token and room for the decode control")
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    _require(not any(root.iterdir()), "gate directory must be fresh and empty")
    # Worker subprocesses must see this checkout.
    repo = str(Path(__file__).resolve().parents[1])
    os.environ["PYTHONPATH"] = repo + os.pathsep + os.environ.get("PYTHONPATH", "")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    engine_kwargs = dict(model=args.model, revision=args.revision, tensor_parallel_size=args.tp,
                         dtype="bfloat16", kv_cache_dtype="bfloat16", enforce_eager=True,
                         enable_prefix_caching=False, async_scheduling=False, speculative_config=None,
                         enable_trace_replay=True,
                         max_num_seqs=1, max_model_len=args.max_model_len, max_num_batched_tokens=args.batch_tokens,
                         gpu_memory_utilization=args.gpu_memory_utilization, max_logprobs=args.logprobs,
                         enable_chunked_prefill=True, generation_config="vllm",
                         kv_transfer_config={"kv_connector": "InklingNativeConnector",
                                             "kv_connector_module_path": "kvt_vllm.inkling_connector", "kv_role": "kv_both",
                                             "kv_connector_extra_config": {"directory": str(root), "model_revision": args.revision}})
    if args.engine_config:
        extra = json.loads(args.engine_config.read_text())
        _require(isinstance(extra, dict) and not (set(extra) & set(engine_kwargs)), "engine config overrides gate safeguards")
        engine_kwargs.update(extra)
    llm = LLM(**engine_kwargs)
    report = {"scope": "native-vLLM-GPU-self-handoff", "model": args.model, "revision": args.revision, "tp": args.tp,
              "logprob_scope": "full_vocabulary" if args.logprobs == -1 else f"top_{args.logprobs}",
              "atol": args.atol, "requested_lengths": lengths, "complete": False, "pass": False, "cases": []}
    atomic_write(root / "gate.json", report)

    def generate(ids, *, forced, transfer=None):
        params = SamplingParams(max_tokens=len(forced), temperature=1, ignore_eos=True, logprobs=args.logprobs,
                                trace_decode_token_ids=forced, detokenize=False,
                                extra_args={"kv_transfer_params": transfer} if transfer else None)
        return llm.generate([TokensPrompt(prompt_token_ids=ids)], [params], use_tqdm=False)[0]

    for n in lengths:
        prefix, tail, artifact = tokens[:n], tokens[n], f"prefix-{n}"
        native = generate(prefix, forced=[tail, 0]).outputs[0]
        _require(list(native.token_ids) == [tail, 0] and len(native.logprobs) == 2, "native trace decode was not honored")
        generate(prefix, forced=[0], transfer={"inkling_action": "capture", "inkling_artifact": artifact})
        deadline = time.monotonic() + args.timeout
        while not all((root / f"{artifact}.rank{rank}.json").exists() for rank in range(args.tp)):
            _require(time.monotonic() < deadline, "timed out waiting for all TP capture receipts")
            time.sleep(0.1)
        identity = json.loads((root / f"{artifact}.rank0.json").read_text())["identity"]
        receipts = verify_ranks(root, artifact, identity, n, digest(prefix), args.tp)
        injected = generate(prefix + [tail], forced=[0],
                            transfer={"inkling_action": "load", "inkling_artifact": artifact})
        for rank, receipt in enumerate(receipts):
            loaded = json.loads((root / f"{artifact}.loaded.rank{rank}.json").read_text())
            _require(loaded["identity"] == identity and loaded["prefix_sha256"] == digest(prefix)
                     and loaded["prefix_length"] == n and loaded["rank"] == rank
                     and loaded["rank_sha256"] == receipt["sha256"] and loaded["native_tokens_scheduled"] == 1
                     and loaded["native_tokens_observed"] == 1,
                     "worker load receipt mismatch")
        unsplit = generate(prefix + [tail], forced=[0]).outputs[0]
        check = compare_logprobs(native.logprobs[1], injected.outputs[0].logprobs[0], atol=args.atol)
        variation = compare_logprobs(native.logprobs[1], unsplit.logprobs[0], atol=args.atol)
        report["cases"].append({"prefix_length": n, "injected_tokens": n, "native_tokens": 1,
                                "injected_vs_native_decode": check, "unsplit_vs_native_decode": variation,
                                "rank_receipts": receipts})
        report["complete"] = len(report["cases"]) == len(lengths)
        report["pass"] = report["complete"] and all(case["injected_vs_native_decode"]["pass"] for case in report["cases"])
        atomic_write(root / "gate.json", report)
        print(json.dumps({"prefix_length": n, **check}), flush=True)
        _require(check["pass"], "native self-handoff logprob gate failed; see gate.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
