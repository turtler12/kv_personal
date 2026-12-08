"""Four-request, nonbenchmark, native-bank oracle for a Small layer36 splice.

GPU command: dedicated Small TP8 only, after the shared host lease. This is a
correctness screen with target-native oracle features, never learned quality
or an end-to-end latency measurement. No Mini or Small training is launched.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from kvt_vllm.inkling_gate import compare_logprobs
from kvt_vllm.inkling_layer_stitch import FORMAT, merge_fixed_lower
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank, save_rank, verify_ranks
from kvt_vllm.inkling_worker import _require

SMALL_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"


def screen(args):
    docs = [json.loads(line) for line in args.documents.read_text().splitlines()]
    selected = sorted((d for d in docs if d["id"].endswith("-04")), key=lambda d: d["id"])
    _require(len(selected) == 6, "expected six frozen excluded documents")
    document = selected[0]
    ids = document["input_ids"]
    _require(
        len(ids) == 32768 and document["split"] in {"select", "selection"}, "screen must use original excluded document"
    )
    prefix, tail, gold = ids[:1024], ids[1024:1040], ids[1040]
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        format=FORMAT,
        document_id=document["id"],
        documents_sha256=file_digest(args.documents),
        document_input_ids_sha256=digest(ids),
        prefix_input_ids_sha256=digest(prefix),
        continuation_positions=[1024, 1040],
        gold_position=1040,
        gold_token_id=gold,
        cut=36,
        lower_visits=36,
        native_upper_visits=12,
        max_requests=4,
        scope="native full-bank oracle only; lower native caches held fixed; not learned quality or speed",
        complete=False,
        passed=False,
        requests=[],
    )
    atomic_write(root / "screen.json", report)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=str(args.model),
        revision=SMALL_REVISION,
        tensor_parallel_size=8,
        worker_extension_cls="kvt_vllm.inkling_layer_stitch.StitchWorker",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        speculative_config=None,
        enable_trace_replay=True,
        max_num_seqs=1,
        max_model_len=1088,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.85,
        max_logprobs=-1,
        generation_config="vllm",
        language_model_only=True,
        kv_transfer_config={
            "kv_connector": "InklingNativeConnector",
            "kv_connector_module_path": "kvt_vllm.inkling_connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"directory": str(root), "model_revision": SMALL_REVISION},
        },
    )
    report["placement"] = llm.collective_rpc("inkling_placement")

    def generate(label, tokens, action, artifact):
        _require(len(report["requests"]) < 4, "bounded oracle request budget exhausted")
        intent = dict(
            label=label, input_ids_sha256=digest(tokens), prompt_tokens=len(tokens), action=action, artifact=artifact
        )
        report["requests"].append(intent)
        atomic_write(root / "screen.json", report)
        params = SamplingParams(
            max_tokens=1,
            temperature=1,
            ignore_eos=True,
            logprobs=-1,
            trace_decode_token_ids=[gold],
            detokenize=False,
            extra_args={"kv_transfer_params": {"inkling_action": action, "inkling_artifact": artifact}},
        )
        start = time.perf_counter()
        out = llm.generate([TokensPrompt(prompt_token_ids=tokens)], [params], use_tqdm=False)[0]
        _require(
            out.finished and list(out.prompt_token_ids) == tokens and list(out.outputs[0].token_ids) == [gold],
            "oracle actual input/forced sampling differs",
        )
        values = out.outputs[0].logprobs[0]
        raw = {int(k): float(v.logprob) for k, v in values.items()}
        atomic_write(root / (label + "-logprobs.pt"), raw, tensor=True)
        intent.update(
            completed=True,
            generation_wall_ms=(time.perf_counter() - start) * 1000,
            wall_scope="instrumented correctness forward including capture/IO; not serving latency",
            raw_logprobs_sha256=file_digest(root / (label + "-logprobs.pt")),
        )
        atomic_write(root / "screen.json", report)
        return values

    report["capture_worker"] = llm.collective_rpc("inkling_stitch_mode", args=("capture", 36, 1024))
    native_prefix = generate("native-prefix", prefix, "capture", "native")
    report["boundary_capture"] = llm.collective_rpc("inkling_stitch_receipt", args=(str(root),))
    llm.collective_rpc("inkling_stitch_mode", args=("replay", 36, 1024))
    replay_prefix = generate("upper-replay-prefix", prefix, "capture", "replayed")
    report["boundary_replay"] = llm.collective_rpc("inkling_stitch_receipt", args=(str(root),))
    llm.collective_rpc("inkling_stitch_mode", args=("off", 36, 1024))
    identity = json.loads((root / "native.rank0.json").read_text())["identity"]
    native = verify_ranks(root, "native", identity, 1024, digest(prefix), 8)
    replay = verify_ranks(root, "replayed", identity, 1024, digest(prefix), 8)
    reports = []
    for rank in range(8):
        merged, check = merge_fixed_lower(
            load_rank(root, "native", native[rank]), load_rank(root, "replayed", replay[rank]), 36
        )
        receipt = save_rank(root, "stitched", merged, identity, digest(prefix))
        reports.append(dict(rank=rank, **check, receipt=receipt))
    report["cache_parity"] = reports
    report["prefix_logits"] = compare_logprobs(native_prefix, replay_prefix, atol=0)
    _require(report["prefix_logits"]["pass"], "oracle prefix logits differ")
    native_tail = generate("native-continuation", prefix + tail, "load", "native")
    actual_tail = generate("stitched-continuation", prefix + tail, "load", "stitched")
    report["continuation_logits"] = compare_logprobs(native_tail, actual_tail, atol=0)
    report["gold_nll"] = {"native": -float(native_tail[gold].logprob), "stitched": -float(actual_tail[gold].logprob)}
    for artifact in ("native", "stitched"):
        for rank in range(8):
            receipt = json.loads((root / f"{artifact}.loaded.rank{rank}.json").read_text())
            _require(
                receipt["prefix_length"] == 1024
                and receipt["native_tokens_observed"] == len(tail)
                and receipt["prefix_sha256"] == digest(prefix),
                "ordinary full-depth continuation receipt differs",
            )
    report.update(
        complete=True,
        passed=report["continuation_logits"]["pass"],
        lower_cache_contract="All six lower streams restored unchanged, including W-1 local KV and K-1 preconv histories. Decode runs all48 layers.",
        replay_lower_context_layers_skipped=True,
        native_oracle_context_forward=True,
        target_oracle_leakage=True,
    )
    atomic_write(root / "screen.json", report)
    _require(report["passed"], "ordinary full-depth continuation differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "documents", "directory"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        screen(args)
    except Exception as exc:
        path = args.directory / "screen.json"
        if path.exists():
            report = json.loads(path.read_text())
            report.update(error=repr(exc), complete=False, passed=False)
            atomic_write(path, report)
        raise


if __name__ == "__main__":
    main()
