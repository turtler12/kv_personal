"""Four-request, nonbenchmark, native-bank oracle for a Small layer36 splice.

GPU command: dedicated Small TP8 only, after the shared host lease. This is a
correctness screen with target-native oracle features, never learned quality
or an end-to-end latency measurement. No Mini or Small training is launched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_gate import compare_logprobs
from kvt_vllm.inkling_layer_stitch import FORMAT, byte_equal, merge_fixed_lower, transfer_parameters
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank, save_rank, verify_ranks
from kvt_vllm.inkling_worker import _require

SMALL_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"


def reuse_verified_prefixes(source, root, report, expected_report_sha, log, expected_log_sha):
    _require(
        file_digest(source / "screen.json") == expected_report_sha and file_digest(log) == expected_log_sha,
        "different failed attempt; scoped recovery refused",
    )
    prior = json.loads((source / "screen.json").read_text())
    text = log.read_text()
    _require(
        '"expected_prefix_length": "1039"' in text
        and '"observed_prefix_length": "1024"' in text
        and "self.plans.matched" in text,
        "failure was not the known scheduler prefix mismatch",
    )
    for key in (
        "document_id",
        "documents_sha256",
        "document_input_ids_sha256",
        "prefix_input_ids_sha256",
        "continuation_positions",
        "gold_position",
        "gold_token_id",
        "cut",
    ):
        _require(prior[key] == report[key], "recovery document/boundary changed")
    requests = prior["requests"]
    _require(
        len(requests) == 3
        and [r["label"] for r in requests] == ["native-prefix", "upper-replay-prefix", "native-continuation"]
        and all(r.get("completed") for r in requests[:2])
        and not requests[2].get("completed")
        and prior["prefix_logits"]["pass"]
        and prior["prefix_logits"]["max_abs_logprob_error"] == 0,
        "unexpected completed work; no duplicate prefix or terminal allowed",
    )
    _require(not (source / "native-continuation-logprobs.pt").exists(), "continuation already produced logits")
    identity = json.loads((source / "native.rank0.json").read_text())["identity"]
    refs = {
        artifact: verify_ranks(source, artifact, identity, 1024, prior["prefix_input_ids_sha256"], 8)
        for artifact in ("native", "replayed", "stitched")
    }
    for rank in range(8):
        merged, _ = merge_fixed_lower(
            load_rank(source, "native", refs["native"][rank]), load_rank(source, "replayed", refs["replayed"][rank]), 36
        )
        stored = load_rank(source, "stitched", refs["stitched"][rank])
        for a, b in zip(merged["states"], stored["states"], strict=True):
            _require(
                a["kv_start"] == b["kv_start"] and a["conv_start"] == b["conv_start"], "saved stitched offsets changed"
            )
            _require(all(byte_equal(a["groups"][k], b["groups"][k]) for k in a["groups"]), "saved stitch changed")
    for row in prior["boundary_capture"]:
        _require(file_digest(source / row["boundary_file"]) == row["boundary_sha256"], "saved full bank changed")
    import torch

    prefix = []
    for row in requests[:2]:
        path = source / (row["label"] + "-logprobs.pt")
        _require(file_digest(path) == row["raw_logprobs_sha256"], "saved prefix logits changed")
        shutil.copy2(path, root / path.name)
        prefix.append(
            {int(k): SimpleNamespace(logprob=float(v)) for k, v in torch.load(path, weights_only=True).items()}
        )
    _require(compare_logprobs(*prefix, atol=0)["pass"], "saved full-vocab prefix logits differ")
    for artifact in ("native", "stitched"):
        for rank in range(8):
            for suffix in ("pt", "json"):
                name = f"{artifact}.rank{rank}.{suffix}"
                shutil.copy2(source / name, root / name)
    result = dict(prior)
    result.pop("error", None)
    result.update(
        complete=False,
        passed=False,
        max_requests=5,
        logical_terminal_cases=4,
        recovery=dict(
            source_report_sha256=expected_report_sha,
            source_log_sha256=expected_log_sha,
            prior_submissions=3,
            prior_completed=2,
            failed_scheduler_submissions=1,
            failed_forward_tokens=0,
            reused_prefixes=2,
            remaining_requests=2,
            failure_basis="scheduler verify_ranks before worker execution",
        ),
    )
    return result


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
    recovering = getattr(args, "recover_from", None) is not None
    if recovering:
        report = reuse_verified_prefixes(
            args.recover_from, root, report, args.recovery_report_sha, args.recovery_log, args.recovery_log_sha
        )
    initial_submissions = len(report["requests"])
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
        _require(
            len(report["requests"]) - initial_submissions < (2 if recovering else 4),
            "bounded oracle request budget exhausted",
        )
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
            extra_args={"kv_transfer_params": transfer_parameters(action, artifact, len(prefix), len(tokens))},
        )
        started_ns = time.time_ns()
        start = time.perf_counter()
        out = llm.generate([TokensPrompt(prompt_token_ids=tokens)], [params], use_tqdm=False)[0]
        _require(
            out.finished and list(out.prompt_token_ids) == tokens and list(out.outputs[0].token_ids) == [gold],
            "oracle actual input/forced sampling differs",
        )
        if action == "load":
            identity = json.loads((root / f"{artifact}.rank0.json").read_text())["identity"]
            ranks = verify_ranks(root, artifact, identity, len(prefix), digest(prefix), 8)
            internal = pilot.loaded_request_id(out, artifact, len(prefix), len(tokens))
            intent["load_receipts"] = pilot.verify_loaded(
                root,
                artifact,
                ranks,
                dict(prefix_length=len(prefix), boundary=dict(input_ids=tokens)),
                internal,
                started_ns,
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

    if not recovering:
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
    report["work_counts"] = dict(
        submissions=len(report["requests"]),
        completed=sum(bool(r.get("completed")) for r in report["requests"]),
        recovery_submissions=len(report["requests"]) - initial_submissions if recovering else 0,
        prefix_forwards=2,
        successful_continuations=2,
        native_full_depth_prefix_tokens=1024,
        upper_only_prefix_tokens=1024,
        native_full_depth_continuation_tokens=32,
        scheduler_failures=1 if recovering else 0,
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
    parser.add_argument("--recover-from", type=Path)
    parser.add_argument("--recovery-report-sha")
    parser.add_argument("--recovery-log", type=Path)
    parser.add_argument("--recovery-log-sha")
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
