"""One frozen development/confirmation and latency round for HeteroFold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

import benchmark_latency as latency
import benchmark_qa as qa
import heterofold as core
from optimized_runtime import OptimizedTable4Benchmark, encode_token_ids, fast_encode_with_offsets

VARIANTS = {"base": (0, 0), "anchor32": (32, 0), "anchor128": (128, 0),
            "replay64": (0, 64), "replay256": (0, 256), "anchor32_replay64": (32, 64)}


def report_quality(rows, variants):
    result = {"count": len(rows), "by_dataset": {}, "macro_f1": {}}
    for dataset in qa.DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        if not subset:
            continue
        result["by_dataset"][dataset] = {
            "count": len(subset), "f1": {v: 100 * sum(r["scores"][v] for r in subset) / len(subset)
                                        for v in ["native"] + variants},
            "paired_delta_vs_base_ci": {v: qa.paired_bootstrap_ci(
                [r["scores"][v] for r in subset], [r["scores"]["base"] for r in subset],
                samples=10000, seed=17) for v in variants if v != "base"},
        }
    for variant in ["native"] + variants:
        result["macro_f1"][variant] = sum(d["f1"][variant] for d in result["by_dataset"].values()) / len(result["by_dataset"])
    result["interval_units"] = "F1 percentage points"
    return result


def select_variant(report, variants):
    return min(variants, key=lambda v: (-report["macro_f1"][v], sum(VARIANTS[v]), v))


def validate_confirmation(cases, selection):
    binding = selection["development_report"]
    report_path = Path(binding["path"])
    if qa.file_metadata(report_path)["sha256"] != binding["sha256"]:
        raise ValueError("development report hash mismatch")
    report = json.loads(report_path.read_text())
    development_binding = report["binding"]["cases"]
    development_path = Path(development_binding["path"])
    if qa.file_metadata(development_path)["sha256"] != development_binding["sha256"]:
        raise ValueError("development cases hash mismatch")
    development = qa.read_jsonl(development_path)
    for key in ("id", "context_sha256"):
        if {r[key] for r in cases} & {r[key] for r in development}:
            raise ValueError(f"confirmation overlaps development: {key}")
    if {(r["dataset"], r["group"]) for r in cases} & {(r["dataset"], r["group"]) for r in development}:
        raise ValueError("confirmation overlaps development groups")
    if not report["complete"] or selection["selected"] != select_variant(report, list(report["binding"]["variants"])):
        raise ValueError("selection does not match complete development report")


def load(args):
    source_outer, receiver_outer, source_tok, receiver_tok, loaded = latency._load_models(args)
    framing = core.ChatFraming.build(receiver_tok)
    source, target = latency.GPUDecoder(source_outer), latency.GPUDecoder(receiver_outer)
    checkpoint = torch.load(args.folded_checkpoint, map_location="cpu", weights_only=True)
    identity = latency.validate_checkpoint_identity(checkpoint, args.source_model,
        args.receiver_model, source, target, framing, plain_text=False)
    mapper = latency.FoldedBatchMapper(checkpoint, target.device, torch.bfloat16)
    benchmark = OptimizedTable4Benchmark(source, target, mapper, source_tok, receiver_tok, framing)
    return benchmark, checkpoint, {"models": loaded, "matched_identity": identity}


def cache_tensors(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


@torch.no_grad()
def original_cache(bench, rows, raw):
    tokens = latency.tokenize_protocol_rows(rows, bench.source_tokenizer,
                                           bench.receiver_tokenizer, bench.framing)
    index = torch.tensor(tokens["alignment"], device=bench.target.device)
    transferred = latency._transfer_raw(raw, bench.target.device)
    front = torch.tensor(tokens["front_ids"], device=bench.target.device)
    cache = bench.target.prefix_cache(front)
    for layer in range(bench.mapper.geometry.receiver_layers):
        k = bench.mapper.map_layer(transferred, index, layer, "k")
        v = bench.mapper.map_layer(transferred, index, layer, "v")
        bench.target.append_mapped_layer(cache, k, v, layer, len(bench.framing.front))
    return cache, torch.tensor(tokens["suffix_ids"], device=bench.target.device)


@torch.no_grad()
def equivalence(bench, rows, raw):
    reference, suffix = original_cache(bench, rows, raw)
    # CPU reference bounds GPU live memory at 32K batch two.
    reference_tensors = [(k.cpu(), v.cpu()) for k, v in cache_tensors(reference)]
    ref_logits = bench.target.suffix_logits(suffix, suffix.shape[1], reference).float().cpu()
    del reference
    actual, actual_suffix, details = bench.build_transfer_cache(rows, raw)
    if not torch.equal(suffix, actual_suffix):
        raise AssertionError("optimized suffix differs")
    checked = 0
    for pair, expected in zip(cache_tensors(actual), reference_tensors, strict=True):
        for tensor, saved in zip(pair, expected, strict=True):
            if not torch.equal(tensor.cpu(), saved):
                raise AssertionError("optimized cache differs from original")
            checked += tensor.numel()
    logits = bench.target.suffix_logits(actual_suffix, actual_suffix.shape[1], actual).float().cpu()
    if not torch.equal(logits, ref_logits):
        raise AssertionError("optimized first logits differ from original")
    return {"exact_cache": True, "exact_logits": True, "cache_elements_checked": checked,
            "max_logit_delta": float((logits - ref_logits).abs().max()),
            "metadata": details["metadata"]}


def qa_rows(case):
    if not case["question_suffix"].startswith("\n\n"):
        raise ValueError("frozen QA suffix lacks expected separator")
    return [{"text": case["shared_text"], "question": case["question_suffix"][2:]}]


@torch.no_grad()
def quality(args):
    cases = qa.read_jsonl(args.cases)
    if len({r["id"] for r in cases}) != len(cases):
        raise ValueError("duplicate case IDs")
    variants = args.variants.split(",")
    selected = None
    if args.selection:
        selection = json.loads(args.selection.read_text())
        validate_confirmation(cases, selection)
        selected = selection["selected"]
        variants = list(dict.fromkeys(["base", selected]))
    if variants[0] != "base" or any(v not in VARIANTS for v in variants):
        raise ValueError("variants must begin with base and be predefined")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "predictions.jsonl"
    binding = {"cases": qa.file_metadata(args.cases), "checkpoint": qa.file_metadata(args.folded_checkpoint),
               "variants": {v: VARIANTS[v] for v in variants}, "backend": args.backend,
               "decoding": qa.decoding_protocol("paper-sampling", 17),
               "selection": qa.file_metadata(args.selection) if args.selection else None,
               "source": {p.name: qa.file_metadata(p)["sha256"] for p in Path(__file__).parent.glob("*.py")}}
    # JSON normalizes tuples and paths for exact resume binding.
    binding = json.loads(json.dumps(binding))
    metadata = args.output_dir / "metadata.json"
    if output.exists():
        if json.loads(metadata.read_text())["binding"] != binding:
            raise ValueError("resume identity mismatch")
        previous = qa.recover_jsonl(output)
        qa.validate_resume_rows(previous, {r["id"]: r["case_sha256"] for r in cases})
    else:
        previous = []
        qa._atomic_json(metadata, {"binding": binding, "started": time.time()})
    benchmark, checkpoint, model_evidence = load(args)
    receiver = core.FrozenDecoder(benchmark.target.outer)
    protocol = binding["decoding"]
    done = {r["id"] for r in previous}
    results = list(previous)
    with output.open("a") as handle:
        for index, case in enumerate(cases):
            if case["id"] in done:
                continue
            started = time.time()
            rows = qa_rows(case)
            raw, _ = benchmark.prepare_source(rows)
            control = equivalence(benchmark, rows, raw) if index == 0 else None
            tokenized = qa._tokenize_case(case, benchmark.source_tokenizer,
                benchmark.receiver_tokenizer, benchmark.framing, core)
            outputs, scores, counts, accounting = {}, {}, {}, {}
            seed = qa._case_seed(case["id"], 17)
            for variant in ["native"] + variants:
                if variant == "native":
                    ids = tokenized["front_ids"] + tokenized["receiver_ids"] + tokenized["suffix_ids"]
                    logits, cache = receiver.forward(ids, logits_last=1)
                    accounting[variant] = {"receiver_context_prefill_tokens": len(tokenized["receiver_ids"])}
                else:
                    anchor, replay = VARIANTS[variant]
                    cache, suffix, evidence = benchmark.build_transfer_cache(
                        rows, raw, anchor_tokens=anchor, replay_tokens=replay)
                    logits = benchmark.target.first_logits(suffix, cache)
                    accounting[variant] = evidence["metadata"]
                outputs[variant], counts[variant] = qa._generate(receiver,
                    benchmark.receiver_tokenizer, logits, cache, case["max_new_tokens"], protocol, seed)
                scores[variant] = qa.max_reference_f1(outputs[variant], case["answers"])
                del logits, cache
            # One direct old benchmark generation is a migration check, not selection evidence.
            if index == 0:
                ref = qa._generate_case(case, checkpoint,
                    core.FrozenDecoder(benchmark.source.outer), receiver,
                    benchmark.source_tokenizer, benchmark.receiver_tokenizer,
                    benchmark.framing, core, protocol, benchmark.mapper)
                if outputs["base"] != ref["outputs"]["mapped"] or outputs["native"] != ref["outputs"]["native"]:
                    raise AssertionError("new QA baseline differs from original QA runner")
                control["original_qa_outputs_match"] = True
            record = {"id": case["id"], "case_sha256": case["case_sha256"],
                      "dataset": case["dataset"], "group": case["group"], "answers": case["answers"],
                      "outputs": outputs, "scores": scores, "generated_tokens": counts,
                      "generation_seed": seed, "accounting": accounting,
                      "control": control, "elapsed_seconds": time.time() - started}
            qa.append_jsonl_durable(handle, record)
            results.append(record)
            del raw
            print(json.dumps({"completed": len(results), "total": len(cases),
                              "dataset": case["dataset"], "scores": scores,
                              "seconds": record["elapsed_seconds"]}), flush=True)
    report = report_quality(results, variants)
    report.update({"complete": len(results) == len(cases), "binding": binding,
                   "model_evidence": model_evidence, "finished": time.time(), "selected": selected})
    qa._atomic_json(args.output_dir / "report.json", report)
    if not args.selection:
        choice = select_variant(report, variants)
        qa._atomic_json(args.output_dir / "selection.json", {
            "selected": choice, "parameters": VARIANTS[choice],
            "development_report": qa.file_metadata(args.output_dir / "report.json"),
            "rule": "highest macro task F1; ties fewer recomputed tokens then name",
            "selected_before_confirmation": True, "time": time.time()})


@torch.no_grad()
def timing(args):
    selection = json.loads(args.selection.read_text())
    variant = selection["selected"]
    anchor, replay = VARIANTS[variant]
    if args.backend != "flash_attention_2":
        raise ValueError("timing requires FlashAttention-2")
    hardware = latency.validate_runtime(torch.device(args.source_device), torch.device(args.target_device),
        args.backend, allow_protocol_deviation=False)
    bench, _checkpoint, model_evidence = load(args)
    original = latency.Table4Benchmark(bench.source, bench.target, bench.mapper,
                                      bench.source_tokenizer, bench.receiver_tokenizer, bench.framing)
    fixture, construction = latency.build_latency_fixture(latency.load_public_rows(args.public_data),
        bench.receiver_tokenizer, bench.framing, (4096, 16384, 32768),
        "Summarize the preceding article in one sentence.", batch_size=2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qa.write_jsonl(args.output_dir / "fixture.jsonl", fixture)
    report = {"selected": variant, "hardware": hardware, "models": model_evidence,
              "fixture": construction, "selection": qa.file_metadata(args.selection),
              "checkpoint": qa.file_metadata(args.folded_checkpoint), "lengths": [],
              "boundary": "native receiver-only tokenization; source offsets retained in optimized cache metadata"}
    for length in (4096, 16384, 32768):
        rows = [r for r in fixture if r["construction"]["target_receiver_article_tokens"] == length]
        probes = ["ASCII\nnaïve café 中 🧪 e\u0301 \x00", ""]
        for row in rows:
            probes.extend((row["text"], "\n\n" + row["question"]))
        for text in probes:
            reference = core.encode_with_offsets(bench.receiver_tokenizer, text)
            if encode_token_ids(bench.receiver_tokenizer, text) != reference[0]:
                raise AssertionError("receiver ID-only tokenization differs from alignment tokenizer")
            if fast_encode_with_offsets(bench.receiver_tokenizer, text) != reference:
                raise AssertionError("optimized receiver offsets differ from reference")
        raw, _ = bench.prepare_source(rows)
        before = latency.source_cache_signature(raw)
        control = equivalence(bench, rows, raw)
        native_control = bench.native_raw_reconstruction_control(rows)
        if not native_control["passed"]:
            raise AssertionError("native cache control failed")
        methods = {
            "original_transfer": lambda cache=raw: original.transfer_once(rows, cache),
            "optimized_base": lambda cache=raw: bench.transfer_once(rows, cache),
            "selected": lambda cache=raw: bench.transfer_once(rows, cache, anchor_tokens=anchor, replay_tokens=replay),
            "native": lambda: bench.native_once(rows),
            "fresh_selected": lambda: bench.fresh_source_once(rows, anchor_tokens=anchor, replay_tokens=replay),
        }
        runs = {name: [] for name in methods}
        names = list(methods)
        for repetition in range(3):
            for name in names[repetition:] + names[:repetition]:
                methods[name]()  # immediate matched-input warmup
                for device in bench.devices:
                    torch.cuda.reset_peak_memory_stats(device)
                result = methods[name]()
                result["peak_allocated_bytes"] = {str(d): torch.cuda.max_memory_allocated(d) for d in bench.devices}
                runs[name].append(result)
        if before != latency.source_cache_signature(raw):
            raise AssertionError("source cache mutated")
        medians = {name: latency.median_total_run(values) for name, values in runs.items()}
        item = {"context_tokens": length, "control": control, "native_control": native_control,
                "native_id_only_tokenization_exact": True,
                "optimized_token_ids_and_offsets_exact": True,
                "runs": runs, "medians": medians,
                "speedup_vs_native": {name: medians["native"]["total_ms"] / m["total_ms"]
                                      for name, m in medians.items() if name != "native"}}
        report["lengths"].append(item)
        qa._atomic_json(args.output_dir / "timing.json", report)
        print(json.dumps({"length": length, "median_ms": {n: m["total_ms"] for n, m in medians.items()}}), flush=True)
        del raw, methods
    report["complete"] = True
    qa._atomic_json(args.output_dir / "timing.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("quality", "timing"))
    p.add_argument("--source-model", required=True)
    p.add_argument("--receiver-model", required=True)
    p.add_argument("--source-device", default="cuda:0")
    p.add_argument("--target-device", default="cuda:1")
    p.add_argument("--folded-checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--backend", default="sdpa")
    p.add_argument("--cases", type=Path)
    p.add_argument("--public-data", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--variants", default=",".join(VARIANTS))
    args = p.parse_args()
    args.allow_protocol_deviation = args.backend != "flash_attention_2"
    (quality if args.mode == "quality" else timing)(args)


if __name__ == "__main__":
    main()
