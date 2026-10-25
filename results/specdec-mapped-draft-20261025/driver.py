#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Multi-sample speculative-decoding benchmark driver.

Three arms per sample, models loaded once:
  native_70b_greedy                 - authoritative baseline
  speculative_native_8b_audio_prefill - conventional spec decode (8B drafts from its own prefill)
  speculative_mapped_70b_to_8b      - our arm (8B draft cache mapped from 70B KV)

Every speculative arm must reproduce the native 70B greedy tokens exactly.
Writes one JSON per sample plus a running summary JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--mapper", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--proposal-length", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="0 = all manifest indices")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--warmup-samples", type=int, default=1)
    p.add_argument("--target-device", default="cuda:0")
    p.add_argument("--draft-device", default="cuda:1")
    return p.parse_args()


def extract_choice(text):
    m = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return m.group(1) if m else None


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    indices = manifest["indices"][args.offset:]
    if args.limit:
        indices = indices[: args.limit]
    parquet = Path(manifest["parquet"])

    from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
        DRAFT_BACKBONE, DRAFT_BACKBONE_REVISION, DRAFT_MODEL, DRAFT_REVISION,
        SOURCE_BACKBONE, SOURCE_BACKBONE_REVISION, SOURCE_MODEL, SOURCE_REVISION,
        install_awq_transformers_compatibility,
    )
    try:
        install_awq_transformers_compatibility()
    except AttributeError:
        import transformers.activations as _act
        if not hasattr(_act, "PytorchGELUTanh"):
            _act.PytorchGELUTanh = _act.GELUTanh
    from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache, slice_cache
    from router.research.real_kv_transfer.mapper import load_mapper_artifact, pack_linear_mapper
    from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
    from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
        DecodeState, HfGreedyBackend, run_native_greedy, run_speculative_greedy,
    )
    from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
        ModelSpec, RotaryModuleAdapter, _load_wrapper, _source_prefix,
        selected_cache_to_device, validate_mapper,
    )
    from router.research.real_kv_transfer.ultravox_speculative_greedy_benchmark import (
        _default_prompt, _validate_decoder_geometry,
    )
    import io
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    mapper_sha = hashlib.sha256(args.mapper.read_bytes()).hexdigest()
    mapper = load_mapper_artifact(args.mapper, device="cpu")
    selected = validate_mapper(mapper, argparse.Namespace(
        source_revision=SOURCE_REVISION, target_revision=DRAFT_REVISION))
    packed = pack_linear_mapper(mapper, device=args.draft_device, dtype=torch.bfloat16)

    load_args = argparse.Namespace(local_files_only=True, attn_implementation="sdpa")
    target_spec = ModelSpec(SOURCE_MODEL, SOURCE_REVISION, SOURCE_BACKBONE,
                            SOURCE_BACKBONE_REVISION, args.target_device)
    draft_spec = ModelSpec(DRAFT_MODEL, DRAFT_REVISION, DRAFT_BACKBONE,
                           DRAFT_BACKBONE_REVISION, args.draft_device)
    print(json.dumps({"stage": "loading 70B NF4 target"}), flush=True)
    target = _load_wrapper(target_spec, torch=torch, source_quantization="nf4", args=load_args)
    print(json.dumps({"stage": "loading 8B BF16 draft"}), flush=True)
    draft = _load_wrapper(draft_spec, torch=torch, source_quantization=None, args=load_args)
    _validate_decoder_geometry(target, layers=80, expected_head_dim=128, label="target")
    _validate_decoder_geometry(draft, layers=32, expected_head_dim=128, label="draft")
    target_backend = HfGreedyBackend(target.model.language_model, torch=torch, device=args.target_device)
    draft_backend = HfGreedyBackend(draft.model.language_model, torch=torch, device=args.draft_device)
    source_rope = RotaryModuleAdapter(target.model.language_model.model.rotary_emb,
                                      torch=torch, device=args.draft_device)
    draft_rope = QwenRotaryAdapter(draft.model.language_model)
    text = _default_prompt(target.processor.tokenizer)
    tokenizer = target.processor.tokenizer
    table = pq.read_table(parquet)

    def load_row(index):
        row = table.slice(index, 1).to_pylist()[0]
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=False)
        if getattr(audio, "ndim", 1) == 2:
            audio = np.mean(audio, axis=1)
        reference = str(row.get("reference", "")).strip() or None
        return audio, int(sr), reference

    def sync():
        torch.cuda.synchronize()

    def target_setup(audio, sr):
        wall = time.perf_counter()
        prefix, boundary, prompt_ids, phases = _source_prefix(
            target.model, target.processor, audio=audio, sampling_rate=sr,
            text=text, torch=torch, device=args.target_device)
        state = target_backend.advance(DecodeState(prefix.cache, boundary, prefix.length), boundary)
        sync()
        return state, boundary, (time.perf_counter() - wall) * 1000.0

    def native_draft_setup(audio, sr):
        wall = time.perf_counter()
        prefix, boundary, _, phases = _source_prefix(
            draft.model, draft.processor, audio=audio, sampling_rate=sr,
            text=text, torch=torch, device=args.draft_device)
        state = draft_backend.advance(DecodeState(prefix.cache, boundary, prefix.length), boundary)
        sync()
        return state, (time.perf_counter() - wall) * 1000.0

    def mapped_draft_setup(target_state, boundary):
        wall = time.perf_counter()
        target_prefix = slice_cache(target_state.cache, end=-1, preserve_type=False)
        transferred = selected_cache_to_device(target_prefix, selected,
                                               device=args.draft_device, dtype=torch.bfloat16)
        positions = torch.arange(target_state.length - 1, device=args.draft_device, dtype=torch.long)
        mapped = packed.map(transferred, positions=positions, source_rope=source_rope,
                            target_rope=draft_rope)
        cache = create_dynamic_cache(tuple((x.keys, x.values) for x in mapped))
        state = draft_backend.advance(
            DecodeState(cache, boundary, target_state.length - 1), boundary)
        sync()
        return state, (time.perf_counter() - wall) * 1000.0

    results = []
    todo = list(indices)
    warmups = todo[: args.warmup_samples]
    for pass_kind, batch in (("warmup", warmups), ("measured", todo)):
        for index in batch:
            audio, sr, reference = load_row(index)
            sample = {"index": int(index), "reference": reference, "arms": {}}
            # Arm A: native 70B greedy
            state, boundary, setup_ms = target_setup(audio, sr)
            gen = run_native_greedy(target=target_backend, state=state,
                                    max_new_tokens=args.max_new_tokens)
            native_tokens = tuple(int(x) for x in gen.token_ids)
            out_text = tokenizer.decode(native_tokens, skip_special_tokens=True)
            sample["arms"]["native_70b_greedy"] = {
                "ttft_ms": setup_ms + gen.ttft_ms,
                "decode_ms": gen.total_latency_ms,
                "total_ms": setup_ms + gen.total_latency_ms,
                "decode_tps": gen.committed_tokens_per_second,
                "predicted": extract_choice(out_text),
                "output_head": out_text[:60],
            }
            # Arms B/C
            for init in ("native_audio_prefill", "mapped_70b_cache"):
                vstate, boundary, t_setup_ms = target_setup(audio, sr)
                if init == "native_audio_prefill":
                    dstate, d_setup_ms = native_draft_setup(audio, sr)
                else:
                    dstate, d_setup_ms = mapped_draft_setup(vstate, boundary)
                gen = run_speculative_greedy(
                    draft=draft_backend, draft_state=dstate, verifier=target_backend,
                    verifier_state=vstate, max_new_tokens=args.max_new_tokens,
                    proposal_length=args.proposal_length, proposal_schedule="constant",
                    minimum_proposal_length=1, proposal_growth_full_streak=1)
                ids = tuple(int(x) for x in gen.token_ids)
                exact = ids == native_tokens
                arm = ("speculative_native_8b" if init == "native_audio_prefill"
                       else "speculative_mapped_70b_to_8b")
                setup_ms = t_setup_ms + d_setup_ms
                sample["arms"][arm] = {
                    "ttft_ms": setup_ms + gen.ttft_ms,
                    "decode_ms": gen.total_latency_ms,
                    "total_ms": setup_ms + gen.total_latency_ms,
                    "decode_tps": gen.committed_tokens_per_second,
                    "draft_proposed": gen.draft_proposed,
                    "draft_accepted": gen.draft_accepted,
                    "acceptance_rate": (gen.draft_accepted / gen.draft_proposed
                                        if gen.draft_proposed else None),
                    "exact_native_70b": exact,
                    "predicted": extract_choice(tokenizer.decode(ids, skip_special_tokens=True)),
                }
                if not exact:
                    sample["arms"][arm]["token_mismatch"] = True
            if pass_kind == "measured":
                results.append(sample)
                (args.out_dir / f"sample-{index:04d}.json").write_text(json.dumps(sample))
                done = len(results)
                print(json.dumps({"done": done, "total": len(todo), "index": int(index)}),
                      flush=True)
                if done % 10 == 0 or done == len(todo):
                    write_summary(args, manifest, mapper_sha, results)
    write_summary(args, manifest, mapper_sha, results)
    print("DRIVER_DONE", flush=True)


def write_summary(args, manifest, mapper_sha, results):
    arms = {}
    for name in ("native_70b_greedy", "speculative_native_8b", "speculative_mapped_70b_to_8b"):
        rows = [r["arms"][name] for r in results if name in r["arms"]]
        if not rows:
            continue
        med = lambda k: statistics.median(x[k] for x in rows if x.get(k) is not None)
        entry = {
            "samples": len(rows),
            "median_ttft_ms": med("ttft_ms"),
            "median_decode_ms": med("decode_ms"),
            "median_total_ms": med("total_ms"),
            "median_decode_tps": med("decode_tps"),
            "accuracy": (sum(1 for r in results
                             if r["arms"].get(name, {}).get("predicted") == r["reference"]) /
                         len(rows)),
        }
        if name != "native_70b_greedy":
            rates = [x["acceptance_rate"] for x in rows if x.get("acceptance_rate") is not None]
            entry["median_acceptance_rate"] = statistics.median(rates) if rates else None
            entry["mean_acceptance_rate"] = (sum(rates) / len(rates)) if rates else None
            entry["all_exact_native_70b"] = all(x["exact_native_70b"] for x in rows)
            entry["exact_count"] = sum(1 for x in rows if x["exact_native_70b"])
        arms[name] = entry
    summary = {
        "schema_version": "ultravox-70b-8b-specdec-benchmark/v1",
        "benchmark": manifest["benchmark"],
        "proposal_length": args.proposal_length,
        "max_new_tokens": args.max_new_tokens,
        "mapper_sha256": mapper_sha,
        "arms": arms,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
