"""CPU-only streaming dequantization of published Inkling 2 text checkpoints.

Reuses Transformers' Inkling2LoopDequantizeExperts (reference upstream commit
4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0), including Small's identical mixed
expert encoding. No model construction, GPUs, downloads, or inference.

Example (source weights must already exist; output must be a different path)::

  python -m scripts.inkling_checkpoint_convert --source /models/Mini \
    --output /models/Mini-BF16-text --model thinkingmachines/Inkling-2-Mini \
    --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9

Expert weights become BF16. Inputs to the upstream op are cast to BF16 exactly
as the native HF BF16 loader does (including amax rounding). Dense weights retain
their original dtype. Original
model.llm.* names are preserved: the native HF loader owns the official expert
interleave and remaining renames. Vision/MTP tensors are excluded. The original
multimodal config is retained with quantization_config removed; capture loads
its text config. Tokenizer sidecars are copied unchanged and hashed. The output
is for native TextModel loading, not a complete multimodal checkpoint.

Each output file holds one tensor, written in expert/row chunks. Source shards
are mmap-read, never materialized together. Default one expert per chunk bounds
Small w13 output chunks to about 40.5 MiB, plus upstream FP32/LUT temporaries and
source pages. Output disk still needs ~52 GB Mini / ~1.18 TB Small text weights
(check --inspect for exact dimensions); source files remain intact. Full source
SHA256 scans are deliberate extra sequential IO. Completed tensors resume only
after input provenance and output hashes match. The final HF index appears last.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import shutil
import struct
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import inkling_ridge_fit as ridge

FORMAT = "inkling-bf16-text-conversion-v1"
EXPERT = re.compile(r"^model\.llm\.layers\.\d+\.mlp\.experts\.w(?:13|2)_weight$")
SUFFIXES = ("", "_scale", "_amax", "_outer_scale_denominator")
SIDECARS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
            "generation_config.json")
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
          "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn}


def header(path):
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        ridge.require(length <= 100_000_000, "invalid safetensors header size")
        return json.loads(stream.read(length))


def plan(source):
    index = json.loads((source / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    files = {}
    for name in sorted(set(mapping.values())):
        ridge.require(Path(name).name == name, "source shard names must be plain filenames")
        files[name] = header(source / name)
    items, consumed = [], set()
    for key in sorted(mapping):
        if not key.startswith("model.llm."):
            continue
        if EXPERT.fullmatch(key):
            names = [key + suffix for suffix in SUFFIXES if key + suffix in mapping]
            ridge.require(key + "_scale" in mapping, f"missing expert scale: {key}")
            nvfp4 = key + "_amax" in mapping
            ridge.require((key + "_outer_scale_denominator" in mapping) == nvfp4, "incomplete NVFP4 metadata")
            info = files[mapping[key]][key]
            shape = list(info["shape"])
            ridge.require(len(shape) == 3, "expert weight must have three axes")
            scale = files[mapping[key + "_scale"]][key + "_scale"]
            ridge.require(info["dtype"] == ("U8" if nvfp4 else "F8_E4M3"), "unexpected packed weight dtype")
            ridge.require(scale["dtype"] == ("F8_E4M3" if nvfp4 else "U8"), "unexpected expert scale dtype")
            if nvfp4:
                shape[-1] *= 2
                ridge.require(files[mapping[key + "_amax"]][key + "_amax"]["shape"] == [shape[0]],
                              "NVFP4 requires one amax per expert")
                ridge.require(files[mapping[key + "_outer_scale_denominator"]][key + "_outer_scale_denominator"]["shape"] == [1],
                              "NVFP4 requires a scalar denominator")
            block = 16 if nvfp4 else 32
            ridge.require(shape[-1] % block == 0 and scale["shape"] == [*shape[:2], shape[-1] // block],
                          "expert block scale geometry mismatch")
            items.append({"key": key, "dtype": "BF16", "shape": shape, "expert": True,
                          "encoding": "NVFP4" if nvfp4 else "MXFP8", "sources": names})
            consumed.update(names)
    for key in sorted(mapping):
        if not key.startswith("model.llm.") or key in consumed:
            continue
        info = files[mapping[key]][key]
        ridge.require(not (".experts." in key and "_weight" in key), f"unrecognized expert sidecar: {key}")
        ridge.require(info["dtype"] in {"BF16", "F16", "F32", "F64", "I64", "I32", "BOOL"},
                      f"unsupported dense tensor dtype {info['dtype']}: {key}")
        items.append({"key": key, "dtype": info["dtype"], "shape": info["shape"], "expert": False, "sources": [key]})
    ridge.require(any(item["expert"] for item in items), "no published Inkling experts found")
    items.sort(key=lambda x: x["key"])
    for i, item in enumerate(items):
        item["path"] = f"model-{i + 1:05d}-of-{len(items):05d}.safetensors"
        item["bytes"] = math.prod(item["shape"]) * torch.empty((), dtype=DTYPES[item["dtype"]]).element_size()
    return mapping, items


def write_tensor(path, item, chunks):
    """Write standard safetensors incrementally; no full-bank contiguous clone."""
    descriptor = {"__metadata__": {"format": "pt"}, item["key"]: {
        "dtype": item["dtype"], "shape": item["shape"], "data_offsets": [0, item["bytes"]]}}
    encoded = json.dumps(descriptor, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    count = 0
    try:
        with temporary.open("wb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            for chunk in chunks:
                ridge.require(chunk.device.type == "cpu" and chunk.dtype == DTYPES[item["dtype"]], "invalid output chunk")
                if chunk.is_floating_point():
                    ridge.require(bool(torch.isfinite(chunk).all()), "non-finite converted weights")
                payload = chunk.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                stream.write(payload)
                count += len(payload)
            ridge.require(count == item["bytes"], "converted tensor byte count differs from plan")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def tensor_chunks(source, mapping, item, *, expert_chunk=1, dense_chunk_bytes=16 * 1024 * 1024):
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    with ExitStack() as stack:
        handles = {name: stack.enter_context(safe_open(str(source / name), framework="pt", device="cpu"))
                   for name in {mapping[key] for key in item["sources"]}}
        key = item["key"]

        def tensor(name, begin=None, end=None):
            handle = handles[mapping[name]]
            return handle.get_tensor(name) if begin is None else handle.get_slice(name)[begin:end]

        if not item["expert"]:
            if not item["shape"]:
                yield tensor(key)
                return
            row_bytes = item["bytes"] // max(1, item["shape"][0])
            rows = max(1, dense_chunk_bytes // max(1, row_bytes))
            for begin in range(0, item["shape"][0], rows):
                yield tensor(key, begin, begin + rows)
            return
        op = Inkling2LoopDequantizeExperts()
        patterns = [key + suffix for suffix in SUFFIXES]
        denominator = tensor(patterns[3]) if patterns[3] in mapping else None
        if denominator is not None:
            ridge.require(bool((denominator > 0).all()), "NVFP4 denominator must be positive")
        for begin in range(0, item["shape"][0], expert_chunk):
            inputs = {name: tensor(name, begin, begin + expert_chunk) for name in patterns[:3] if name in mapping}
            if denominator is not None:
                inputs[patterns[3]] = denominator
            # Match core_model_loading.spawn_materialize dtype semantics, including
            # FP32 amax rounding, before the official dequantization operation.
            inputs = {name: value.to(torch.bfloat16) for name, value in inputs.items()}
            yield op.convert(inputs, patterns, [key])[key]


def convert(source, output, *, model, revision, expert_chunk=1):
    from transformers import core_model_loading

    ridge.require(source.resolve() != output.resolve(), "source and output must differ")
    ridge.require(re.fullmatch(r"[0-9a-f]{40}", revision) is not None, "require an immutable 40-character source revision")
    ridge.require(expert_chunk >= 1, "expert_chunk must be positive")
    config = json.loads((source / "config.json").read_text())
    ridge.require(config.get("model_type") in {"inkling2", "inkling2_loop"}, "require published Inkling 2 configuration")
    mapping, items = plan(source)
    output.mkdir(parents=True, exist_ok=True)
    with ridge.output_lock(output):
        paths = sorted(set(mapping.values()) | {"config.json", "model.safetensors.index.json"}
                       | {name for name in SIDECARS if (source / name).exists()})
        identities = {name: ridge.file_identity(source / name) for name in paths}
        source_hashes = {name: ridge.file_digest(source / name) for name in paths}
        upstream = Path(inspect.getfile(core_model_loading))
        run = {"format": FORMAT, "source_model": model, "source_revision": revision,
               "source_files": source_hashes, "upstream_core_model_loading_sha256": ridge.file_digest(upstream),
               "converter_sha256": ridge.file_digest(Path(__file__)), "expert_chunk": expert_chunk,
               "scope": "text_only", "expert_output_dtype": "bfloat16", "dense_dtype": "preserved",
               "dequant_input_dtype": "bfloat16 (matches native HF loader)",
               "output_tensor_bytes": sum(item["bytes"] for item in items)}
        progress_path = output / "conversion.json"
        if progress_path.exists():
            progress = json.loads(progress_path.read_text())
            ridge.require(progress["run"] == run, "output belongs to different source or conversion settings")
        else:
            ridge.require(not any(output.glob("*.safetensors")) and not (output / "model.safetensors.index.json").exists(),
                          "output contains untracked checkpoint files")
            progress = {"run": run, "tensors": {}, "complete": False}
            ridge.atomic_save(progress_path, progress)
        for item in items:
            path = output / item["path"]
            if item["key"] in progress["tensors"]:
                ridge.require(ridge.file_digest(path) == progress["tensors"][item["key"]]["sha256"],
                              "completed output tensor hash mismatch")
                continue
            write_tensor(path, item, tensor_chunks(source, mapping, item, expert_chunk=expert_chunk))
            progress["tensors"][item["key"]] = {**item, "sha256": ridge.file_digest(path)}
            ridge.atomic_save(progress_path, progress)
            print(json.dumps({"tensor": item["key"], "bytes": item["bytes"], "done": len(progress["tensors"]),
                              "total": len(items)}), flush=True)
        ridge.require(all(ridge.file_identity(source / name) == identities[name] for name in paths),
                      "source changed during conversion")
        config.pop("quantization_config", None)
        config.get("text_config", {}).pop("quantization_config", None)
        ridge.atomic_save(output / "config.json", config)
        for name in SIDECARS:
            if (source / name).exists():
                shutil.copyfile(source / name, output / name)
        index = {"metadata": {"total_size": run["output_tensor_bytes"]},
                 "weight_map": {item["key"]: item["path"] for item in items}}
        ridge.atomic_save(output / "model.safetensors.index.json", index)
        progress["complete"] = True
        ridge.atomic_save(progress_path, progress)
        return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--expert-chunk", type=int, default=1)
    parser.add_argument("--inspect", action="store_true", help="read headers only; no writes, hashes or tensor reads")
    args = parser.parse_args()
    if args.inspect:
        _, items = plan(args.source)
        print(json.dumps({"tensors": len(items), "output_tensor_bytes": sum(x["bytes"] for x in items),
                          "largest_tensor_bytes": max(x["bytes"] for x in items),
                          "expert_encodings": sorted({x["encoding"] for x in items if x["expert"]})}))
        return
    if not all((args.output, args.model, args.revision)):
        parser.error("conversion requires --output, --model, and --revision")
    result = convert(args.source, args.output, model=args.model, revision=args.revision, expert_chunk=args.expert_chunk)
    print(json.dumps({"complete": result["complete"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
