#!/usr/bin/env python3
"""Build the training-only intervention masks without loading model/cache tensors."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

os.environ.update({
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "USE_TF": "0", "USE_FLAX": "0", "TOKENIZERS_PARALLELISM": "false",
})

from prepare import load_verified_inputs, prepare_metadata  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STUDY = HERE.parent
TARGET = Path(
    "/Users/medha/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/"
    "snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
)
HELPER_SHA256 = "6677d005c1b92f1d5934ed0d459bfe91433e370be1d453d172f91fef9e72625b"
TOKENIZER_FILES = {
    "config.json": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
VERSIONS = {"torch": "2.9.1", "transformers": "4.57.3", "tokenizers": "0.22.2"}


def binding(path: Path, expected: str | None = None) -> dict[str, Any]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"input file changed: {path}")
    return {"path": str(path.absolute()), "bytes": len(raw), "sha256": digest}


def build() -> dict[str, Any]:
    helper = binding(HERE / "prepare.py", HELPER_SHA256)
    token_files = [binding(TARGET / name, sha) for name, sha in TOKENIZER_FILES.items()]
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"CPU preparation package versions changed: {versions}")
    inputs = load_verified_inputs(
        STUDY / "data-v1/train-cases.json", STUDY / "data-v1/manifest.json",
        STUDY / "capture-mps-v1/capture/capture-manifest.json",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        TARGET, local_files_only=True, use_fast=True, trust_remote_code=False,
    )
    if not tokenizer.is_fast:
        raise ValueError("the frozen fast tokenizer is required")
    if sorted(tokenizer.all_special_ids) != list(range(151643, 151657)):
        raise ValueError("the target tokenizer special-ID set changed")

    def tokenize(text: str) -> dict[str, Any]:
        return dict(tokenizer(text, add_special_tokens=False, return_offsets_mapping=True))

    result = prepare_metadata(inputs, tokenize, special_token_ids=tokenizer.all_special_ids)
    # Verify the tokenizer and helper remained unchanged through preparation.
    if token_files != [binding(TARGET / name, sha) for name, sha in TOKENIZER_FILES.items()]:
        raise ValueError("tokenizer files changed during preparation")
    if helper != binding(HERE / "prepare.py", HELPER_SHA256):
        raise ValueError("helper changed during preparation")
    result.update({
        "helper": helper,
        "builder": binding(Path(__file__)),
        "preparation_plan": binding(HERE / "PLAN.md"),
        "tokenizer": {
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "files": token_files,
            "add_special_tokens": False,
            "return_offsets_mapping": True,
            "local_files_only": True,
        },
        "versions": versions,
        "quality_certified": False,
        "gpu_execution_performed": False,
        "model_or_cache_tensors_loaded": False,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "prepared-metadata-v1.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"will not replace existing research metadata: {args.output}")
    result = build()
    payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    with args.output.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({
        **binding(args.output), "cases": len(result["cases"]),
        "case_ids_sha256": result["case_ids_sha256"],
        "gpu_execution_performed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
