"""Pack paired Qwen3 KV value captures into leak-free train/evaluation tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def pack(
    root: Path,
    output: Path,
    train_count: int = 24,
    total_count: int = 32,
    source_model: str = "Qwen/Qwen3-8B",
    target_model: str = "Qwen/Qwen3-32B",
) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "format": "high-fidelity-value-split-v1",
        "source": source_model,
        "target": target_model,
        "train_indices": list(range(train_count)),
        "eval_indices": list(range(train_count, total_count)),
        "splits": {},
    }
    splits: dict[str, object] = {}
    for split, ids in (
        ("train", range(train_count)),
        ("eval", range(train_count, total_count)),
    ):
        by_side: dict[str, object] = {}
        split_rows: list[dict[str, object]] = []
        for side in ("source", "target"):
            examples = []
            expected_layers: int | None = None
            for offset, index in enumerate(ids):
                path = root / side / "train" / f"{index:05d}.safetensors"
                with safe_open(str(path), framework="pt", device="cpu") as handle:
                    metadata = handle.metadata() or {}
                    layers = int(metadata["layers"])
                    if expected_layers is None:
                        expected_layers = layers
                    elif layers != expected_layers:
                        raise ValueError(f"inconsistent layer count at {path}")
                    values = torch.stack(
                        [
                            handle.get_tensor(f"layers.{layer}.value")[0]
                            for layer in range(layers)
                        ]
                    )
                examples.append(values)
                identity = {
                    "index": index,
                    "exact_id": metadata["exact_id"],
                    "token_hash": metadata["token_hash"],
                }
                if side == "source":
                    split_rows.append(identity)
                elif split_rows[offset] != identity:
                    raise ValueError(f"unpaired source/target capture at index {index}")
            packed = torch.stack(examples, dim=1).contiguous()
            path = output / f"{split}-{side}.safetensors"
            save_file(
                {"values": packed},
                str(path),
                metadata={
                    "format": "high-fidelity-packed-values-v1",
                    "split": split,
                    "side": side,
                    "ids": json.dumps([row["exact_id"] for row in split_rows]),
                },
            )
            by_side[side] = {
                "path": str(path),
                "shape": list(packed.shape),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            print(
                "JCODE_PROGRESS "
                + json.dumps(
                    {"message": f"packed {split} {side} {list(packed.shape)}"}
                ),
                flush=True,
            )
        splits[split] = {"rows": split_rows, **by_side}
    manifest["splits"] = splits
    manifest_path = output / "leak-free-split-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--total-count", type=int, default=32)
    parser.add_argument("--source-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--target-model", default="Qwen/Qwen3-32B")
    args = parser.parse_args()
    path = pack(
        args.root,
        args.output,
        args.train_count,
        args.total_count,
        args.source_model,
        args.target_model,
    )
    print(json.dumps({"manifest": str(path), "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
