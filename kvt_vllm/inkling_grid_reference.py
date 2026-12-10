"""CPU reference math for the compact fixed-grid serving experiment."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, token_features
from kvt_vllm.inkling_grid_projection_student import entries, from_entries
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require


def load_weights(root):
    meta = json.loads((root / "index.json").read_text())
    path = root / "weights.pt"
    _require(meta["complete"] and meta["weights_sha256"] == file_digest(path), "incomplete grid weights")
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu"), meta


def compact_ids(ids, prefix, head):
    pos = positions(prefix, head)
    _require(len(pos) > head and prefix < len(ids), "invalid compact prefix")
    return [ids[i] for i in pos] + ids[prefix:], torch.tensor(pos)


def project_columns(columns, projection):
    n = len(columns[0])
    _require(all(c.device.type == "cpu" and len(c) == n for c in columns), "reference projection requires CPU columns")
    return torch.cat([torch.cat([c[i : i + 512] for c in columns], 1) @ projection for i in range(0, n, 512)])


def vocabulary_entries(table, student):
    # Whole-vocabulary setup, independent of all benchmark prompts. Use the same
    # BF16 GEMM dimensions as reference rows; final table chunk is audited below.
    return torch.cat([entries(table[i : i + 512], student) for i in range(0, len(table), 512)])


def distilled_features(table_entries, ids, student):
    return from_entries(table_entries[torch.tensor(ids)], student)


@torch.inference_mode()
def copy_and_correct(arena, projected, pos, head, weights):
    phi = token_features(projected, pos, group_indices(len(projected), head, pos)) if weights is not None else None
    for rank in range(8):
        arena.ready("source", rank)
        arena.claim("target", rank)
        source, target = arena.local_buffer(f"source/{rank}"), arena.local_buffer(f"target/{rank}")
        _require(source.shape == target.shape, "compact native source/target layouts differ")
        target.copy_(source)
        if weights is not None:
            for bank in range(8):
                visit = 5 + 6 * bank
                k, v = [arena.tensor(f"target/{rank}/{visit}/{s}") for s in ("cached_k", "cached_v")]
                initial = torch.stack([k.flatten(1).cpu(), v.flatten(1).cpu()], 1)
                cell = 8 * bank + rank
                result = apply_weights(phi, initial, head, weights["key"][cell], weights["value"][cell])
                k.copy_(result[:, 0].reshape(k.shape))
                v.copy_(result[:, 1].reshape(v.shape))
        torch.cuda.synchronize(target.device)
    return dict(
        native_state_tensors=2304,
        corrected_global_tensors=128 if weights is not None else 0,
        correction_device="cpu",
        physical_positions="consecutive",
        compact_tokens=len(pos),
    )


def gate_targets(arena, reference_root, mapping, uid):
    item = mapping["items"][uid]
    directory = reference_root / "small"
    paths = sorted(directory.glob(item["artifact"] + ".rank*.pt"))
    _require(len(paths) == 8, f"expected eight target reference ranks: {directory}")
    count, differences = 0, []
    for path in paths:
        envelope = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        receipt = next(r for r in item["rank_receipts"] if r["rank"] == envelope["snapshot"]["rank"])
        _require(file_digest(path) == receipt["sha256"], "reference tensor file changed")
        snapshot = envelope["snapshot"]
        rank = snapshot["rank"]
        _require(envelope["prefix_sha256"] == arena.config["prefix_sha256"], "reference compact prefix differs")
        for visit, state in enumerate(snapshot["states"]):
            for name, expected in state["groups"].items():
                actual = arena.tensor(f"target/{rank}/{visit}/{name}").cpu()
                count += 1
                if not torch.equal(actual, expected):
                    delta = actual.float() - expected.float()
                    differences.append(
                        dict(
                            rank=rank,
                            visit=visit,
                            state=name,
                            max_abs=delta.abs().max().item(),
                            rms=delta.square().mean().sqrt().item(),
                        )
                    )
    _require(count == 2304, "incomplete reference target gate")
    return dict(
        compared=count,
        equal=count - len(differences),
        differences=differences,
        reference_mapping_sha256=file_digest(Path(mapping["_path"])) if "_path" in mapping else None,
    )
