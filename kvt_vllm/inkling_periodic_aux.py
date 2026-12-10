"""Native Small global features from a fixed, causal grid of original token positions."""

import uuid
from contextlib import ExitStack

import torch

from kvt_vllm.inkling_retrieval_probe import allocate, gather
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_shared_global_fit import ORDER


def positions(length, head, block=64, keep=8):
    if not (0 < head <= length and 0 < keep <= block):
        raise ValueError("invalid deterministic block or prefix")
    return list(range(head)) + [i for i in range(head, length) if (i - head) % block >= block - keep]


LAYOUTS = ("periodic8", "bookends8", "span128")


def layout_positions(length, head, layout):
    """Use the same native token budget for all three layouts, including partial blocks."""
    base = positions(length, head)
    if layout == "periodic8":
        return base
    if layout not in LAYOUTS:
        raise ValueError(f"unknown fixed layout {layout}")
    budget = len(base) - head
    if layout == "bookends8":
        left = (budget + 1) // 2
        return list(range(head + left)) + list(range(length - (budget - left), length))
    result = list(range(head))
    for start in range(head, length, 1024):
        stop = min(start + 1024, length)
        full, partial = divmod(stop - start, 64)
        count = 8 * full + max(0, partial - 56)
        result.extend(range(stop - count, stop))
    assert len(result) == len(base)
    return result


def match_previous(anchors, original):
    """Index of the last Small observation at or before each original position."""
    assert anchors.ndim == original.ndim == 1 and int(anchors[0]) == 0
    return torch.searchsorted(anchors, original, right=True) - 1


@torch.inference_mode()
def capture(small, directory, job, destination, purpose, *, save_native=False):
    head = job["boundary"]["native_head_tokens"]
    original = job["boundary"]["input_ids"][: job["prefix_length"]]
    pos = positions(len(original), head)
    ids = [original[i] for i in pos]
    nonce = uuid.uuid4().hex
    with ExitStack() as scope:
        arena = allocate(directory / "small" / nonce, small, small, ids, scope)
        receipt = small.call("/teacher-capture", dict(input_ids=ids, nonce=nonce, artifact=nonce, purpose=purpose))
        assert receipt["prefix_sha256"] == digest(ids) and {t["rank"] for t in receipt["rank_receipts"]} == set(
            range(8)
        )
        idx = torch.arange(len(ids))
        glob = torch.stack([gather(arena, int(k.split(".")[0]), k.split(".")[1], idx) for k in ORDER], 1)
        assert glob.shape == (len(ids), 16, 1024)
        native_ranks = []
        if save_native:
            from kvt_vllm.inkling_retrieval_run import cpu_snapshot

            for rank, envelope in enumerate(arena.envelopes("source")):
                assert envelope["prefix_sha256"] == digest(ids) and envelope["snapshot"]["rank"] == rank
                file = destination.with_name(f"periodic-native.rank{rank}.pt")
                atomic_write(file, cpu_snapshot(envelope), tensor=True)
                native_ranks.append(dict(rank=rank, file=file.name, sha256=file_digest(file)))
        atomic_write(
            destination,
            dict(
                uid=job["uid"],
                original_prefix_sha256=digest(original),
                original_length=len(original),
                compressed_input_ids=ids,
                compressed_sha256=digest(ids),
                positions=torch.tensor(pos),
                head_length=head,
                block=64,
                keep=8,
                output_order=ORDER,
                y=glob,
            ),
            tensor=True,
        )
    return dict(
        file=destination.name,
        sha256=file_digest(destination),
        prefix_length=len(original),
        original_prefix_sha256=digest(original),
        sampled_tokens=len(ids),
        compressed_sha256=digest(ids),
        capture=receipt,
        native_ranks=native_ranks,
        positions="opening then last eight positions of every 64-token block",
        native_position_ids="consecutive positions on compressed input",
    )
