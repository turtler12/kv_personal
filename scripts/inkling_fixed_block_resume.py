"""Resume a fixed-block cache publication using immutable rank artifacts."""

from pathlib import Path

from kvt_vllm.inkling_transfer import digest, rank_paths, verify_ranks


def available(root, stem, identity, ids):
    """Return a verified immutable generation or the first empty retry destination."""
    world = identity["world"]
    attempt = 0
    while True:
        name = stem if attempt == 0 else f"{stem}-attempt{attempt}"
        pairs = [p for rank in range(world) for p in rank_paths(Path(root), name, rank)]
        present = [p.is_file() for p in pairs]
        if not any(present):
            return name, None
        if all(present):
            # Mismatched model, hashes or original prompt are errors. Never bless a stale generation.
            receipts = verify_ranks(root, name, identity, len(ids), digest(ids), world)
            return name, receipts
        attempt += 1
