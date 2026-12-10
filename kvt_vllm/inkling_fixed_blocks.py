"""Place native Small block states and mapped Mini states at original token positions."""

from dataclasses import dataclass

from kvt_vllm.inkling_training import STATES

# Fractions count whole right-aligned blocks. The latest block is always native.
MODES = {
    "all-native": ((0,), 1, ("cached_k", "cached_v")),
    "half": ((0,), 2, ("cached_k", "cached_v")),
    "three-quarters": ((0, 1, 2), 4, ("cached_k", "cached_v")),
    "quarter": ((0,), 4, ("cached_k", "cached_v")),
    "half-keys": ((0,), 2, ("cached_k",)),
    "half-values": ((0,), 2, ("cached_v",)),
    "terminal-only": ((), 1, ()),
}


@dataclass(frozen=True)
class Chunk:
    start: int
    stop: int
    overlap_start: int
    from_end: int


def chunks(n, h, block=1024, overlap=128):
    if not 0 < h < n or block < 1 or not 0 <= overlap < block:
        raise ValueError("invalid fixed-block layout")
    out = []
    for i, end in enumerate(range(n, h, -block)):
        start = max(h, end - block)
        out.append(Chunk(start, end, max(h, start - overlap), i))
    return out[::-1]


def standalone_ids(ids, h, c):
    return ids[:h] + ids[c.overlap_start : c.stop]


def used(c, mode):
    residues, modulus, _ = MODES[mode]
    return c.from_end % modulus in residues


def native_work(partition, h, mode):
    # All variants use native local and short-convolution history from the terminal block.
    parts = [c for c in partition if used(c, mode) or c.from_end == 0]
    return dict(
        native_unique_body_positions=sum(c.stop - c.start for c in partition if used(c, mode)),
        native_prefill_calls=len(parts),
        native_prefill_tokens=sum(h + c.stop - c.overlap_start for c in parts),
    )


def collect_chunk(native, target_envs, capture_envs, c, h, n):
    """Keep complete native global rows, plus final available local and convolution tails."""
    m = h + c.stop - c.overlap_start
    a = m - (c.stop - c.start)
    final = c.stop == n
    for rank, (tgt, src) in enumerate(zip(target_envs, capture_envs, strict=True)):
        s, d = src["snapshot"], tgt["snapshot"]
        assert src["identity"] == tgt["identity"] and d["rank"] == s["rank"] == rank
        assert d["prefix_length"] == n and s["prefix_length"] == m and s["signature"] == d["signature"]
        for visit, (target, donor, signature) in enumerate(zip(d["states"], s["states"], s["signature"], strict=True)):
            global_visit = signature["window"] is None
            assert global_visit == (visit % 6 == 5)
            for name in STATES:
                g, dest = donor["groups"][name], target["groups"][name]
                if global_visit and name in ("cached_k", "cached_v"):
                    assert len(g) == m and len(dest) == n
                    y = native[(rank, visit, name)]
                    y[c.start : c.stop].copy_(g[a:])
                    if final:
                        y[:h].copy_(g[:h])
                elif final:
                    # A Small terminal chunk contains enough real text for its 1,023 local
                    # positions and the three rows of all four short-convolution histories.
                    count = len(dest)
                    offset = "kv_start" if name in ("cached_k", "cached_v") else "conv_start"
                    assert m - donor[offset] == len(g) and n - target[offset] == count
                    assert count <= len(g) and (count <= c.stop - c.overlap_start or n == m)
                    dest.copy_(g[-count:])


def merge_global(target, baseline, native, partition, h, name, mode):
    if target.shape != baseline.shape or native.shape != target.shape:
        raise ValueError("global cache shape mismatch")
    assert partition[0].start == h and partition[-1].stop == len(target)
    target[:h].copy_(native[:h])
    for c in partition:
        take = used(c, mode) and name in MODES[mode][2]
        source = native if take else baseline
        target[c.start : c.stop].copy_(source[c.start : c.stop])
