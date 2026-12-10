"""Patch a compact prefix's global cache pages while the same Small request still owns them."""

import time

import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_transfer import atomic_write, file_digest


def next_budget(computed, prefix, budget):
    if min(computed, prefix, budget) < 0 or prefix == 0 or budget == 0:
        raise ValueError("invalid scheduling boundary")
    return min(budget, prefix - computed) if computed < prefix else budget


def load_features(folder, request, *, timeout=90):
    """The writer publishes an atomic, request-specific receipt after writing features."""
    import json

    ready = folder / "features.json"
    until = time.monotonic() + timeout
    while not ready.is_file():
        if time.monotonic() >= until:
            raise TimeoutError("projected Mini features did not reach the receiver")
        time.sleep(0.001)
    obj = json.loads(ready.read_text())
    for key in ("nonce", "prefix_sha256", "source_prefix_sha256", "prefix", "head", "weight_index_sha256"):
        if obj[key] != request[key]:
            raise ValueError(f"feature request identity mismatch for {key}")
    f = folder / "features.pt"
    if f.stat().st_size != obj["bytes"]:
        raise ValueError("feature tensor length mismatch")
    # The writer and workers share one immutable request file on the same host.
    # Audit mode additionally re-hashes its bytes on every rank.
    if request.get("gate") and file_digest(f) != obj["sha256"]:
        raise ValueError("feature content hash mismatch")
    features = torch.load(f, weights_only=True, mmap=True, map_location="cpu")
    if tuple(features.shape) != (request["prefix"], 128) or features.dtype != torch.float32:
        raise ValueError("invalid pooled Mini features")
    return features


def publish_features(folder, request, features):
    if (
        features.device.type != "cpu"
        or features.dtype != torch.float32
        or tuple(features.shape) != (request["prefix"], 128)
    ):
        raise ValueError("invalid feature publication")
    f = folder / "features.pt"
    if f.exists() or (folder / "features.json").exists():
        raise FileExistsError("duplicate feature publication")
    atomic_write(f, features.contiguous(), tensor=True)
    fields = {
        k: request[k]
        for k in ("nonce", "prefix_sha256", "source_prefix_sha256", "prefix", "head", "weight_index_sha256")
    }
    atomic_write(folder / "features.json", dict(**fields, bytes=f.stat().st_size, sha256=file_digest(f)))


@torch.inference_mode()
def patch_pages(bridge, tables, features, head, weights, math):
    """Leave the native opening, 40 local caches, and all convolution states in place."""
    if math not in ("cpu", "gpu") or bridge.world != 8 or features.shape[1] != 128:
        raise ValueError("unsupported page patch layout")
    prefix = len(features)
    if not 0 < head < prefix:
        raise ValueError("invalid native opening")
    globals_ = [v for v in bridge.visits if v.window is None]
    if [v.logical_visit for v in globals_] != list(range(5, 48, 6)):
        raise ValueError("unexpected global visit layout")
    slots = bridge.request_slots()
    device = globals_[0].kv.device if math == "gpu" else torch.device("cpu")
    data = features.to(device)
    key, value = weights
    for b, v in enumerate(globals_):
        blocks, offsets = slots(v.kv, tables[v.attention_name], 0, prefix)
        raw = v.kv[blocks, :, offsets, :]
        if raw.shape != (prefix, 1, 256) or v.head_dim != 128:
            raise ValueError("unexpected native rank K/V shape")
        native = raw.reshape(prefix, 2, 128).to(device)
        fitted = apply_weights(data, native, head, key[b], value[b])
        # Advanced indexing writes directly to the receiver's original request pages.
        v.kv[blocks[head:], :, offsets[head:], :] = fitted[head:].to(v.kv.device).reshape(-1, 1, 256)
    return len(globals_)


def audit_pages(bridge, tables, request, expected):
    """Compare all states on a dedicated proof request before Small consumes its suffix."""
    actual = bridge.export_request(tables, request["prefix"], request_id=request["request_id"])
    ref = torch.load(expected, weights_only=True, mmap=True, map_location="cpu")
    if ref["prefix_sha256"] != request["prefix_sha256"] or ref["snapshot"]["rank"] != bridge.rank:
        raise ValueError("unrelated reference snapshot")
    count = 0
    diff = []
    for i, (x, y) in enumerate(zip(actual["states"], ref["snapshot"]["states"], strict=True)):
        if (
            x["kv_start"] != y["kv_start"]
            or x["conv_start"] != y["conv_start"]
            or x["groups"].keys() != y["groups"].keys()
        ):
            raise ValueError("reference cache extents differ")
        for name, t in x["groups"].items():
            other = y["groups"][name]
            if t.shape != other.shape or t.dtype != other.dtype:
                raise ValueError("reference cache geometry differs")
            if not torch.equal(t, other):
                error = t.float() - other.float()
                diff.append(
                    dict(
                        visit=i,
                        state=name,
                        changed=int((t != other).sum()),
                        max_abs=float(error.abs().max()),
                        rms=float(error.square().mean().sqrt()),
                    )
                )
            count += 1
    if count != 288:
        raise ValueError("incomplete per-rank state audit")
    return dict(compared=count, equal=count - len(diff), differences=diff)
