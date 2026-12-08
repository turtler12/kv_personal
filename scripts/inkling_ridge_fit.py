"""Forward-only ridge fitting from pinned, aligned Inkling captures.

Run ``python -m scripts.inkling_ridge_fit --manifest features.json --output ridge``.
No models are loaded. Inputs are a JSON manifest and ordinary torch.save files;
torch.load uses weights_only and mmap. Save shared tokens/embeddings once per
document and paired state rows separately per map. Paths are manifest-relative.
CPU is the default; --device cuda:0 places row batches, FP64 moments and the
solve on one GPU. Saved weights always live on CPU. An unavailable requested
CUDA device raises; choose --device cpu for an explicit fallback. Device choice
does not invalidate completed maps on resume. Only one writer may use an output
directory at a time, including --map jobs; a concurrent writer fails promptly.
Capture files must remain immutable while fitting. Shared-file hashes are
verified once per process and reused only while file identity/stat are unchanged.

Manifest (manifest_sha256 is sha256 of canonical JSON excluding that field)::

    {"format": "inkling-ridge-features-v1", "manifest_sha256": "...",
     "provenance": {"mini": {"model": "...", "revision": "..."},
                    "small": {"model": "...", "revision": "..."},
                    "tokenizer": {"id": "...", "revision": "..."},
                    "capture": {"revision": "...", "precision": "..."}},
     "documents": [{"id": "doc", "split": "train", "text_sha256": "...",
                    "shared": {"path": "doc.pt", "sha256": "..."}}],
     "maps": [{"id": "0.cached_k", "state": "cached_k",
               "source_visits": [0, 1], "target_visit": 0,
               "shards": [{"document_id": "doc", "path": "doc.0.k.pt", "sha256": "..."}]}]}

Shared file: document_id, text_sha256, mini_input_ids and small_input_ids
(identical int64[T]), positions (strictly increasing int64[N]), embeddings
(float[N,2,E], Mini's input embeddings at t and t-1). At t=0 the previous
embedding is zero; it never wraps to another document. State file: document_id,
map_id, shared_sha256, state, source_visits, target_visit, mini_positions and
small_positions (both identical to shared positions), mini (float[N,2,Dm]),
small (float[N,Ds]). Capture must export token-aligned rows before eviction or
convolution-buffer rollover, in logical visit order. The two source visits are
explicit: the capture planner chooses the nearest compatible visits.

Selection/eval documents may be declared without shared files; fitting refuses
their shards and duplicate text across splits. No evaluation is performed.
Each atomically saved map is a resumable checkpoint with W[in,out] float32,
metadata and training-only residual diagnostics. This is a ridge checkpoint,
not a serving adapter or evidence of successful state injection.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch

from kvt.methods.ridge import solve_spd

FORMAT = "inkling-ridge-features-v1"
LAMBDA = 0.01
STATES = {
    "cached_k": "stored key after convolution and clipping; no rotary transform",
    "cached_v": "stored value after convolution and normalization",
    "conv_k": "raw key projection before key convolution",
    "conv_v": "raw value projection before value convolution",
    "conv_attn": "attention output after output projection, before convolution",
    "conv_mlp": "MoE output before post-MLP convolution",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_manifest(manifest, *, shard_split="train"):
    require(shard_split in {"train", "selection"}, "invalid requested shard split")
    require(manifest.get("format") == FORMAT, "unsupported feature manifest format")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    require(manifest.get("manifest_sha256") == digest(body), "manifest provenance digest mismatch")
    provenance = manifest["provenance"]
    for section, fields in {"mini": ("model", "revision"), "small": ("model", "revision"),
                            "tokenizer": ("id", "revision"), "capture": ("revision", "precision")}.items():
        require(all(isinstance(provenance.get(section, {}).get(key), str)
                    and provenance[section][key].strip() for key in fields), f"missing {section} provenance")
    docs = {}
    texts = set()
    for doc in manifest["documents"]:
        require(isinstance(doc["id"], str) and doc["id"] and doc["id"] not in docs,
                "duplicate or invalid document id")
        require(doc["split"] in {"train", "selection", "eval"}, "invalid document split")
        require(is_sha(doc["text_sha256"]) and doc["text_sha256"] not in texts,
                "duplicate document text or invalid text digest (including across splits)")
        docs[doc["id"]] = doc
        texts.add(doc["text_sha256"])
    ids = set()
    targets = set()
    require(bool(manifest["maps"]), "no maps to fit")
    for spec in manifest["maps"]:
        require(isinstance(spec["id"], str) and re.fullmatch(r"[A-Za-z0-9_.-]+", spec["id"])
                and spec["id"] not in {".", ".."} and spec["id"] not in ids, "invalid or duplicate map id")
        require(spec["state"] in STATES, "unsupported state quantity")
        visits = spec["source_visits"]
        require(isinstance(visits, list) and len(visits) == 2 and len(set(visits)) == 2
                and all(type(v) is int and 0 <= v < 48 for v in visits), "need two distinct logical source visits")
        require(type(spec["target_visit"]) is int and 0 <= spec["target_visit"] < 48,
                "invalid target logical visit")
        target = (spec["target_visit"], spec["state"])
        require(target not in targets, "duplicate target map")
        targets.add(target)
        ids.add(spec["id"])
        seen = set()
        require(bool(spec["shards"]), "map has no training shards")
        for shard in spec["shards"]:
            doc_id = shard["document_id"]
            require(doc_id in docs and docs[doc_id]["split"] == shard_split,
                    "only training documents may be fitted" if shard_split == "train" else "unexpected evaluation split")
            require(doc_id not in seen, "duplicate document shard in map; store one aligned shard per document")
            seen.add(doc_id)
            for ref in (shard, docs[doc_id]["shared"]):
                require(isinstance(ref["path"], str) and ref["path"] and is_sha(ref["sha256"]),
                        "invalid shard path or digest")
    return docs


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def load_shard(root, ref, verified):
    path = (root / ref["path"]).resolve()
    identity = file_identity(path)
    if verified.get(path) != (identity, ref["sha256"]):
        require(file_digest(path) == ref["sha256"], f"shard digest mismatch: {path}")
        require(file_identity(path) == identity, f"capture changed while hashing: {path}")
        verified[path] = (identity, ref["sha256"])
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def indices(tensor, name):
    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.int64 and tensor.ndim == 1,
            f"{name} must be int64 vector")
    return tensor


def aligned_rows(shared, paired, doc, spec):
    require(shared["document_id"] == doc["id"] == paired["document_id"], "document identity mismatch")
    require(shared["text_sha256"] == doc["text_sha256"], "document text digest mismatch")
    require(paired["shared_sha256"] == doc["shared"]["sha256"], "shared capture provenance mismatch")
    require(paired["map_id"] == spec["id"], "map identity mismatch")
    for key in ("state", "source_visits", "target_visit"):
        require(paired[key] == spec[key], f"state quantity/visit mismatch: {key}")
    tokens = indices(shared["mini_input_ids"], "Mini token IDs")
    target_tokens = indices(shared["small_input_ids"], "Small token IDs")
    require(tokens.numel() > 0 and bool((tokens >= 0).all()) and torch.equal(tokens, target_tokens),
            "Mini/Small token IDs differ or are invalid")
    pos = indices(shared["positions"], "positions")
    require(pos.numel() > 0 and int(pos[0]) >= 0 and int(pos[-1]) < tokens.numel()
            and bool((pos[1:] > pos[:-1]).all()), "positions must be ordered, unique and within the document")
    for key in ("mini_positions", "small_positions"):
        require(torch.equal(indices(paired[key], key), pos), f"token alignment mismatch: {key}")
    mini, small, embeddings = paired["mini"], paired["small"], shared["embeddings"]
    for value, name, ndim in ((mini, "mini", 3), (small, "small", 2), (embeddings, "embeddings", 3)):
        require(isinstance(value, torch.Tensor) and value.is_floating_point() and value.ndim == ndim
                and value.shape[0] == len(pos) and value.shape[-1] > 0, f"invalid {name} feature shape/dtype")
    require(mini.shape[1] == embeddings.shape[1] == 2, "expected two source visits and t/t-1 embeddings")
    if int(pos[0]) == 0:
        require(bool((embeddings[0, 1] == 0).all()), "t=0 previous embedding must be zero, never wrap documents")
    return mini, small, embeddings


@torch.no_grad()
def fit_map(root, docs, spec, batch_rows, device, verified):
    gram = cross = None
    rows, dims = 0, None
    target_sq = torch.zeros((), dtype=torch.float64, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    for ref in spec["shards"]:
        doc = docs[ref["document_id"]]
        shared = load_shard(root, doc["shared"], verified)
        paired = load_shard(root, ref, verified)
        mini, small, embeddings = aligned_rows(shared, paired, doc, spec)
        shape = (mini.shape[-1], small.shape[-1], embeddings.shape[-1])
        require(dims is None or dims == shape, "feature widths changed between documents")
        dims = shape
        for start in range(0, mini.shape[0], batch_rows):
            stop = start + batch_rows
            x = torch.cat((mini[start:stop].flatten(1), embeddings[start:stop].flatten(1)), dim=1)
            x = x.to(device=device, dtype=torch.float64, non_blocking=True)
            y = small[start:stop].to(device=device, dtype=torch.float64, non_blocking=True)
            # Keep validation and diagnostics on-device until this map finishes.
            finite.logical_and_(torch.isfinite(x).all() & torch.isfinite(y).all())
            if gram is None:
                gram = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64, device=device)
                cross = torch.zeros((x.shape[1], y.shape[1]), dtype=torch.float64, device=device)
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, y)
            target_sq.add_(y.square().sum())
            rows += len(x)
        del shared, paired, mini, small, embeddings
    require(gram is not None and rows > 0, "no training rows")
    require(bool(finite), "non-finite capture features")
    weights = solve_spd(gram, cross, LAMBDA, dtype="float64").float()
    require(bool(torch.isfinite(weights).all()), "non-finite float32 checkpoint weights")
    w64 = weights.double()
    sse = float(target_sq - 2 * (w64 * cross).sum() + ((gram @ w64) * w64).sum())
    target_sq = float(target_sq)
    require(math.isfinite(sse) and math.isfinite(target_sq), "non-finite training residual statistics")
    return weights.cpu(), {"training_rows": rows, "training_sse": max(0.0, sse), "training_target_sq": target_sq,
                     "fit_device": str(device),
                     "mini_state_width": dims[0], "small_state_width": dims[1], "embedding_width": dims[2]}


def atomic_save(path, value, *, tensor=False):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if tensor:
            torch.save(value, temporary)
        else:
            temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def training_device(name):
    device = torch.device(name)
    require(device.type in {"cpu", "cuda"}, "training device must be cpu or cuda[:index]")
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA is unavailable; explicitly use --device cpu for CPU fitting")
        index = torch.cuda.current_device() if device.index is None else device.index
        require(index < torch.cuda.device_count(), "requested CUDA device does not exist")
        device = torch.device("cuda", index)
    return device


@contextmanager
def output_lock(output):
    """Kernel-released lock survives process crashes without stale-lock cleanup."""
    with (output / ".fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another fitter owns this output directory; use one writer per directory") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def fit(manifest_path, output, *, map_ids=None, batch_rows=512, device="cpu"):
    device = training_device(device)
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        return _fit(manifest_path, output, map_ids=map_ids, batch_rows=batch_rows, device=device)


def _fit(manifest_path, output, *, map_ids, batch_rows, device):
    require(type(batch_rows) is int and batch_rows > 0, "batch_rows must be positive")
    manifest = json.loads(manifest_path.read_text())
    docs = validate_manifest(manifest)
    selected = set(map_ids) if map_ids else {s["id"] for s in manifest["maps"]}
    require(selected <= {s["id"] for s in manifest["maps"]}, "unknown requested map id")
    verified = {}
    run = {"format": "inkling-ridge-checkpoint-v1", "manifest_sha256": manifest["manifest_sha256"],
           "provenance": manifest["provenance"], "lambda": LAMBDA, "lambda_scale": "sum",
           "center": False, "intercept": False, "solve_dtype": "float64", "weight_dtype": "float32",
           "input_order": ["mini_visit_0", "mini_visit_1", "mini_embedding_t", "mini_embedding_t_minus_1"]}
    index_path = output / "index.json"
    index = {"run": run, "maps": {}, "complete": False}
    if index_path.exists():
        index = json.loads(index_path.read_text())
        require(index["run"] == run, "output belongs to different manifest or fitting settings")
    for spec in manifest["maps"]:
        if spec["id"] not in selected:
            continue
        path = output / f"{spec['id']}.pt"
        metadata = {**run, "map": spec, "quantity": STATES[spec["state"]]}
        if path.exists():
            checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            require(checkpoint["metadata"] == metadata, f"existing map provenance mismatch: {path}")
            if spec["id"] in index["maps"]:
                require(file_digest(path) == index["maps"][spec["id"]]["sha256"], "checkpoint digest mismatch")
            w, stats = checkpoint["W"], checkpoint["training"]
            require(w.dtype == torch.float32 and tuple(w.shape) ==
                    (2 * (stats["mini_state_width"] + stats["embedding_width"]), stats["small_state_width"])
                    and bool(torch.isfinite(w).all()), "invalid checkpoint weights")
            del checkpoint, w
        else:
            require(spec["id"] not in index["maps"], "indexed checkpoint is missing")
            w, stats = fit_map(manifest_path.parent, docs, spec, batch_rows, device, verified)
            atomic_save(path, {"W": w, "metadata": metadata, "training": stats}, tensor=True)
            del w
        index["maps"][spec["id"]] = {"path": path.name, "sha256": file_digest(path), **stats}
        index["complete"] = len(index["maps"]) == len(manifest["maps"])
        atomic_save(index_path, index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map", dest="map_ids", action="append", help="fit only this map (repeatable); default all")
    parser.add_argument("--batch-rows", type=int, default=512)
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda[:index]; no implicit CUDA fallback")
    args = parser.parse_args()
    result = fit(args.manifest, args.output, map_ids=args.map_ids, batch_rows=args.batch_rows, device=args.device)
    print(json.dumps({"maps_saved": len(result["maps"]), "complete": result["complete"]}))


if __name__ == "__main__":
    main()
