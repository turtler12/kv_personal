"""Translate pinned packed-vLLM Mini state into native Small rank envelopes.

``translate`` accepts live/exported rank envelopes, actual prefix token IDs and
the native Mini embedding_rpc bundle, augmented with ``identity`` equal to the
source worker identity. Embedding stride must be one: rows contain normalized
[t,t-1] embeddings, with zero previous at t=0. The receiver signature is the
actual Small worker's _signature(), not a guessed HF layout. For a chat opening,
pass its native Small rank envelopes and exact head_input_ids; for raw latency
pass neither. Small never runs on the translated prefix in this module.

All source TP ranks are required. KV/preconv vectors concatenate in rank/head
order; post-projection hidden replicas must agree exactly. Each full-output
ridge map is applied once, split into receiver rank-local heads for KV/preconv,
and replicated for hidden streams. Retain global KV, W-1 local KV and K-1 conv
rows only. Missing donor history raises rather than synthesizing expired rows.

A ResidentRidge on cuda keeps weights and matmul resident; pass output_device
to choose GPU envelopes or CPU persistence. Path mode hashes/loads one map at
a time and includes that IO in translation_wall_seconds. read_envelopes and
save_translated are OFFLINE file stages timed separately: include them, capture,
transport, and native suffix in any end-to-end benchmark. No latency or released
model correctness claim follows from CPU geometry tests. No scheduler lifecycle
or native suffix token processing is performed here.
"""

from __future__ import annotations

import copy
import hashlib
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_training import REPLICAS, STATES
from kvt_vllm.inkling_transfer import digest, load_rank, save_rank, verify_ranks
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require
from scripts.inkling_ridge_apply import ResidentRidge, _check_index, _load_map, _sync
from scripts.inkling_ridge_capture import source_visits


def fitted_source_visits(index, source_layout, target_layout, visit):
    """Validate the trained cutoff without renormalizing full-model layer positions."""
    depth = index.get("source_visit_limit", index["run"].get("source_visit_limit", len(source_layout)))
    _require(index["run"].get("source_visit_limit", depth) == depth, "conflicting fitted donor depth")
    if depth == len(source_layout):
        return source_visits(source_layout, target_layout, visit)
    _require(depth in (6, 12, 24) and len(source_layout) == len(target_layout) == 48,
             "unsupported fitted donor depth/layout")
    choices = [i for i, item in enumerate(source_layout[:depth]) if item["type"] == target_layout[visit]["type"]]
    _require(bool(choices), "no compatible donor attention type")
    nearest = sorted(choices, key=lambda i: (abs(i / 47 - visit / 47), i))[:2]
    return nearest if len(nearest) == 2 else nearest * 2


def _token_ids(ids):
    _require(isinstance(ids, (list, tuple)) and all(type(t) is int and t >= 0 for t in ids), "invalid token IDs")
    return list(ids)


def _layout(signature):
    _require(signature and [s["visit"] for s in signature] == list(range(len(signature))),
             "missing/duplicate logical visits")
    owners = [s[key] for s in signature for key in ("attention", "convolution")]
    _require(len(set(owners)) == len(owners), "logical visit cache owners alias")
    for s in signature:
        h, d, hidden, kernel = (s[k] for k in ("heads", "head_dim", "hidden_size", "kernel_size"))
        _require(all(type(v) is int and v > 0 for v in (h, d, hidden, kernel)) and hidden % h == 0
                 and kernel >= 2 and (s["window"] is None or type(s["window"]) is int and s["window"] >= 2),
                 "invalid packed geometry")
        _require([tuple(x) for x in s["streams"]] ==
                 [(0, d), (d, d), (2 * d, hidden // h), (2 * d + hidden // h, hidden // h)],
                 "invalid replicated hidden stream layout")
    return [{"physical_layer": s["physical"], "cache_slot": s["visit"],
             "type": "full_attention" if s["window"] is None else "sliding_attention"} for s in signature]


def _start(layout, state, length):
    capacity = (length if layout["window"] is None else layout["window"] - 1) if state in STATES[:2] else layout["kernel_size"] - 1
    return max(0, length - capacity)


def _width(layout, state):
    return layout["hidden_size"] if state in REPLICAS else layout["heads"] * layout["head_dim"]


def _checked(envelopes, ids, *, expected_identity=None):
    _require(envelopes and ids, "nonempty rank envelopes and prefix required")
    identity = envelopes[0]["identity"]
    world = identity["world"]
    _require(type(world) is int and world > 0 and len(envelopes) == world, "missing source/head TP ranks")
    _require(identity.get("runtime") == VERSION and (expected_identity is None or identity == expected_identity),
             "rank model/runtime identity mismatch")
    ordered = sorted(envelopes, key=lambda e: e["snapshot"]["rank"])
    _require([e["snapshot"]["rank"] for e in ordered] == list(range(world)), "duplicate/missing TP ranks")
    signature = ordered[0]["snapshot"]["signature"]
    _layout(signature)
    length = len(ids)
    for envelope in ordered:
        snapshot = envelope["snapshot"]
        _require(envelope["identity"] == identity and envelope["prefix_sha256"] == digest(ids),
                 "rank token/model identity mismatch")
        _require(snapshot["format"] == FORMAT and snapshot["runtime"] == VERSION and snapshot["world"] == world
                 and snapshot["prefix_length"] == length and snapshot["signature"] == signature
                 and snapshot["request_id"] == ordered[0]["snapshot"]["request_id"]
                 and len(snapshot["states"]) == len(signature), "rank geometry/extent mismatch")
        for spec, state in zip(signature, snapshot["states"], strict=True):
            ks, cs = _start(spec, "cached_k", length), _start(spec, "conv_k", length)
            _require((state["kv_start"], state["conv_start"]) == (ks, cs), "source/head absolute positions mismatch")
            _require(set(state["groups"]) == set(STATES), "missing packed state group")
            for name, value in state["groups"].items():
                shape = ((length - ks, spec["heads"], spec["head_dim"]) if name in STATES[:2]
                         else (length - cs, _width(spec, name)))
                _require(isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 and tuple(value.shape) == shape,
                         f"invalid packed tensor shape/dtype: {name}")
                _require(bool(torch.isfinite(value).all()), "nonfinite packed source/head state")
                if name in REPLICAS:
                    first = ordered[0]["snapshot"]["states"][spec["visit"]]["groups"][name]
                    _require(torch.equal(value.to(first.device), first), "hidden TP replicas differ")
    return identity, signature, ordered


def _slice(envelopes, visit, state, start, stop, device, *, replicate=False):
    parts = []
    for envelope in envelopes[:1] if replicate else envelopes:
        data = envelope["snapshot"]["states"][visit]
        offset = data["kv_start" if state in STATES[:2] else "conv_start"]
        _require(offset <= start <= stop <= envelope["snapshot"]["prefix_length"], "required donor/native history was evicted")
        parts.append(data["groups"][state][start - offset:stop - offset].flatten(1).to(device, torch.float32))
    return parts[0] if replicate else torch.cat(parts, dim=-1)


def _tensor_digest(value):
    h = hashlib.sha256()
    for begin in range(0, len(value), 512):
        h.update(value[begin:begin + 512].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def same_model_directory(recorded, live):
    if recorded == live:
        return True
    if not isinstance(recorded, str) or not isinstance(live, str):
        return False
    a, b = Path(recorded), Path(live)
    return a.is_absolute() and b.is_absolute() and a.is_dir() and b.is_dir() and a.samefile(b)


def matching_config_hash(captured, live):
    if captured.get("config_sha256") == live["config_sha256"]:
        return True
    old, new = captured.get("model"), live["model"]
    if old == new or not same_model_directory(old, new):
        return False
    from vllm.transformers_utils.config import get_config

    # HF includes the absolute mount name in its serialized config. Prove both
    # recorded digests from the same directory, changing exactly that field.
    config = get_config(new, True, revision=live["model_revision"]).to_dict()
    if config.get("_name_or_path") != new or digest(config) != live["config_sha256"]:
        return False
    return digest({**config, "_name_or_path": old}) == captured.get("config_sha256")


def _provenance(provenance, source_identity, target_identity, source_layout, target_layout):
    settings = provenance.get("capture", {}).get("settings", {})
    for role, identity, layout in (("mini", source_identity, source_layout), ("small", target_identity, target_layout)):
        _require(all(isinstance(identity.get(k), str) and identity[k] for k in
                     ("model", "model_revision", "config_sha256")), "missing deployed model/config provenance")
        _require(identity.get("runtime") == VERSION and identity.get("precision") == "torch.bfloat16",
                 "require pinned native BF16 deployment identity")
        _require(same_model_directory(provenance[role].get("model"), identity["model"])
                 and provenance[role].get("revision") == identity["model_revision"],
                 f"checkpoint {role} model/revision differs from deployed identity")
        captured = settings.get(role, {}).get("runtime", {})
        _require(same_model_directory(captured.get("model"), identity["model"])
                 and all(captured.get(k) == identity.get(k) for k in
                         ("model_revision", "runtime", "precision")) and matching_config_hash(captured, identity),
                 f"checkpoint {role} was not captured by this packed runtime/config/precision")
        _require(settings.get("visits", {}).get(role) == layout, "checkpoint logical visit layout mismatch")
    _require((source_identity["model"], source_identity["model_revision"]) !=
             (target_identity["model"], target_identity["model_revision"])
             and digest(source_identity) != digest(target_identity), "Mini and Small identities must be distinct")


@torch.no_grad()
def translate(checkpoint, sources, *, provenance, source_input_ids, target_input_ids, embedding_bundle,
              target_identity, target_signature, head_input_ids=(), heads=None, request_id="ridge-translated",
              batch_rows=512, device=None, output_device="cpu", adapter=None):
    """Return (Small rank envelopes, receipt), without any receiver model call."""
    started = time.perf_counter()
    _require(type(batch_rows) is int and batch_rows > 0 and isinstance(request_id, str) and request_id,
             "positive row batch and request identity required")
    resident = checkpoint if isinstance(checkpoint, ResidentRidge) else None
    _require(resident is None or not resident.closed, "resident mapper is closed")
    device = torch.device(device if device is not None else resident.device if resident else "cpu")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _require(device.type in {"cpu", "cuda"} and (resident is None or device == resident.device), "mapper device mismatch")
    output_device = torch.device(output_device)
    _require(output_device.type in {"cpu", "cuda"}, "unsupported output device")
    _sync(device)
    src_ids, tgt_ids, head_ids = map(_token_ids, (source_input_ids, target_input_ids, head_input_ids))
    _require(src_ids == tgt_ids and len(tgt_ids) > len(head_ids) and tgt_ids[:len(head_ids)] == head_ids,
             "Mini/Small prefix IDs or native opening do not align")
    source_identity, source_signature, sources = _checked(sources, src_ids)
    source_layout, target_layout = _layout(source_signature), _layout(target_signature)
    _require(all(s["physical"] == s["visit"] and s["pass"] == 0 for s in target_signature),
             "Small target must have distinct nonlooping physical visits")
    world = target_identity["world"]
    _require(type(world) is int and world > 0, "invalid receiver TP world")
    _provenance(provenance, source_identity, target_identity, source_layout, target_layout)
    if head_ids:
        _, head_signature, heads = _checked(heads, head_ids, expected_identity=target_identity)
        _require(head_signature == target_signature, "native head receiver geometry mismatch")
    else:
        _require(not heads, "zero opening must not supply native receiver context")
    embeddings, info = embedding_bundle["embeddings"], embedding_bundle["info"]
    _require(embedding_bundle.get("identity") == source_identity, "embedding source model identity mismatch")
    _require(info["token_hash"] == digest(src_ids) and info["stride"] == 1
             and list(embeddings.shape) == info["shape"] and embeddings.ndim == 3
             and embeddings.shape[:2] == (len(src_ids), 2)
             and embeddings.shape[-1] == source_signature[0]["hidden_size"]
             and embeddings.is_floating_point() and bool((embeddings[0, 1] == 0).all()),
             "need aligned native t/t-1 embeddings at every position, zero previous at t0")
    _require(torch.equal(embeddings[1:, 1], embeddings[:-1, 0]), "previous embedding does not match actual token t-1")
    _require(_tensor_digest(embeddings) == info["sha256"], "embedding tensor digest mismatch")
    directory = None if resident else Path(checkpoint)
    index = resident.index if resident else _check_index(directory, provenance)
    _require(index["run"]["provenance"] == provenance and index["complete"] is True
             and index["run"]["lambda"] == 0.01 and index["run"]["lambda_scale"] == "sum",
             "ridge checkpoint convention/provenance mismatch")
    length, head_length = len(tgt_ids), len(head_ids)
    snapshots = [{"format": FORMAT, "runtime": VERSION, "rank": rank, "world": world,
                  "request_id": request_id, "prefix_length": length, "signature": copy.deepcopy(target_signature),
                  "states": [{"kv_start": _start(s, "cached_k", length), "conv_start": _start(s, "conv_k", length),
                              "groups": {}} for s in target_signature]} for rank in range(world)]

    def maps():
        if resident:
            yield from resident._entries
        else:
            for map_id, ref in index["maps"].items():
                value = _load_map(directory, index, map_id, ref)
                yield map_id, ref, value["metadata"], value["W"].to(device)

    if adapter is not None and hasattr(adapter, "bind"):
        adapter.bind(src_ids)
    used, seen = [], set()
    for map_id, ref, metadata, weights in maps():
        spec = metadata["map"]
        visit, state, neighbors = spec["target_visit"], spec["state"], spec["source_visits"]
        _require(type(visit) is int and 0 <= visit < len(target_signature) and state in STATES
                 and (visit, state) not in seen, "duplicate/invalid target map")
        _require(neighbors == fitted_source_visits(index, source_layout, target_layout, visit), "incorrect nearest compatible source visits")
        seen.add((visit, state))
        target = target_signature[visit]
        begin, mapped_begin = _start(target, state, length), max(head_length, _start(target, state, length))
        local_width = _width(target, state)
        width = local_width if state in REPLICAS else local_width * world
        input_width = sum(_width(source_signature[v], state) * (1 if state in REPLICAS else source_identity["world"])
                          for v in neighbors) + 2 * embeddings.shape[-1]
        _require(tuple(weights.shape) == (input_width, width), "ridge map input/output geometry mismatch")
        outputs = [torch.empty((length - begin, local_width), dtype=torch.bfloat16, device=output_device)
                   for _ in range(world)]
        if begin < head_length:
            for rank in range(world):
                outputs[rank][:head_length - begin].copy_(
                    _slice([heads[rank]], visit, state, begin, head_length, output_device, replicate=True))
        finite = torch.ones((), dtype=torch.bool, device=device)
        for offset in range(mapped_begin, length, batch_rows):
            stop = min(length, offset + batch_rows)
            features = [_slice(sources, v, state, offset, stop, device, replicate=state in REPLICAS) for v in neighbors]
            features.append(embeddings[offset:stop].flatten(1).to(device, torch.float32))
            x = torch.cat(features, dim=-1).to(dtype=weights.dtype)
            prediction = x @ weights
            if adapter is not None:
                if hasattr(adapter, "apply"):
                    prediction = adapter.apply(map_id, x, prediction, offset, stop)
                else:
                    prediction = adapter.predict(map_id, x, prediction)
            prediction = prediction.to(torch.bfloat16)
            finite.logical_and_(torch.isfinite(x).all() & torch.isfinite(prediction).all())
            for rank in range(world):
                part = prediction if state in REPLICAS else prediction[:, rank * local_width:(rank + 1) * local_width]
                outputs[rank][offset - begin:stop - begin].copy_(part)
        _require(bool(finite), "nonfinite map features/output")
        for rank, value in enumerate(outputs):
            if state in STATES[:2]:
                value = value.reshape(-1, target["heads"], target["head_dim"])
            snapshots[rank]["states"][visit]["groups"][state] = value
        used.append({"id": map_id, "sha256": ref["sha256"], "source_visits": neighbors,
                     "target_visit": visit, "state": state, "retained_positions": [begin, length],
                     "mapped_positions": [mapped_begin, length]})
    _require(seen == {(v, s) for v in range(len(target_signature)) for s in STATES}, "missing six-state receiver maps")
    _sync(device)
    _sync(output_device)
    receipt = {"format": "inkling-packed-translation-v1", "source_identity": source_identity,
               "target_identity": target_identity, "source_identity_sha256": digest(source_identity),
               "target_identity_sha256": digest(target_identity), "source_input_ids_sha256": digest(src_ids),
               "target_input_ids_sha256": digest(tgt_ids), "native_head_input_ids_sha256": digest(head_ids),
               "source_request_ids": [e["snapshot"]["request_id"] for e in sources],
               "source_rank_sha256": [e.get("rank_receipt", {}).get("sha256") for e in sources],
               "source_state_positions": [{"visit": v, "kv": [s["kv_start"], length],
                                            "conv": [s["conv_start"], length]}
                                           for v, s in enumerate(sources[0]["snapshot"]["states"])],
               "embedding_positions": [0, length],
               "source_layout_sha256": digest(source_signature), "target_layout_sha256": digest(target_signature),
               "embedding_sha256": info["sha256"], "manifest_sha256": index["run"]["manifest_sha256"],
               "mapper_sha256": digest(index), "native_head_tokens": head_length,
               "translated_context_tokens": length - head_length, "target_native_context_tokens": 0,
               "prefix_length": length, "maps": used, "mapper_device": str(device), "output_device": str(output_device),
               "weight_dtype": str(weights.dtype), "matmul_precision": torch.get_float32_matmul_precision(),
               "batch_rows": batch_rows, "source_visit_limit": index.get("source_visit_limit", index["run"].get("source_visit_limit", len(source_layout))),
               "mode": "resident" if resident else "offline-reference", "weights_read_per_request": resident is None,
               "resident_load_wall_seconds": resident.load_wall_seconds if resident else None,
               "translation_wall_seconds": time.perf_counter() - started,
               "timing_scope": "validation, embedding hash, map IO if reference, matmul and output transfers; excludes rank file IO"}
    if adapter is not None:
        receipt["baseline_sha256"] = receipt["mapper_sha256"]
        receipt["adapter_format"] = adapter.format
        receipt["adapter_sha256"] = adapter.adapter_sha256
        receipt["mapper_sha256"] = digest([receipt["baseline_sha256"], adapter.adapter_sha256])
    for snapshot in snapshots:
        snapshot["translation"] = receipt
    return [{"identity": copy.deepcopy(target_identity), "prefix_sha256": digest(tgt_ids), "snapshot": s}
            for s in snapshots], receipt


def read_envelopes(root, artifact, identity, input_ids):
    """Offline validated disk input. Time this stage in any end-to-end benchmark."""
    ids = _token_ids(input_ids)
    receipts = verify_ranks(root, artifact, identity, len(ids), digest(ids), identity["world"])
    return [{"identity": copy.deepcopy(identity), "prefix_sha256": digest(ids),
             "snapshot": load_rank(root, artifact, receipt), "rank_receipt": copy.deepcopy(receipt)} for receipt in receipts]


def save_translated(root, artifact, envelopes):
    """Offline normal rank publication, with its actual serialization/hash time."""
    started = time.perf_counter()
    Path(root).mkdir(parents=True, exist_ok=True)
    receipts = [save_rank(root, artifact, e["snapshot"], e["identity"], e["prefix_sha256"]) for e in envelopes]
    return {"rank_receipts": receipts, "rank_save_wall_seconds": time.perf_counter() - started,
            "scope": "offline rank serialization and SHA256; not included in translation_wall_seconds"}
