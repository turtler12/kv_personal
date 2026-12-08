"""Serial native HF text-model captures and aligned day-one ridge shards.

Run separate ``capture --role mini`` and ``capture --role small`` processes,
then ``assemble``. Models must already be locally available. Default document
length is 32768, stride 16, and forward chunk size 512; --length is an explicit
fixture override. Only train documents are forwarded. Select/eval rows remain
manifest declarations, never training shards. No simultaneous model residency,
full-prefix recording, LM logits, weight downloads, or automatic device fallback.

Sample incoming native cache updates before eviction/convolution rollover.
Only selected rows cross to CPU, and one document's sampled states are retained
at a time. Full-attention KV still grows with document length, and native model
attention/workspace memory remains necessary. This is NOT a verified placement
recipe for released Mini/Small weights; CPU tests use tiny random text models.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import torch

from scripts import inkling_ridge_fit as ridge
from scripts import inkling_state_bridge as bridge

CAPTURE_FORMAT = "inkling-ridge-capture-v1"


def documents(path, *, length=32768):
    """Read pinned train_documents_day1 JSONL, checking text and token hashes."""
    rows, ids, texts = [], set(), set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        uid = row["id"]
        ridge.require(isinstance(uid, str) and uid and uid not in ids, "duplicate or invalid document id")
        ridge.require(row["split"] in {"train", "select", "selection", "eval"}, "invalid document split")
        tokens = row["input_ids"]
        ridge.require(isinstance(tokens, list) and len(tokens) == length
                      and all(type(x) is int and x >= 0 for x in tokens), "wrong document token length or IDs")
        text_hash = hashlib.sha256(row["prompt"].encode()).hexdigest()
        ridge.require(text_hash == row["prompt_sha256"] and text_hash not in texts,
                      "document text digest mismatch or duplicate text")
        ridge.require(ridge.digest(tokens) == row["input_ids_sha256"], "document token digest mismatch")
        ridge.require(isinstance(row["tokenizer"], str) and "@" in row["tokenizer"], "missing tokenizer pin")
        rows.append(row)
        ids.add(uid)
        texts.add(text_hash)
    ridge.require(bool(rows), "no documents")
    ridge.require(len({r["tokenizer"] for r in rows}) == 1, "documents have different tokenizer pins")
    return rows


def visit_layout(config):
    return [{"physical_layer": physical, "cache_slot": slot, "type": config.layer_types[physical]}
            for physical, slot in bridge.logical_visits(config)]


def source_visits(mini, small, target):
    """Nearest two same-attention-type visits by normalized execution depth."""
    ridge.require(len(mini) > 1 and len(small) > 1, "need multiple logical visits")
    eligible = [v for v, item in enumerate(mini) if item["type"] == small[target]["type"]]
    ridge.require(len(eligible) >= 2, "need two compatible Mini visits for every target type")
    return sorted(eligible, key=lambda v: (abs(v / (len(mini) - 1) - target / (len(small) - 1)), v))[:2]


@torch.no_grad()
def capture_states(model, input_ids, *, stride=16, chunk_size=512, embeddings=False):
    """Return CPU sampled rows using real native cache update boundaries.

    No module/global monkeypatches. Wrappers belong to a fresh document cache,
    and are removed even if forwarding fails. Chunks avoid cached single-token
    forwards, whose fused convolution path bypasses update_conv_state.
    """
    config, cache_cls, runtime = bridge._backend(model.config)
    ridge.require(type(stride) is int and stride > 0, "stride must be positive")
    ridge.require(type(chunk_size) is int and chunk_size >= 2, "chunk_size must be at least two")
    ridge.indices(input_ids, "input_ids")
    ridge.require(input_ids.numel() > 0 and bool((input_ids >= 0).all()), "empty or invalid token IDs")
    ridge.require(not model.training, "capture requires model.eval()")
    positions = torch.arange(0, len(input_ids), stride, dtype=torch.int64)
    layout = visit_layout(config)
    slots = {item["cache_slot"]: visit for visit, item in enumerate(layout)}
    rows, counts = {}, {}
    cache = cache_cls(config=config)
    original_update, original_conv = cache.update, cache.update_conv_state
    start = stop = 0

    def sample(tensor, slot, state, *, kv=False):
        key = (slots[slot], state)
        ridge.require(tensor.shape[0] == 1, "only one document per forward is supported")
        ridge.require(tensor.shape[-2 if kv else -1] == stop - start, "native update token count changed")
        selected = positions[(positions >= start) & (positions < stop)]
        # Index before transpose/flatten/copy; never materialize the full activation on CPU.
        part = tensor.index_select(-2 if kv else -1, (selected - start).to(tensor.device))
        part = part.transpose(1, 2).flatten(2)[0] if kv else part.transpose(1, 2)[0]
        part = part.detach().to("cpu")
        if key not in rows:
            rows[key] = torch.empty((len(positions), part.shape[-1]), dtype=part.dtype)
            counts[key] = 0
        offset = counts[key]
        rows[key][offset:offset + len(selected)].copy_(part)
        counts[key] += len(selected)

    def update(key_states, value_states, layer_idx, *args, **kwargs):
        sample(key_states, layer_idx, "cached_k", kv=True)
        sample(value_states, layer_idx, "cached_v", kv=True)
        return original_update(key_states, value_states, layer_idx, *args, **kwargs)

    def update_conv(conv_states, layer_idx, state_idx=0, **kwargs):
        sample(conv_states, layer_idx, bridge.STATE_NAMES[2 + state_idx])
        return original_conv(conv_states, layer_idx, state_idx=state_idx, **kwargs)

    cache.update, cache.update_conv_state = update, update_conv
    device = model.get_input_embeddings().weight.device
    try:
        while start < len(input_ids):
            stop = min(start + chunk_size, len(input_ids))
            if len(input_ids) - stop == 1:
                stop += 1
            result = model(input_ids[start:stop].unsqueeze(0).to(device), cache=cache, use_cache=True)
            ridge.require(result.cache is cache, "native model replaced capture cache")
            del result
            start = stop
    finally:
        del cache.update, cache.update_conv_state
    expected = {(v, state) for v in range(len(layout)) for state in bridge.STATE_NAMES}
    ridge.require(set(rows) == expected and all(n == len(positions) for n in counts.values()),
                  "native backend skipped/duplicated state updates; kernelized capture is unsupported")
    ridge.require(all(bool(torch.isfinite(x).all()) for x in rows.values()), "non-finite native capture")
    result = {"positions": positions, "states": rows, "visits": layout, "runtime": runtime}
    if embeddings:
        paired_ids = torch.stack((input_ids[positions], input_ids[(positions - 1).clamp_min(0)]), dim=1)
        result["embeddings"] = model.get_input_embeddings()(paired_ids.to(device)).detach().cpu()
        result["embeddings"][positions == 0, 1] = 0
    return result


def save_ref(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    ridge.atomic_save(path, value, tensor=True)
    return {"path": name, "sha256": ridge.file_digest(path)}


def capture_document(model, row, root, *, role, model_pin, stride=16, chunk_size=512):
    """Persist one model/document; existing complete captures are hash-verified."""
    ridge.require(role in {"mini", "small"} and row["split"] == "train", "capture only train Mini/Small rows")
    _, _, runtime = bridge._backend(model.config)
    settings = {"format": CAPTURE_FORMAT, "role": role, "model": model_pin,
                "document_id": row["id"], "text_sha256": row["prompt_sha256"],
                "input_ids_sha256": row["input_ids_sha256"], "tokenizer": row["tokenizer"],
                "stride": stride, "chunk_size": chunk_size, "runtime": runtime,
                "config_sha256": bridge._config_digest(model.config),
                "capture_revision": ridge.file_digest(Path(__file__)), "precision": str(model.dtype)}
    root = root / role / ridge.digest(row["id"])
    root.mkdir(parents=True, exist_ok=True)
    with ridge.output_lock(root):
        metadata_path = root / "metadata.json"
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text())
            ridge.require(previous["settings"] == settings, "capture belongs to different settings/document/model")
            for ref in [previous["shared"], *previous["states"].values()]:
                ridge.require(ridge.file_digest(root / ref["path"]) == ref["sha256"], "capture file digest mismatch")
            return previous
        captured = capture_states(model, torch.tensor(row["input_ids"], dtype=torch.int64),
                                  stride=stride, chunk_size=chunk_size, embeddings=role == "mini")
        shared = {"input_ids": torch.tensor(row["input_ids"], dtype=torch.int64), "positions": captured["positions"]}
        if role == "mini":
            shared["embeddings"] = captured["embeddings"]
        metadata = {"settings": settings, "visits": captured["visits"], "shared": save_ref(root, "shared.pt", shared),
                    "states": {}}
        for visit, state in list(captured["states"]):
            value = captured["states"].pop((visit, state))
            key = f"{visit}.{state}"
            metadata["states"][key] = save_ref(root, f"{key}.pt", value)
        ridge.atomic_save(metadata_path, metadata)
        return metadata


def assemble(rows, captures, output, *, shard_split="train"):
    """Pair persisted captures one map/document at a time, with bounded CPU reads."""
    output.mkdir(parents=True, exist_ok=True)
    with ridge.output_lock(output):
        ridge.require(not (output / "features.json").exists(),
                      "feature manifest already exists; keep fitted captures immutable and choose a fresh output")
        return _assemble(rows, captures, output, shard_split=shard_split)


def _assemble(rows, captures, output, *, shard_split="train"):
    manifest = {"format": ridge.FORMAT, "documents": [], "maps": []}
    reference = None
    for row in rows:
        doc = {"id": row["id"], "split": "selection" if row["split"] == "select" else row["split"],
               "text_sha256": row["prompt_sha256"]}
        if shard_split == "selection" and doc["split"] != shard_split:
            continue
        manifest["documents"].append(doc)
        if doc["split"] != shard_split:
            continue
        loaded, shared = {}, {}
        for role in ("mini", "small"):
            root = captures / role / ridge.digest(row["id"])
            meta = json.loads((root / "metadata.json").read_text())
            settings = meta["settings"]
            ridge.require(settings["format"] == CAPTURE_FORMAT and settings["role"] == role
                          and settings["document_id"] == row["id"] and settings["text_sha256"] == doc["text_sha256"]
                          and settings["input_ids_sha256"] == row["input_ids_sha256"]
                          and settings["tokenizer"] == row["tokenizer"], "capture document identity mismatch")
            loaded[role] = (root, meta)
            shared[role] = ridge.load_shard(root, meta["shared"], {})
        mini_root, mini = loaded["mini"]
        small_root, small = loaded["small"]
        signature = {role: {key: val for key, val in meta["settings"].items()
                            if key not in {"document_id", "text_sha256", "input_ids_sha256"}}
                     for role, (_, meta) in loaded.items()}
        signature["visits"] = {role: meta["visits"] for role, (_, meta) in loaded.items()}
        ridge.require(reference is None or signature == reference, "capture settings/layout changed between documents")
        if reference is None:
            reference = signature
            token_id, token_rev = row["tokenizer"].rsplit("@", 1)
            manifest["provenance"] = {role: meta["settings"]["model"] for role, (_, meta) in loaded.items()}
            manifest["provenance"].update(tokenizer={"id": token_id, "revision": token_rev},
                                           capture={"revision": ridge.digest(signature),
                                                    "precision": json.dumps({r: m["settings"]["precision"]
                                                                             for r, (_, m) in loaded.items()}),
                                                    "settings": signature})
            for target in range(len(small["visits"])):
                sources = source_visits(mini["visits"], small["visits"], target)
                for state in bridge.STATE_NAMES:
                    manifest["maps"].append({"id": f"{target}.{state}", "state": state,
                                             "source_visits": sources, "target_visit": target, "shards": []})
        ridge.require(torch.equal(shared["mini"]["input_ids"], shared["small"]["input_ids"])
                      and torch.equal(shared["mini"]["input_ids"], torch.tensor(row["input_ids"]))
                      and torch.equal(shared["mini"]["positions"], shared["small"]["positions"]),
                      "Mini/Small token IDs or sample positions differ")
        shared_value = {"document_id": doc["id"], "text_sha256": doc["text_sha256"],
                        "mini_input_ids": shared["mini"]["input_ids"], "small_input_ids": shared["small"]["input_ids"],
                        "positions": shared["mini"]["positions"], "embeddings": shared["mini"]["embeddings"]}
        key = ridge.digest(doc["id"])
        doc["shared"] = save_ref(output, f"{key}/shared.pt", shared_value)
        for spec in manifest["maps"]:
            state, sources, target = spec["state"], spec["source_visits"], spec["target_visit"]
            paired = {"document_id": doc["id"], "map_id": spec["id"], "shared_sha256": doc["shared"]["sha256"],
                      "state": state, "source_visits": sources, "target_visit": target,
                      "mini_positions": shared_value["positions"], "small_positions": shared_value["positions"],
                      "mini": torch.stack([ridge.load_shard(mini_root, mini["states"][f"{v}.{state}"], {}) for v in sources], 1),
                      "small": ridge.load_shard(small_root, small["states"][f"{target}.{state}"], {})}
            ridge.aligned_rows(shared_value, paired, doc, spec)
            spec["shards"].append({"document_id": doc["id"], **save_ref(output, f"{key}/{spec['id']}.pt", paired)})
    manifest["manifest_sha256"] = ridge.digest(manifest)
    ridge.validate_manifest(manifest, shard_split=shard_split)
    ridge.atomic_save(output / "features.json", manifest)
    return manifest


def load_model(path, *, revision, device="cpu", dtype="float32", attention="eager", role):
    """Load existing native HF text weights; refuse missing/random text parameters."""
    from transformers import AutoConfig

    ridge.training_device(device)
    full_config = AutoConfig.from_pretrained(path, revision=revision, local_files_only=True)
    config = full_config.get_text_config()
    # Preserve packed-weight metadata: dropping the outer config would silently
    # treat published NVFP4 tensors as ordinary dense weights. Native HF owns
    # quantizer/device validation; packed-weight placement is not CPU-tested.
    if hasattr(full_config, "quantization_config"):
        config.quantization_config = full_config.quantization_config
    key_mapping = {r"^model\.language_model\.": ""} if config is not full_config else None
    expected = "inkling2_loop_text" if role == "mini" else "inkling2_text"
    ridge.require(config.model_type == expected, f"{role} requires {expected}")
    family, prefix = ("inkling2_loop", "Inkling2Loop") if role == "mini" else ("inkling2", "Inkling2")
    module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    model, info = getattr(module, f"{prefix}TextModel").from_pretrained(
        path, revision=revision, config=config, local_files_only=True, dtype=getattr(torch, dtype),
        attn_implementation=attention, device_map=None if device == "cpu" else device,
        key_mapping=key_mapping, output_loading_info=True)
    ridge.require(not info.get("missing_keys") and not info.get("mismatched_keys") and not info.get("error_msgs"),
                  f"native text weights did not load completely: {info}")
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--role", choices=("mini", "small"), required=True)
    capture.add_argument("--model", required=True, help="locally staged HF text checkpoint or cached HF model ID")
    capture.add_argument("--revision", required=True, help="immutable checkpoint revision/provenance pin")
    capture.add_argument("--device", default="cpu")
    capture.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    capture.add_argument("--attention", default="eager", choices=("eager", "sdpa"))
    capture.add_argument("--stride", type=int, default=16)
    capture.add_argument("--chunk-size", type=int, default=512)
    capture.add_argument("--document", action="append", help="capture only these training document IDs")
    combine = commands.add_parser("assemble")
    combine.add_argument("--shard-split", choices=("train", "selection"), default="train")
    combine.add_argument("--captures", type=Path, required=True)
    for command in (capture, combine):
        command.add_argument("--documents", type=Path, required=True)
        command.add_argument("--length", type=int, default=32768, help="expected token length; change only for fixtures")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = documents(args.documents, length=args.length)
    if args.command == "assemble":
        manifest = assemble(rows, args.captures, args.output, shard_split=args.shard_split)
        print(json.dumps({"manifest": str(args.output / "features.json"), "maps": len(manifest["maps"])}))
        return
    train = [row for row in rows if row["split"] == "train"]
    if args.document:
        ridge.require(set(args.document) <= {row["id"] for row in train}, "unknown/non-training requested document")
        train = [row for row in train if row["id"] in args.document]
    ridge.require(bool(train), "no training documents")
    model = load_model(args.model, revision=args.revision, device=args.device, dtype=args.dtype,
                       attention=args.attention, role=args.role)
    for row in train:
        capture_document(model, row, args.output, role=args.role,
                         model_pin={"model": args.model, "revision": args.revision},
                         stride=args.stride, chunk_size=args.chunk_size)
        print(json.dumps({"role": args.role, "document_id": row["id"], "status": "captured"}), flush=True)


if __name__ == "__main__":
    main()
