"""Diagnostic all-position Small5 hidden-input global mapper with strict provenance."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_hidden5_service import COLUMNS, tensor_digest
from kvt_vllm.inkling_hidden5_service import FORMAT as CAPTURE_FORMAT
from kvt_vllm.inkling_layer_stitch import MODEL_SHA
from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import SOURCE_HASHES, _require
from scripts.inkling_hidden5_fit import FEATURES, FORMAT, assemble_features, predict_reduced
from scripts.inkling_hybrid_anchor_fit import ORDER


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        _require(temporal is None and global_conv_policy == "mapped", "hidden mapper policy is fixed")
        super().__init__(directory / "native-anchor-base", device, global_conv_policy=global_conv_policy)
        _require(self.anchor == 5, "hidden map requires native Small5")
        index = json.loads((directory / "index.json").read_text())
        recipe = index["recipe"]
        _require(
            index["complete"]
            and recipe["format"] == FORMAT
            and recipe["feature_source"] in FEATURES
            and recipe["source_visit_limit"] == 6
            and recipe["small_aux_anchor"] == 5
            and index["native_anchor_base_sha256"] == self.sha256,
            "hidden map policy/base changed",
        )
        ref = index["selected"]
        path = directory / ref["path"]
        _require(file_digest(path) == ref["sha256"], "hidden map weights changed")
        obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        _require(
            digest(obj["recipe"]) == digest(recipe) and tuple(recipe["output_order"]) == ORDER,
            "hidden map recipe changed",
        )
        self.hidden_feature_source = recipe["feature_source"]
        self.feature_width, self.hidden_kind = recipe["input_width"], ref["kind"]
        overhead = {"qkv": 0, "qkv-embedding": 4608, "kv-qkv-embedding": 6656, "kv-embedding": 6656}
        self.hidden_width = self.feature_width - overhead[self.hidden_feature_source]
        _require(self.hidden_width >= 0 and self.hidden_width % 3 == 0, "hidden feature geometry differs")
        _require((self.hidden_width == 0) == (self.hidden_feature_source == "kv-embedding"), "missing native streams")
        if self.hidden_kind == "affine":
            _require(
                obj["W"].shape == (self.feature_width, 14336) and obj["bias"].shape == (14336,),
                "hidden affine layout differs",
            )
            self.hidden_weights = {k: obj[k].to(device=device, dtype=torch.bfloat16) for k in ("W", "bias")}
        else:
            _require(
                self.hidden_kind == "reduced_rank" and obj["format"] == FORMAT and obj["rank"] == ref["rank"],
                "invalid hidden factor kind",
            )
            _require(
                obj["A"].shape == (self.feature_width, obj["rank"])
                and obj["B"].shape == (obj["rank"], 14336)
                and obj["loc"].shape == obj["inv"].shape == (self.feature_width,)
                and obj["mean_y"].shape == (14336,),
                "hidden factor layout differs",
            )
            self.hidden_weights = {
                k: obj[k].to(device=device, dtype=torch.bfloat16 if k in ("A", "B", "mean_y") else torch.float32)
                for k in ("loc", "inv", "A", "B", "mean_y")
            }
        self.hidden_sha256 = file_digest(directory / "index.json")


def checked_hidden(arena, capture, root, width):
    ref = capture["local_hidden"]
    absolute = Path(ref["path"])
    _require(
        absolute.is_absolute() and absolute.is_relative_to("/result/local-hidden5") and ".." not in absolute.parts,
        "hidden capture path differs",
    )
    path = root / absolute.relative_to("/result")
    _require(file_digest(path) == ref["sha256"], "native hidden artifact changed")
    obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    n, expected = arena.config["length"], arena.config["prefix_sha256"]
    _require(
        obj["format"] == CAPTURE_FORMAT
        and obj["rank"] == 0
        and obj["world"] == 8
        and obj["input_ids_sha256"] == ref["input_ids_sha256"] == expected
        and obj["tokens"] == n
        and tuple(obj["columns"]) == COLUMNS,
        "hidden prompt/stream identity differs",
    )
    _require(
        obj["source_pins"]["model_sha256"] == MODEL_SHA
        and obj["source_pins"]["attention_sha256"] == SOURCE_HASHES["models/inkling2/nvidia/attention.py"],
        "hidden native source differs",
    )
    hidden = obj["hidden"]
    _require(
        hidden.dtype == torch.bfloat16
        and hidden.shape == (n, 3, width // 3)
        and list(hidden.shape) == ref["shape"]
        and torch.equal(obj["positions"], torch.arange(n)),
        "hidden original-position geometry differs",
    )
    _require(
        tensor_digest(hidden) == ref["tensor_sha256"] == obj["tensor_sha256"]
        and tensor_digest(obj["positions"]) == ref["positions_sha256"] == obj["positions_sha256"],
        "hidden tensor or position bytes changed",
    )
    return hidden.flatten(1)


@torch.inference_mode()
def apply_hidden_globals(arena, weights, capture, result_root, head_length):
    _require(arena.config.get("source_visit_limit", 6) == 6, "hidden map pins Mini6 state base")
    kind = getattr(weights, "hidden_feature_source", "qkv")
    hidden = checked_hidden(arena, capture, result_root, weights.hidden_width) if kind != "kv-embedding" else None
    native_kv, embeddings = None, None
    if kind != "qkv":
        embeddings = arena.tensor("embeddings").flatten(1).cpu()
        _require(embeddings.shape == (arena.config["length"], 4608), "raw Mini embedding geometry differs")
    if kind.startswith("kv-"):
        native_kv = torch.cat(
            [
                arena.tensor(f"target/{rank}/5/{state}").flatten(1).cpu()
                for state in ("cached_k", "cached_v")
                for rank in range(8)
            ],
            1,
        )
        _require(native_kv.shape == (arena.config["length"], 2048), "native Small5 KV geometry differs")
    features = assemble_features(kind, native_kv, hidden, embeddings)
    device = weights.w.device
    world = arena.config["target"]["identity"]["world"]
    _require(world == 8, "hidden receiver requires TP8")
    for start in range(head_length, len(features), 512):
        stop = min(start + 512, len(features))
        x = features[start:stop].to(device)
        if weights.hidden_kind == "affine":
            values = x @ weights.hidden_weights["W"] + weights.hidden_weights["bias"]
        else:
            values = predict_reduced(x, weights.hidden_weights)
        values = values.reshape(-1, 14, 1024)
        _require(torch.isfinite(values).all(), "nonfinite hidden map output")
        for group, name in enumerate(ORDER):
            visit, state = name.split(".")
            for rank in range(world):
                target = arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                _require(target.shape == (len(features), 128), "hidden target layout differs")
                target[start:stop].copy_(values[:, group, rank * 128 : (rank + 1) * 128])
    for target_device in {arena.buffers[f"target/{r}"].device for r in range(world)}:
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
    return dict(
        hidden_mapper_sha256=weights.hidden_sha256,
        hidden_mapper_kind=weights.hidden_kind,
        hidden_capture_sha256=capture["local_hidden"]["sha256"] if kind != "kv-embedding" else None,
        hidden_feature_source=kind,
        all_original_prefix_positions=True,
        native_head_tokens=head_length,
        hidden_source_visit=5,
        source_visit_limit=6,
        implementation_sha256=file_digest(Path(__file__)),
        cpu_hidden_export_included=kind != "kv-embedding",
        provisional_affine_overlay_executed=True,
        timing_claim=False,
    )


class AuxMapper(BaseMapper):
    @torch.inference_mode()
    def replace_globals(self, head_length):
        result = BaseMapper.replace_globals(self, head_length)
        result.update(apply_hidden_globals(self.arena, self.auxiliary, self.capture, self.result_root, head_length))
        return result
