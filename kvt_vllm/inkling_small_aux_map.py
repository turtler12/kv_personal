"""Override global memory with the native-first-bank auxiliary before publishing."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_depth_transfer import DepthMapper
from kvt_vllm.inkling_map import _start
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_small_aux_fit import FORMAT


def zero_global_output_convolutions(arena, anchor, head_length):
    changed = 0
    for visit in range(anchor, 48, 6):
        for state in ("conv_attn", "conv_mlp"):
            begin = _start(arena.config["target"]["signature"][visit], state, arena.config["length"])
            offset = max(0, head_length - begin)
            for rank in range(arena.config["target"]["identity"]["world"]):
                tensor = arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                tensor[offset:].zero_()
                changed += int(offset < len(tensor))
    return changed


class AuxWeights:
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        _require(global_conv_policy in {"mapped", "zero"}, "invalid auxiliary convolution policy")
        self.global_conv_policy = global_conv_policy
        self.index = json.loads((directory / "index.json").read_text())
        _require(self.index["complete"] and self.index["format"] == FORMAT, "invalid auxiliary checkpoint")
        ref = self.index["selected"]
        path = directory / ref["path"]
        _require(file_digest(path) == ref["sha256"], "auxiliary weights changed")
        obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        self.anchor = self.index["exact_global_visit"]
        _require(self.anchor in (5, 11, 17), "unsupported native auxiliary depth")
        self.exact = tuple(range(5, self.anchor + 1, 6))
        self.order = tuple(f"{v}.{s}" for v in range(self.anchor + 6, 48, 6) for s in ("cached_k", "cached_v"))
        _require(
            tuple(obj["output_order"]) == self.order
            and obj["W"].shape == (2048 * len(self.exact) + 4608, 1024 * len(self.order)),
            "auxiliary layout differs",
        )
        self.w = obj["W"].to(device=device, dtype=torch.bfloat16)
        self.bias = obj["bias"].to(device=device, dtype=torch.bfloat16)
        self.sha256 = file_digest(directory / "index.json")
        self.temporal, self.temporal_sha256 = None, None
        if temporal:
            from scripts.inkling_temporal_global import TemporalGlobal

            meta = json.loads((temporal / "complete.json").read_text())
            path = temporal / "weights.pt"
            _require(file_digest(path) == meta["sha256"], "auxiliary temporal weights changed")
            obj = torch.load(path, weights_only=True, map_location=device)
            recipe, state = obj["recipe"], obj["state"]
            _require(
                self.anchor == 11
                and recipe["small_aux_anchor"] == 11
                and recipe["source_visit_limit"] == 6
                and recipe["base_sha256"] == self.sha256,
                "auxiliary temporal base differs",
            )
            net = TemporalGlobal(len(state["loc"]), recipe["width"], state["loc"], state["inv"], state["scale"]).to(
                device
            )
            net.load_state_dict(state)
            self.temporal, self.temporal_sha256 = net.eval(), meta["sha256"]


class AuxMapper(DepthMapper):
    def __init__(self, *args, auxiliary, capture, result_root, **kwargs):
        super().__init__(*args, **kwargs)
        _require(self.depth == 6, "auxiliary production candidate requires native Mini6")
        self.auxiliary, self.capture, self.result_root = auxiliary, capture, result_root

    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        # Do not expose ready receipts until every auxiliary replacement is done.
        arena, pending = self.arena, []
        publish = arena.publish

        def defer(role, rank, rid):
            _require(role == "target" and rid == request_id, "unexpected auxiliary publication")
            pending.append((role, rank, rid))

        arena.publish = defer
        try:
            result = super().run_head(request_id, heads, head_length)
            result["auxiliary"] = self.replace_globals(head_length)
        finally:
            arena.publish = publish
        _require(
            sorted(r for _, r, _ in pending) == list(range(arena.config["target"]["identity"]["world"])),
            "missing deferred target ranks",
        )
        for role, rank, rid in pending:
            publish(role, rank, rid)
        return result

    def replace_globals(self, head_length):
        arena, weights, capture = self.arena, self.auxiliary, self.capture
        length = arena.config["length"]
        _require(
            capture["tokens"] == length and capture["prompt_sha256"] == arena.config["prefix_sha256"],
            "auxiliary prompt mismatch",
        )
        _require(capture["truncate"] and capture["capture"], "must use actual truncated native auxiliary")
        world = arena.config["target"]["identity"]["world"]
        _require(world == 8 and {r["rank"] for r in capture["ranks"]} == set(range(world)), "missing auxiliary shards")
        features = {(visit, state): [] for visit in weights.exact for state in ("k", "v")}
        exact_early = 0
        for rank in range(world):
            ref = next(r for r in capture["ranks"] if r["rank"] == rank)
            path = self.result_root / Path(ref["path"]).relative_to("/result")
            _require(file_digest(path) == ref["sha256"], "auxiliary shard changed")
            obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            _require(
                obj["rank"] == rank and obj["input_ids_sha256"] == arena.config["prefix_sha256"],
                "auxiliary shard ownership changed",
            )
            _require(obj.get("anchor_visit", 5) == weights.anchor, "auxiliary depth differs from trained features")
            banks = obj.get("global_banks", {5: {"k": obj["k"], "v": obj["v"]}})
            _require(set(banks) == set(weights.exact), "missing native auxiliary global bank")
            for visit, bank in banks.items():
                for state in ("k", "v"):
                    _require(bank[state].shape == (length, 1, 128), "auxiliary shape differs")
                    features[visit, state].append(bank[state].flatten(1))
            if capture.get("capture_early", False):
                snapshot = obj["early_states"]
                _require(
                    snapshot is not None
                    and snapshot["prefix_length"] == length
                    and digest(snapshot["signature"]) == digest(arena.config["target"]["signature"][: weights.anchor]),
                    "native early-state layout differs",
                )
                for visit, saved in enumerate(snapshot["states"]):
                    for state in STATES:
                        begin = saved["kv_start"] if state in ("cached_k", "cached_v") else saved["conv_start"]
                        _require(
                            begin == _start(arena.config["target"]["signature"][visit], state, length),
                            "native early-state position differs",
                        )
                        dest = arena.tensor(f"target/{rank}/{visit}/{state}")
                        value = saved["groups"][state]
                        _require(dest.numel() == value.numel(), "native early-state width differs")
                        dest.flatten().copy_(value.flatten())
                        exact_early += 1
        device = weights.w.device
        features = {key: torch.cat(parts, 1).to(device) for key, parts in features.items()}
        embeddings = arena.tensor("embeddings").flatten(1).to(device)
        for (visit, state), values in features.items():
            for rank in range(world):
                arena.tensor(f"target/{rank}/{visit}/cached_{state}").flatten(1).copy_(
                    values[:, rank * 128 : (rank + 1) * 128]
                )
        for start in range(head_length, length, 512):
            stop = min(start + 512, length)
            x = torch.cat(
                [
                    *[features[visit, state][start:stop] for visit in weights.exact for state in ("k", "v")],
                    embeddings[start:stop],
                ],
                1,
            )
            prediction = (x @ weights.w + weights.bias).reshape(-1, len(weights.order), 1024)
            if weights.temporal is not None:
                offset = max(0, start - 21)
                context = torch.cat(
                    [
                        *[features[visit, state][offset:stop] for visit in weights.exact for state in ("k", "v")],
                        embeddings[offset:stop],
                    ],
                    1,
                )
                net = weights.temporal
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    h = net.encode(context)[start - offset :]
                    delta = torch.einsum("tw,grswd->tgrsd", h, net.output).float() * net.scale[None, :, :, :, None]
                delta = delta[:, 2:].permute(0, 1, 3, 2, 4).reshape_as(prediction)
                prediction = (prediction.float() + delta).bfloat16()
            _require(torch.isfinite(prediction).all(), "nonfinite auxiliary prediction")
            for group, name in enumerate(weights.order):
                visit, state = name.split(".")
                for rank in range(world):
                    arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)[start:stop].copy_(
                        prediction[:, group, rank * 128 : (rank + 1) * 128]
                    )
        zeroed = (
            zero_global_output_convolutions(arena, weights.anchor, head_length)
            if weights.global_conv_policy == "zero"
            else 0
        )
        for device in {arena.buffers[f"target/{r}"].device for r in range(world)}:
            torch.cuda.synchronize(device)
        return dict(
            checkpoint_index_sha256=weights.sha256,
            exact_global_visit=weights.anchor,
            exact_global_visits=list(weights.exact),
            exact_early_state_tensors=exact_early,
            global_conv_policy=weights.global_conv_policy,
            zeroed_global_output_convolution_tensors=zeroed,
            temporal_weights_sha256=weights.temporal_sha256,
            predicted_global_visits=list(range(weights.anchor + 6, 48, 6)),
            native_head_tokens=head_length,
            all_original_positions=True,
            capture_record_sha256=digest(capture),
            dtype=str(weights.w.dtype),
            timing_claim=False,
            implementation_sha256=file_digest(Path(__file__)),
        )
