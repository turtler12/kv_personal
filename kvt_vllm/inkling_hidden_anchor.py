"""Capture genuine Mini pre-projection AttnRes K/V inputs at sparse positions.

These are normalized context-dependent inputs to native qkvr, not embeddings,
attention outputs, or raw residual sums. Four causal positions per anchor retain
the short-convolution neighborhood. GLOBAL visits are the default; local mode
captures all40 sliding visits, including distinct loop-pass K/V input mixes.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_training import verify_capture_source
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import VERSION, _require, from_model

FORMAT = "inkling-native-hidden-anchor-v1"


def anchor_positions(length, stride, lags=4):
    _require(type(length) is int and length > 0 and type(stride) is int and stride >= lags > 0,
             "invalid anchor sampling geometry")
    anchors = torch.arange(0, length, stride, dtype=torch.int64)
    neighbors = (anchors[:, None] - torch.arange(lags)).flatten()
    return anchors, neighbors[neighbors >= 0].unique(sorted=True)


def features(record, visit, stream, anchors, lags=4):
    _require(stream in {"k", "v"}, "unknown pre-projection stream")
    positions = record["positions"]
    requested = anchors[:, None] - torch.arange(lags)
    valid = requested >= 0
    indices = torch.searchsorted(positions, requested.clamp_min(0))
    _require(bool((indices < len(positions)).all()) and torch.equal(positions[indices], requested.clamp_min(0)),
             "missing exact causal anchor neighbor")
    values = record["visits"][visit][stream][indices].float() * valid[..., None]
    return values.flatten(1)


class HiddenAnchorProjector:
    """Verify/load the immutable adapter once for a complete mapping stage.

    This does not fabricate local cache/conv state or restore a full prefix.
    A receiver must explicitly supply native opening/suffix repair and retain
    the original-position ledger when packing these rows into memory slots.
    """

    def __init__(self, directory, *, device="cpu"):
        root = Path(directory)
        index = json.loads((root / "index.json").read_text())
        self.design, self.device = index["design"], device
        _require(index["complete"] is True and self.design["format"] in {
                     "inkling-hidden-anchor-global-kv-v1", "inkling-hidden-anchor-local-kv-v1"},
                 "incomplete or foreign hidden anchor adapter")
        self.index_sha256 = file_digest(root / "index.json")
        self.weights = {}
        for key, ref in index["maps"].items():
            path = root / ref["path"]
            _require(file_digest(path) == ref["sha256"], "hidden anchor weights changed")
            weights = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            self.weights[key] = {**weights, "W": weights["W"].to(device)}

    @torch.inference_mode()
    def predict(self, record):
        _require(record["format"] == FORMAT and record["identity"]["model_revision"] == self.design["source"]["revision"]
                 and record["lags"] == self.design["lags"], "hidden anchor source/semantics mismatch")
        positions = record.get("anchors")
        if positions is None:
            positions, _ = anchor_positions(record["length"], record["stride"], record["lags"])
        states = {}
        for key, weights in self.weights.items():
            x = features(record, weights["source_visit"], weights["stream"], positions, weights["lags"])
            result = (x.to(self.device) @ weights["W"]).bfloat16().cpu()
            _require(bool(torch.isfinite(result).all()), "nonfinite predicted memory anchors")
            states[key] = result
        return {"positions": positions, "states": states, "source_identity": record["identity"],
                "input_ids_sha256": record["input_ids_sha256"], "adapter_index_sha256": self.index_sha256,
                "target": self.design["target"], "scope": self.design["inference"]}


def predict_anchors(directory, record, *, device="cpu"):
    return HiddenAnchorProjector(directory, device=device).predict(record)


class HiddenAnchorWorker(InklingRPCWorkerExtension):
    def inkling_begin_anchors(self, uid, ids_sha256, length, stride, revision, selected_anchors=None, visit_ids=None):
        from vllm.distributed import get_tensor_model_parallel_world_size

        verify_capture_source(importlib.metadata.distribution("vllm").locate_file("vllm"), VERSION)
        _require(get_tensor_model_parallel_world_size() == 1, "initial hidden anchor collector requires native Mini TP1")
        _require(not getattr(self, "anchor_handles", []), "anchor capture already active")
        model = self.model_runner.get_model()
        bridge = from_model(model)
        config = self.vllm_config.model_config
        identity = {"runtime": VERSION, "model": str(config.model), "model_revision": revision,
                    "world": bridge.world, "config_sha256": digest(config.hf_config.to_dict()), "precision": str(config.dtype)}
        anchors, expected = anchor_positions(length, stride)
        if selected_anchors is not None:
            _require(isinstance(selected_anchors, list) and selected_anchors
                     and all(type(p) is int and 0 <= p < length for p in selected_anchors)
                     and selected_anchors == sorted(set(selected_anchors)), "invalid exact source anchor positions")
            anchors = torch.tensor(selected_anchors, dtype=torch.int64)
            neighbors = (anchors[:, None] - torch.arange(4)).flatten()
            expected = neighbors[neighbors >= 0].unique(sorted=True)
        state = dict(format=FORMAT, uid=uid, input_ids_sha256=ids_sha256, length=length, stride=stride,
                     lags=4, identity=identity, positions=expected, anchors=anchors, visits={},
                     semantics="native normalized AttnRes x_k/x_v immediately before qkvr projection")
        self.anchor_state, self.anchor_handles = state, []
        lookup = {(v.physical_layer, v.pass_index): v.logical_visit for v in bridge.visits}
        global_visits = sorted(v.logical_visit for v in bridge.visits if not model.model.layers[v.physical_layer].attn.is_local)
        expected_visits = global_visits if visit_ids is None else visit_ids
        _require(expected_visits and expected_visits == sorted(set(expected_visits))
                 and set(expected_visits) <= {v.logical_visit for v in bridge.visits}, "invalid logical capture visits")
        state["global_visits"], state["captured_visits"] = global_visits, expected_visits
        for physical, layer in enumerate(model.model.layers):
            if not any(v.physical_layer == physical and v.logical_visit in expected_visits for v in bridge.visits):
                continue

            def hook(module, args, kwargs, physical=physical):
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                positions = args[0]
                pass_index = kwargs.get("pass_idx", args[6] if len(args) > 6 else 0)
                visit = lookup[(physical, pass_index)]
                if visit not in expected_visits:
                    return
                xk = args[2] if len(args) > 2 else kwargs.get("x_k")
                xv = args[3] if len(args) > 3 else kwargs.get("x_v")
                if module.is_local and xk is None:
                    xk = xv = args[1] if len(args) > 1 else kwargs["x_q"]
                _require(xk is not None and xv is not None and len(xk) == len(positions),
                         "native global attention projection inputs changed")
                with gpu_sync_allowed():
                    rows = torch.where(torch.isin(positions, expected.to(positions.device)))[0]
                    # Index selected rows BEFORE any host copy. No full activation copy.
                    selected = {"positions": positions[rows].long().cpu(),
                                "k": xk[rows].detach().cpu(), "v": xv[rows].detach().cpu()}
                state["visits"].setdefault(visit, []).append(selected)

            self.anchor_handles.append(layer.attn.register_forward_pre_hook(hook, with_kwargs=True))
        return {"global_visits": expected_visits, "sampled_rows": len(expected)}

    def inkling_end_anchors(self, directory):
        for handle in self.anchor_handles:
            handle.remove()
        self.anchor_handles = []
        state = self.anchor_state
        self.anchor_state = None
        _require(sorted(state["visits"]) == state["captured_visits"], "missed native logical visit")
        for visit, chunks in list(state["visits"].items()):
            merged = {key: torch.cat([part[key] for part in chunks]) for key in ("positions", "k", "v")}
            _require(torch.equal(merged.pop("positions"), state["positions"]), "replayed/missing anchor positions")
            _require(all(value.ndim == 2 and value.dtype == torch.bfloat16 and bool(torch.isfinite(value).all())
                         for value in merged.values()), "invalid native hidden anchor tensor")
            state["visits"][visit] = merged
        path = Path(directory) / (digest(state["uid"]) + ".pt")
        atomic_write(path, state, tensor=True)
        return {"uid": state["uid"], "path": path.name, "sha256": file_digest(path), "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "documents", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--scope", choices=("global", "local"), default="global")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.documents.read_text().splitlines()]
    _require(len({row["id"] for row in rows}) == len(rows)
             and all(len(row["input_ids"]) >= args.length and row["split"] in {"train", "select"} for row in rows),
             "invalid original training/selection corpus")
    args.output.mkdir(parents=True, exist_ok=True)
    _require(not any(args.output.iterdir()), "hidden capture directory must be fresh; no automatic retries")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    engine = LLM(model=str(args.model), revision=args.revision, tensor_parallel_size=1,
                 worker_extension_cls="kvt_vllm.inkling_hidden_anchor.HiddenAnchorWorker", dtype="bfloat16",
                 kv_cache_dtype="bfloat16", enforce_eager=True, enable_prefix_caching=False,
                 async_scheduling=False, speculative_config=None, max_num_seqs=1, max_model_len=args.length + 1,
                 max_num_batched_tokens=1024, enable_chunked_prefill=True, generation_config="vllm",
                 gpu_memory_utilization=0.9, language_model_only=True, seed=42)
    report = dict(format=FORMAT, revision=args.revision, length=args.length, stride=args.stride,
                  documents_sha256=file_digest(args.documents), records=[], complete=False)
    geometry = engine.collective_rpc("inkling_geometry", args=(args.revision,))[0]
    visits = [s["visit"] for s in geometry["signature"] if (s["window"] is None) == (args.scope == "global")]
    report.update(scope=args.scope, captured_visits=visits)
    for row in rows:
        ids = row["input_ids"][:args.length]
        atomic_write(args.output / (digest(row["id"]) + ".attempt.json"),
                     dict(uid=row["id"], split=row["split"], input_ids_sha256=digest(ids), status="attempting"))
        engine.collective_rpc("inkling_begin_anchors", args=(row["id"], digest(ids), len(ids), args.stride, args.revision, None, visits))
        result = engine.generate([TokensPrompt(prompt_token_ids=ids)],
                                 SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False), use_tqdm=False)[0]
        _require(list(result.prompt_token_ids) == ids and result.finished, "anchor native prompt mismatch")
        records = engine.collective_rpc("inkling_end_anchors", args=(str(args.output),))
        _require(len(records) == 1 and records[0]["uid"] == row["id"], "anchor rank/UID mismatch")
        report["records"].append({**records[0], "split": row["split"], "input_ids_sha256": digest(ids)})
        report["complete"] = len(report["records"]) == len(rows)
        atomic_write(args.output / "index.json", report)
        print(json.dumps(report["records"][-1]), flush=True)


if __name__ == "__main__":
    main()
