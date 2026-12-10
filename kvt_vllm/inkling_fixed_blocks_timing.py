"""Live fixed native blocks plus original-position Mini global K/V gaps.

Only this serving experiment is defined here. Layout and reference mathematics
remain in inkling_fixed_blocks; a new schedule must pass its own target-state gate.
"""

import json
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_terminal_cache as terminal
from kvt_vllm.inkling_cuda_arena import DeviceArena
from kvt_vllm.inkling_depth_transfer import neighbors
from kvt_vllm.inkling_fixed_blocks import MODES, used
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import _check_index, _load_map

SCOPE = "fixed-native-blocks-mini-global-gaps-v1"


def implementation_digest():
    return digest(
        [
            terminal.implementation_digest(),
            file_digest(Path(__file__)),
            file_digest(Path(__file__).with_name("inkling_fixed_blocks.py")),
        ]
    )


class Service(terminal.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_digest()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["max_num_seqs"] = 8

    def request(self, route, body, emit):
        if route != "/blocks-capture":
            return super().request(route, body, emit)
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        _require(
            self.role == "small" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
            "native block service identity differs",
        )
        jobs = body["blocks"]
        _require(1 <= len(jobs) <= 8 and len({j["artifact"] for j in jobs}) == len(jobs), "invalid native block batch")
        arenas = []
        try:
            prompts, params = [], []
            for job in jobs:
                ids = job["input_ids"]
                _require(
                    1 < len(ids) <= 1164 and all(type(i) is int and i >= 0 for i in ids), "invalid fixed block tokens"
                )
                arena = DeviceArena(self.root / job["artifact"])
                arenas.append(arena)
                _require(
                    arena.config["source"]["identity"] == self.info["identity"]
                    and arena.config["prefix_sha256"] == digest(ids),
                    "unrelated native block arena",
                )
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                params.append(
                    SamplingParams(
                        max_tokens=1,
                        temperature=0,
                        ignore_eos=True,
                        detokenize=False,
                        extra_args={
                            "kv_transfer_params": {"inkling_action": "capture", "inkling_artifact": job["artifact"]}
                        },
                    )
                )
            started = time.perf_counter()
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
            _require(len(outputs) == len(jobs), "native block generation count differs")
            receipts = []
            for job, arena, output in zip(jobs, arenas, outputs, strict=True):
                _require(
                    list(output.prompt_token_ids) == job["input_ids"]
                    and output.finished
                    and len(output.outputs) == 1
                    and len(output.outputs[0].token_ids) == 1,
                    "native block did not consume the exact tokens",
                )
                receipts.append(
                    dict(
                        artifact=job["artifact"],
                        input_ids_sha256=digest(job["input_ids"]),
                        request_id=output.request_id,
                        rank_receipts=[arena.ready("source", r) for r in range(8)],
                    )
                )
            return dict(
                blocks=receipts,
                batch=len(jobs),
                native_wall_seconds=time.perf_counter() - started,
                sampler_discarded=True,
                prefix_caching=False,
            )
        finally:
            for arena in arenas:
                arena.close()


def capture_arena(directory, metadata, ids):
    unused = dict(
        role="blocks-capture-only", identity=metadata["identity"], signature=[], placement=metadata["placement"]
    )
    return DeviceArena.from_deployments(directory, metadata, unused, ids)


def gap_intervals(partition, mode, name):
    if mode not in MODES or name not in STATES[:2]:
        raise ValueError("unsupported global block policy")
    return [(c.start, c.stop) for c in partition if not (used(c, mode) and name in MODES[mode][2])]


@torch.inference_mode()
def overlay_block(target, source, chunk, head, mode):
    """Copy selected full global rows; the terminal block owns every local/conv tail."""
    n, m = target.config["length"], source.config["length"]
    _require(m == head + chunk.stop - chunk.overlap_start and chunk.stop <= n, "block positions differ")
    _require(target.config["target"] == source.config["source"], "native block target geometry differs")
    signatures = target.config["target"]["signature"]
    start = m - (chunk.stop - chunk.start)
    for rank in range(8):
        source.ready("source", rank)
        for visit, spec in enumerate(signatures):
            for name in STATES:
                global_kv = spec["window"] is None and name in STATES[:2]
                if chunk.stop != n and not (global_kv and used(chunk, mode) and name in MODES[mode][2]):
                    continue
                dest = target.tensor(f"target/{rank}/{visit}/{name}")
                src = source.tensor(f"source/{rank}/{visit}/{name}")
                if spec["window"] is None and name in STATES[:2]:
                    _require(len(src) == m and len(dest) == n, "global block extent differs")
                    if used(chunk, mode) and name in MODES[mode][2]:
                        dest[chunk.start : chunk.stop].copy_(src[start:])
                    if chunk.stop == n:
                        dest[:head].copy_(src[:head])
                elif chunk.stop == n:
                    _require(
                        len(dest) <= len(src) and (len(dest) <= chunk.stop - chunk.overlap_start or n == m),
                        "terminal block lacks native history",
                    )
                    dest.copy_(src[-len(dest) :])
    for rank in range(8):
        torch.cuda.synchronize(target.tensor(f"target/{rank}/0/cached_k").device)


class GlobalMaps:
    """Load just the16 surviving maps; preserve full reference GEMM row shapes."""

    def __init__(self, directory, mini, small, device="cpu", batch_rows=8192):
        from kvt_vllm.inkling_online import signature

        self.directory, self.device = Path(directory), torch.device(device)
        raw = json.loads((self.directory / "index.json").read_text())
        self.index = _check_index(self.directory, raw["run"]["provenance"])
        _require(
            self.index.get("source_visit_limit", self.index["run"].get("source_visit_limit", 48)) == 6,
            "fixed-block mapper requires the trained six-visit checkpoint",
        )
        source, target = signature(mini), signature(small)
        mapping._provenance(
            self.index["run"]["provenance"],
            mini["identity"],
            small["identity"],
            mapping._layout(source),
            mapping._layout(target),
        )
        _require(batch_rows in {512, 4096, 8192}, "unvalidated global map row shape")
        self.batch_rows, self.entries = batch_rows, []
        for visit in range(5, 48, 6):
            for name in STATES[:2]:
                key = f"{visit}.{name}"
                obj = _load_map(self.directory, self.index, key, self.index["maps"][key])
                src = obj["metadata"]["map"]["source_visits"]
                _require(
                    src == neighbors(mapping._layout(source), mapping._layout(target), visit, 6),
                    "global source visits differ",
                )
                weight = obj["W"].to(self.device, dtype=torch.bfloat16)
                self.entries.append((visit, name, src, weight))
        self.bytes = sum(w.numel() * w.element_size() for _, _, _, w in self.entries)
        self.index_sha256 = file_digest(self.directory / "index.json")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def apply(self, arena, partition, head, mode):
        arena.ready("embeddings")
        for rank in range(8):
            arena.ready("source", rank)
        n = arena.config["length"]
        e = arena.tensor("embeddings").flatten(1).to(self.device)
        cache, finite = {}, torch.ones((), device=self.device, dtype=torch.bool)
        for visit, name, src, weight in self.entries:
            gaps = gap_intervals(partition, mode, name)
            if not gaps:
                continue
            for v in set(src):
                if (v, name) not in cache:
                    cache[v, name] = torch.cat(
                        [arena.tensor(f"source/{r}/{v}/{name}").flatten(1).to(self.device) for r in range(8)], 1
                    )
            destinations = [arena.tensor(f"target/{r}/{visit}/{name}").flatten(1) for r in range(8)]
            width = destinations[0].shape[1]
            _require(
                weight.shape == (2 * cache[src[0], name].shape[1] + e.shape[1], 8 * width),
                "global ridge geometry differs",
            )
            for start in range(head, n, self.batch_rows):
                stop = min(n, start + self.batch_rows)
                # Compute every original row in the frozen shape, even rows later replaced by native blocks.
                x = torch.cat([cache[v, name][start:stop] for v in src] + [e[start:stop]], 1)
                y = (x @ weight).bfloat16()
                finite.logical_and_(torch.isfinite(y).all())
                for left, right in gaps:
                    lo, hi = max(left, start), min(right, stop)
                    if lo < hi:
                        for rank, dest in enumerate(destinations):
                            dest[lo:hi].copy_(y[lo - start : hi - start, rank * width : (rank + 1) * width])
        _require(bool(finite), "nonfinite mapped global states")
        for rank in range(8):
            torch.cuda.synchronize(arena.tensor(f"target/{rank}/5/cached_k").device)
        return dict(
            global_maps=16,
            resident_weight_bytes=self.bytes,
            map_dtype="bfloat16",
            batch_rows=self.batch_rows,
            checkpoint_index_sha256=self.index_sha256,
            map_device=str(self.device),
            all_original_gemm_rows=True,
        )


if __name__ == "__main__":
    from kvt_vllm.inkling_fixed_tail_fast import main

    main(service=Service)
