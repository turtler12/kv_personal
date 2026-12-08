"""Pinned full-AttnRes-bank layer-boundary oracle, not a trained adapter.

A Small suffix needs the completed residual blocks AND the current partial
block. A single hidden vector is not a sufficient native continuation state.
This bounded diagnostic captures the whole bank, skips lower prefill layers,
and leaves ordinary decoding unchanged after explicitly disarming replay.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import types
from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from kvt_vllm.inkling_worker import _require

MODEL_SHA = "b4d2bc025ea9fc1177f374c73b145268bf84924209f29b80645b0d50fa778948"
FORMAT = "inkling-full-attnres-bank-oracle-v1"


def instrument_forward(source, namespace):
    """Add one explicit boundary to the otherwise unchanged native loop.

    Production callers separately verify the complete installed source hash.
    The transform refuses any other loop structure instead of guessing.
    """
    tree = ast.parse(textwrap.dedent(source))
    function = tree.body[0]
    _require(isinstance(function, ast.FunctionDef) and function.name == "forward", "unknown native forward")
    loops = [
        n
        for n in function.body
        if isinstance(n, ast.For)
        and ast.unparse(n.target) == "(i, layer)"
        and ast.unparse(n.iter) == "enumerate(self.layers)"
    ]
    _require(len(loops) == 1, "native Small layer loop changed")
    function.decorator_list = []
    guard = ast.parse("""
if self._stitch_mode == 'replay' and i < self._stitch_cut:
    continue
if self._stitch_mode != 'off' and i == self._stitch_cut:
    num_blocks, inputs = self._stitch_boundary(positions, stack, num_blocks, inputs, begin, end, capacity)
""").body
    loops[0].body[:0] = guard
    ast.fix_missing_locations(tree)
    scope = dict(namespace)
    exec(compile(tree, "<pinned-inkling-layer-stitch>", "exec"), scope)
    return scope["forward"]


def transfer_parameters(action, artifact, prefix_length, prompt_length):
    """Pin the stored prefix explicitly; scheduler defaults only support a one-token tail."""
    _require(action in {"capture", "load"} and isinstance(artifact, str) and artifact, "invalid stitch action")
    _require(
        type(prefix_length) is int and type(prompt_length) is int and 0 < prefix_length <= prompt_length,
        "invalid original-prefix boundary",
    )
    value = dict(inkling_action=action, inkling_artifact=artifact)
    if action == "load":
        _require(prefix_length < prompt_length, "load must leave native continuation tokens")
        value["inkling_prefix_length"] = prefix_length
    else:
        _require(prefix_length == prompt_length, "capture must contain exactly the declared prefix")
    return value


def byte_equal(left, right):
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    )


class BoundaryBank:
    def __init__(self, cut, block_size, length):
        _require(type(cut) is int and cut > 0 and cut % block_size == 0, "cut must start a residual block")
        _require(type(length) is int and 0 < length <= 2048, "oracle is bounded to2048 real prefix tokens")
        self.cut, self.blocks, self.length = cut, cut // block_size, length
        self.chunks, self.visited = [], []

    def boundary(self, mode, positions, stack, num_blocks, inputs, begin, end, capacity):
        _require(begin == 0 and end == capacity == len(positions), "oracle requires unsharded sequence rows")
        pos = positions.detach().long().cpu()
        _require(
            pos.ndim == 1 and len(pos) and torch.equal(pos, torch.arange(int(pos[0]), int(pos[0]) + len(pos))),
            "boundary positions are not contiguous original positions",
        )
        start, stop = int(pos[0]), int(pos[-1]) + 1
        _require(
            stop <= self.length and start == sum(b - a for a, b in self.visited),
            "boundary omitted/repeated original rows",
        )
        self.visited.append((start, stop))
        if mode == "capture":
            _require(num_blocks == self.blocks, "native completed-block count differs")
            saved_inputs = None if inputs is None else [x.detach().cpu().clone() for x in inputs]
            self.chunks.append(
                dict(positions=pos, bank=stack[: num_blocks + 1].detach().cpu().clone(), inputs=saved_inputs)
            )
            return num_blocks, inputs
        _require(mode == "replay" and len(self.visited) <= len(self.chunks), "unknown/missing boundary capture")
        saved = self.chunks[len(self.visited) - 1]
        _require(
            torch.equal(pos, saved["positions"]) and saved["bank"].shape == stack[: self.blocks + 1].shape,
            "replay chunking or full-bank shape changed",
        )
        stack[: self.blocks + 1].copy_(saved["bank"])
        # Preserve fused native inputs for exact oracle parity. A learned bank
        # must instead recompute every mix from its predicted bank, never use
        # these target-native inputs. This screen does not claim learned quality.
        restored = None if saved["inputs"] is None else [x.to(stack.device) for x in saved["inputs"]]
        return self.blocks, restored

    def finish(self):
        _require(sum(b - a for a, b in self.visited) == self.length, "incomplete original-position traversal")
        return dict(
            tokens=self.length,
            chunks=self.visited,
            streams=self.blocks + 1,
            bank_bytes=sum(c["bank"].numel() * c["bank"].element_size() for c in self.chunks),
            fused_input_bytes=sum(x.numel() * x.element_size() for c in self.chunks for x in c["inputs"] or []),
        )


def merge_fixed_lower(native, replay, cut):
    """Keep every lower KV/conv tensor fixed; retain only replayed upper states."""
    for key in ("format", "runtime", "rank", "world", "prefix_length", "signature"):
        _require(native[key] == replay[key], "oracle snapshot identity/positions differ")
    _require(0 < cut < len(native["states"]), "invalid cache cut")
    result = dict(replay, states=native["states"][:cut] + replay["states"][cut:])
    checked = 0
    for expected, actual in zip(native["states"][cut:], result["states"][cut:], strict=True):
        _require(
            (expected["kv_start"], expected["conv_start"]) == (actual["kv_start"], actual["conv_start"]),
            "upper state original offsets differ",
        )
        for group in STATES:
            _require(
                byte_equal(expected["groups"][group], actual["groups"][group]), "oracle upper state differs: " + group
            )
            checked += 1
    return result, dict(
        upper_state_tensors_bitwise_equal=checked,
        fixed_lower_visits=cut,
        lower_source="same native baseline; deliberate oracle only",
        native_upper_visits=len(result["states"]) - cut,
    )


def install_boundary(worker):
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    inner = worker.model_runner.get_model().model
    _require(
        type(inner).__name__ == "Inkling2Model" and not inner.aux_hidden_state_layers,
        "requires ordinary Small without speculative states",
    )
    if not hasattr(inner, "_stitch_mode"):
        path = Path(inspect.getfile(type(inner)))
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA, "native Small model source changed")
        native = inner.forward
        patched = instrument_forward(inspect.getsource(type(inner).forward), native.__func__.__globals__)
        inner.forward = types.MethodType(patched, inner)

        def boundary(model, *args):
            with gpu_sync_allowed():
                return worker.stitch_bank.boundary(model._stitch_mode, *args)

        inner._stitch_boundary = types.MethodType(boundary, inner)
    return inner


class StitchWorker(InklingRPCWorkerExtension):
    def inkling_stitch_mode(self, mode, cut, length):
        inner = install_boundary(self)
        _require(
            mode in {"capture", "replay", "off"} and cut == 36 and len(inner.layers) == 48 and inner.block_size == 6,
            "screen is predeclared Small cut36/48, block6",
        )
        if mode == "capture":
            self.stitch_bank = BoundaryBank(cut, inner.block_size, length)
        elif mode == "replay":
            _require(self.stitch_bank.length == length and self.stitch_bank.cut == cut, "oracle source extent changed")
            self.stitch_bank.finish()
            self.stitch_bank.visited = []
        inner._stitch_cut, inner._stitch_mode = cut, mode
        return dict(
            rank=self.rank,
            mode=mode,
            cut=cut,
            full_layers=len(inner.layers),
            model_source_sha256=MODEL_SHA,
            sequence_parallel_min_tokens=getattr(inner.seq_parallel, "min_tokens", None),
        )

    def inkling_stitch_receipt(self, directory):
        report = self.stitch_bank.finish()
        path = Path(directory) / f"boundary.rank{self.rank}.pt"
        if not path.exists():
            atomic_write(
                path,
                dict(format=FORMAT, rank=self.rank, cut=self.stitch_bank.cut, chunks=self.stitch_bank.chunks),
                tensor=True,
            )
        return dict(rank=self.rank, **report, boundary_file=path.name, boundary_sha256=file_digest(path))


class SparseBoundaryBank:
    """Training targets only; never reuse target-native rows at inference."""

    def __init__(self):
        self.chunks, self.next_position = [], 0

    def boundary(self, mode, positions, stack, num_blocks, inputs, begin, end, capacity):
        _require(
            mode == "capture" and begin == 0 and end == capacity == len(positions),
            "training requires native unsharded rows",
        )
        pos = positions.detach().long().cpu()
        _require(
            torch.equal(pos, torch.arange(self.next_position, self.next_position + len(pos))) and num_blocks == 6,
            "training boundary sequence or block bank differs",
        )
        self.next_position += len(pos)
        _require(
            self.next_position <= 32768 and stack.shape[-1] == 4608 and inputs is not None and len(inputs) == 1,
            "training target is Small cut36 local fused input",
        )
        select = positions.remainder(16) == 0
        # Only the selected rows leave GPU. Completed bank is [7,T,4608].
        values = torch.cat([stack[:7, select], inputs[0][select].unsqueeze(0)], dim=0)
        self.chunks.append(dict(positions=pos[pos.remainder(16) == 0], targets=values.detach().cpu().clone()))
        return num_blocks, inputs

    def finish(self):
        _require(self.next_position == 32768, "incomplete full32K teacher capture")
        positions = torch.cat([c["positions"] for c in self.chunks])
        _require(torch.equal(positions, torch.arange(0, 32768, 16)), "teacher anchor positions differ")
        return positions, torch.cat([c["targets"] for c in self.chunks], dim=1)


class StitchTrainingWorker(InklingRPCWorkerExtension):
    def inkling_stitch_training_begin(self, document):
        inner = install_boundary(self)
        _require(
            document["length"] == 32768 and document["split"] in {"fit", "tune", "excluded"},
            "unknown training declaration",
        )
        self.stitch_document = document
        self.stitch_bank = SparseBoundaryBank()
        inner._stitch_cut, inner._stitch_mode = 36, "capture"

    def inkling_stitch_training_end(self, directory):
        from kvt_vllm.inkling_transfer import digest

        positions, target = self.stitch_bank.finish()
        value = dict(
            format="inkling-layer-stitch-teacher-v1",
            **self.stitch_document,
            cut=36,
            stride=16,
            positions=positions,
            targets=target,
            streams="six completed blocks, current partial, next local-attention input; all eight must be predicted",
            model_source_sha256=MODEL_SHA,
        )
        tensor_sha = hashlib.sha256(target.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        path = Path(directory) / (digest(self.stitch_document["id"]) + ".pt")
        if self.rank == 0:
            _require(not path.exists(), "teacher capture already exists")
            atomic_write(path, value, tensor=True)
        self.model_runner.get_model().model._stitch_mode = "off"
        self.stitch_bank = None
        return dict(
            rank=self.rank,
            path=path.name if self.rank == 0 else None,
            sha256=file_digest(path) if self.rank == 0 else None,
            targets_sha256=tensor_sha,
            sampled_rows=len(positions),
            streams=8,
        )
