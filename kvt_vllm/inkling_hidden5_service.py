"""Opt-in rank-zero capture of native Small5 normalized Q/K/V input streams.

Only flagged teacher/auxiliary calls arm a temporary attention pre-hook. The hook
observes the existing native forward; it neither runs a second model nor changes
inputs, outputs or cache state. Global AttnRes has three distinct input streams.
"""

import hashlib
import importlib.metadata
import inspect
import uuid
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_layer_stitch import MODEL_SHA
from kvt_vllm.inkling_small_aux_service import Service as AuxiliaryService
from kvt_vllm.inkling_small_aux_service import Worker as AuxiliaryWorker
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import SOURCE_HASHES, _require, verify_source

FORMAT = "inkling-native-small5-projection-inputs-v1"
SEMANTICS = "native Small logical visit5 post-AttnRes/post-input-normalization inputs, before Q/K/V projection"
COLUMNS = ("x_q", "x_k", "x_v")


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class HiddenCapture:
    """Strict one-prompt accumulator; ignores scheduler padding after actual rows."""

    def __init__(self, uid, length, input_sha256, width, rank, world):
        _require(type(length) is int and length > 0 and type(width) is int and width > 0, "invalid hidden extent")
        _require(type(rank) is int and world == 8 and 0 <= rank < world, "hidden capture requires TP8")
        self.spec = dict(
            format=FORMAT,
            uid=uid,
            input_ids_sha256=input_sha256,
            tokens=length,
            width=width,
            rank=rank,
            world=world,
            logical_visit=5,
            columns=COLUMNS,
            semantics=SEMANTICS,
            dtype="torch.bfloat16",
            stored_rank=0,
        )
        self.next = 0
        self.chunks, self.trace = [], []

    def append(self, positions, inputs, *, actual_tokens, sequence_length):
        n, stop = actual_tokens, sequence_length
        _require(type(n) is int and 0 < n <= len(positions) and type(stop) is int, "invalid native chunk metadata")
        _require(stop - n == self.next and stop <= self.spec["tokens"], "hidden capture skipped/repeated original rows")
        _require(positions.ndim == 1 and positions.dtype in (torch.int32, torch.int64), "invalid hidden positions")
        _require(
            torch.equal(positions[:n].detach().cpu(), torch.arange(self.next, stop, dtype=positions.dtype)),
            "hidden positions differ from original prompt",
        )
        _require(
            len(inputs) == 3
            and all(
                t is not None
                and t.ndim == 2
                and t.shape == (len(positions), self.spec["width"])
                and t.dtype == torch.bfloat16
                for t in inputs
            ),
            "hidden inputs must be full-width BF16 Q/K/V streams",
        )
        if self.spec["rank"] == 0:
            # Copy BEFORE the native projection/temporary buffers can overwrite inputs.
            values = torch.stack([t[:n].detach().to(device="cpu", copy=True) for t in inputs], 1).contiguous()
            _require(torch.isfinite(values).all(), "nonfinite native hidden input")
            self.chunks.append(values)
        self.trace.append(dict(start=self.next, stop=stop, actual_tokens=n, scheduled_rows=len(positions)))
        self.next = stop

    def finish(self, directory, source_pins):
        _require(self.next == self.spec["tokens"] and self.trace, "hidden capture omitted original positions")
        result = dict(**self.spec, trace=self.trace, source_pins=source_pins, exported=self.spec["rank"] == 0)
        if self.spec["rank"] != 0:
            _require(not self.chunks, "nonzero rank retained hidden tensors")
            return result
        hidden = torch.cat(self.chunks)
        positions = torch.arange(self.spec["tokens"], dtype=torch.int64)
        _require(hidden.shape == (self.spec["tokens"], 3, self.spec["width"]), "hidden extent differs")
        result.update(
            shape=list(hidden.shape), tensor_sha256=tensor_digest(hidden), positions_sha256=tensor_digest(positions)
        )
        path = Path(directory) / "rank0.pt"
        _require(not path.exists(), "hidden artifact already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, dict(**result, hidden=hidden, positions=positions), tensor=True)
        return dict(**result, path=str(path), sha256=file_digest(path), bytes=path.stat().st_size)


def unpack_inputs(args, kwargs):
    names = ("positions", "x_q", "x_k", "x_v", "tau", "out", "pass_idx")
    _require(len(args) <= len(names), "native Small attention signature changed")
    values = dict(zip(names, args, strict=False))
    _require(not set(values).intersection(kwargs), "duplicate native attention arguments")
    values.update(kwargs)
    _require(values.get("pass_idx", 0) == 0, "hidden capture refuses looped visits")
    _require(all(name in values for name in names[:4]), "missing native global projection inputs")
    return values["positions"], tuple(values[name] for name in COLUMNS)


class Hidden5Mixin:
    def inkling_hidden5_begin(self, uid, length, input_sha256):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.forward_context import get_forward_context
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        _require(getattr(self, "hidden5_capture", None) is None, "hidden capture already armed")
        distribution = importlib.metadata.distribution("vllm")
        verify_source(distribution.locate_file("vllm"), distribution.version)
        _require(
            self.vllm_config.model_config.enforce_eager is True
            and self.vllm_config.cache_config.enable_prefix_caching is False,
            "hidden capture requires eager execution without prefix caching",
        )
        model = self.model_runner.get_model().model
        _require(
            type(model).__name__ == "Inkling2Model" and len(model.layers) == 48,
            "hidden capture requires ordinary native Small",
        )
        _require(file_digest(Path(inspect.getfile(type(model)))) == MODEL_SHA, "native Small model source changed")
        att = model.layers[5].attn
        _require(
            not att.is_local
            and file_digest(Path(inspect.getfile(type(att)))) == SOURCE_HASHES["models/inkling2/nvidia/attention.py"],
            "native Small5 attention source changed",
        )
        capture = HiddenCapture(
            uid,
            length,
            input_sha256,
            model.config.hidden_size,
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
        )
        self.hidden5_source_pins = dict(
            model_sha256=MODEL_SHA,
            attention_sha256=SOURCE_HASHES["models/inkling2/nvidia/attention.py"],
            implementation_sha256=file_digest(Path(__file__)),
            runtime_version=distribution.version,
            config_sha256=digest(self.vllm_config.model_config.hf_config.to_dict()),
        )
        self.hidden5_capture = capture

        def before(module, args, kwargs):
            positions, streams = unpack_inputs(args, kwargs)
            metadata = get_forward_context().attn_metadata
            name, _ = module._pass_cache(0)
            _require(
                isinstance(metadata, dict) and name in metadata, "missing actual hidden-capture scheduler metadata"
            )
            md = metadata[name]
            with gpu_sync_allowed():
                _require(len(md.seq_lens) == 1, "hidden capture requires exactly one original prompt")
                capture.append(
                    positions, streams, actual_tokens=md.num_actual_tokens, sequence_length=int(md.seq_lens[0])
                )
            # Returning None leaves every native argument unchanged.
            return None

        self.hidden5_hook = att.register_forward_pre_hook(before, with_kwargs=True)
        return dict(
            rank=capture.spec["rank"],
            world=capture.spec["world"],
            width=capture.spec["width"],
            source_pins=self.hidden5_source_pins,
            armed=True,
        )

    def inkling_hidden5_end(self, directory):
        capture = getattr(self, "hidden5_capture", None)
        _require(capture is not None, "hidden capture is not armed")
        pins = self.hidden5_source_pins
        self.inkling_hidden5_abort()
        path = Path(directory)
        _require(
            path.is_absolute() and path.is_relative_to("/result/local-hidden5"),
            "hidden output outside capture directory",
        )
        return capture.finish(path, pins)

    def inkling_hidden5_abort(self):
        handle = getattr(self, "hidden5_hook", None)
        if handle is not None:
            handle.remove()
        self.hidden5_hook, self.hidden5_capture = None, None
        return dict(disarmed=True)


class Worker(Hidden5Mixin, AuxiliaryWorker):
    pass


class Service(AuxiliaryService):
    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_hidden5_service.Worker"

    def request(self, route, body, emit):
        if route not in ("/teacher-capture", "/aux-capture") or not body.get("capture_local_hidden", False):
            return super().request(route, body, emit)
        _require(
            body["capture_local_hidden"] is True and self.role == "small", "explicit native Small hidden flag required"
        )
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "hidden capture deployment differs")
        ids = body["input_ids"]
        _require(
            0 < len(ids) < self.maximum and all(type(t) is int and t >= 0 for t in ids),
            "invalid hidden original prefix",
        )
        _require(self.info["identity"]["world"] == 8, "hidden capture requires native TP8")
        uid = str(body.get("uid", body.get("nonce", body.get("artifact", ""))))
        _require(bool(uid), "hidden capture needs request identity")
        store = Path("/result/local-hidden5") / digest([route, uid, ids, uuid.uuid4().hex])
        clean_body = dict(body)
        clean_body.pop("capture_local_hidden")
        try:
            armed = self.llm.collective_rpc("inkling_hidden5_begin", args=(uid, len(ids), digest(ids)))
            _require(
                sorted(r["rank"] for r in armed) == list(range(8)) and len({r["width"] for r in armed}) == 1,
                "hidden capture missing native ranks",
            )
            result = super().request(route, clean_body, emit)
            ranks = self.llm.collective_rpc("inkling_hidden5_end", args=(str(store),))
        except BaseException:
            self.llm.collective_rpc("inkling_hidden5_abort")
            raise
        _require(
            sorted(r["rank"] for r in ranks) == list(range(8)) and [r["rank"] for r in ranks if r["exported"]] == [0],
            "hidden export must be rank zero only",
        )
        zero = next(r for r in ranks if r["rank"] == 0)
        _require(
            all(r["input_ids_sha256"] == digest(ids) and r["trace"] == zero["trace"] for r in ranks),
            "hidden rank traces differ",
        )
        _require(
            Path(zero["path"]).is_absolute() and file_digest(Path(zero["path"])) == zero["sha256"],
            "hidden rank-zero artifact failed readback",
        )
        result["local_hidden"] = dict(zero, rank_receipts=ranks, extra_model_forwards=0)
        return result


if __name__ == "__main__":
    fast.main(service=Service, measurement=depth.measure)
