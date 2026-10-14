"""Shared capture store: content-space KV captures of a model on a document set, computed once and memory-mapped by
every later fit (instructions/1013_code.md item 8).

Every stage-1 fit (ridge scoring + fits, HeteroFold Recolor, the KVLingo base) needs the SAME captures of the same
documents (``kvt.calibration.capture_content_cache``): before, each method re-ran both models over all base docs
(200 x 32k tokens per model at 32k). And the 8B capture of the generic docs is identical in both pairs (8B is the
target of 1.7B->8B and the source of 8B->32B). ``cached_capture`` keys a capture by everything it depends on --

    model registry name + pinned revision, dtype, capture stride, the exact token ids (``basecache.tokens_digest``),
    the GPU model it was captured on, torch + transformers versions, the capture scheme

-- and stores the bf16 tensors as raw files under ``$KVT_CAPTURE_STORE`` (default ``/dev/shm/kvt-cap``; ``off``
disables) with a JSON record. Hits are memory-mapped read-only (``MAP_PRIVATE`` over tmpfs pages), so concurrent fits
share the same physical pages and nothing is copied into process memory. A miss captures straight into the
file-backed tensors (no extra host copy) under a per-key lock (a concurrent caller of the same key waits and then
hits), then publishes atomically (tmp dir + rename). Exact: the stored tensors ARE ``capture_content_cache``'s
output (tests/kvt/test_capstore.py: ``torch.equal`` vs a fresh capture).

Space: a capture is refused (plain in-memory capture instead, with a warning) unless the store keeps at least
``$KVT_CAPTURE_STORE_MIN_FREE_GB`` (default 32) free after reserving it; files are fully reserved with
``posix_fallocate`` before writing, so a full tmpfs cannot SIGBUS the writer. Nothing is evicted automatically:
``python -m kvt.capstore ls`` / ``rm <key|all>``. ``warm --model M --run-config J`` fills one model's capture of a
run's base docs as a separate queue job (A and B on two GPUs in parallel; the fits run ``after=`` them). Sizes (bf16, K+V) per 409,600 rows (200 docs x 32k at stride 16):
1.7B 47 GB, 8B 60 GB, 32B 107 GB.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Any

SCHEME = "content-rope-stripped-v1"  # bump whenever capture_content_cache's output changes
_DTYPE_NAMES = {"bfloat16": 2, "float32": 4}


def store_root() -> Path | None:
    value = os.environ.get("KVT_CAPTURE_STORE", "/dev/shm/kvt-cap")
    if value.lower() in ("off", "0", "false", "no", ""):
        return None
    return Path(value)


def _min_free_bytes() -> int:
    return int(float(os.environ.get("KVT_CAPTURE_STORE_MIN_FREE_GB", "32")) * 1e9)


def capture_key(name: str, tokens: Any, *, stride: int, dtype: str, device: Any) -> tuple[str, dict[str, Any]]:
    """(hash, fields) of a capture of registry model ``name`` on ``tokens`` (list of docs) at ``stride``."""
    import torch
    import transformers

    from .basecache import tokens_digest
    from .registry import resolve

    pin = resolve(name)
    dev = torch.device(device)
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" and torch.cuda.is_available() else "cpu"
    fields = {"scheme": SCHEME, "model": name, "model_id": pin.model_id, "revision": pin.revision, "dtype": dtype,
              "stride": int(stride), "tokens_sha": tokens_digest(tokens, []), "n_docs": len(tokens),
              "gpu": gpu, "torch": torch.__version__.split("+")[0], "transformers": transformers.__version__}
    h = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]
    return h, fields


def _torch_dtype(dtype: str) -> Any:
    import torch

    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]


def _numel(shape: Any) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def load(h: str) -> tuple[Any, Any, dict[str, Any]] | None:
    """(keys, values, record) of a stored capture, memory-mapped read-only, or None."""
    import torch

    root = store_root()
    if root is None:
        return None
    d = root / h
    rec_path = d / "record.json"
    if not rec_path.exists():
        return None
    try:
        rec = json.loads(rec_path.read_text())
        shape = tuple(int(s) for s in rec["shape"])
        dt = _torch_dtype(rec["fields"]["dtype"])
        n = _numel(shape)
        out = []
        for part in ("keys", "values"):
            f = d / f"{part}.bin"
            if f.stat().st_size != n * _DTYPE_NAMES[rec["fields"]["dtype"]]:
                return None
            out.append(torch.from_file(str(f), shared=False, size=n, dtype=dt).view(shape))
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None
    with contextlib.suppress(OSError):
        os.utime(rec_path)  # last-use time for `ls`
    return out[0], out[1], rec


@contextlib.contextmanager
def _lock(root: Path, h: str):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with open(root / f".{h}.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def cached_capture(name: str, tokens: list[list[int]], *, stride: int, dtype: str, device: Any,
                   model: Any = None, load_model_fn: Any = None) -> tuple[Any, Any]:
    """``capture_content_cache`` of registry model ``name`` (loaded on ``device`` only on a miss, unless ``model``
    is given) through the store. Returns (keys, values) ``[layers, 1, kv_heads, seq_total, head_dim]`` on the CPU
    (memory-mapped on a hit or a fresh store write; ordinary tensors if the store is off / full)."""
    import torch

    from .calibration import capture_content_cache
    from .decode import empty_cuda

    def _model() -> tuple[Any, bool]:
        if model is not None:
            return model, False
        if load_model_fn is not None:
            return load_model_fn(name, device=device, dtype=dtype).model, True
        from .registry import load_model

        return load_model(name, device=device, dtype=dtype).model, True

    root = store_root()
    if root is None:
        m, owned = _model()
        out = capture_content_cache(m, tokens, stride=stride, dtype=dtype)
        if owned:
            del m
            empty_cuda()
        return out
    h, fields = capture_key(name, tokens, stride=stride, dtype=dtype, device=device)
    hit = load(h)
    if hit is not None:
        print(f"capstore: hit {name} {fields['n_docs']} docs stride {stride} -> {root / h}", flush=True)
        return hit[0], hit[1]
    with _lock(root, h):
        hit = load(h)  # a concurrent caller may have written it while we waited
        if hit is not None:
            print(f"capstore: hit (after wait) {name} -> {root / h}", flush=True)
            return hit[0], hit[1]
        tmp = root / f".{h}.tmp-{socket.gethostname()}-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        state: dict[str, Any] = {}
        elem = _DTYPE_NAMES[dtype]

        def allocate(shape: Any, rt_dtype: Any) -> tuple[Any, Any]:
            n = _numel(shape)
            need = 2 * n * elem
            free = shutil.disk_usage(root).free
            if free - need < _min_free_bytes():
                print(f"[warn] capstore: {need / 1e9:.1f} GB capture would leave {(free - need) / 1e9:.1f} GB free "
                      f"in {root} (< KVT_CAPTURE_STORE_MIN_FREE_GB); capturing in memory, not stored", flush=True)
                state["stored"] = False
                return (torch.empty(shape, dtype=rt_dtype), torch.empty(shape, dtype=rt_dtype))
            parts = []
            for part in ("keys", "values"):
                f = tmp / f"{part}.bin"
                with open(f, "wb") as fh:
                    if hasattr(os, "posix_fallocate"):  # Linux: reserve -> ENOSPC here, never SIGBUS later
                        os.posix_fallocate(fh.fileno(), 0, n * elem)
                    else:  # macOS has no posix_fallocate; truncate sizes the file (sparse, no reservation)
                        fh.truncate(n * elem)
                parts.append(torch.from_file(str(f), shared=True, size=n, dtype=rt_dtype).view(shape))
            state["stored"] = True
            state["shape"] = list(shape)
            return parts[0], parts[1]

        m, owned = _model()
        start = time.time()
        try:
            keys, values = capture_content_cache(m, tokens, stride=stride, dtype=dtype, allocate=allocate)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        finally:
            if owned:
                del m
                empty_cuda()
        if not state.get("stored"):
            shutil.rmtree(tmp, ignore_errors=True)
            return keys, values
        (tmp / "record.json").write_text(json.dumps({"fields": fields, "shape": state["shape"],
                                                     "capture_s": round(time.time() - start, 1),
                                                     "host": socket.gethostname(), "created": time.time()},
                                                    indent=1))
        final = root / h
        if final.exists():  # a stale/partial directory without a valid record
            shutil.rmtree(final, ignore_errors=True)
        os.rename(tmp, final)
        print(f"capstore: stored {name} {fields['n_docs']} docs stride {stride} "
              f"({2 * _numel(state['shape']) * elem / 1e9:.1f} GB) -> {final}", flush=True)
        del keys, values
    hit = load(h)
    if hit is None:  # pragma: no cover - just written
        raise RuntimeError(f"capstore: could not re-open {root / h}")
    return hit[0], hit[1]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = store_root()
    if root is None or not root.exists():
        print(f"capture store: {root} (empty or disabled)")
        return 0
    if not args or args[0] == "ls":
        total = 0
        for d in sorted(root.iterdir()):
            rec = d / "record.json"
            if not d.is_dir() or not rec.exists():
                continue
            r = json.loads(rec.read_text())
            size = sum(f.stat().st_size for f in d.glob("*.bin"))
            total += size
            f = r["fields"]
            print(f"{d.name}  {size / 1e9:7.1f} GB  {f['model']:>5} stride {f['stride']:>3} docs {f['n_docs']:>4} "
                  f"{f['gpu']}  last use {time.strftime('%m-%d %H:%M', time.localtime(rec.stat().st_mtime))}")
        print(f"total {total / 1e9:.1f} GB in {root}; free {shutil.disk_usage(root).free / 1e9:.1f} GB")
        return 0
    if args[0] == "warm":
        # python -m kvt.capstore warm --model 8B (--run-config run.json | --calibration <preset>) [--device cuda:0]
        # Fill the store with one model's stage-1 capture of a run's base docs as its OWN queue job, so the captures
        # of A and B run on two GPUs in parallel and the stage-1 fits (ridge / HeteroFold / KVLingo, `after=` these
        # jobs) start with both captures stored instead of queueing on one capture lock.
        import argparse

        ap = argparse.ArgumentParser(prog="python -m kvt.capstore warm")
        ap.add_argument("--model", required=True)
        ap.add_argument("--run-config", default=None)
        ap.add_argument("--calibration", default=None)
        ap.add_argument("--device", default="cuda:0")
        ap.add_argument("--dtype", default="bfloat16")
        a = ap.parse_args(args[1:])
        from .calibration import CALIBRATIONS, select_calibration_tokens
        from .registry import load_tokenizer

        if bool(a.run_config) == bool(a.calibration):
            raise SystemExit("pass exactly one of --run-config / --calibration")
        if a.run_config:
            from .runconfig import RunConfig

            spec = RunConfig.from_dict(json.loads(Path(a.run_config).read_text())).calibration_spec()
        else:
            spec = CALIBRATIONS[a.calibration]
        train, _sel = select_calibration_tokens(spec, load_tokenizer(a.model))
        start = time.time()
        k, _v = cached_capture(a.model, train, stride=spec.capture_stride, dtype=a.dtype, device=a.device)
        print(f"capstore warm {a.model}: {tuple(k.shape)} in {time.time() - start:.0f}s", flush=True)
        return 0
    if args[0] == "rm" and len(args) == 2:
        targets = [d for d in root.iterdir() if d.is_dir()] if args[1] == "all" else [root / args[1]]
        for d in targets:
            shutil.rmtree(d, ignore_errors=True)
            print(f"removed {d}")
        return 0
    print("usage: python -m kvt.capstore [ls | rm <key|all> | warm --model M (--run-config J | --calibration P)]")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
