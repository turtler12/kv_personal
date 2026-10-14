"""Shared teacher logits of the end-to-end held-out KL (instructions/1013_code.md item 12).

HeteroFold's early stopping (``kvt.attn_calib.e2e_teacher``) and KVLingo's held-out KL (``kvt.distill``'s teacher
pass / memo) both use B's native logits over the last ``cont`` tokens of each held-out doc -- the identical forward
``B(doc, use_cache=False, logits_to_keep=cont).logits[0, -cont:]`` on the same 100 held-out docs. The inference
forward is deterministic, so a stored copy is exact. Keyed by model + revision, the exact token ids
(``basecache.tokens_digest``), ``cont``, dtype, GPU model, torch + transformers versions; stored as one ``.pt`` per
doc set under ``$KVT_TEACHER_STORE`` (default ``/dev/shm/kvt-teacher``; ``off`` disables). 100 docs x 128 positions x
151,936 vocab in bf16 = 3.9 GB.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path
from typing import Any


def store_root() -> Path | None:
    value = os.environ.get("KVT_TEACHER_STORE", "/dev/shm/kvt-teacher")
    return None if value.lower() in ("off", "0", "false", "no", "") else Path(value)


def teacher_key(name: str, docs: list[list[int]], cont: int, dtype: Any, device: Any) -> str:
    import torch
    import transformers

    from .basecache import tokens_digest
    from .registry import resolve

    pin = resolve(name)
    dev = torch.device(device)
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    fields = {"model": name, "revision": pin.revision, "tokens_sha": tokens_digest(docs, []), "cont": int(cont),
              "dtype": str(dtype), "gpu": gpu, "torch": torch.__version__.split("+")[0],
              "transformers": transformers.__version__, "scheme": "logits_to_keep-v1"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]


def compute(target: Any, doc: list[int], cont: int) -> Any:
    """B's native logits over the last ``cont`` tokens of ``doc`` (CPU copy, model dtype)."""
    import torch

    from .decode import model_device

    with torch.inference_mode():
        out = target(input_ids=torch.tensor([doc], device=model_device(target), dtype=torch.long), use_cache=False,
                     logits_to_keep=cont)
    return out.logits[0, -cont:, :].to("cpu", copy=True)


def teachers(target: Any, name: str, docs: list[list[int]], cont: int) -> list[Any]:
    """Teacher logits of every doc (stored copy if present, else computed and stored)."""
    import torch

    from .decode import model_device

    root = store_root()
    if root is None:
        return [compute(target, d, cont) for d in docs]
    dev = model_device(target)
    try:
        h = teacher_key(name, docs, cont, next(target.parameters()).dtype, dev)
    except KeyError:  # not a registry model (tests / ad-hoc models): no pinned revision to key on -> no store
        return [compute(target, d, cont) for d in docs]
    path = root / f"{h}.pt"
    if path.exists():
        try:
            got = torch.load(path, map_location="cpu")
            if len(got) == len(docs):
                print(f"teachercache: hit {name} {len(docs)} docs cont {cont} -> {path}", flush=True)
                return got
        except Exception:  # noqa: BLE001  torn file: recompute
            pass
    out = [compute(target, d, cont) for d in docs]
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
        torch.save(out, tmp)
        os.replace(tmp, path)
    except OSError as e:
        print(f"[warn] teachercache write failed ({e!r})", flush=True)
    return out
