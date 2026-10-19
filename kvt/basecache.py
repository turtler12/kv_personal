"""Content-keyed cache of stage-1 BASE fits shared by learned-stage variants of a sweep.

Every KVLingo run (``ridge_distill``) first fits a relative-depth ridge base, and every HeteroFold run first fits a
Recolor base. Within a sweep many runs share the SAME base (e.g. distillation context 1k/4k/8k/16k on one base, or
Recolor with and without calibration), yet each used to re-capture both models and re-fit it (tens of minutes to
an hour per run at 16k-32k contexts). The base depends only on:

    pair, base docs (CalibrationSpec WITHOUT its store tag), capture stride, ridge lambda, standardize,
    method-specific base knobs (KVLingo nu + centering; HeteroFold radius + solve dtype), model dtype,
    and the fit device TYPE (CPU vs GPU statistics agree only to float tolerance, so they are never mixed),

so it is cached under a hash of exactly those (+ a scheme version bumped whenever the base-fit code changes).
Hits are bit-identical to a re-fit on the same device type (safetensors round-trip of fp32 weights; tested).

Layout: ``$KVT_MAPPER_ROOT/<A>-to-<B>/_base_cache/<kind>-<hash>.safetensors`` + ``.json`` (the key fields, held-out
NRMSE, provenance). ``KVT_BASE_CACHE=off`` disables reads and writes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

# v2: token-digest key. v3 (2026-10-14): train captures via the shared capture store (exact); accelerator fits read
# off streamed float64 sufficient statistics (key knob stage1_stats; float tolerance vs full-tensor fits).
SCHEME = {"ridge_distill_base": "relative-depth-v3", "heterofold_base": "recolor-radius4-v3",
          "glm5_base": "glm5-mla-v1",  # the GLM-5 pair's MLA base (kvt/glm5_map.py; its own file format)
          "glm5_moments": "glm5-mla-v1"}  # its stage-1 moments (every source feature x every receiver slot; nu-free)


def tokens_digest(train_tokens: Any, selection_tokens: Any) -> str:
    """sha256 of the EXACT selected token ids (train docs, then held-out docs): the base fit's data identity, robust to
    anything that changes which documents are chosen (scan window, oversampling, selection code, corpus files)."""
    h = hashlib.sha256()
    for block in (train_tokens, selection_tokens):
        h.update(b"|block|")
        for doc in block:
            h.update(len(doc).to_bytes(4, "little"))
            h.update(b"".join(int(t).to_bytes(4, "little") for t in doc))
    return h.hexdigest()


def enabled() -> bool:
    return os.environ.get("KVT_BASE_CACHE", "on").lower() not in ("off", "0", "false", "no")


def base_key(kind: str, prefill: str, decode: str, spec: Any, *, ridge_lambda: float, standardize: bool,
             dtype: str, fit_device_type: str, tokens_sha: str, **knobs: Any) -> tuple[str, dict[str, Any]]:
    """(hash, key fields) of a base fit. ``spec`` is the run's CalibrationSpec (its store tag is ignored: it only names
    the learned stage); ``tokens_sha`` = tokens_digest(train, selection) pins the exact documents."""
    import torch

    from .registry import resolve

    untagged = dataclasses.replace(spec, tag="")
    a, b = resolve(prefill), resolve(decode)
    fields = {"kind": kind, "scheme": SCHEME[kind], "pair": f"{prefill}->{decode}",
              "source_revision": a.revision, "target_revision": b.revision,
              "base_calib_key": untagged.key(), "scan_limit": spec.scan_limit, "tokens_sha": tokens_sha,
              "capture_stride": spec.capture_stride, "ridge_lambda": ridge_lambda, "standardize": standardize,
              "dtype": dtype, "fit_device_type": fit_device_type, "torch": torch.__version__.split("+")[0],
              # captures run on the GPU in `dtype` even for a CPU fit: never mix GPU models (bf16 kernels differ)
              "capture_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", **knobs}
    h = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
    return h, fields


def _paths(prefill: str, decode: str, kind: str, h: str) -> tuple[Path, Path]:
    from .store import pair_dir

    d = pair_dir(prefill, decode) / "_base_cache"
    return d / f"{kind}-{h}.safetensors", d / f"{kind}-{h}.json"


def load(kind: str, prefill: str, decode: str, h: str, *, device: str = "cpu") -> tuple[Any, dict] | None:
    """(artifact, meta) of a cached base, or None. Verifies the stored digest."""
    if not enabled():
        return None
    from .mapper import load_mapper_artifact

    st, js = _paths(prefill, decode, kind, h)
    if not (st.exists() and js.exists()):
        return None
    try:
        meta = json.loads(js.read_text())
        art = load_mapper_artifact(str(st), device=device)
    except Exception:  # noqa: BLE001  torn / partial file (safetensors raises a plain Exception): refit
        return None
    if art.digest() != meta.get("digest"):
        return None  # torn / foreign file: refit
    return art, meta


def save(kind: str, prefill: str, decode: str, h: str, artifact: Any, fields: dict[str, Any],
         **extra: Any) -> None:
    """Atomically store a freshly fitted base (tmp + rename; concurrent writers write identical content)."""
    if not enabled():
        return
    import socket

    from .artifacts import write_json_atomic
    from .mapper import save_mapper_artifact

    st, js = _paths(prefill, decode, kind, h)
    try:  # a cache write must never fail the (expensive) fit that produced the base
        st.parent.mkdir(parents=True, exist_ok=True)
        tmp = st.with_name(f".{st.name}.{socket.gethostname()}.{os.getpid()}.tmp")
        save_mapper_artifact(artifact, tmp)
        os.replace(tmp, st)
        write_json_atomic(js, {**fields, "digest": artifact.digest(), **extra})
    except Exception as e:  # noqa: BLE001
        print(f"[warn] base cache write failed ({e!r}); continuing without caching", flush=True)
