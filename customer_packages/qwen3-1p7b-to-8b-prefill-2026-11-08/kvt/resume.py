"""Crash-resume state for the long fits (a crash late in a fit must not redo the expensive early work).

* ridge stage 1 (``kvt.learn``): every candidate-k mapper is written to its store path right after its fit and
  registered here (path, sha256, digest) BEFORE the held-out NRMSE / k selection; the held-out NRMSE accumulates one
  selection doc at a time and its running float64 sums are checkpointed after every doc. A re-run of the same slot
  reloads the fitted mappers (digest-checked) instead of re-accumulating the statistics and refitting.
* HeteroFold / KVLingo stage-1 bases (sufficient-statistics path): the base is saved here right after its fit, the
  held-out NRMSE is checkpointed per doc; the base cache (kvt/basecache.py) then takes over as before.
* HeteroFold early stopping (``kvt.attn_calib`` / ``kvt.task_stage2``): every layer's (B, G) snapshots are saved here
  before the whole-map selection, and every completed check's held-out KL is recorded; a re-run goes straight to the
  selection and re-scores only the checks not yet recorded.
* ``kvt.select_k`` checkpoints every (k, doc) result in ``<selection>.progress.json`` next to the selection file
  (not here; see select_k).

Layout: ``$KVT_RESUME_ROOT/<A>-to-<B>/<name>/`` (default ``$KVT_MAPPER_ROOT/<A>-to-<B>/_resume/<name>/``) holding
``state.json`` (the key fields + their hash, entries) and tensor files. A state whose key differs from the current
run's (other docs, base, config, GPU, ...) is ignored and overwritten. The owner deletes the directory once the final
artifact is saved. Every resumed value is the stored one (floats as ``float.hex``), so a resumed run takes exactly the
decisions an uninterrupted run would have. ``KVT_RESUME=off`` disables reads and writes (then nothing is resumed).

``KVT_TEST_CRASH_AT=<point>`` (tests / GPU smokes only; default unset) raises at a named point (``select_k:doc2``,
``nrmse:doc1``, ``early_stop:check1``, ``ridge:fit2``); ``<point>:kill`` sends SIGKILL to the process instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


class SimulatedCrash(RuntimeError):
    """Raised by :func:`crash_point` (simulated crash; tests and smokes only)."""


def crash_point(point: str) -> None:
    want = os.environ.get("KVT_TEST_CRASH_AT", "")
    if not want:
        return
    if want == point:
        raise SimulatedCrash(f"KVT_TEST_CRASH_AT={point}: simulated crash")
    if want == f"{point}:kill":
        import signal

        print(f"KVT_TEST_CRASH_AT={want}: SIGKILL", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)


def enabled() -> bool:
    return os.environ.get("KVT_RESUME", "on").lower() not in ("off", "0", "false", "no")


def hexf(x: float) -> str:
    return float(x).hex()


def unhexf(s: str) -> float:
    return float.fromhex(s)


def device_identity(device: Any) -> str:
    """The GPU model of ``device`` ("cpu" off CUDA): resumed numbers are only reused on the same hardware."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(dev)
    return dev.type


def tokens_sha(docs: Any) -> str:
    """sha256 of exact token ids (doc lengths included)."""
    h = hashlib.sha256()
    for doc in docs:
        h.update(len(doc).to_bytes(4, "little"))
        h.update(b"".join(int(t).to_bytes(4, "little") for t in doc))
    return h.hexdigest()


def resume_root(prefill: str, decode: str) -> Path:
    from .store import _pair, pair_dir

    env = os.environ.get("KVT_RESUME_ROOT", "").strip()
    return Path(env) / _pair(prefill, decode) if env else pair_dir(prefill, decode) / "_resume"


def slot_name(sel_path: Path) -> str:
    """Resume-directory name of a store slot (its selection file's stem)."""
    return Path(sel_path).stem


def clear_slot(prefill: str, decode: str, sel_path: Path) -> None:
    """Delete a store slot's resume directory (ridge stage 1), if any."""
    shutil.rmtree(resume_root(prefill, decode) / slot_name(sel_path), ignore_errors=True)


def slot_pending(prefill: str, decode: str, sel_path: Path) -> bool:
    """True while an interrupted fit of this store slot left resume state (``kvt learn`` then still owes the slot its
    run-config record even if this call writes no mapper file)."""
    return (resume_root(prefill, decode) / slot_name(sel_path) / "state.json").exists()


class ResumeState:
    """One resumable unit of work (module doc). ``fields`` = everything the saved state depends on."""

    def __init__(self, prefill: str, decode: str, name: str, fields: dict[str, Any]) -> None:
        self.fields = json.loads(json.dumps(fields, sort_keys=True, default=str))
        self.key = hashlib.sha256(json.dumps(self.fields, sort_keys=True).encode()).hexdigest()[:16]
        self.dir = resume_root(prefill, decode) / name
        self.path = self.dir / "state.json"
        self.entries: dict[str, Any] = {}
        self.resumed = False  # a valid state of THIS key existed when the run started
        if not enabled() or not self.path.exists():
            return
        from .artifacts import read_text_robust

        try:
            raw = json.loads(read_text_robust(self.path))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return
        if raw.get("key") == self.key:
            self.entries = dict(raw.get("entries") or {})
            self.resumed = bool(self.entries)
        else:
            print(f"resume: ignoring stale state {self.dir} (key {raw.get('key')} != {self.key})", flush=True)

    # -- small JSON entries ---------------------------------------------------------------------------------------
    def get(self, name: str, default: Any = None) -> Any:
        return self.entries.get(name, default)

    def put(self, name: str, value: Any) -> None:
        """Set an entry and write the state atomically. A failed checkpoint write never fails the fit."""
        if not enabled():
            return
        from .artifacts import write_json_atomic

        self.entries[name] = value
        try:
            write_json_atomic(self.path, {"key": self.key, "fields": self.fields, "entries": self.entries})
        except OSError as e:
            print(f"[warn] resume checkpoint write failed ({e!r}); continuing", flush=True)

    # -- mapper artifacts -----------------------------------------------------------------------------------------
    def register_artifact(self, tag: str, path: Path | str, sha256: str, digest: str) -> None:
        """Record an artifact already written to ``path`` (e.g. a candidate mapper at its store path)."""
        self.put(f"artifact:{tag}", {"path": str(path), "sha256": sha256, "digest": digest})

    def save_artifact(self, tag: str, artifact: Any) -> None:
        """Write ``artifact`` into the resume directory (tmp + rename) and register it."""
        if not enabled():
            return
        import socket

        from .artifacts import sha256_file
        from .mapper import save_mapper_artifact

        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            final = self.dir / f"{tag}.safetensors"
            tmp = self.dir / f".{tag}.{socket.gethostname()}.{os.getpid()}.tmp"
            save_mapper_artifact(artifact, tmp)
            os.replace(tmp, final)
            self.register_artifact(tag, final, sha256_file(final), artifact.digest())
        except OSError as e:
            print(f"[warn] resume artifact write failed ({e!r}); continuing", flush=True)

    def artifact_entry(self, tag: str) -> dict | None:
        return self.entries.get(f"artifact:{tag}")

    def load_artifact(self, tag: str, *, device: str = "cpu", check_sha: bool = True) -> Any:
        """The registered artifact, or None if absent / changed (sha256 of the file and the artifact digest must equal
        the registered ones)."""
        entry = self.artifact_entry(tag)
        if entry is None:
            return None
        from .artifacts import cached_sha256
        from .mapper import load_mapper_artifact

        path = Path(entry["path"])
        try:
            if not path.exists() or (check_sha and cached_sha256(path) != entry["sha256"]):
                return None
            art = load_mapper_artifact(path, device=device)
        except Exception as e:  # noqa: BLE001  torn file -> recompute
            print(f"resume: {tag} at {path} unusable ({e!r}); recomputing", flush=True)
            return None
        if art.digest() != entry["digest"]:
            return None
        return art

    # -- raw tensors (early-stopping snapshots) --------------------------------------------------------------------
    def save_tensors(self, name: str, tensors: dict[str, Any], **meta: Any) -> None:
        if not enabled():
            return
        import socket

        from safetensors.torch import save_file

        from .artifacts import sha256_file

        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            final = self.dir / f"{name}.safetensors"
            tmp = self.dir / f".{name}.{socket.gethostname()}.{os.getpid()}.tmp"
            save_file({k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}, str(tmp))
            os.replace(tmp, final)
            self.put(f"tensors:{name}", {"path": str(final), "sha256": sha256_file(final),
                                         "bytes": final.stat().st_size, **meta})
        except OSError as e:
            print(f"[warn] resume tensor write failed ({e!r}); continuing", flush=True)

    def load_tensors(self, name: str) -> tuple[dict[str, Any], dict] | None:
        entry = self.entries.get(f"tensors:{name}")
        if entry is None:
            return None
        from .artifacts import parse_safetensors, read_bytes_robust

        path = Path(entry["path"])
        try:
            if not path.exists():
                return None
            buf = read_bytes_robust(path)
            if hashlib.sha256(buf).hexdigest() != entry["sha256"]:
                return None
            tensors, _ = parse_safetensors(buf, name=str(path))
        except Exception as e:  # noqa: BLE001
            print(f"resume: tensors {name} at {path} unusable ({e!r}); recomputing", flush=True)
            return None
        return tensors, entry

    def clear(self) -> None:
        """Delete the directory (the final artifact is saved; nothing here is a result)."""
        shutil.rmtree(self.dir, ignore_errors=True)
