"""Core orchestration for the Qwen2.5 transfer-page performance campaign.

The module has no torch dependency.  GPU execution is supplied by a backend so
the protocol, persistence, and statistics can be tested with deterministic fakes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence


SCHEMA = "q25-transfer-page-sample-v1"
MANIFEST_SCHEMA = "q25-transfer-page-manifest-v1"
CONTEXT_LENGTHS = (2048, 8192, 16384, 32768, 65536, 131072)
ARM_ORDER = ("native-3b", "native-7b", "transfer-3b-72b", "native-72b")


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    model: str
    source_model: str | None = None


ARMS = {
    "native-3b": Arm("native-3b", "native", "q25-3B"),
    "native-7b": Arm("native-7b", "native", "q25-7B"),
    "transfer-3b-72b": Arm("transfer-3b-72b", "transfer", "q25-72B", "q25-3B"),
    "native-72b": Arm("native-72b", "native", "q25-72B"),
}


@dataclass(frozen=True)
class RunConfig:
    repetitions: int = 30
    warmups: int = 5
    decode_tokens: int = 32
    seed: int = 17
    dtype: str = "bfloat16"
    source_device: str = "cuda:0"
    target_device: str = "cuda:1"

    def validate(self) -> None:
        if self.repetitions < 3:
            raise ValueError("repetitions must be at least 3")
        if self.warmups < 0 or self.decode_tokens < 1:
            raise ValueError("warmups must be nonnegative and decode_tokens positive")


class Backend(Protocol):
    """Execution boundary implemented by the real KVT backend and test fakes."""

    def metadata(self) -> Mapping[str, Any]: ...
    def feasibility(self, arm: Arm, context_length: int, config: RunConfig) -> tuple[bool, str | None]: ...
    def prepare(self, arm: Arm, context_length: int, config: RunConfig) -> None: ...
    def measure(self, arm: Arm, context_length: int, config: RunConfig) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    ordered = sorted(float(value) for value in values)
    if not 0 <= q <= 100:
        raise ValueError("percentile must be in [0, 100]")
    index = (len(ordered) - 1) * q / 100.0
    lower, upper = math.floor(index), math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(values: Sequence[float]) -> dict[str, float]:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


def accounting(sample: Mapping[str, Any], arm: Arm) -> dict[str, float]:
    """Derive the two TTFT definitions from non-overlapping synchronized phases."""
    source = float(sample.get("source_prefill_ms", 0.0))
    mapping = float(sample.get("mapping_ms", 0.0))
    native_sink = float(sample.get("native_sink_ms", 0.0))
    boundary = float(sample["target_first_token_ms"])
    if arm.kind == "transfer":
        return {"cold_e2e_ttft_ms": source + mapping + native_sink + boundary,
                "sunk_source_ttft_ms": mapping + native_sink + boundary}
    return {"cold_e2e_ttft_ms": boundary, "sunk_source_ttft_ms": boundary}


def validate_measurement(sample: Mapping[str, Any], arm: Arm) -> dict[str, Any]:
    required = ("total_latency_ms", "target_first_token_ms", "decode_tokens", "decode_ms",
                "peak_gpu_memory_bytes")
    missing = [name for name in required if name not in sample]
    if missing:
        raise ValueError(f"backend measurement missing: {', '.join(missing)}")
    out = dict(sample)
    if arm.kind == "transfer":
        for name in ("source_prefill_ms", "mapping_ms"):
            if name not in out:
                raise ValueError(f"transfer measurement missing: {name}")
    decode_ms = float(out["decode_ms"])
    out["decode_tps"] = 0.0 if decode_ms <= 0 else float(out["decode_tokens"]) / (decode_ms / 1000.0)
    out.update(accounting(out, arm))
    for name, value in out.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite measurement {name}")
    return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
    return rows


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _git(repo: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=repo, check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_manifest(repo: Path, backend: Backend, config: RunConfig,
                   contexts: Sequence[int], arms: Sequence[Arm]) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA,
        "created_unix_s": time.time(),
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo, "status", "--porcelain")),
        "host": {"hostname": socket.gethostname(), "platform": platform.platform(),
                 "python": platform.python_version()},
        "config": asdict(config),
        "contexts": list(contexts),
        "arms": [asdict(arm) for arm in arms],
        "backend": dict(backend.metadata()),
        "protocol": {
            "timing": "wall clock bracketed by backend device synchronization",
            "cold_e2e": "source prefill + mapping/transfer + target boundary first token",
            "sunk_source": "mapping/transfer + target boundary first token",
            "memory": "peak allocated bytes, reset after resident model load",
        },
    }


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def run_campaign(backend: Backend, output: Path, manifest_path: Path, repo: Path,
                 config: RunConfig, contexts: Sequence[int], arms: Sequence[Arm]) -> list[dict[str, Any]]:
    config.validate()
    manifest = build_manifest(repo, backend, config, contexts, arms)
    run_id = stable_hash({"config": manifest["config"], "contexts": manifest["contexts"],
                          "arms": manifest["arms"], "backend": manifest["backend"]})
    manifest["run_id"] = run_id
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("run_id") != run_id:
            raise ValueError("existing manifest belongs to a different run")
    else:
        write_json_atomic(manifest_path, manifest)
    rows = read_jsonl(output)
    done = {(row["arm"], int(row["context_length"]), int(row["repetition"]))
            for row in rows if row.get("run_id") == run_id and row.get("status") in {"ok", "skipped"}}
    try:
        for arm in arms:
            for context in contexts:
                feasible, reason = backend.feasibility(arm, context, config)
                if not feasible:
                    key = (arm.name, context, -1)
                    if key not in done:
                        append_jsonl(output, {"schema_version": SCHEMA, "run_id": run_id,
                            "arm": arm.name, "context_length": context, "repetition": -1,
                            "status": "skipped", "reason": reason or "backend marked infeasible"})
                        done.add(key)
                    continue
                backend.prepare(arm, context, config)
                for _ in range(config.warmups):
                    backend.measure(arm, context, config)
                for repetition in range(config.repetitions):
                    key = (arm.name, context, repetition)
                    if key in done:
                        continue
                    measurement = validate_measurement(backend.measure(arm, context, config), arm)
                    row = {"schema_version": SCHEMA, "run_id": run_id, "arm": arm.name,
                           "context_length": context, "repetition": repetition, "status": "ok",
                           "measurement": measurement}
                    append_jsonl(output, row)
                    rows.append(row)
                    done.add(key)
    finally:
        backend.close()
    return read_jsonl(output)


def aggregate(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    skips: dict[tuple[str, int], str] = {}
    for row in rows:
        key = (str(row["arm"]), int(row["context_length"]))
        if row.get("status") == "ok":
            grouped.setdefault(key, []).append(row["measurement"])
        elif row.get("status") == "skipped":
            skips[key] = str(row.get("reason", "infeasible"))
    output = []
    metric_names = ("cold_e2e_ttft_ms", "sunk_source_ttft_ms", "total_latency_ms",
                    "source_prefill_ms", "mapping_ms", "native_sink_ms",
                    "target_first_token_ms", "decode_tps")
    for arm in ARM_ORDER:
        contexts = sorted({key[1] for key in set(grouped) | set(skips) if key[0] == arm})
        for context in contexts:
            key = (arm, context)
            if key in skips and key not in grouped:
                output.append({"arm": arm, "context_length": context, "status": "skipped",
                               "reason": skips[key]})
                continue
            samples = grouped[key]
            metrics = {name: summarize([float(sample.get(name, 0.0)) for sample in samples])
                       for name in metric_names}
            peaks = [int(sample["peak_gpu_memory_bytes"]) for sample in samples]
            output.append({"arm": arm, "context_length": context, "status": "ok",
                           "repetitions": len(samples), "metrics": metrics,
                           "peak_gpu_memory_bytes": max(peaks)})
    return output
