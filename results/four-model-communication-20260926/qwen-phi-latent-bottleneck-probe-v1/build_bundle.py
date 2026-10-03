"""Build the immutable local bundle for the GH200 latent bottleneck probe."""

from __future__ import annotations

import hashlib
import gzip
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = ROOT / "layer-correspondence-audit-v1"
PROBE = AUDIT / "multisource-probe-v1" / "cleanup-retry-v1"
RECEIVER = ROOT / "qwen-phi-multisource-receiver-v1"
ENDPOINT = (RECEIVER / "initialization-retry-v1/retrieved-v1/gh200/run-v1/recipient/"
            "training/multisource/endpoint-02048.json")
REMOTE = Path("/home/ubuntu/model-mesh-20260926/qwen-phi-latent-bottleneck-probe-v1/code-v1")

SOURCES = {
    "PLAN.md": HERE / "PLAN.md",
    "feature_extraction.py": HERE / "feature_extraction.py",
    "multi_source_probe.py": HERE / "multi_source_probe.py",
    "probe_math.py": HERE / "probe_math.py",
    "queue_job.py": PROBE / "queue_job.py",
    "mesh_adapter.py": RECEIVER / "initialization-retry-v1/upload-v1/mesh_adapter.py",
    "multisource_adapter.py": RECEIVER / "initialization-retry-v1/upload-v1/multisource_adapter.py",
    "mesh_rendering.py": RECEIVER / "initialization-retry-v1/upload-v1/mesh_rendering.py",
    "cases-v1.json": AUDIT / "cases-v1.json",
    "sample-manifest-v1.json": PROBE / "sample-manifest-v1.json",
    "endpoint-02048.json": ENDPOINT,
    "sample-physical-completion-v1.json": PROBE / "physical-completion-v1.json",
    "sample-independent-acceptance-v1.json": PROBE / "independent-acceptance-v1.json",
    "receiver-physical-completion-v3.json": RECEIVER / "initialization-retry-v1/physical-completion-v3.json",
}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            value.update(block)
    return value.hexdigest()


def bound(path: Path, remote: Path | None = None) -> dict[str, Any]:
    return {"path": str(remote or path), "bytes": path.stat().st_size, "sha256": sha(path)}


def _write_json(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        stream.flush()
    temporary.replace(path)


def _normalized(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def build() -> dict[str, Any]:
    missing = [str(path) for path in SOURCES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing frozen inputs: " + ", ".join(missing))
    upload = HERE / "upload-v1"
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir()
    for name, source in SOURCES.items():
        shutil.copyfile(source, upload / name)
    code_names = [name for name in SOURCES if name.endswith(".py") or name == "PLAN.md"]
    input_names = [name for name in SOURCES if name.endswith(".json")]
    protocol: dict[str, Any] = {
        "schema": "qwen-phi-latent-bottleneck-probe-protocol/v1",
        "worker_id": "gh200",
        "output_root": "/home/ubuntu/model-mesh-20260926/qwen-phi-latent-bottleneck-probe-v1/attempt-v1/gh200",
        "timeout_seconds": 3600,
        "code": {name: bound(upload / name, REMOTE / name) for name in code_names},
        "inputs": {name.removesuffix(".json").replace("-", "_"): bound(upload / name, REMOTE / name)
                   for name in input_names},
        "cuda": {"device": "cuda:0", "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
                 "protected_pid": 25085, "minimum_free_bytes": 12 * 2**30,
                 "allocator_limit_bytes": 8 * 2**30, "process_ceiling_bytes": 10 * 2**30,
                 "host_rss_ceiling_bytes": 32 * 2**30},
        "lock": {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                 "device": 64769, "inode": 19190451},
        "splits": {"fit": 32, "selection": 32, "validation": 64,
                   "samples_per_document": 8},
        "math": {"ridge_fraction": 0.01, "bootstrap_seed": 2026100209,
                 "bootstrap_samples": 10000, "projection_seed": 2026100210,
                 "projection_rank": 256},
        "flags": {key: False for key in ("quality_certified", "qualification_allowed",
                  "route_qualified", "promotion_allowed", "winner_selected")},
    }
    # Runtime uses these stable aliases rather than filename-derived spellings.
    aliases = {"cases": "cases-v1.json", "sample_manifest": "sample-manifest-v1.json",
               "endpoint_record": "endpoint-02048.json"}
    for alias, filename in aliases.items():
        protocol["inputs"][alias] = protocol["inputs"].pop(
            filename.removesuffix(".json").replace("-", "_"))
    protocol_path = HERE / "protocol-gh200-v1.json"
    _write_json(protocol_path, protocol)
    shutil.copyfile(protocol_path, upload / protocol_path.name)
    archive = HERE / "code-config-data-v1.tar.gz"
    with tempfile.NamedTemporaryFile("wb", dir=HERE, delete=False) as raw:
        temporary_archive = Path(raw.name)
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as stream:
                for path in sorted(upload.iterdir()):
                    stream.add(path, arcname=path.name, filter=_normalized)
    temporary_archive.replace(archive)
    manifest = {"schema": "qwen-phi-latent-bottleneck-probe-upload/v1",
                "protocol": bound(protocol_path), "archive": bound(archive),
                "files": {path.name: bound(path) for path in sorted(upload.iterdir())}}
    manifest_path = HERE / "upload-manifest-v1.json"
    _write_json(manifest_path, manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
