"""Exact immutable inputs for the target-only reconstruction diagnostic."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

ROOT = "/home/ubuntu/qwen-ministral-long-context-20261007"
TARGET = "/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/62fe147ff09274aafff903249ac86f3e6c827a85"
VERSION = "native-reconstruction-diagnostic-v001"
DESIGN_SHA = "b4bf294b6bfc99ef79596ffffa1917716bdff792a81dd3d49f52008249c8a4c3"
CORE_SHA = "104d54068a411498d74881128f68eb923040872f724db3dbf1f901e9db599b71"
NATURAL_SHA = "26310708d9aebeed4bdf242e66807b956d2357eacfe8016913308ad86477a320"
RUNTIME_MODEL_SHA = "8c90d112715f4aa70b47d2d43c88e119a457c90c4ff6f11131492504447e52d9"
SOURCE_FILES = {
    "experiment.py": "14eb3c7516777b77bf5cf9a76a16a12f408def0aab64d98f90c377e7e0e2eb76",
    "modeling.py": "2ed695dd932ba244f2c7253c54b40c6598cc3f38fd4c722edec64f1024862905",
    "tokenization.py": "ac145c0598b6a6b8323001cd411df996e7fb74f89338399a32fc5335351f4412",
    "chat_protocol.py": "5f71ecbf59d7b09620e7f8fa558331d4952ab37a4ab049395e675994647c03f7",
    "data.py": "1380f4daed27b16178a97427b9cca4f2b59cee9b0db8d4b28c42e14dd0a2aaee",
    "natural_data.py": "3e829632fd1f9def0edeb0dba6b8bdb56c3a787467a9e51e1e698e10f8e7159b",
    "run_stage.py": "a8a16dafb083479597526314bc3b0c702820f32024fbc41556f7772277b11670",
}
CODE_FILES = (
    "bindings.py",
    "worker.py",
    "launch_diagnostic.py",
    "diagnostic.py",
    "design.json",
)
PACKAGES = (
    "torch",
    "transformers",
    "mistral-common",
    "tokenizers",
    "accelerate",
    "safetensors",
)


def sha_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def digest(value):
    # The exact existing experiment digest convention is intentional.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def expected_case_id(split, budget, index):
    task = ("lookup", "composition", "prose")[index % 3]
    namespace = f"kvx-v1:20261016:{split}:b{budget}:i{index}:{task}"
    suffix = hashlib.sha256((namespace + "\0id").encode()).hexdigest()[:10].upper()
    return f"{split}-b{budget}-{task}-{index:05d}-{suffix}"


def write_json(path, value, exclusive=False):
    import os

    path = Path(path)
    destination = path if exclusive else Path(str(path) + ".tmp")
    with destination.open("x" if exclusive else "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        destination.replace(path)


def exact_files(directory, names):
    return {name: sha_file(Path(directory) / name) for name in sorted(names)}


def runtime_fingerprint():
    """Hash installed executable Python/native package payloads without LM weights."""
    versions, files = {}, {}
    installed = {
        d.metadata["Name"].lower().replace("_", "-"): d.metadata["Name"]
        for d in importlib.metadata.distributions()
    }
    optional = {
        name
        for name in installed
        if name.startswith("nvidia-")
        or name
        in {"triton", "kernels", "tiktoken", "torchvision", "numpy", "sentencepiece"}
    }
    for name in sorted(set(PACKAGES) | optional):
        distribution = importlib.metadata.distribution(name)
        versions[name] = distribution.version
        payloads = distribution.files
        if payloads is None:
            raise RuntimeError(
                "runtime package has no installed file inventory: " + name
            )
        selected = [
            entry
            for entry in payloads
            if str(entry).endswith((".py", ".so", ".dylib", ".pyd"))
            or ".so." in Path(str(entry)).name
        ]
        if not selected:
            raise RuntimeError("runtime package executable inventory is empty: " + name)
        files[name] = {
            str(entry): sha_file(distribution.locate_file(entry)) for entry in selected
        }
    return dict(versions=versions, executable_files=files)


def model_fingerprint(target):
    target = Path(target)
    index = json.loads((target / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any(
        Path(name).name != name or not name.endswith(".safetensors") for name in shards
    ):
        raise RuntimeError("invalid target weight-shard inventory")
    assets = {
        p.name
        for p in target.iterdir()
        if p.is_file()
        and (p.suffix in (".json", ".jinja", ".txt") or p.name == "tokenizer.model")
    }
    if not {"config.json", "model.safetensors.index.json"} <= assets:
        raise RuntimeError("missing target configuration/index")
    return exact_files(target, shards | assets)


def verify_static(root, bundle):
    root, bundle = Path(root), Path(bundle)
    if (
        sha_file(bundle / "design.json") != DESIGN_SHA
        or sha_file(bundle / "diagnostic.py") != CORE_SHA
    ):
        raise RuntimeError("frozen diagnostic design/core changed")
    if exact_files(root / "src-v007", SOURCE_FILES) != SOURCE_FILES:
        raise RuntimeError("immutable campaign source changed")
    if sha_file(root / "natural-data-v001/dev.json") != NATURAL_SHA:
        raise RuntimeError("frozen natural DEV input changed")
    design = json.loads((bundle / "design.json").read_text())
    if (
        len(design["cases"]) != 7
        or design["repeats"] != 2
        or set(design["legs"]) != set("ABCD")
    ):
        raise RuntimeError("diagnostic case/repeat/leg design mismatch")
    return design


def verify_bindings(root, bundle, path, expected_sha, *, runtime=True):
    root, bundle, path = Path(root), Path(bundle), Path(path)
    if sha_file(path) != expected_sha:
        raise RuntimeError("reviewed binding receipt hash mismatch")
    receipt = json.loads(path.read_text())
    expected = dict(
        version=VERSION,
        source_version="src-v007",
        target=TARGET,
        source_files=SOURCE_FILES,
        design_sha256=DESIGN_SHA,
        natural_input_sha256=NATURAL_SHA,
        cpu_preflight_passed=True,
        weights_loaded=False,
        gpu_work_performed=False,
    )
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise RuntimeError("diagnostic binding receipt is incomplete or inconsistent")
    if any(
        receipt.get(k) is not expected[k]
        for k in ("cpu_preflight_passed", "weights_loaded", "gpu_work_performed")
    ):
        raise RuntimeError("diagnostic preflight flags are not exact booleans")
    verify_static(root, bundle)
    if receipt.get("code_files") != exact_files(bundle, CODE_FILES):
        raise RuntimeError("diagnostic code payload differs from reviewed receipt")
    if model_fingerprint(TARGET) != receipt.get("model_files"):
        raise RuntimeError("pinned target model bytes changed")
    if runtime and runtime_fingerprint() != receipt.get("runtime"):
        raise RuntimeError("installed runtime bytes/versions changed")
    return receipt
