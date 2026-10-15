"""Explicit local/remote CLI, never SSH: bounded native NQ DEV preparation/admission."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = "/home/ubuntu/qwen-ministral-long-context-20261007"
VERSION = "nq-native-candidate-v001"
DEPLOYMENT_NAME = "nq-native-operator-v002"
HOST = "ubuntu@68.209.73.165"
PLAN_SHA = "b704c456ad1bb1880017a3b41060545f209bfb14df17a8d201d9c8115e61a431"
MANIFEST_SHA = "1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112"
HARD_SECONDS = 2700
MAX_RSS = 64 * 1024**3
GRADIENT_SHA = "28fdea762fce314a9d43f727fe1b3495f5587451a5b9f06e61b97c75bc35860f"
BASE_SHA = "ea0f09394794c74d5c6c3638237fa0919815409898aeb7e208e578ca68cea4cc"
FINGERPRINT_SHA = "f4787019b012b8e75421ef405433cb8e1a895f0c3d93159ebf99feb8a16f8ea2"
CORE = {
    "contracts.py": "3767628700deb7339f263ba122dc2002772fa6312c1e883f0ec28292725d1f8b",
    "harness.py": "b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65",
}
SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_REVISION = "62fe147ff09274aafff903249ac86f3e6c827a85"
SOURCE = (
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/"
    + SOURCE_REVISION
)
TARGET = (
    "/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/"
    + TARGET_REVISION
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def bound_json(path, expected):
    path = Path(path)
    require(
        path.is_file() and not path.is_symlink() and sha(path) == expected,
        "bound file changed: " + str(path),
    )
    return json.loads(path.read_text())


def load_module(path, expected, name):
    require(sha(path) == expected, "reviewed helper changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helpers(bundle):
    gradient = load_module(
        Path(bundle) / "reviewed_gradient.py", GRADIENT_SHA, "nq_reviewed_gradient"
    )
    namespace, metadata = gradient.helper_namespace(bundle)
    return gradient, namespace, metadata


def package(here, output):
    """Create a deterministic exclusive archive; no model/data/network operations."""
    here = Path(here)
    gradient_path = (
        here.parent / "mapper-gradient-diagnostic-v001/operate_gradient_lily.py"
    )
    gradient = load_module(gradient_path, GRADIENT_SHA, "nq_packaging_gradient")
    base = load_module(
        here.parent / "launch_transfer_lily.py", BASE_SHA, "nq_packaging_base"
    )
    native = load_module(
        here.parent / "native-reconstruction-diagnostic-v001/bindings.py",
        FINGERPRINT_SHA,
        "nq_packaging_fingerprint",
    )
    contracts = load_module(
        here / "contracts.py", CORE["contracts.py"], "nq_packaging_contracts"
    )
    admission, _ = base.remote_sources()
    ending = "\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n"
    require(admission.endswith(ending), "reviewed admission shape changed")
    metadata = dict(
        base_sha256=BASE_SHA,
        native_binding_sha256=FINGERPRINT_SHA,
        admission_source=admission[: -len(ending)],
        fingerprint_source=inspect.getsource(native.runtime_fingerprint),
        fingerprint_packages=list(native.PACKAGES),
    )
    plan = (here.parent / "NQ-NATIVE-DEVELOPMENT-PLAN.md").read_bytes()
    require(
        hashlib.sha256(plan).hexdigest() == PLAN_SHA,
        "frozen native development plan changed",
    )
    payload = {name: (here / name).read_bytes() for name in CORE}
    payload["native-development-plan.md"] = plan
    for name, digest in CORE.items():
        require(
            hashlib.sha256(payload[name]).hexdigest() == digest,
            "candidate core changed",
        )
    for name, digest in contracts.SCORING_FILES.items():
        value = (here.parent / "nq-scoring-adapter-v001" / name).read_bytes()
        require(hashlib.sha256(value).hexdigest() == digest, "frozen scoring changed")
        payload["scoring/" + name] = value
    payload.update(
        {
            "operate_native_lily.py": (here / "operate_native_lily.py").read_bytes(),
            "reviewed_gradient.py": gradient_path.read_bytes(),
            "helpers.json": (json.dumps(metadata, indent=2) + "\n").encode(),
        }
    )
    manifest = dict(
        version=VERSION,
        host=HOST,
        directory=ROOT + "/" + DEPLOYMENT_NAME,
        hard_seconds=HARD_SECONDS,
        max_rss=MAX_RSS,
        files={
            name: hashlib.sha256(value).hexdigest() for name, value in payload.items()
        },
    )
    payload["deployment.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    with Path(output).open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, value in sorted(payload.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mode, item.mtime = len(value), 0o600, 0
                archive.addfile(item, io.BytesIO(value))
    return dict(
        archive=str(output),
        archive_sha256=gradient.sha_file(output),
        deployment_sha256=hashlib.sha256(payload["deployment.json"]).hexdigest(),
        manifest=manifest,
    )


def verify_identity(manifest, bundle):
    expected = set(CORE) | {
        "operate_native_lily.py",
        "reviewed_gradient.py",
        "helpers.json",
        "native-development-plan.md",
        "scoring/projection.py",
        "scoring/fixed_decision.py",
        "scoring/protocol.json",
        "scoring/prompt.txt",
    }
    require(
        str(bundle) == ROOT + "/" + DEPLOYMENT_NAME
        and manifest.get("directory") == str(bundle)
        and manifest.get("version") == VERSION
        and manifest.get("host") == HOST
        and manifest.get("hard_seconds") == HARD_SECONDS
        and manifest.get("max_rss") == MAX_RSS
        and set(manifest["files"]) == expected,
        "deployment identity/allowlist/limits mismatch",
    )
    for name, digest in CORE.items():
        require(manifest["files"][name] == digest, "candidate core hash mismatch")
    require(
        manifest["files"]["native-development-plan.md"] == PLAN_SHA,
        "native development plan mismatch",
    )
    require(
        manifest["files"]["reviewed_gradient.py"] == GRADIENT_SHA,
        "gradient helper hash mismatch",
    )


def install(archive, archive_sha, deployment_sha, destination):
    require(sha(archive) == archive_sha, "archive changed")
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        require(
            len({m.name for m in members}) == len(members)
            and all(m.isfile() and m.size <= 8 * 1024**2 for m in members),
            "invalid archive members",
        )
        payload = {m.name: stream.extractfile(m).read() for m in members}
    require(
        hashlib.sha256(payload["deployment.json"]).hexdigest() == deployment_sha,
        "deployment receipt changed",
    )
    manifest = json.loads(payload["deployment.json"])
    verify_identity(manifest, destination)
    require(
        set(payload) == set(manifest["files"]) | {"deployment.json"},
        "archive allowlist mismatch",
    )
    for name, digest in manifest["files"].items():
        require(
            hashlib.sha256(payload[name]).hexdigest() == digest,
            "archive content changed",
        )
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for name, value in payload.items():
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
    return manifest


def verify_deployment(bundle, deployment_sha):
    bundle = Path(bundle)
    manifest = bound_json(bundle / "deployment.json", deployment_sha)
    verify_identity(manifest, bundle)
    for name, digest in manifest["files"].items():
        path = bundle / name
        require(
            path.is_file() and not path.is_symlink() and sha(path) == digest,
            "deployed file changed: " + name,
        )
    return manifest


def exported_manifest(manifest_path, manifest_sha, contracts):
    path = Path(manifest_path)
    require(
        path.name == "manifest.json" and path.parent.name == "bundle",
        "only committed export manifest permitted",
    )
    path.resolve().relative_to(Path(ROOT).resolve())
    manifest, cases = contracts.load_manifest(path, manifest_sha)
    receipts = {}
    for name, p in [
        ("export", path.parent / "export-status.json"),
        ("worker", path.parent.parent / "worker-status.json"),
        ("supervisor", path.parent.parent / "supervisor-status.json"),
    ]:
        require(
            p.is_file() and not p.is_symlink(), "missing completed exporter receipt"
        )
        value = json.loads(p.read_text())
        require(value.get("status") == "complete", "exporter did not complete")
        if name != "supervisor":
            require(
                value.get("manifest_sha256") == manifest_sha
                and value.get("cases") == 48
                and value.get("split") == "dev"
                and value.get("cohort") == "strict_support"
                and value.get("input_unchanged_verified") is True
                and value.get("final_model_cases_emitted") is False
                and value.get("model_outcomes_seen") is False
                and value.get("approval_synthesized") is False,
                "invalid completed exporter evidence",
            )
        else:
            require(value.get("returncode") == 0, "export supervisor failed")
        receipts[name] = dict(path=str(p), sha256=sha(p), value=value)
    require(
        receipts["worker"]["value"]["protocol_sha256"]
        == receipts["supervisor"]["value"]["protocol_sha256"]
        and receipts["worker"]["value"]["inputs_sha256"]
        == receipts["supervisor"]["value"]["inputs_sha256"],
        "export completion provenance differs",
    )
    return manifest, cases, receipts


def make_bindings(
    bundle, deployment_sha, asset_path, asset_sha, manifest_path, manifest_sha, output
):
    verify_deployment(bundle, deployment_sha)
    gradient, base, _ = helpers(bundle)
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "binding preparation requires CPU-only environment",
    )
    require(
        manifest_sha == MANIFEST_SHA,
        "manifest differs from frozen native development plan",
    )
    asset = bound_json(asset_path, asset_sha)
    require(
        asset["root"] == ROOT
        and asset["source_path"] == SOURCE
        and asset["target_path"] == TARGET
        and asset["production_dir"] == ROOT + "/src-v007",
        "existing model/runtime inventory has wrong pinned paths",
    )
    contracts = load_module(
        Path(bundle) / "contracts.py", CORE["contracts.py"], "nq_binding_contracts"
    )
    _, cases, receipts = exported_manifest(manifest_path, manifest_sha, contracts)
    keep = (
        "source_path",
        "target_path",
        "source_files",
        "target_files",
        "python_sha256",
        "torch_version",
        "transformers_version",
        "runtime_files",
        "runtime_fingerprint",
        "target_path_json_sha256",
    )
    binding = {key: asset[key] for key in keep}
    binding.update(
        root=ROOT,
        version=VERSION,
        production_dir=ROOT + "/src-v007",
        deployment_sha256=deployment_sha,
        native_development_plan_sha256=PLAN_SHA,
        source_files_sha256=contracts.SOURCE_FILES,
        scoring_files_sha256=contracts.SCORING_FILES,
        prior_asset_binding=dict(path=str(asset_path), sha256=asset_sha),
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        export_receipts=receipts,
        case_count=len(cases),
        source_weights_loaded=False,
        hard_seconds=HARD_SECONDS,
        max_rss=MAX_RSS,
        target_device="cuda:1",
        cuda_visible_devices="0,1",
    )
    gradient.write_json(output, binding, exclusive=True)
    return dict(path=str(output), sha256=sha(output))


def validate_binding_shape(binding, deployment_sha):
    expected = dict(
        version=VERSION,
        root=ROOT,
        production_dir=ROOT + "/src-v007",
        source_path=SOURCE,
        target_path=TARGET,
        deployment_sha256=deployment_sha,
        hard_seconds=HARD_SECONDS,
        max_rss=MAX_RSS,
        target_device="cuda:1",
        cuda_visible_devices="0,1",
        case_count=48,
        native_development_plan_sha256=PLAN_SHA,
        manifest_sha256=MANIFEST_SHA,
    )
    require(
        all(binding.get(k) == v for k, v in expected.items())
        and binding.get("source_weights_loaded") is False,
        "binding identity/placement/limits mismatch",
    )


def verify_assets(binding, bundle):
    """Rehash existing reviewed inventory before tokenizer/model loading; no weights instantiated."""
    gradient, _, metadata = helpers(bundle)
    prior = bound_json(
        binding["prior_asset_binding"]["path"], binding["prior_asset_binding"]["sha256"]
    )
    for key in (
        "source_path",
        "target_path",
        "source_files",
        "target_files",
        "python_sha256",
        "torch_version",
        "transformers_version",
        "runtime_files",
        "runtime_fingerprint",
        "target_path_json_sha256",
    ):
        require(
            prior[key] == binding[key],
            "derived inventory differs from original reviewed binding: " + key,
        )
    require(
        Path(sys.executable).resolve() == Path(ROOT + "/runtime/bin/python").resolve(),
        "wrong runtime interpreter",
    )
    require(
        sha(sys.executable) == binding["python_sha256"], "runtime executable changed"
    )
    import importlib.metadata

    namespace = dict(
        importlib=importlib,
        Path=Path,
        sha_file=sha,
        PACKAGES=tuple(metadata["fingerprint_packages"]),
    )
    exec(metadata["fingerprint_source"], namespace)
    require(
        namespace["runtime_fingerprint"]() == binding["runtime_fingerprint"],
        "runtime package inventory changed",
    )
    for path, digest in binding["runtime_files"].items():
        require(sha(path) == digest, "runtime payload changed: " + path)
    for side in ("source", "target"):
        require(
            gradient.snapshot_files(binding[side + "_path"])
            == binding[side + "_files"],
            "pinned snapshot assets changed: " + side,
        )
    target = bound_json(
        Path(ROOT) / "target-path.json", binding["target_path_json_sha256"]
    )
    require(
        target["path"] == TARGET and target["revision"] == TARGET_REVISION,
        "target receipt changed",
    )
    for name, digest in binding["source_files_sha256"].items():
        require(
            sha(Path(binding["production_dir"]) / name) == digest,
            "source code changed: " + name,
        )
    import torch
    import transformers

    require(
        str(torch.__version__) == binding["torch_version"]
        and transformers.__version__ == binding["transformers_version"],
        "runtime version changed",
    )


def certify_tokenizer_identity(source, target, binding):
    """Certify actual local assets before filling TF5's missing informational path."""
    require(
        binding["source_path"] == SOURCE and binding["target_path"] == TARGET,
        "tokenizer binding snapshot paths differ",
    )
    require(
        getattr(source, "name_or_path", None) == SOURCE,
        "source tokenizer snapshot identity differs",
    )
    original_name = getattr(target, "name_or_path", None)
    require(
        original_name in ("", TARGET),
        "target tokenizer metadata conflicts with pinned snapshot",
    )
    selected = getattr(target, "_tokenizer_path", None)
    require(
        isinstance(selected, (str, os.PathLike)),
        "target tokenizer loaded-file provenance missing",
    )
    expected_path = Path(TARGET) / "tekken.json"
    require(
        Path(selected) == expected_path,
        "target tokenizer loaded a different file or revision",
    )
    expected_sha = binding["target_files"].get("tekken.json")
    require(
        expected_sha is not None and sha(expected_path) == expected_sha,
        "target tokenizer loaded asset bytes differ from reviewed binding",
    )
    # MistralCommonBackend5.0 records _tokenizer_path but leaves name_or_path empty.
    # Only annotate after the exact selected file and its bytes have been proved.
    if original_name == "":
        target.name_or_path = TARGET
    return dict(
        source_name_or_path=source.name_or_path,
        target_original_name_or_path=original_name,
        target_certified_name_or_path=target.name_or_path,
        target_loaded_file=str(expected_path),
        target_loaded_file_sha256=expected_sha,
        metadata_only_annotation=original_name == "",
    )


def tokenizer_preflight(binding, bundle):
    import torch
    from transformers import AutoConfig, AutoTokenizer, MistralCommonBackend
    import harness

    require(
        binding["source_files_sha256"] == harness.bound.SOURCE_FILES
        and binding["scoring_files_sha256"] == harness.bound.SCORING_FILES,
        "bound implementation files differ",
    )
    manifest, cases, receipts = exported_manifest(
        binding["manifest_path"], binding["manifest_sha256"], harness.bound
    )
    require(
        receipts == binding["export_receipts"], "export receipts changed after binding"
    )
    modules = harness.components(binding["production_dir"], Path(bundle) / "scoring")
    source = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    target = MistralCommonBackend.from_pretrained(TARGET, local_files_only=True)
    tokenizer_identity = certify_tokenizer_identity(source, target, binding)
    require(
        AutoConfig.from_pretrained(
            SOURCE, local_files_only=True
        ).max_position_embeddings
        == 40960,
        "source configured context changed",
    )
    runtime = dict(
        source_tokenizer=source,
        target_tokenizer=target,
        source_protocol=modules["chat_protocol"].ChatProtocol.build(source),
        target_protocol=modules["chat_protocol"].ChatProtocol.build(target),
        encode=modules["tokenization"].encode_with_offsets,
        prompt=modules["prompt"],
        projection=modules["projection"],
        scoring=modules["fixed_decision"],
    )
    rows = []
    for case in cases:
        tokens = harness.prepare_tokens(case, runtime)
        # Validate the exact displayed sidecar without gold or a fabricated prediction.
        modules["projection"]._boundaries(
            case["prefix"], case["retained_token_to_character"]
        )
        rows.append(
            dict(
                id=case["id"],
                budget=case["budget"],
                token_sha256=harness.bound.digest(tokens),
                source_total=tokens["source"]["total"],
                target_total=tokens["target"]["total"],
                prefix_sha256=case["prefix_sha256"],
                sidecar_sha256=case["sidecar_sha256"],
            )
        )
    return runtime, dict(
        passed=True,
        rows=rows,
        manifest_sha256=binding["manifest_sha256"],
        models_loaded=False,
        source_weights_loaded=False,
        tokenizer_identity=tokenizer_identity,
        cuda_initialized=torch.cuda.is_initialized(),
    )


def validate_cpu_receipt(
    directory, binding_sha, deployment_sha, manifest_sha, expected_preflight_sha=None
):
    directory = Path(directory)
    status = json.loads((directory / "supervisor-status.json").read_text())
    receipt = json.loads((directory / "result/worker-receipt.json").read_text())
    path = directory / "result/cpu-preflight.json"
    if expected_preflight_sha is not None:
        require(sha(path) == expected_preflight_sha, "CPU preflight bytes changed")
    row = json.loads(path.read_text())
    require(
        status.get("stage") == "completed"
        and status.get("returncode") == 0
        and receipt.get("status") == "completed"
        and receipt.get("mode") == "cpu-preflight",
        "CPU preflight did not complete",
    )
    for value in (receipt, row):
        require(
            value.get("bindings_sha256") == binding_sha
            and value.get("deployment_sha256") == deployment_sha
            and value.get("manifest_sha256") == manifest_sha
            and value.get("native_development_plan_sha256") == PLAN_SHA,
            "CPU preflight binding mismatch",
        )
    require(
        row.get("passed") is True
        and row.get("models_loaded") is False
        and row.get("source_weights_loaded") is False
        and row.get("cuda_initialized") is False
        and len(row["rows"]) == 48
        and len({r["id"] for r in row["rows"]}) == 48
        and all(
            sum(r["budget"] == b for r in row["rows"]) == 24 for b in (16384, 32768)
        ),
        "invalid CPU preflight evidence",
    )
    return path, row


def run_worker(
    bundle,
    deployment_sha,
    mode,
    binding_path,
    binding_sha,
    output,
    cpu_directory=None,
    cpu_sha=None,
):
    gradient, _, _ = helpers(bundle)
    output = Path(output)
    output.mkdir(exist_ok=False)
    state = dict(
        status="checking",
        mode=mode,
        bindings_sha256=binding_sha,
        deployment_sha256=deployment_sha,
        native_development_plan_sha256=PLAN_SHA,
        models_loaded=False,
        source_weights_loaded=False,
        started=time.time(),
    )
    try:
        verify_deployment(bundle, deployment_sha)
        binding = bound_json(binding_path, binding_sha)
        validate_binding_shape(binding, deployment_sha)
        expected_visibility = "" if mode == "cpu-preflight" else "0,1"
        require(
            mode in ("cpu-preflight", "gpu")
            and os.environ.get("CUDA_VISIBLE_DEVICES") == expected_visibility,
            "worker GPU visibility mismatch",
        )
        state["manifest_sha256"] = binding["manifest_sha256"]
        gradient.write_json(output / "worker-receipt.json", state)
        verify_assets(binding, bundle)
        import torch

        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("high")
        runtime, preflight = tokenizer_preflight(binding, bundle)
        preflight.update(
            bindings_sha256=binding_sha,
            deployment_sha256=deployment_sha,
            native_development_plan_sha256=PLAN_SHA,
        )
        require(preflight["cuda_initialized"] is False, "preflight initialized CUDA")
        gradient.write_json(output / "cpu-preflight.json", preflight, exclusive=True)
        if mode == "gpu":
            require(
                cpu_directory is not None and cpu_sha is not None,
                "missing prior CPU preflight",
            )
            _, previous = validate_cpu_receipt(
                cpu_directory,
                binding_sha,
                deployment_sha,
                binding["manifest_sha256"],
                cpu_sha,
            )
            require(
                previous == preflight,
                "GPU worker tokenization differs from admitted CPU preflight",
            )
            require(torch.cuda.device_count() == 2, "expected exactly physical GPU0/1")
            from transformers import AutoModelForImageTextToText
            import harness

            model = AutoModelForImageTextToText.from_pretrained(
                TARGET,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": "cuda:1"},
                attn_implementation="sdpa",
            )
            state["models_loaded"] = True
            gradient.write_json(output / "worker-receipt.json", state)
            runtime, lm = harness.bind_loaded_runtime(
                binding["production_dir"],
                Path(bundle) / "scoring",
                runtime["source_tokenizer"],
                runtime["target_tokenizer"],
                model,
            )
            require(
                harness.frozen_evidence(lm)["devices"] == ["cuda:1"],
                "target placement mismatch",
            )
            report = harness.run_manifest(
                binding["manifest_path"],
                binding["manifest_sha256"],
                runtime,
                lm,
                output / "panel",
            )
            state["native_dev_gates_passed"] = report["all_native_dev_gates_passed"]
        state.update(
            status="completed", finished=time.time(), scientific_transfer_success=False
        )
        gradient.write_json(output / "worker-receipt.json", state)
        return state
    except BaseException:
        state.update(
            status="failed",
            error=traceback.format_exc(),
            scientific_transfer_success=False,
            finished=time.time(),
        )
        try:
            gradient.write_json(output / "worker-receipt.json", state)
        except Exception:
            pass
        raise


def admit(
    bundle, deployment_sha, mode, binding_path, binding_sha, attempt, cpu_directory=None
):
    verify_deployment(bundle, deployment_sha)
    gradient, base, _ = helpers(bundle)
    require(
        mode in ("cpu-preflight", "gpu")
        and re.fullmatch("nq-native-v001-lily-" + mode + r"-[A-Za-z0-9-]+", attempt),
        "invalid stage/attempt",
    )
    binding = bound_json(binding_path, binding_sha)
    validate_binding_shape(binding, deployment_sha)
    directory = Path(ROOT) / "runs" / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(
        stage="checking",
        attempt=attempt,
        mode=mode,
        host=HOST,
        deployment_sha256=deployment_sha,
        bindings_sha256=binding_sha,
        hard_seconds=HARD_SECONDS,
        max_rss=MAX_RSS,
        supervisor_pid=None,
        time=time.time(),
    )
    gradient.write_json(directory / "launch-receipt.json", receipt, exclusive=True)
    descriptors = []
    try:
        # An exclusive stage intent survives refused/ambiguous admission; no blind retries.
        gradient.write_json(
            Path(ROOT) / (DEPLOYMENT_NAME + "-" + mode + "-intent.json"),
            receipt,
            exclusive=True,
        )
        extra = []
        if mode == "gpu":
            require(cpu_directory is not None, "GPU requires completed CPU preflight")
            cpu_path, _ = validate_cpu_receipt(
                cpu_directory, binding_sha, deployment_sha, binding["manifest_sha256"]
            )
            extra = [
                "--cpu-directory",
                str(cpu_directory),
                "--cpu-sha256",
                sha(cpu_path),
            ]
            locks = [
                Path(ROOT) / "campaign-supervisor.lock",
                Path(ROOT) / "source64-resource.lock",
                Path("/tmp/onetriangle-gpu-0.lock"),
                Path("/tmp/onetriangle-gpu-1.lock"),
            ]
            descriptors = base["acquire_locks"](locks)
            receipt["gpu_admission"] = base["verify_empty_gpus"]()
            available = gradient.mem_available()
            require(
                available >= gradient.MIN_AVAILABLE,
                "MemAvailable below48GiB; refusing GPU admission",
            )
            receipt.update(locks=list(map(str, locks)), mem_available_bytes=available)
        script = str(Path(bundle) / "operate_native_lily.py")
        command = [
            ROOT + "/runtime/bin/python",
            "-u",
            script,
            "_worker",
            "--mode",
            mode,
            "--deployment-sha256",
            deployment_sha,
            "--binding",
            str(binding_path),
            "--binding-sha256",
            binding_sha,
            "--output",
            str(directory / "result"),
        ] + extra
        supervisor = [
            "/usr/bin/python3",
            script,
            "_supervise",
            "--directory",
            str(directory),
            "--descriptors",
            json.dumps(descriptors),
            "--command",
            json.dumps(command),
            "--mode",
            mode,
            "--deployment-sha256",
            deployment_sha,
        ]
        receipt.update(
            stage="admitted", worker_command=command, supervisor_command=supervisor
        )
        gradient.write_json(directory / "launch-receipt.json", receipt)
        with (directory / "supervisor.log").open("x") as log:
            child = subprocess.Popen(
                supervisor,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                pass_fds=tuple(descriptors),
            )
        receipt.update(
            stage="supervisor-started", supervisor_pid=child.pid, time=time.time()
        )
        gradient.write_json(directory / "launch-receipt.json", receipt)
        return receipt
    except BaseException:
        receipt.update(
            stage="admission-failed", error=traceback.format_exc(), time=time.time()
        )
        gradient.write_json(directory / "launch-receipt.json", receipt)
        raise
    finally:
        for descriptor in descriptors:
            os.close(
                descriptor
            )  # Close only; never unlock inherited open descriptions.


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("package")
    p.add_argument("--output", required=True)
    p = sub.add_parser("install")
    for key in ("archive", "archive-sha256", "deployment-sha256"):
        p.add_argument("--" + key, required=True)
    p = sub.add_parser("bind")
    for key in (
        "deployment-sha256",
        "asset-bindings",
        "asset-bindings-sha256",
        "manifest",
        "manifest-sha256",
        "output",
    ):
        p.add_argument("--" + key, required=True)
    for action in ("admit", "_worker"):
        p = sub.add_parser(action)
        for key in ("deployment-sha256", "mode", "binding", "binding-sha256"):
            p.add_argument("--" + key, required=True)
        p.add_argument("--attempt" if action == "admit" else "--output", required=True)
        p.add_argument("--cpu-directory")
        if action == "_worker":
            p.add_argument("--cpu-sha256")
    p = sub.add_parser("_supervise")
    for key in ("directory", "descriptors", "command", "mode", "deployment-sha256"):
        p.add_argument("--" + key, required=True)
    args = parser.parse_args(argv)
    here = Path(__file__).resolve().parent
    if args.action == "package":
        result = package(here, args.output)
    elif args.action == "install":
        result = install(
            args.archive,
            args.archive_sha256,
            args.deployment_sha256,
            ROOT + "/" + DEPLOYMENT_NAME,
        )
    elif args.action == "bind":
        result = make_bindings(
            here,
            args.deployment_sha256,
            args.asset_bindings,
            args.asset_bindings_sha256,
            args.manifest,
            args.manifest_sha256,
            args.output,
        )
    elif args.action == "admit":
        result = admit(
            here,
            args.deployment_sha256,
            args.mode,
            args.binding,
            args.binding_sha256,
            args.attempt,
            args.cpu_directory,
        )
    elif args.action == "_worker":
        result = run_worker(
            here,
            args.deployment_sha256,
            args.mode,
            args.binding,
            args.binding_sha256,
            args.output,
            args.cpu_directory,
            args.cpu_sha256,
        )
    else:
        verify_deployment(here, args.deployment_sha256)
        gradient, _, _ = helpers(here)
        result = gradient.supervise(
            args.directory,
            json.loads(args.descriptors),
            json.loads(args.command),
            args.mode,
            seconds=HARD_SECONDS,
            rss_limit=MAX_RSS,
        )
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
