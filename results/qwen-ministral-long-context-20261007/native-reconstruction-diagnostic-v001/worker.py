"""Target-only diagnostic worker; immutable bindings and inherited admission required."""

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import bindings as bound


def load_components(root):
    sys.path.insert(0, str(Path(root) / "src-v007"))
    from chat_protocol import ChatProtocol
    from data import generate_case
    from tokenization import encode_with_offsets
    from transformers import MistralCommonBackend

    tokenizer = MistralCommonBackend.from_pretrained(
        bound.TARGET, local_files_only=True
    )
    return tokenizer, ChatProtocol.build(tokenizer), generate_case, encode_with_offsets


def select_inputs(root, design, tokenizer, protocol, generate_case, encode):
    rows = json.loads((Path(root) / "natural-data-v001/dev.json").read_text())
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise RuntimeError("duplicate frozen natural input IDs")
    result = []
    for specification in design["cases"]:
        if specification["id"].startswith("longbench-v2:dev:"):
            case = by_id[specification["id"]]
        else:
            case = generate_case(
                "dev", 0, 32768, tokenizer, task="lookup", seed=20261016, reserve=160
            )
        if (
            case["id"] != specification["id"]
            or bound.digest(case) != specification["case_hash"]
            or case["budget"] != specification["budget"]
            or case.get("split") != "dev"
        ):
            raise RuntimeError("selected case differs from frozen design")
        prefix_ids, _ = encode(tokenizer, case["prefix"])
        question = "\n\n" + case["suffix"]
        if not case["task"].startswith("longbench"):
            question += "\nGive only the exact answer, with no explanation."
        prefix = protocol.prefix(prefix_ids)
        suffix = protocol.suffix(tokenizer.encode(question, add_special_tokens=False))
        history = specification["forced_history"]
        if (
            not prefix
            or not suffix
            or any(
                type(token) is not int or token < 0
                for token in prefix + suffix + history
            )
        ):
            raise RuntimeError("invalid diagnostic input token stream")
        if len(prefix) + len(suffix) + 64 > case["budget"] or len(history) > 63:
            raise RuntimeError("diagnostic input exceeds frozen budget/history")
        result.append(
            dict(
                id=case["id"],
                case_hash=bound.digest(case),
                budget=case["budget"],
                prefix=prefix,
                suffix=suffix,
                forced_history=history,
                input_sha256=bound.digest(
                    dict(prefix=prefix, suffix=suffix, history=history)
                ),
            )
        )
    if len(result) != 7 or len({row["id"] for row in result}) != 7:
        raise RuntimeError("diagnostic requires exactly seven distinct cases")
    return result


def runtime_model_sha():
    module = importlib.import_module(
        "transformers.models.ministral3.modeling_ministral3"
    )
    return bound.sha_file(module.__file__)


def preflight(root, bundle, output):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU preparation requires CUDA_VISIBLE_DEVICES empty")
    design = bound.verify_static(root, bundle)
    tokenizer, protocol, generate, encode = load_components(root)
    inputs = select_inputs(root, design, tokenizer, protocol, generate, encode)
    if runtime_model_sha() != bound.RUNTIME_MODEL_SHA:
        raise RuntimeError("installed Ministral source differs from reviewed source")
    receipt = dict(
        version=bound.VERSION,
        source_version="src-v007",
        target=bound.TARGET,
        source_files=bound.SOURCE_FILES,
        design_sha256=bound.DESIGN_SHA,
        natural_input_sha256=bound.NATURAL_SHA,
        code_files=bound.exact_files(bundle, bound.CODE_FILES),
        model_files=bound.model_fingerprint(bound.TARGET),
        runtime=bound.runtime_fingerprint(),
        inputs=inputs,
        target_front=list(protocol.front),
        target_back=list(protocol.back),
        runtime_model_source_sha256=runtime_model_sha(),
        cpu_preflight_passed=True,
        weights_loaded=False,
        gpu_work_performed=False,
    )
    bound.write_json(output, receipt, exclusive=True)
    return receipt


def append_event(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def save_vectors(path, vectors, torch):
    if any(
        v.device.type != "cpu" or v.dtype != torch.float32 or v.ndim != 1
        for v in vectors
    ):
        raise RuntimeError("full logits must be one-dimensional CPU float32 vectors")
    with Path(path).open("xb") as stream:
        torch.save(vectors, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return dict(
        path=Path(path).name,
        sha256=bound.sha_file(path),
        positions=len(vectors),
        vocabulary_sizes=[v.numel() for v in vectors],
        dtype="float32",
    )


def frozen_evidence(lm):
    parameters = list(lm.wrapper.parameters())
    row = dict(
        training=lm.wrapper.training,
        trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
        total_parameters=sum(p.numel() for p in parameters),
        devices=sorted({str(p.device) for p in parameters}),
        floating_dtypes=sorted(
            {str(p.dtype) for p in parameters if p.is_floating_point()}
        ),
    )
    if (
        row["training"]
        or row["trainable_parameters"]
        or row["devices"] != ["cuda:1"]
        or row["floating_dtypes"] != ["torch.bfloat16"]
    ):
        raise RuntimeError("target model is not frozen BF16 evaluation-only on cuda:1")
    return row


def verify_inherited_locks(admission, root):
    import fcntl
    import stat

    expected = [
        str(Path(root) / "campaign-supervisor.lock"),
        str(Path(root) / "source64-resource.lock"),
        "/tmp/onetriangle-gpu-0.lock",
        "/tmp/onetriangle-gpu-1.lock",
    ]
    descriptors = admission.get("lock_fds", [])
    if (
        admission.get("locks") != expected
        or len(descriptors) != 4
        or len(set(descriptors)) != 4
    ):
        raise RuntimeError("four inherited lock descriptors are required")
    for fd, path in zip(descriptors, expected, strict=True):
        if type(fd) is not int:
            raise RuntimeError("invalid inherited lock descriptor")
        opened, named = os.fstat(fd), os.stat(path, follow_symlinks=False)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
            named.st_dev,
            named.st_ino,
        ):
            raise RuntimeError("inherited lock descriptor does not match admitted lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def run(root, bundle, bindings_path, bindings_sha, output, admission_path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    status = dict(
        stage="verifying",
        pid=os.getpid(),
        diagnostic_only=True,
        scientific_success=False,
    )
    bound.write_json(output / "status.json", status)
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
            raise RuntimeError("diagnostic requires the exact admitted visible GPUs")
        admission = json.loads(Path(admission_path).read_text())
        if (
            admission.get("stage") not in ("admitted", "supervisor-started")
            or admission.get("bindings_sha256") != bindings_sha
            or admission.get("attempt") != output.parent.name
            or admission.get("gpu_admission", {}).get("compute_processes") != []
        ):
            raise RuntimeError("worker lacks a matching successful admission receipt")
        verify_inherited_locks(admission, root)
        receipt = bound.verify_bindings(root, bundle, bindings_path, bindings_sha)
        design = json.loads((Path(bundle) / "design.json").read_text())
        tokenizer, protocol, generate, encode = load_components(root)
        inputs = select_inputs(root, design, tokenizer, protocol, generate, encode)
        if (
            inputs != receipt["inputs"]
            or runtime_model_sha() != bound.RUNTIME_MODEL_SHA
        ):
            raise RuntimeError("CPU-pinned token inputs/runtime source changed")
        import torch
        from transformers import AutoModelForImageTextToText
        from modeling import FrozenLM
        import diagnostic

        if torch.cuda.device_count() != 2:
            raise RuntimeError("expected exactly two admitted visible GPUs")
        torch.manual_seed(20261016)
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("high")
        model = AutoModelForImageTextToText.from_pretrained(
            bound.TARGET,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:1"},
            attn_implementation="sdpa",
        )
        lm = FrozenLM(model)
        frozen = frozen_evidence(lm)
        bound.write_json(
            output / "manifest.json",
            dict(
                bindings_sha256=bindings_sha,
                frozen=frozen,
                seed=20261016,
                target_only=True,
                source_model_loaded=False,
                model_config=model.config.to_dict(),
                input_streams=inputs,
                target_front=list(protocol.front),
                target_back=list(protocol.back),
                environment={
                    k: os.environ.get(k)
                    for k in (
                        "CUDA_VISIBLE_DEVICES",
                        "HF_HUB_OFFLINE",
                        "TRANSFORMERS_OFFLINE",
                    )
                },
                runtime_model_source_sha256=runtime_model_sha(),
                runtime=receipt["runtime"],
            ),
        )
        original_forward, original_capture = lm.forward, lm.capture
        current = {}

        def forward(ids, cache=None, **kwargs):
            append_event(
                output / "forward-events.jsonl",
                dict(
                    current,
                    kind="forward",
                    length=len(ids),
                    use_cache=True,
                    past_length=0 if cache is None else int(cache.get_seq_length()),
                ),
            )
            return original_forward(ids, cache, **kwargs)

        def capture(ids):
            append_event(
                output / "forward-events.jsonl",
                dict(current, kind="capture", length=len(ids), use_cache=False),
            )
            return original_capture(ids)

        lm.forward, lm.capture = forward, capture
        completed = []
        original_trajectory = diagnostic.forced_trajectory
        for case_index, item in enumerate(inputs):
            for repeat in range(2):
                current.update(case_id=item["id"], case_index=case_index, repeat=repeat)
                case_dir = output / f"case-{case_index:02d}-repeat-{repeat}"
                case_dir.mkdir(exist_ok=False)
                status.update(stage="running", **current)
                bound.write_json(output / "status.json", status)
                torch.cuda.reset_peak_memory_stats(1)
                saved = {}

                def trajectory(*args, **kwargs):
                    label = "ABCD"[len(saved)]
                    vectors = original_trajectory(*args, **kwargs)
                    saved[label] = save_vectors(
                        case_dir / f"{label}-logits.pt", vectors, torch
                    )
                    bound.write_json(case_dir / "vector-receipts.json", saved)
                    return vectors

                diagnostic.forced_trajectory = trajectory
                started = time.monotonic()
                try:
                    metrics, vectors = diagnostic.run_comparison(
                        lm, item["prefix"], item["suffix"], item["forced_history"]
                    )
                finally:
                    diagnostic.forced_trajectory = original_trajectory
                torch.cuda.synchronize(1)
                if set(saved) != set("ABCD") or any(
                    len(v) != len(item["forced_history"]) + 1 for v in vectors.values()
                ):
                    raise RuntimeError(
                        "diagnostic did not retain every leg/history vector"
                    )
                metrics.update(
                    **current,
                    input_sha256=item["input_sha256"],
                    vectors=saved,
                    elapsed_seconds=time.monotonic() - started,
                    frozen_after=frozen_evidence(lm),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(1),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(1),
                )
                if repeat == 1:
                    earlier = output / f"case-{case_index:02d}-repeat-0"
                    prior_metrics = json.loads((earlier / "metrics.json").read_text())
                    metrics["repeat_cache_metrics_equal"] = metrics.get(
                        "cache_comparisons"
                    ) == prior_metrics.get("cache_comparisons")
                    metrics["repeat_forward_lengths_equal"] = metrics.get(
                        "forward_lengths"
                    ) == prior_metrics.get("forward_lengths")
                    metrics["repeat_comparisons"] = {
                        label: [
                            dict(position=i, **diagnostic.tensor_difference(a, b))
                            for i, (a, b) in enumerate(
                                zip(
                                    torch.load(
                                        earlier / f"{label}-logits.pt",
                                        map_location="cpu",
                                        weights_only=True,
                                    ),
                                    vectors[label],
                                    strict=True,
                                )
                            )
                        ]
                        for label in "ABCD"
                    }
                bound.write_json(case_dir / "metrics.json", metrics)
                completed.append(
                    dict(
                        case_index=case_index,
                        repeat=repeat,
                        metrics_sha256=bound.sha_file(case_dir / "metrics.json"),
                    )
                )
                bound.write_json(output / "completed-comparisons.json", completed)
                del metrics, vectors
                gc.collect()
        status.update(
            stage="complete",
            completed_comparisons=len(completed),
            completed_legs=len(completed) * 4,
            frozen_after=frozen_evidence(lm),
        )
    except BaseException:
        status.update(stage="failed", error=traceback.format_exc())
        raise
    finally:
        status["finished_at"] = time.time()
        bound.write_json(output / "status.json", status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "run"))
    parser.add_argument("--root", type=Path, default=Path(bound.ROOT))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--bindings-sha256")
    parser.add_argument("--admission", type=Path)
    args = parser.parse_args(argv)
    bundle = Path(__file__).resolve().parent
    if args.phase == "preflight":
        if args.bindings or args.bindings_sha256 or args.admission:
            parser.error("preflight does not accept run receipts")
        preflight(args.root, bundle, args.output)
    else:
        if not all((args.bindings, args.bindings_sha256, args.admission)):
            parser.error("run requires exact bindings and admission receipt")
        run(
            args.root,
            bundle,
            args.bindings,
            args.bindings_sha256,
            args.output,
            args.admission,
        )


if __name__ == "__main__":
    main()
