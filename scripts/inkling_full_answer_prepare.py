"""Prepare native Small answers, genuine Mini features, and teacher-forced full-vocabulary training rows."""

import argparse
import json
import os
import shutil
import uuid
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import group_indices, token_features
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_ridge_fit import output_lock

# Content hashes from the released config and shard index at each Hub revision.
# Local model paths bypass Hub revision resolution.
MODEL_FILES = {
    "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9": {
        "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
        "model.safetensors.index.json": "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838",
    },
    "885d78bfca61a7e9a498e33cfa7ad35850533b8c": {
        "config.json": "58211cb34baf5e71ef4cc12c2f17466775a0bfb2c23d5abae9ecc3bd44f770fb",
        "model.safetensors.index.json": "380049228e9932948bcb1e45b99834d2153fce4dc85df6d5eeeb74a92cbc0bb4",
    },
}


def verify_model_metadata(path, revision):
    pins = MODEL_FILES[revision]
    for name, expected in pins.items():
        if file_digest(Path(path) / name) != expected:
            raise ValueError(f"local {name} differs from released revision {revision}")


def read_json(path):
    return json.loads(path.read_text())


def select_rows(manifest, path, phase):
    if manifest["format"] != "inkling-full-answer-data-v1" or not manifest["complete"]:
        raise ValueError("expected a frozen full-answer prompt corpus")
    if file_digest(path) != manifest["data_sha256"]:
        raise ValueError("prompt corpus hash changed")
    if phase not in ("canary", "pilot", "full"):
        raise ValueError("unknown phase")
    if not manifest["policy"]["native_document_tail"] == 1024:
        raise ValueError("the native tail length changed")
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if phase != "full" and row["split"] != "heldout" and not row["pilot"]:
                continue
            ids, p, h = row["input_ids"], row["prefix_length"], row["native_head_tokens"]
            pos = positions(p, h)
            if (
                len(pos) <= h
                or row["context_end"] - p != 1024
                or not p < row["context_end"] <= len(ids) <= 31744
                or ids[p:] != row["native_suffix_ids"]
                or pos != row["compact_positions"]
                or [ids[i] for i in pos] != row["compact_prefix_ids"]
                or digest(ids) != row["input_ids_sha256"]
            ):
                raise ValueError(f"invalid deterministic transfer boundary for {row['uid']}")
            rows.append(row)
    counts = Counter(row["split"] for row in rows)
    expected = dict(
        heldout=manifest["split"]["heldout"], train=manifest["split"]["train" if phase == "full" else "pilot"]
    )
    if len(rows) != len({r["uid"] for r in rows}) or counts != expected:
        raise ValueError("frozen cohort membership differs")
    if phase == "canary":
        # Choose the shortest real rows to measure memory and a gradient before the pilot.
        return [
            min((r for r in rows if r["split"] == split), key=lambda r: (len(r["input_ids"]), r["uid"]))
            for split in ("train", "heldout")
        ]
    return rows


def artifact(root, uid, suffix):
    return root / (digest(uid) + suffix)


def verified(root, row, spec):
    proof = artifact(root, row["uid"], ".json")
    if not proof.is_file():
        return None
    item = read_json(proof)
    if item["spec"] != spec or item["uid"] != row["uid"] or item["input_ids_sha256"] != row["input_ids_sha256"]:
        raise ValueError(f"foreign stage receipt: {proof}")
    path = artifact(root, row["uid"], ".pt")
    if file_digest(path) != item["sha256"]:
        raise ValueError(f"stage tensor differs from receipt: {path}")
    return path


def persist(root, row, spec, value):
    path = artifact(root, row["uid"], ".pt")
    atomic_write(path, value, tensor=True)
    atomic_write(
        artifact(root, row["uid"], ".json"),
        dict(uid=row["uid"], spec=spec, input_ids_sha256=row["input_ids_sha256"], sha256=file_digest(path)),
    )


def teacher_answers(args, manifest, rows, root, spec):
    from vllm import LLM, SamplingParams

    from kvt_vllm.inkling_worker import VERSION

    if version("vllm") != VERSION:
        raise ValueError(f"expected native vLLM {VERSION}")

    pending = [r for r in rows if not verified(root, r, spec)]
    if not pending:
        return
    settings = read_json(args.engine_config) if args.engine_config else {}
    fixed = dict(
        model=str(args.model),
        revision=manifest["models"]["small"]["revision"],
        dtype="bfloat16",
        tensor_parallel_size=8,
        enable_prefix_caching=False,
        language_model_only=True,
        kv_cache_dtype="bfloat16",
        max_model_len=32768,
        max_num_seqs=args.batch,
        max_num_batched_tokens=2048,
        enforce_eager=True,
        enable_chunked_prefill=True,
        generation_config="vllm",
        gpu_memory_utilization=0.9,
        seed=0,
    )
    if any(fixed[k] != v for k, v in settings.items() if k in fixed):
        raise ValueError("engine settings change the frozen teacher policy")
    engine = LLM(**(settings | fixed))
    params = SamplingParams(temperature=0.0, max_tokens=1024, detokenize=True)
    for start in range(0, len(pending), args.batch):
        batch = pending[start : start + args.batch]
        outs = engine.generate(
            [{"prompt_token_ids": row["input_ids"]} for row in batch], sampling_params=params, use_tqdm=False
        )
        for row, output in zip(batch, outs, strict=True):
            if not output.finished or list(output.prompt_token_ids) != row["input_ids"] or len(output.outputs) != 1:
                raise RuntimeError("native Small generation returned a different or incomplete request")
            answer = output.outputs[0]
            ids = list(answer.token_ids)
            if not 0 < len(ids) <= 1024:
                raise RuntimeError("native Small answer outside the frozen supervision budget")
            persist(root, row, spec, dict(answer_ids=ids, text=answer.text, finish_reason=answer.finish_reason))


def mini_features(args, manifest, rows, root, spec):
    from kvt_vllm.inkling_capture_only_arena import create
    from kvt_vllm.inkling_compact_timing import Client
    from kvt_vllm.inkling_cuda_arena import POOL
    from kvt_vllm.inkling_grid_reference import load_weights, project_columns
    from kvt_vllm.inkling_grid_reference_service import implementation_digest

    os.environ["INKLING_DONOR_VISITS"] = "6"
    client = Client(args.mini_port)
    meta = client.metadata
    if (
        meta["role"] != "mini"
        or meta["identity"]["model_revision"] != manifest["models"]["mini"]["revision"]
        or meta["implementation_sha256"] != implementation_digest()
        or meta["directory"] != str(args.directory)
        or meta["settings"]["enable_prefix_caching"]
    ):
        raise ValueError("different Mini checkpoint, service implementation, or cache policy")
    verify_model_metadata(meta["settings"]["model"], manifest["models"]["mini"]["revision"])
    weights, _ = load_weights(args.parent)
    try:
        for row in rows:
            if verified(root, row, spec):
                continue
            p, h = row["prefix_length"], row["native_head_tokens"]
            prefix = row["input_ids"][:p]
            nonce = uuid.uuid4().hex
            directory = args.directory / "mini" / nonce
            arena = create(directory, meta, prefix)
            try:
                reply = client.call("/grid-mini-capture", dict(nonce=nonce, input_ids=prefix, artifact=nonce))
                traces = reply["grid_feature_trace"]
                if len(traces) != 8 or any(t["prefix_tokens"] != p or t["reference"] for t in traces):
                    raise RuntimeError("incomplete real Mini prefix capture")
                for rank in range(8):
                    arena.ready("source", rank)
                arena.ready("embeddings")
                columns = [
                    arena.tensor(f"source/{rank}/5/{state}").flatten(1).cpu()
                    for state in ("cached_k", "cached_v")
                    for rank in range(8)
                ]
                columns.append(arena.tensor("embeddings").flatten(1).cpu())
                z = project_columns(columns, weights["projection"])
                pos = torch.tensor(row["compact_positions"])
                features = token_features(z, pos, group_indices(p, h, pos))
                persist(root, row, spec, dict(features=features, original_prefix_sha256=digest(prefix)))
            finally:
                arena.close()
                shutil.rmtree(directory)
    finally:
        POOL.clear()


def assemble(args, manifest, rows, root, spec, common):
    from kvt_vllm.inkling_full_answer_receiver import load_receiver, prepare_example

    receiver = None
    refs = []
    for row in rows:
        uid = row["uid"]
        answer_path = verified(args.output / "answers", row, common["answers"])
        feature_path = verified(args.output / "features", row, common["features"])
        if not answer_path or not feature_path:
            raise ValueError(f"missing native answer or Mini features for {uid}")
        row_spec = spec | dict(
            answer_sha256=read_json(answer_path.with_suffix(".json"))["sha256"],
            feature_sha256=read_json(feature_path.with_suffix(".json"))["sha256"],
        )
        if not verified(root, row, row_spec):
            if receiver is None:
                receiver = load_receiver(
                    args.model,
                    revision=manifest["models"]["small"]["revision"],
                    device_map=args.device_map,
                    devices=args.receiver_devices,
                    expert_storage=args.expert_storage,
                    prefill_chunk_size=args.prefill_chunk_size,
                )
            answer = torch.load(answer_path, weights_only=True, map_location="cpu")["answer_ids"]
            feature = torch.load(feature_path, weights_only=True, map_location="cpu")
            source = row["input_ids"][: row["prefix_length"]]
            if digest(source) != feature["original_prefix_sha256"]:
                raise ValueError("Mini capture prefix changed")
            native_suffix = row["native_suffix_ids"]
            value = prepare_example(
                receiver,
                uid=uid,
                original_prefix_ids=source,
                compact_prefix_ids=row["compact_prefix_ids"],
                suffix_ids=native_suffix + answer[:-1],
                answer_start=len(native_suffix) - 1,
                answer_ids=answer,
                features=feature["features"],
                head=row["native_head_tokens"],
            )
            persist(root, row, row_spec, value)
        proof = read_json(artifact(root, uid, ".json"))
        refs.append(
            dict(
                uid=uid,
                split="validation" if row["split"] == "heldout" else "train",
                file=artifact(root, uid, ".pt").name,
                sha256=proof["sha256"],
            )
        )
    atomic_write(
        root / (args.phase + "-manifest.json"),
        dict(
            format="inkling-full-answer-training-v1",
            parent_index_sha256=spec["parent"],
            prompt_corpus_sha256=manifest["data_sha256"],
            rows=refs,
        ),
    )


def stage_specs(args, manifest):
    from kvt_vllm.inkling_worker import VERSION

    root = Path(__file__).resolve().parents[1]
    base = dict(
        corpus=manifest["data_sha256"],
        parent=file_digest(args.parent / "index.json"),
        models=manifest["models"],
        preparer=file_digest(Path(__file__)),
    )
    settings = read_json(args.engine_config) if args.engine_config else {}
    specs = {s: base | dict(stage=s) for s in ("answers", "features", "assemble")}
    specs["answers"].update(
        sampling=dict(temperature=0.0, max_tokens=1024, seed=0), runtime=VERSION, batch=args.batch, engine=settings
    )
    specs["features"].update(
        engine=settings,
        donor_visits=6,
        runtime=VERSION,
        files={
            f: file_digest(root / "kvt_vllm" / f)
            for f in (
                "inkling_grid_reference_service.py",
                "inkling_grid_reference.py",
                "inkling_grid_memory.py",
                "inkling_capture_only_arena.py",
            )
        },
    )
    specs["assemble"].update(
        prefill_chunk_size=args.prefill_chunk_size,
        files={
            f: file_digest(root / f)
            for f in (
                "kvt_vllm/inkling_full_answer_receiver.py",
                "kvt_vllm/inkling_full_answer_packed.py",
                "scripts/inkling_state_bridge.py",
            )
        },
    )
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("answers", "features", "assemble"))
    parser.add_argument("--phase", choices=("canary", "pilot", "full"), default="pilot")
    for arg in ("data", "output", "parent"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--mini-port", type=int, default=19992)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--receiver-devices", type=lambda x: x.split(","))
    parser.add_argument("--expert-storage", choices=("cpu", "device"), default="device")
    parser.add_argument("--prefill-chunk-size", type=int, default=256)
    parser.add_argument("--engine-config", type=Path)
    args = parser.parse_args()
    if args.stage == "features" and not args.directory or args.stage != "features" and not args.model:
        parser.error("features requires --directory; answers and assemble require --model")
    manifest = read_json(args.data)
    if args.stage != "features":
        verify_model_metadata(args.model, manifest["models"]["small"]["revision"])
    rows = select_rows(manifest, args.data.parent / manifest["data_file"], args.phase)
    root = args.output / args.stage
    root.mkdir(parents=True, exist_ok=True)
    common = stage_specs(args, manifest)
    with output_lock(root):
        if args.stage == "answers":
            teacher_answers(args, manifest, rows, root, common["answers"])
        elif args.stage == "features":
            mini_features(args, manifest, rows, root, common["features"])
        else:
            assemble(args, manifest, rows, root, common["assemble"], common)


if __name__ == "__main__":
    main()
