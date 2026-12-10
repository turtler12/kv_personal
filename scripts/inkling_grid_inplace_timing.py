"""Clock original IDs to first target token for an in-place compact correction on one H100 host."""

import argparse
import json
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_grid_feature_pool import feature_pool
from kvt_vllm.inkling_grid_inplace import publish_features
from kvt_vllm.inkling_grid_projection_student import load_student
from kvt_vllm.inkling_grid_reference import compact_ids, distilled_features, vocabulary_entries
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, rank_paths


def read(f):
    return json.loads(f.read_text())


def gate_files(root, label, uid):
    row = read(root / label / "mapping.json")["items"][uid]
    return [
        dict(path=str(rank_paths(root / "small", row["artifact"], r)[0]), sha256=row["rank_receipts"][r]["sha256"])
        for r in range(8)
    ]


def projection_kind(source, choice):
    if source not in {"mini6", "distilled"} or choice not in {"gpu", "cpu-streamed"}:
        raise ValueError("unknown source/projection policy")
    if source == "distilled":
        if choice != "gpu":
            raise ValueError("cpu-streamed projection applies only to actual Mini features")
        return "distilled-vocabulary"
    return choice


def candidate_recipe(weight_index_sha256, source, math, projection, implementation):
    return digest([weight_index_sha256, source, math, projection_kind(source, projection), implementation])


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    projection_policy = projection_kind(a.source, a.projection)
    embedding_source = getattr(a, "embedding_source", "captured")
    if embedding_source == "native-table" and (a.source != "mini6" or a.projection != "cpu-streamed"):
        raise ValueError("native-table embeddings require actual Mini and exact CPU-streamed projection")
    module = Path(__file__).parents[1] / "kvt_vllm"
    feature_files = ["inkling_grid_feature_pool.py", "inkling_grid_memory.py",
                     "inkling_grid_sharded.py" if a.source == "mini6" else "inkling_grid_projection_student.py"]
    feature_implementation = {name: file_digest(module / name) for name in feature_files}
    if embedding_source == "native-table":
        for name in ("inkling_embedding_table.py", "inkling_grid_table_service.py", "inkling_capture_only_arena.py"):
            feature_implementation[name] = file_digest(module / name)
    config = read(a.config)
    small = Client(a.small_port)
    assert (
        small.metadata["scope"] == "single-request-compact-global-patch-v1"
        and not small.metadata["settings"]["enable_prefix_caching"]
    )
    true_source = a.source == "mini6"
    mini = Client(a.mini_port) if true_source else None
    if true_source:
        import os

        from kvt_vllm.inkling_grid_reference import load_weights

        os.environ["INKLING_DONOR_VISITS"] = "6"
        weights, _ = load_weights(Path(config["true_weights"]))
        projection = weights["projection"].to("cuda:0") if a.projection == "gpu" else weights["projection"]
        assert not mini.metadata["settings"]["enable_prefix_caching"]
    student = load_student(Path(config["student"]))
    obj = torch.load(config["vocabulary"], weights_only=True, mmap=True, map_location="cpu")
    assert obj["capture"]["identity"]["model_revision"] == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    table = None if true_source else vocabulary_entries(obj["table"], student)
    native_table = None
    if embedding_source == "native-table":
        from kvt_vllm.inkling_embedding_table import NormalizedEmbeddingTable
        native_table = NormalizedEmbeddingTable(obj["table"], obj["capture"])
        feature_implementation["normalized_vocabulary_sha256"] = file_digest(Path(config["vocabulary"]))
    p = read(a.plan)
    check_plan(p)
    a.output.mkdir(parents=True, exist_ok=False)
    weight_sha = file_digest(Path(config["true_weights" if true_source else "distilled_weights"]) / "index.json")
    assert read(Path(config["distilled_weights"]) / "index.json")["source_student_index_sha256"] == file_digest(
        Path(config["student"]) / "index.json"
    )
    setup = dict(
        small=small.metadata,
        student_sha=file_digest(Path(config["student"]) / "index.json"),
        weight_index_sha256=weight_sha,
        plan=p["plan_sha256"],
        feature_producer=f"actual Mini6 capture and {projection_policy} projection"
        if true_source
        else "Mini vocabulary projection student",
        mini=mini.metadata if mini else None,
        timing="request preparation through first token, same request owns every Small cache page",
        cpu_threads=a.threads,
        client_code_sha256=file_digest(Path(__file__)),
        projection=projection_policy,
        embedding_source=embedding_source,
        vocabulary_capture=obj["capture"] if native_table is not None else None,
        projection_rows=512 if true_source else None,
        feature_implementation_sha256=feature_implementation,
    )
    atomic_write(a.output / "deployment.json", setup)
    rows = []
    with ThreadPoolExecutor(1) as pool:
        for j in p["items"]:
            ids = j["boundary"]["input_ids"]
            n = j["prefix_length"]
            h = j["boundary"]["native_head_tokens"]
            for mode in a.arms:
                nonce = uuid.uuid4().hex
                gate = None
                if a.gate:
                    producer = "true" if true_source else "distilled"
                    root = Path(config["native_reference" if mode == "identity" else producer + "_reference"])
                    label = config["native_label" if mode == "identity" else producer + "_label"]
                    gate = gate_files(root, label, j["uid"])
                began = time.perf_counter()
                short, pos = compact_ids(ids, n, h)
                m = len(pos)
                folder = a.directory / "small" / nonce
                folder.mkdir(parents=True)
                req = dict(
                    nonce=nonce,
                    math=mode,
                    head=h,
                    prefix=m,
                    prefix_sha256=digest(short[:m]),
                    source_prefix_sha256=digest(ids[:n]),
                    weight_index_sha256=weight_sha,
                    gate=gate,
                )
                token = []

                def first(tokens, token=token):
                    token.append((time.perf_counter(), tokens))

                future = pool.submit(small.generate, dict(nonce=nonce, input_ids=short, inplace=req), first)
                producer = time.perf_counter()
                feature_audit = None
                if mode != "identity":
                    if true_source:
                        from kvt_vllm.inkling_capture_only_arena import create
                        from kvt_vllm.inkling_grid_sharded import project_source, project_source_cpu_streamed

                        art = "source-" + nonce
                        bound_embeddings = native_table.bind(ids[:n], expected_identity=mini.metadata["identity"]) if native_table else None
                        src = create(a.directory / "mini" / art, mini.metadata, ids[:n], embedding_source=embedding_source)
                        try:
                            route = "/grid-mini-table-capture" if native_table else "/grid-mini-capture"
                            proof = mini.call(route, dict(nonce=nonce, input_ids=ids[:n], artifact=art))
                            assert len(proof["grid_feature_trace"]) == 8 and all(
                                t["prefix_tokens"] == n and t["reference"] is False for t in proof["grid_feature_trace"]
                            )
                            z = (project_source(src, projection) if a.projection == "gpu"
                                 else project_source_cpu_streamed(src, projection, embedding_features=bound_embeddings))
                        finally:
                            src.close()
                            shutil.rmtree(src.directory)
                    else:
                        z = distilled_features(table, ids[:n], student)
                    phi = feature_pool(z, pos, h)
                    publish_features(folder, req, phi)
                    if a.gate:
                        projected_file, pooled_file = a.output / f"{nonce}.projected.pt", a.output / f"{nonce}.features.pt"
                        atomic_write(projected_file, z, tensor=True)
                        atomic_write(pooled_file, phi, tensor=True)
                        feature_audit = dict(projected_file=projected_file.name, projected_sha256=file_digest(projected_file),
                                             features_file=pooled_file.name, features_sha256=file_digest(pooled_file),
                                             original_prefix_sha256=req["source_prefix_sha256"],
                                             projection=projection_policy)
                ready = time.perf_counter()
                out = future.result(timeout=240)
                assert len(token) == 1 and out["first_token"] == token[0][1]
                assert out["actual_input_ids_sha256"] == digest(short) and out["prefix_sha256"] == req["prefix_sha256"]
                counts = [r["audit"] for r in out["ranks"]] if a.gate else None
                if counts is not None:
                    assert sum(r["compared"] for r in counts) == 2304
                row = dict(
                    uid=j["uid"],
                    original_tokens=len(ids),
                    source_original_prefix=n,
                    small_native_prefix=m,
                    native_suffix=len(ids) - n,
                    original_input_ids_sha256=digest(ids),
                    recipe=candidate_recipe(setup["weight_index_sha256"], a.source, mode, a.projection,
                                            digest(feature_implementation)),
                    arm=mode,
                    source=a.source,
                    projection=projection_policy,
                    embedding_source=embedding_source,
                    source_trace=proof if true_source and mode != "identity" else None,
                    feature_audit=feature_audit,
                    ttft_ms=(token[0][0] - began) * 1000,
                    producer_ms=(ready - producer) * 1000,
                    token=out["first_token"],
                    audit_only=bool(a.gate),
                    proof=out,
                )
                rows.append(row)
                atomic_write(a.output / "summary.json", dict(complete=False, rows=rows, plan=p["plan_sha256"]))
                print(
                    mode,
                    j["uid"],
                    round(row["ttft_ms"], 2),
                    sum(r["equal"] for r in counts) if counts else None,
                    flush=True,
                )
                shutil.rmtree(folder)
    atomic_write(a.output / "summary.json", dict(complete=True, rows=rows, plan=p["plan_sha256"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "output", "plan", "directory"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--small-port", type=int, default=19740)
    p.add_argument("--mini-port", type=int, default=19741)
    p.add_argument("--source", choices=("distilled", "mini6"), default="distilled")
    p.add_argument("--projection", choices=("gpu", "cpu-streamed"), default="gpu")
    p.add_argument("--embedding-source", choices=("captured", "native-table"), default="captured")
    p.add_argument("--gate", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("identity", "cpu", "gpu"), default=["identity", "cpu", "gpu"])
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
