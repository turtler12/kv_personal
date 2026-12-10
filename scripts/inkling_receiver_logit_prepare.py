"""Freeze all160 training/calibration compact K/V corrections and exact terminal histories."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_grid_readout_fit import prepare
from scripts.inkling_hybrid_anchor_fit import split_docs

FORMAT = "inkling-fixed-compact-logit-calibration-v1"


def terminals(ids, row, prefix):
    answer = row["continuation_positions"]
    q_end = answer[0] if answer else len(ids)
    assert prefix < q_end <= len(ids)
    result = [dict(kind="question", length=q_end, next_gold_id=ids[q_end] if q_end < len(ids) else None)]
    if len(answer) >= 2:
        stop = answer[min(len(answer) - 1, max(1, len(answer) // 2))]
        assert q_end < stop < len(ids)
        result.append(dict(kind="teacher_forced_answer", length=stop, next_gold_id=ids[stop]))
    return result


def combine(native, delta, gains, head):
    assert native.shape == delta.shape and native.ndim == 3 and native.shape[1:] == (16, 1024)
    assert gains.shape == (8, 2) and torch.isfinite(gains).all() and (gains >= 0).all() and (gains <= 2).all()
    result = native.clone()
    result[head:] = (native[head:].float() + delta[head:] * gains.flatten()[None, :, None]).bfloat16()
    return result


def corrections(phi, weight, head):
    # Match both the frozen row slice and per-cell GEMM shape. Including head rows
    # in GEMM can change FP32 reduction rounding at later BF16 ties.
    delta = torch.zeros(64, phi.shape[1], 2, 128, dtype=torch.float32)
    for cell in range(64):
        for kv, name in enumerate(("key", "value")):
            delta[cell, head:, kv] = phi[cell, head:] @ weight[name][cell].float()
    return delta.reshape(8, 8, phi.shape[1], 2, 128).permute(2, 0, 3, 1, 4).reshape(phi.shape[1], 16, 1024)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"] and len(manifest["docs"]) == 160
    fit, cal = split_docs(manifest["docs"])
    assert (len(fit), len(cal)) == (128, 32)
    sidecar = json.loads(a.sidecar.read_text())
    side = {r["uid"]: r for r in sidecar["rows"]}
    index = json.loads((a.weights / "index.json").read_text())
    assert index["complete"] and file_digest(a.weights / "weights.pt") == index["weights_sha256"]
    weight = torch.load(a.weights / "weights.pt", weights_only=True, map_location="cpu", mmap=True)
    assert weight["key"].dtype == weight["value"].dtype and weight["key"].dtype in (
        torch.bfloat16,
        torch.float32,
    ), "unexpected frozen storage dtype"
    storage_dtype = str(weight["key"].dtype)
    # The frozen serving helper promotes stored weights to FP32 before GEMM.
    weight = dict(weight, key=weight["key"].float(), value=weight["value"].float())
    a.output.mkdir(parents=True, exist_ok=False)
    contract = dict(
        format=FORMAT,
        data_manifest_sha256=file_digest(a.data / "manifest.json"),
        sidecar_sha256=file_digest(a.sidecar),
        checkpoint_index_sha256=file_digest(a.weights / "index.json"),
        checkpoint_weights_sha256=index["weights_sha256"],
        checkpoint_source=str(a.weights),
        source_sha256=file_digest(Path(__file__)),
        selector=False,
        fixed_membership="head + last8 of64",
        fit_ids=[d["id"] for d in fit],
        calibration_ids=[d["id"] for d in cal],
        arithmetic="FP32 correction matmul/add, final BF16; head unchanged",
        checkpoint_storage_dtype=storage_dtype,
        serving_parameters=16,
        parameterization="one fixed gain per global bank and K/V",
        objective="native top128+other partition KL; not full vocabulary KL",
    )
    records = []
    checked = set()
    for doc in manifest["docs"]:
        dense, pos, _, phi, source = prepare(a.data, doc, weight["projection"], checked)
        ids = dense["token_ids"].tolist()
        n = dense["prefix_length"]
        h = dense["head_length"]
        assert side[doc["id"]]["input_ids_sha256"] == digest(ids)
        delta = corrections(phi, weight, h)
        native = source.reshape(8, 8, len(pos), 2, 128).permute(2, 0, 3, 1, 4).reshape(len(pos), 16, 1024).bfloat16()
        ungated = combine(native, delta, torch.ones(8, 2), h)
        for cell in range(64):
            bank, rank = divmod(cell, 8)
            want = apply_weights(phi[cell, :, :128], source[cell], h, weight["key"][cell], weight["value"][cell])
            assert torch.equal(want, ungated[:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128]), (
                "frozen arithmetic differs"
            )
        obj = dict(
            uid=doc["id"],
            original_ids=ids,
            original_ids_sha256=digest(ids),
            prefix_length=n,
            compact_positions=pos,
            compact_ids=[ids[i] for i in pos.tolist()],
            head_length=h,
            native=native,
            correction=delta,
            split=doc["split"],
            family=doc["family"],
            terminals=terminals(ids, side[doc["id"]], n),
        )
        path = a.output / (digest(doc["id"]) + ".pt")
        atomic_write(path, obj, tensor=True)
        records.append(
            dict(
                uid=doc["id"],
                split=doc["split"],
                family=doc["family"],
                file=path.name,
                sha256=file_digest(path),
                original_ids_sha256=digest(ids),
                terminals=obj["terminals"],
                compact_ids_sha256=digest(obj["compact_ids"]),
                original_prefix_tokens=n,
                compact_prefix_tokens=len(pos),
            )
        )
        atomic_write(a.output / "manifest.json", dict(contract=contract, records=records, complete=False))
        print(len(records), doc["id"], flush=True)
    atomic_write(a.output / "manifest.json", dict(contract=contract, records=records, complete=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "sidecar", "weights", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    run(p.parse_args())
