"""Compare the disk evaluator's real BF16 maps to exported live receiver states.

This is a numerical equivalence audit, never a latency measurement. It uses the
same GPU GEMM dtype and row chunk as the live export. A single unequal state
fails the gate while retaining per-state error diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_map import _tensor_digest, translate
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_ridge_apply import ResidentRidge, _check_index, _load_map


def tensor_bytes_sha(value):
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def compare(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("receiver tensor geometry or precision differs")
    actual, expected = actual.cpu(), expected.cpu()
    delta = actual.float() - expected.float()
    return dict(
        shape=list(actual.shape),
        dtype=str(actual.dtype),
        elements=actual.numel(),
        exact=torch.equal(actual, expected),
        differing_elements=int((actual != expected).sum()),
        max_abs_error=float(delta.abs().max()) if delta.numel() else 0.0,
        squared_error=float(delta.square().double().sum()),
        expected_squared_norm=float(expected.float().square().double().sum()),
        actual_sha256=tensor_bytes_sha(actual),
        expected_sha256=tensor_bytes_sha(expected),
    )


class StreamingBF16Ridge(ResidentRidge):
    """Same verified matrix bytes/GEMM, bounded residency for an audit GPU."""

    def __init__(self, directory, provenance, *, device, dtype):
        self.device = torch.device(device)
        self.index = _check_index(directory, provenance)
        self.closed = False
        self.load_wall_seconds = 0.0
        self.directory, self.dtype = directory, dtype
        self._entries = self.entries()

    def entries(self):
        for key, ref in self.index["maps"].items():
            value = _load_map(self.directory, self.index, key, ref)
            yield key, ref, value["metadata"], value["W"].to(self.device, dtype=self.dtype)

    def close(self):
        self._entries.close()
        self.closed = True


@torch.inference_mode()
def run(export, checkpoint, output, device, stream_weights=False):
    manifest = read(export / "manifest.json")
    index = read(checkpoint / "index.json")
    if sha(checkpoint / "index.json") != manifest["checkpoint_index_sha256"]:
        raise ValueError("export and disk evaluator checkpoints differ")
    if manifest["weight_dtype"] != "torch.bfloat16" or manifest["actual_capture_depth"] != 48:
        raise ValueError("expected full-donor reference capture and BF16 map")
    if torch.device(device).type != "cuda":
        raise ValueError("production-equivalence audit requires GPU BF16 GEMM")
    envelopes = {
        role: [
            torch.load(export / f"{role}-{r}.pt", map_location="cpu", weights_only=True, mmap=True) for r in range(8)
        ]
        for role in ["source", "head", "target"]
    }
    ids, n, h = manifest["input_ids"], manifest["prefix_length"], manifest["native_head_tokens"]
    embedding = torch.load(export / "embeddings.pt", map_location="cpu", weights_only=True, mmap=True)
    bundle = dict(
        identity=envelopes["source"][0]["identity"],
        embeddings=embedding,
        info=dict(token_hash=digest(ids[:n]), stride=1, shape=list(embedding.shape), sha256=_tensor_digest(embedding)),
    )
    provenance = index["run"]["provenance"]
    factory = StreamingBF16Ridge if stream_weights else ResidentRidge
    with factory(checkpoint, provenance, device=device, dtype=torch.bfloat16) as ridge:
        result, receipt = translate(
            ridge,
            envelopes["source"],
            provenance=provenance,
            source_input_ids=ids[:n],
            target_input_ids=ids[:n],
            embedding_bundle=bundle,
            target_identity=envelopes["target"][0]["identity"],
            target_signature=envelopes["target"][0]["snapshot"]["signature"],
            head_input_ids=ids[:h],
            heads=envelopes["head"],
            batch_rows=manifest["batch_rows"],
            device=device,
        )
    rows = []
    for rank, (actual, expected) in enumerate(zip(result, envelopes["target"], strict=True)):
        for key in ["identity", "prefix_sha256"]:
            if actual[key] != expected[key]:
                raise ValueError("receiver identity/prefix differs")
        for visit in range(48):
            a, b = actual["snapshot"]["states"][visit], expected["snapshot"]["states"][visit]
            if (a["kv_start"], a["conv_start"]) != (b["kv_start"], b["conv_start"]):
                raise ValueError("receiver original positions differ")
            for state in STATES:
                rows.append(
                    dict(rank=rank, visit=visit, state=state, **compare(a["groups"][state], b["groups"][state]))
                )
    audit = dict(
        complete=True,
        all_equal=all(r["exact"] for r in rows),
        scope="exported-live-target-versus-official-disk-mapper",
        latency_claim=False,
        decode_equivalence_claim=False,
        uid=manifest["uid"],
        manifest_sha256=sha(export / "manifest.json"),
        checkpoint_index_sha256=sha(checkpoint / "index.json"),
        mapper_digest=digest(index),
        original_input_ids_sha256=digest(ids),
        source_capture_visits=48,
        audit_streams_weight_io=stream_weights,
        fitted_source_visits=manifest["trained_depth"],
        map_batch_rows=manifest["batch_rows"],
        weight_dtype="torch.bfloat16",
        runner_sha256=sha(Path(__file__)),
        map_source_sha256=sha(Path(__file__).parents[1] / "kvt_vllm/inkling_map.py"),
        translation=receipt,
        states=rows,
    )
    save(output, audit)
    if not audit["all_equal"]:
        raise ValueError("disk/live mapped state differs; diagnostics saved, equivalence not established")
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["export", "checkpoint", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--stream-weights", action="store_true")
    a = p.parse_args()
    result = run(a.export, a.checkpoint, a.output, a.device, a.stream_weights)
    print(json.dumps(dict(all_equal=result["all_equal"], checked_states=len(result["states"]))))


if __name__ == "__main__":
    main()
