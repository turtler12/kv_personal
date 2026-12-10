"""Strict CPU audit of saved fixed-block timing targets and all-rank identities."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import file_digest, rank_paths


def read(path):
    return json.loads(path.read_text())


def converged(block):
    ranks = block["rank_receipts"]
    if [r["rank"] for r in ranks] != list(range(8)):
        raise ValueError("native block rank coverage differs")
    for key in ("generation", "request_id", "prefix_length", "prefix_sha256"):
        if len({r[key] for r in ranks}) != 1:
            raise ValueError(f"native block ranks disagree on {key}")
    if ranks[0]["prefix_sha256"] != block["input_ids_sha256"]:
        raise ValueError("native block input hash differs")
    # vLLM public and worker-internal request IDs can differ, so compare the
    # worker IDs to one another, never assume equality with the public output ID.
    return dict(rank_count=8, worker_request_id=ranks[0]["request_id"], generation=ranks[0]["generation"])


def compare(actual, expected):
    for key in ("identity", "prefix_sha256"):
        if actual[key] != expected[key]:
            raise ValueError("target identity or prompt differs")
    a, b = actual["snapshot"], expected["snapshot"]
    for key in ("rank", "world", "prefix_length", "signature"):
        if a[key] != b[key]:
            raise ValueError("target original-position geometry differs")
    if len(a["states"]) != 48 or len(b["states"]) != 48:
        raise ValueError("target must contain all48 logical visits")
    differences = []
    for visit, (x, y) in enumerate(zip(a["states"], b["states"], strict=True)):
        if (x["kv_start"], x["conv_start"]) != (y["kv_start"], y["conv_start"]):
            raise ValueError("retained absolute positions differ")
        if set(x["groups"]) != set(STATES) or set(y["groups"]) != set(STATES):
            raise ValueError("missing cache state groups")
        for state in STATES:
            left, right = x["groups"][state], y["groups"][state]
            if left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16 or left.shape != right.shape:
                raise ValueError("target state dtype or shape differs")
            bits = left.contiguous().view(torch.int16) != right.contiguous().view(torch.int16)
            if bits.any():
                differences.append(dict(visit=visit, state=state, different_elements=int(bits.sum()),
                                        numerically_equal=bool(torch.equal(left, right))))
    return dict(compared=288, equal=288 - len(differences), differences=differences)


def run(root, reference):
    summary = read(root / "summary.json")
    rows = []
    for row in summary["rows"]:
        if row["mode"] == "native-small":
            continue
        blocks = [converged(b) for b in row["native_block_receipts"]]
        label = "blocks-" + row["mode"]
        maps = [read(r / label / label / "mapping.json") for r in (root, reference)]
        entries = [m["items"][row["uid"]] for m in maps]
        comparisons = []
        for rank in range(8):
            envelopes = []
            for directory, entry in zip((root, reference), entries, strict=True):
                path, _ = rank_paths(directory / "small", entry["artifact"], rank)
                if file_digest(path) != entry["rank_receipts"][rank]["sha256"]:
                    raise ValueError("saved target file checksum differs")
                envelopes.append(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
            comparisons.append(dict(rank=rank, **compare(*envelopes)))
        rows.append(dict(uid=row["uid"], mode=row["mode"], recipe_sha256=row["recipe_sha256"],
                         blocks=blocks, ranks=comparisons, exact=all(r["equal"] == 288 for r in comparisons)))
    return dict(complete=True, source_complete=summary.get("complete", False),
                all_bitwise_equal=summary.get("complete", False) and bool(rows) and all(r["exact"] for r in rows), rows=rows,
                source_summary_sha256=file_digest(root / "summary.json"),
                scope="strict saved-target bytes and TP receipt identities; not generated-answer quality")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.reference)
    args.output.write_text(json.dumps(result, indent=2))
    if not result["all_bitwise_equal"]:
        raise SystemExit("fixed-block targets differ at the bit level")
