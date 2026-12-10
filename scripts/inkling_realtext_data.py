"""Strict readers for the frozen real-text capture corpus, including retry receipts."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import file_digest


def split_docs(docs):
    assert len(docs) == 27 and len({d["id"] for d in docs}) == 27
    assert all(d["id"].startswith("inkling-realtext-v3/") for d in docs)
    fit = [d for d in docs if d["split"] == "fit"]
    cal = [d for d in docs if d["split"] == "calibration"]
    assert len(fit) == 21 and len(cal) == 6
    for key in ("source_prompt_sha256", "context_sha256", "text_sha256", "input_ids_sha256"):
        assert {d[key] for d in fit}.isdisjoint({d[key] for d in cal}), key
    return fit, cal


def load_doc(args, doc, rank, *, verify=True):
    receipt = args.data / doc["receipts"]["file"]
    if verify:
        assert file_digest(receipt) == doc["receipts"]["sha256"]
    row = json.loads(receipt.read_text())
    assert row["uid"] == doc["id"] and row["split"] == doc["split"]
    full = args.data / doc["dense"]["file"]
    queries = row["queries"]
    assert queries["original_uid"] == doc["id"]
    assert {r["rank"] for r in queries["ranks"]} == set(range(8))
    ref = next(r for r in queries["ranks"] if r["rank"] == rank)
    query = args.queries / Path(queries["directory"]).name / ref["file"]
    if verify:
        assert file_digest(full) == doc["dense"]["sha256"]
        assert file_digest(query) == ref["sha256"]
    kv = torch.load(full, weights_only=True, map_location="cpu", mmap=True)
    q = torch.load(query, weights_only=True, map_location="cpu", mmap=True)
    assert kv["uid"] == doc["id"] and q["uid"] == queries["uid"]
    assert q["uid"].startswith(doc["id"] + "/capture/")
    assert kv["prompt_sha256"] == queries["prompt_sha256"] == doc["input_ids_sha256"] == q["input_ids_sha256"]
    assert q["rank"] == rank and q["purpose"] == "train" and q["all_query_heads"]
    assert set(q["visits"]) == set(range(5, 48, 6))
    assert kv["x"].shape == (kv["prefix_length"], 8704)
    assert kv["y"].shape == (len(kv["token_ids"]), 16, 1024)
    return kv, q
