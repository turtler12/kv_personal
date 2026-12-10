"""Freeze then collect training-only native answer-content decisions on32fit/16cal."""

import argparse
import collections
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_content_logit import GENERATION_TOKENS, ORDINALS, QUOTAS, content_terminals, select_rows
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest

FORMAT = "inkling-native-content-logit-reference-v3b"


def read(path):
    return json.loads(path.read_text())


def prepare(a):
    base = read(a.prepared / "manifest.json")
    assert base["complete"] and len(base["records"]) == 160
    selected = select_rows(base["records"])
    config = read(a.tokenizer / "tokenizer_config.json")
    tokens = config["added_tokens_decoder"]
    expected = {
        200001: "<|message_model|>",
        200004: "<|content_text|>",
        200008: "<|content_thinking|>",
        200010: "<|end_message|>",
    }
    assert all(tokens[str(key)]["content"] == value for key, value in expected.items())
    special_ids = sorted(int(key) for key, value in tokens.items() if value["special"])
    plan = dict(
        format=FORMAT,
        prepared_manifest_sha256=file_digest(a.prepared / "manifest.json"),
        source_sha256=file_digest(Path(__file__)),
        quotas=QUOTAS,
        fixed_ordinals=list(ORDINALS),
        native_generation=dict(max_tokens=GENERATION_TOKENS, temperature=0.0, seed=42, detokenize=False),
        selection="per split/family UID-SHA256 order; no output or loss filtering",
        missing_policy="report missing content ordinals; never replace docs or extend output budget",
        tokenizer_json_sha256=file_digest(a.tokenizer / "tokenizer.json"),
        tokenizer_config_sha256=file_digest(a.tokenizer / "tokenizer_config.json"),
        special_ids=special_ids,
        source_models_unchanged=True,
        official_benchmark_examples_used=False,
        items=[],
    )
    for row in selected:
        path = a.prepared / row["file"]
        assert file_digest(path) == row["sha256"]
        obj = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        terminal = next(t for t in obj["terminals"] if t["kind"] == "question")
        ids = obj["original_ids"][: terminal["length"]]
        assert ids[-1] == 200010 and obj["prefix_length"] < len(ids) and len(ids) + GENERATION_TOKENS <= 16385
        plan["items"].append(
            dict(
                uid=row["uid"],
                split=row["split"],
                family=row["family"],
                original_record=row,
                input_ids=ids,
                input_ids_sha256=digest(ids),
                prefix_length=obj["prefix_length"],
                boundary_tail_ids=ids[-16:],
            )
        )
    plan["plan_sha256"] = digest(plan)
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_write(a.output / "plan.json", plan)
    print(json.dumps(dict(prepared=True, n=len(plan["items"]), plan_sha256=plan["plan_sha256"])))


def collect(a):
    assert a.deadline_utc and a.port
    plan = read(a.output / "plan.json")
    assert plan["format"] == FORMAT and plan["plan_sha256"] == digest(
        {k: v for k, v in plan.items() if k != "plan_sha256"}
    )
    assert file_digest(a.tokenizer / "tokenizer.json") == plan["tokenizer_json_sha256"]
    tokenizer = Tokenizer.from_file(str(a.tokenizer / "tokenizer.json"))
    service = Client(a.port)
    assert service.metadata["role"] == "small"
    atomic_write(a.output / "deployment.json", service.metadata)
    folder = a.output / "receipts"
    folder.mkdir(exist_ok=True)
    records = []
    for item in plan["items"]:
        path = folder / (digest(item["uid"]) + ".json")
        assert not path.exists(), "single attempt; preserve any partial run separately"
        assert time.time() < a.deadline_utc - 10, "no new native generation past the coordinated deadline"
        response = service.call(
            "/training-continuation", dict(uid=item["uid"], purpose="train", input_ids=item["input_ids"])
        )
        assert response["input_ids_sha256"] == item["input_ids_sha256"]
        assert response["generation"] == plan["native_generation"] and not response["cache_injection"]
        supervision = content_terminals(
            item["input_ids"], response["generated_ids"], tokenizer, set(plan["special_ids"])
        )
        record = dict(
            uid=item["uid"],
            split=item["split"],
            family=item["family"],
            response=response,
            supervision=supervision,
            native_generated_text=tokenizer.decode(response["generated_ids"], skip_special_tokens=False),
            original_input_ids_sha256=item["input_ids_sha256"],
            plan_sha256=plan["plan_sha256"],
        )
        atomic_write(path, record)
        records.append(
            dict(
                uid=item["uid"],
                file=str(path.relative_to(a.output)),
                sha256=file_digest(path),
                split=item["split"],
                family=item["family"],
                eligible=supervision["eligible"],
                terminal_count=len(supervision["terminals"]),
            )
        )
        atomic_write(
            a.output / "capture-summary.json",
            dict(
                complete=len(records) == len(plan["items"]),
                n=len(records),
                records=records,
                plan_sha256=plan["plan_sha256"],
                counts=dict(collections.Counter(r["split"] for r in records)),
                actual_content_decisions=sum(r["terminal_count"] for r in records),
                training_and_heldout_only=True,
                actual_downstream_quality="pending",
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "collect"))
    for key in ("prepared", "output", "tokenizer"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--port", type=int)
    p.add_argument("--deadline-utc", type=float)
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare(args) if args.mode == "prepare" else collect(args)
