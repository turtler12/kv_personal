"""Freeze disjoint development/confirmation panels from the original pinned raw data.

CPU only. Uses canonical prompt rendering and exact pinned token ledgers. No
model calls, answer-dependent filtering, truncation, or benchmark-code execution.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts.inkling_quality import digest, freeze_manifest

SEED = 20261208
N = 64
MAX_PROMPT = 32768


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(rows, quotas, used_docs, used_inputs, seed):
    """Select without replacement by stratum and document, independent of answers."""
    chosen = []
    for stratum, count in quotas.items():
        pool = sorted((r for r in rows if r["meta"]["panel_stratum"] == stratum), key=lambda r: digest([seed, r["id"]]))
        for row in pool:
            fingerprint = digest([row["context"], row["history"], row["question"], row["options"]])
            if row["doc"] in used_docs or fingerprint in used_inputs:
                continue
            chosen.append(row)
            used_docs.add(row["doc"])
            used_inputs.add(fingerprint)
            count -= 1
            if count == 0:
                break
        if count:
            raise ValueError(f"insufficient untouched documents in stratum {stratum}: missing {count}")
    return chosen


def build(source, previous, output):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    from kvt.config.load import build as config_build
    from kvt.config.schema import EvalSpec, GlobalsConfig
    from kvt.evals.benches.core import BenchBase, Record
    from kvt.evals.benches.generation import BcbBench
    from kvt.evals.benches.locomo import LOCOMO_FILE, LocomoBench
    from kvt.evals.benches.reasoning import ZebraBench
    from scripts.inkling_day1_documents import Exclusions
    from scripts.inkling_extra_items import FILES
    from scripts.inkling_pilot_manifest import source_records
    from scripts.inkling_quality_tokens import build as build_ledger
    from scripts.inkling_quality_tokens import partition, validate_ledger

    old = json.loads(previous.read_text())
    train_path = source / "day1-train/documents.jsonl"
    training = list(map(json.loads, train_path.read_text().splitlines()))
    excluded_training = Exclusions(r["prompt"] for r in training)
    prov = copy.deepcopy(old["provenance"])
    for _, name, expected in source_records(prov):
        assert sha(Path(name)) == expected, name
    specs = {k: config_build(EvalSpec, v["spec"]) for k, v in prov["evals"].items()}
    rules = config_build(GlobalsConfig, prov["globals"])
    tokenizer = Tokenizer.from_file(str(source / "tokenizers/mini/tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    template = (source / "tokenizers/mini/chat_template.jinja").read_text()
    pools = {k: [] for k in specs}
    renderer = BenchBase(name="frozen-public-source")

    def add(name, record, stratum):
        item = asdict(renderer._render(specs[name].prompt, record))
        item["meta"] = {k: str(v) for k, v in item["meta"].items()}
        item["meta"]["panel_stratum"] = str(stratum)
        pools[name].append(item)

    for r in pq.read_table(source / "sources/arc-challenge.parquet").to_pylist():
        choices = r["choices"]
        label = list(choices["label"]).index(r["answerKey"])
        add(
            "arc_chat@off",
            Record(
                id=r["id"],
                doc="arc:" + r["id"],
                fields={"text": r["question"]},
                options=tuple(choices["text"]),
                gold=label,
            ),
            "ABCD"[label] if label < 4 else "other",
        )
    for r in map(json.loads, (source / "sources/math500.jsonl").read_text().splitlines()):
        add(
            "math500@off",
            Record(
                id=r["unique_id"],
                doc="math:" + r["unique_id"],
                fields={"problem": r["problem"]},
                gold=r["answer"],
                meta={"subject": r["subject"], "level": str(r["level"])},
            ),
            str(r["level"]),
        )
    for article in map(json.loads, (source / "sources/quality.dev.jsonl").read_text().splitlines()):
        for q in article["questions"]:
            add(
                "quality_chat@off",
                Record(
                    id=q["question_unique_id"],
                    doc="quality:" + article["article_id"],
                    fields={"article": article["article"], "question": q["question"]},
                    options=tuple(q["options"]),
                    gold=int(q["gold_label"]) - 1,
                    meta={"article_id": article["article_id"], "difficult": str(q["difficult"])},
                ),
                str(q["difficult"]),
            )
    for r in json.loads((source / "sources/longbench2.json").read_text()):
        # A conservative character prefilter only saves tokenization work; the exact
        # eligibility and strata below always use the complete canonical prompt.
        if len(r["context"]) > 180000:
            continue
        add(
            "longbench2_chat@off",
            Record(
                id=r["_id"],
                doc="longbench2:" + hashlib.sha256(r["context"].encode()).hexdigest(),
                fields={"document": r["context"], "question": r["question"]},
                options=tuple(r["choice_" + c] for c in "ABCD"),
                gold="ABCD".index(r["answer"]),
                meta={"difficulty": r["difficulty"], "domain": r["domain"]},
            ),
            "pending-length",
        )
    ruler_source = Path(prov["evals"]["ruler@off"]["sources"][0]["local_path"])
    for r in map(json.loads, ruler_source.read_text().splitlines()):
        # Historical RULER rows already contain the canonical original probe.
        pools["ruler@off"].append(
            dict(
                id=r["id"],
                doc="ruler:" + r["id"],
                context=r["prefix"],
                question=r["probe"],
                options=[],
                gold=json.dumps(r["expected_answer_atoms"]),
                history=[],
                meta={
                    "rendered": "chat",
                    "task": r["task"],
                    "category": "retrieval",
                    "length": "8192",
                    "panel_stratum": r["task"],
                },
            )
        )
    previous_hot = os.environ.get("KVT_HOT")
    try:
        with tempfile.TemporaryDirectory(prefix="inkling-fresh-pins-") as temp:
            os.environ["KVT_HOT"] = temp
            for filename, (rel, expected) in FILES.items():
                assert sha(source / "sources" / filename) == expected
                dest = Path(temp) / "data/eval-raw" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to((source / "sources" / filename).resolve())
            dest = Path(temp) / "data/eval-locomo-v1" / LOCOMO_FILE
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to((source / "sources/locomo10.json").resolve())
            for name, loader in [
                ("zebralogic@off", ZebraBench(name="zebralogic_cot", version="v2")),
                ("bcb@off", BcbBench(name="bcb", task="bcb")),
                ("locomo@off", LocomoBench(name="locomo")),
            ]:
                for r in loader.items("eval", prompt=specs[name].prompt, rules=rules):
                    item = asdict(r)
                    item["meta"]["panel_stratum"] = item["meta"].get("bucket", item["meta"].get("cat", "all"))
                    pools[name].append(item)
    finally:
        if previous_hot is None:
            os.environ.pop("KVT_HOT", None)
        else:
            os.environ["KVT_HOT"] = previous_hot
    scorable = set(json.loads((source / "sources/bcb_scorable.json").read_text())["scorable"])
    pools["bcb@off"] = [r for r in pools["bcb@off"] if r["id"] in scorable]
    used_docs = {r["doc"] for r in old["items"]}
    used_inputs = {digest([r["context"], r["history"], r["question"], r["options"]]) for r in old["items"]}
    old_ids = {r["uid"] for r in old["items"]}
    eligibility = {}
    for name, rows in pools.items():
        kept = []
        for row in rows:
            if row["doc"] in used_docs or name + ":" + row["id"] in old_ids:
                continue
            content = row["context"] or row["question"]
            if excluded_training.overlaps(content) or any(
                excluded_training.overlaps(m["content"]) for m in row["history"]
            ):
                continue
            probe = {**row, "uid": name + ":" + row["id"], "eval_id": name}
            token = partition(probe, prov["evals"][name]["spec"], tokenizer, template)
            n = token["prompt_tokens"]
            if n > MAX_PROMPT:
                continue
            row["meta"]["panel_prompt_tokens"] = str(n)
            if name == "longbench2_chat@off":
                row["meta"]["panel_stratum"] = (
                    "0-8k" if n <= 8192 else "8-16k" if n <= 16384 else "16-24k" if n <= 24576 else "24-32k"
                )
            kept.append(row)
        pools[name] = kept
        eligibility[name] = dict(Counter(r["meta"]["panel_stratum"] for r in kept))
    print(json.dumps({"eligible": eligibility}), flush=True)
    quotas = {
        "arc_chat@off": dict.fromkeys("ABCD", 2),
        "math500@off": {"1": 1, "2": 1, "3": 2, "4": 2, "5": 2},
        "quality_chat@off": {"0": 4, "1": 4},
        "longbench2_chat@off": {"8-16k": 3, "16-24k": 3, "24-32k": 2},
        "ruler@off": dict.fromkeys(sorted(eligibility["ruler@off"]), 2),
        "zebralogic@off": dict.fromkeys(["small", "medium", "large", "xlarge"], 2),
        "bcb@off": {"all": 8},
    }
    convs = sorted({r["doc"] for r in pools["locomo@off"]}, key=lambda d: digest([SEED, d]))
    assert len(convs) == 2, convs
    # One previously unused conversation per panel preserves document independence.
    # Its eight questions are clustered; uncertainty is explicitly conditional on
    # this one conversation and cannot estimate across-conversation variation.
    output.mkdir(parents=True, exist_ok=False)
    selected = {}
    for i, label in enumerate(("development", "confirmation")):
        selected[label] = {
            name: choose(pools[name], quota, used_docs, used_inputs, SEED + i) for name, quota in quotas.items()
        }
        locomo = []
        for cat, count in {"1": 2, "2": 2, "4": 2, "5": 2}.items():
            rows = sorted(
                (r for r in pools["locomo@off"] if r["doc"] == convs[i] and r["meta"]["panel_stratum"] == cat),
                key=lambda r: digest([SEED + i, r["id"]]),
            )
            assert len(rows) >= count
            locomo.extend(rows[:count])
        selected[label]["locomo@off"] = locomo
        used_docs.add(convs[i])
        fresh = copy.deepcopy(prov)
        fresh["inherited_source_code_commit"] = fresh["code_commit"]
        fresh["code_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        fresh["quality_harness_sha256"] = sha(Path(__file__).with_name("inkling_quality.py"))
        fresh["training_exclusion"] = {
            "path": str(train_path),
            "sha256": sha(train_path),
            "documents": len(training),
            "rule": "Exact text or normalized word13gram overlap against all training/selection prompts; context or short-task question and each history turn.",
        }
        for name in fresh["evals"]:
            fresh["evals"][name]["selection"] = (
                "Fresh stratified panel; see panel_policy. Original prompt/scorer protocol retained."
            )
        fresh["panel_policy"] = {
            "label": label,
            "seed": SEED + i,
            "n": N,
            "per_task": 8,
            "max_prompt_tokens": MAX_PROMPT,
            "longbench_character_prefilter": 180000,
            "truncation": False,
            "previous_manifest_sha256": old["manifest_sha256"],
            "selection_uses_model_outputs": False,
            "quotas": quotas,
            "locomo_categories": {"1": 2, "2": 2, "4": 2, "5": 2},
            "locomo_doc": convs[i],
            "locomo_uncertainty": "One fresh conversation per panel; cannot estimate across-conversation uncertainty.",
            "confirmation": "Sealed: no candidate selection or generation until final candidate identity is frozen.",
        }
        manifest = freeze_manifest(selected[label], N, SEED + i, fresh)
        ledger = build_ledger(manifest, source / "tokenizers")
        validate_ledger(ledger, manifest)
        (output / f"{label}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        (output / f"{label}-tokens.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    a, b = (json.loads((output / f"{label}.json").read_text()) for label in ("development", "confirmation"))
    assert not ({r["doc"] for r in a["items"]} & {r["doc"] for r in b["items"]})
    policy = {
        "format": "inkling-fresh-panels-v1",
        "generation": {
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "none",
            "retries": 0,
            "budgets": "Original frozen task budget_first, identical per UID across all arms; no answer-dependent extension.",
        },
        "panels": {
            label: {
                "manifest_sha256": json.loads((output / f"{label}.json").read_text())["manifest_sha256"],
                "file_sha256": sha(output / f"{label}.json"),
                "ledger_sha256": json.loads((output / f"{label}-tokens.json").read_text())["ledger_sha256"],
            }
            for label in selected
        },
        "eligible_counts": eligibility,
        "source_manifest_sha256": sha(previous),
        "builder_sha256": sha(Path(__file__)),
        "statistics": {
            "primary": "Equal-weight macro mean across eight tasks; paired candidate-minus-native-Small gap.",
            "near_target_gap_pp": -3,
            "minimum_native_full_credit_retained": 0.95,
            "full_credit": "Native score exactly1; loss counts candidate score<1 on those same IDs.",
            "interval": "Seed20261208,10000 paired document-cluster bootstrap draws within task;95%percentile interval. LoCoMo single cluster limitation explicit.",
            "partial_scoring": "No aggregate quality or near-target claim until every scheduled response has a valid final score.",
        },
        "implementation_hashes": {
            str(p): sha(p)
            for p in [
                Path(__file__),
                Path("scripts/inkling_quality.py"),
                Path("scripts/inkling_quality_tokens.py"),
                Path("scripts/inkling_paired_quality.py"),
                *sorted(Path("kvt/scoring").rglob("*.py")),
            ]
        },
        "scorer_policy": "Original frozen scorers; isolated official BigCodeBench execution and gold positive controls; preserve raw answers and receipts.",
    }
    (output / "panel-policy.json").write_text(json.dumps(policy, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"output": str(output), "panels": policy["panels"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.source, a.previous, a.output)


if __name__ == "__main__":
    main()
