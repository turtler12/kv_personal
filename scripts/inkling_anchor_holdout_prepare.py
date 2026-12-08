"""Prospective16 input-only freeze and authorized opaque overlap index; no model queries."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from scripts.inkling_quality import digest, freeze_manifest

SEED = 20261209
SALT = "inkling-anchor16-overlap-exclusion-20261208-v1"
TASKS = ("quality_chat@off", "longbench2_chat@off", "ruler@off", "locomo@off")
CHECKPOINT = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
MAPPER = "a3f65d88042a68f723207f142c6d78e83c24b601f4553e3843cfeab819f8ed09"
DEV_PLAN = "229b3504d4ca6b7ba700036522468641406d9ffbe72091951a71285a17faf4e3"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2)


def opaque(kind, value):
    return digest([SALT, kind, value])


def extract_membership(path, out):
    before = sha(path)
    # json.load materializes the complete original file. Application access is
    # restricted to these four membership fields; no prompt or gold is accessed.
    with path.open() as f:
        parsed = json.load(f)
    rows = [
        dict(
            uid=opaque("uid", r["uid"]),
            doc=opaque("doc", r["doc"]),
            input_sha256=r["input_sha256"],
            context_sha256=r["context_sha256"],
        )
        for r in parsed["items"]
    ]
    del parsed
    if sha(path) != before:
        raise ValueError("original sealed bytes changed")
    result = dict(
        purpose="authorized evaluator-only overlap exclusion",
        salt=SALT,
        source_file_sha256=before,
        parser_reads_complete_json_bytes=True,
        application_fields=["items[].uid", "items[].doc", "items[].input_sha256", "items[].context_sha256"],
        prompt_gold_answer_scorer_fields_used=False,
        model_queries=0,
        original_release_claimed=False,
        rows=rows,
    )
    write(out, result)
    return result


def registration(source, out):
    from kvt_vllm import inkling_linked_anchors as candidate

    dev = json.loads((source / "fresh-panels-20261208/development.json").read_text())
    body = dict(
        format="inkling-anchor-prospective-long16-v1",
        seed=SEED,
        n=16,
        per_task=4,
        tasks=list(TASKS),
        candidate_development_plan_sha256=DEV_PLAN,
        candidate_mapper_sha256=MAPPER,
        selector_file_sha256=sha(Path(candidate.__file__)),
        policy=candidate.POLICY,
        checkpoint_sha256=CHECKPOINT,
        model_revisions=dict(
            mini="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", small="885d78bfca61a7e9a498e33cfa7ad35850533b8c"
        ),
        generation=dict(temperature=0, seed=42, max_tokens=2048, retries=0, thinking="off"),
        original_task_specs={k: dev["provenance"]["evals"][k]["spec"] for k in TASKS},
        selection_uses_candidate_answers=False,
        selection_order="SHA256([selection_seed,eval_id,item_id])",
        exact_original_prompts=True,
        truncation=False,
        max_prompt_tokens=32768,
        min_context_tokens=1024,
        quotas={
            "quality_chat@off": {"0": 2, "1": 2},
            "longbench2_chat@off": {"8-16k": 2, "16-24k": 1, "24-32k": 1},
            "ruler@off": {"niah_multikey_1": 1, "niah_multiquery": 1, "niah_multivalue": 1, "niah_single_2": 1},
            "locomo@off": {"1": 1, "2": 1, "4": 1, "5": 1},
        },
        exclusion=dict(
            uid_and_inputs="historical64,development64,opaque original sealed64",
            training="original day1 train normalized13gram exclusion",
            document="exclude all development/sealed documents; also historical docs except LoCoMo",
            within_panel="one question per document",
            locomo="No unused conversations remain. Four unseen questions from four distinct historical conversations, excluding dev/sealed conversations. Question-level heldout only.",
        ),
        arms=["native_mini", "native_small", "anchor_mapped", "same_passage_only"],
        new_unique_uids_max=16,
        requests_per_arm_max=16,
        conditional_launch=dict(
            complete_genuine_development_n=32,
            paired_controls_required=True,
            macro_gap_min_pp=-3,
            native_full_credit_retention_min=0.95,
            native_full_credit_min=1,
            all_official_scores_required=True,
        ),
        heldout_acceptance=dict(
            macro_gap_min_pp=-3,
            native_full_credit_retention_min=0.95,
            native_full_credit_min=1,
            adapter_minus_passage_effect="Always report including paired wins/losses and95% document-cluster bootstrap; no superiority assumed.",
        ),
        statistics=dict(
            seed=20261209,
            draws=10000,
            interval="paired within-task document-cluster95% percentile; small pilot, no population equivalence",
        ),
        independent_release_lock="anchor-prospective16/release-intent.json",
        original_global_confirmation_consumed=False,
        no_hyperparameter_change_after_freeze=True,
        no_timing_claim=True,
    )
    body["registration_sha256"] = digest(body)
    write(out, body)
    return body


def build(source, output, exclusion):
    from tokenizers import Tokenizer

    from kvt.config.load import build as config_build
    from kvt.config.schema import EvalSpec, GlobalsConfig
    from kvt.evals.benches.core import BenchBase, Record
    from kvt.evals.benches.locomo import LOCOMO_FILE, LocomoBench
    from kvt_vllm import inkling_linked_anchors as candidate
    from kvt_vllm import inkling_pilot as pilot
    from scripts.inkling_day1_documents import Exclusions
    from scripts.inkling_quality_tokens import build as build_ledger
    from scripts.inkling_quality_tokens import partition, validate_ledger

    reg = json.loads((output / "registration.json").read_text())
    assert reg["registration_sha256"] == digest({k: v for k, v in reg.items() if k != "registration_sha256"})
    assert (
        sha(Path(candidate.__file__)) == reg["selector_file_sha256"]
        and digest([candidate.POLICY, CHECKPOINT]) == MAPPER
    )
    sealed = json.loads(exclusion.read_text())
    assert sealed["salt"] == SALT and not sealed["prompt_gold_answer_scorer_fields_used"]
    historical = json.loads((source / "quality.json").read_text())
    dev = json.loads((source / "fresh-panels-20261208/development.json").read_text())
    used_uid = {opaque("uid", r["uid"]) for r in historical["items"] + dev["items"]} | {
        r["uid"] for r in sealed["rows"]
    }
    used_input = {r["input_sha256"] for r in historical["items"] + dev["items"]} | {
        r["input_sha256"] for r in sealed["rows"]
    }
    forbidden_docs = {opaque("doc", r["doc"]) for r in dev["items"]} | {r["doc"] for r in sealed["rows"]}
    historical_docs = {opaque("doc", r["doc"]) for r in historical["items"]}
    train = source / "day1-train/documents.jsonl"
    training = Exclusions(json.loads(s)["prompt"] for s in train.read_text().splitlines())
    from scripts.inkling_pilot_manifest import source_records

    for _, name, expected in source_records(dev["provenance"]):
        if sha(Path(name)) != expected:
            raise ValueError("original pinned source changed: " + name)
    prov = copy.deepcopy(dev["provenance"])
    prov["evals"] = {k: prov["evals"][k] for k in TASKS}
    specs = {k: config_build(EvalSpec, v["spec"]) for k, v in prov["evals"].items()}
    rules = config_build(GlobalsConfig, prov["globals"])
    renderer = BenchBase(name="frozen-public-source")
    tok = Tokenizer.from_file(str(source / "tokenizers/mini/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    template = (source / "tokenizers/mini/chat_template.jinja").read_text()
    pools = {k: [] for k in TASKS}

    def add(name, record, stratum):
        row = asdict(renderer._render(specs[name].prompt, record))
        row["meta"] = {k: str(v) for k, v in row["meta"].items()}
        row["meta"]["heldout_stratum"] = stratum
        pools[name].append(row)

    for article in map(json.loads, (source / "sources/quality.dev.jsonl").read_text().splitlines()):
        for q in article["questions"]:
            add(
                "quality_chat@off",
                Record(
                    id=q["question_unique_id"],
                    doc="quality:" + article["article_id"],
                    fields=dict(article=article["article"], question=q["question"]),
                    options=tuple(q["options"]),
                    gold=int(q["gold_label"]) - 1,
                    meta=dict(article_id=article["article_id"], difficult=str(q["difficult"])),
                ),
                str(q["difficult"]),
            )
    for r in json.loads((source / "sources/longbench2.json").read_text()):
        if len(r["context"]) > 180000:
            continue
        add(
            "longbench2_chat@off",
            Record(
                id=r["_id"],
                doc="longbench2:" + hashlib.sha256(r["context"].encode()).hexdigest(),
                fields=dict(document=r["context"], question=r["question"]),
                options=tuple(r["choice_" + c] for c in "ABCD"),
                gold="ABCD".index(r["answer"]),
                meta=dict(difficulty=r["difficulty"], domain=r["domain"]),
            ),
            "pending",
        )
    ruler = Path(prov["evals"]["ruler@off"]["sources"][0]["local_path"])
    for r in map(json.loads, ruler.read_text().splitlines()):
        pools["ruler@off"].append(
            dict(
                id=r["id"],
                doc="ruler:" + r["id"],
                context=r["prefix"],
                question=r["probe"],
                options=[],
                gold=json.dumps(r["expected_answer_atoms"]),
                history=[],
                meta=dict(
                    rendered="chat", task=r["task"], category="retrieval", length="8192", heldout_stratum=r["task"]
                ),
            )
        )
    before = os.environ.get("KVT_HOT")
    try:
        with tempfile.TemporaryDirectory() as temp:
            os.environ["KVT_HOT"] = temp
            dest = Path(temp) / "data/eval-locomo-v1" / LOCOMO_FILE
            dest.parent.mkdir(parents=True)
            dest.symlink_to(source / "sources/locomo10.json")
            for r in LocomoBench(name="locomo").items("eval", prompt=specs["locomo@off"].prompt, rules=rules):
                row = asdict(r)
                row["meta"]["heldout_stratum"] = str(row["meta"].get("cat"))
                pools["locomo@off"].append(row)
    finally:
        if before is None:
            os.environ.pop("KVT_HOT", None)
        else:
            os.environ["KVT_HOT"] = before
    selected = {}
    counts = {}
    picked_docs = set()
    for name, rows in pools.items():
        eligible = []
        for row in rows:
            uid = name + ":" + row["id"]
            dh = opaque("doc", row["doc"])
            fingerprint = digest({k: row[k] for k in ("context", "history", "question", "options")})
            if (
                opaque("uid", uid) in used_uid
                or fingerprint in used_input
                or dh in forbidden_docs
                or (name != "locomo@off" and dh in historical_docs)
            ):
                continue
            if training.overlaps(row["context"] or row["question"]) or any(
                training.overlaps(m["content"]) for m in row["history"]
            ):
                continue
            token = partition(dict(row, uid=uid, eval_id=name), prov["evals"][name]["spec"], tok, template)
            n = token["prompt_tokens"]
            if n > 32768 or token["mapped_context_tokens"] < 1024:
                continue
            if name == "longbench2_chat@off":
                row["meta"]["heldout_stratum"] = (
                    "0-8k" if n <= 8192 else "8-16k" if n <= 16384 else "16-24k" if n <= 24576 else "24-32k"
                )
            eligible.append(row)
        counts[name] = len(eligible)
        selected[name] = []
        for stratum, quota in reg["quotas"][name].items():
            ordered = sorted(
                (r for r in eligible if r["meta"]["heldout_stratum"] == stratum),
                key=lambda r: digest([SEED, name, r["id"]]),
            )
            for row in ordered:
                if row["doc"] in picked_docs:
                    continue
                selected[name].append(row)
                picked_docs.add(row["doc"])
                quota -= 1
                if quota == 0:
                    break
            if quota:
                raise ValueError(f"insufficient independent heldout {name}/{stratum}: {quota}")
    prov["prospective_holdout"] = reg
    prov["membership_exclusion_sha256"] = sha(exclusion)
    prov["training_exclusion"] = dict(file_sha256=sha(train), rule="original normalized13gram exclusion")
    manifest = freeze_manifest(selected, 16, SEED, prov)
    ledger = build_ledger(manifest, source / "tokenizers")
    validate_ledger(ledger, manifest)
    config = json.loads((source / "fresh-panels-20261208/quality-config.json").read_text())
    config["generation"] = dict(temperature=0, seed=42)
    native = pilot.prepare_quality(manifest, ledger, config)
    candidate_plan = pilot.freeze_plan(
        dict(
            kind="quality",
            items=[candidate.select(j, tok) for j in native["items"]],
            quality=native["quality"],
            source_plan_sha256=native["plan_sha256"],
            selective_policy=candidate.POLICY,
            selector_sha256=sha(Path(candidate.__file__)),
            prospective_registration_sha256=reg["registration_sha256"],
        )
    )
    for name, value in [
        ("manifest.json", manifest),
        ("tokens.json", ledger),
        ("quality-config.json", config),
        ("native-plan.json", native),
        ("candidate-plan.json", candidate_plan),
    ]:
        write(output / name, value)
    audit = dict(
        n=16,
        per_task=4,
        document_count=len(picked_docs),
        uid_overlap=0,
        input_overlap=0,
        dev_or_original_sealed_document_overlap=0,
        historical_document_overlap=sum(opaque("doc", r["doc"]) in historical_docs for r in manifest["items"]),
        locomo_question_level_only=True,
        eligible_counts=counts,
        registration_sha256=reg["registration_sha256"],
        sealed_membership_extraction_sha256=sha(exclusion),
        model_queries=0,
        confirmation_global_lock_untouched=True,
        files={p.name: sha(p) for p in output.iterdir() if p.is_file()},
    )
    write(output / "freeze-audit.json", audit)
    print(
        json.dumps(
            dict(
                n=16,
                manifest_sha256=manifest["manifest_sha256"],
                native_plan_sha256=native["plan_sha256"],
                candidate_plan_sha256=candidate_plan["plan_sha256"],
                audit_sha256=sha(output / "freeze-audit.json"),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["register", "membership", "build"])
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--membership", type=Path)
    a = p.parse_args()
    if a.mode == "register":
        registration(a.source, a.output)
    elif a.mode == "membership":
        extract_membership(a.source, a.output)
    else:
        build(a.source, a.output, a.membership)
