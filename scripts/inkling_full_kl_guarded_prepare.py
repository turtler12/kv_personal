"""Freeze genuinely unused source-group continuation windows before a guarded fit."""

import argparse
import json
from collections import Counter
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_linked_evidence import POLICY, select
from kvt_vllm.inkling_transfer import digest, file_digest
from scripts.inkling_day1_documents import Exclusions, load_tokenizers, verify_pin
from scripts.inkling_full_kl_guarded_policy import SETTINGS, SETTINGS_SHA

COUNTS = {"code": 2, "web": 2, "dialogue": 2}
SEED = "inkling-kl-constraint-tribunal-v1:"


def prepare(corpus, tokenizers, development):
    raw, _, _ = load_tokenizers(tokenizers)
    source = corpus / "sources/generic-mix-units-v1"
    verify_pin(source, "generic-mix-units-v1")
    old = [json.loads(line) for line in (corpus / "documents.jsonl").read_text().splitlines()]
    dev = json.loads(development.read_text())
    pilot.check_plan(dev)
    if len(old) != 30 or len(dev["items"]) != 64:
        raise ValueError("expected original30 and public development64 exclusion sources")
    used = {s["group"] for d in old for s in d["source_units"]}
    forbidden = [d["prompt"] for d in old] + [raw.decode(j["boundary"]["input_ids"]) for j in dev["items"]]
    excluded = Exclusions(forbidden)
    rows = [json.loads(line) for line in (source / "units.jsonl").read_text().splitlines()]
    import hashlib

    rows.sort(key=lambda r: hashlib.sha256((SEED + r["uid"]).encode()).hexdigest())
    selected, count, dropped, texts = [], Counter(), Counter(), []
    for row in rows:
        family = row["family"]
        if family not in COUNTS or count[family] >= COUNTS[family] or row["group"] in used:
            continue
        if excluded.overlaps(row["text"]):
            dropped["word13gram_overlap"] += 1
            continue
        ids = raw.encode(row["text"], add_special_tokens=False).ids
        if len(ids) < 4160:
            dropped["shorter_than4160"] += 1
            continue
        selected.append(
            {k: row.get(k) for k in ("uid", "group", "family", "source", "license")}
            | dict(
                input_ids=ids[:4160],
                input_ids_sha256=digest(ids[:4160]),
                original_unit_tokens=len(ids),
                full_text_sha256=hashlib.sha256(row["text"].encode()).hexdigest(),
            )
        )
        count[family] += 1
        used.add(row["group"])
        texts.append(raw.decode(ids[:4160]))
        excluded = Exclusions(forbidden + texts)
        if count == COUNTS:
            break
    if count != COUNTS:
        raise ValueError("insufficient strictly independent source groups; no automatic relaxation")
    jobs, prior = [], []
    for row in selected:
        uid, ids = "guarded-tribunal:" + row["uid"], row["input_ids"]
        boundary = dict(
            uid=uid,
            eval_id="nonbenchmark-continuation",
            input_ids=ids[:4096],
            input_ids_sha256=digest(ids[:4096]),
            native_head_tokens=12,
            mapped_context_tokens=4020,
            native_suffix_tokens=64,
            prompt_tokens=4096,
            prompt_sha256=digest(ids[:4096]),
        )
        original = pilot._job(uid, boundary, dict(max_tokens=1, temperature=0, seed=42), item_id=uid, messages=[])
        jobs.append(select(original, raw))
        prior.append(
            dict(
                uid=uid,
                distillation=dict(
                    teacher_ids=ids, continuation_extension=ids[-64:], split="fresh_tribunal", original_start=0
                ),
            )
        )
    declaration = dict(
        settings=SETTINGS,
        settings_sha256=SETTINGS_SHA,
        counts=COUNTS,
        selection="ascending SHA256(fixed seed + original unit UID); first eligible per quota",
        selection_seed=SEED,
        source_group_disjoint=True,
        strict_any_shared_word13gram_rejected=True,
        excluded_original30=True,
        excluded_public_development64=True,
        sealed_data_read=False,
        pretrained_exposure_unknown=True,
        adaptation_unseen_only=True,
        no_claim_of_six_family_or_public_qa_generalization=True,
        files={
            "units": file_digest(source / "units.jsonl"),
            "source_manifest": file_digest(source / "MANIFEST.json"),
            "original30": file_digest(corpus / "documents.jsonl"),
            "public_dev64": file_digest(development),
            "tokenizer": file_digest(tokenizers / "mini/tokenizer.json"),
        },
        selected=selected,
        rejected=dict(dropped),
        model_requests=0,
    )
    plan = pilot.freeze_plan(
        dict(
            kind="selection",
            items=jobs,
            selective_policy=POLICY,
            declaration=dict(split=dict(fit=[], tune=[], excluded=[j["uid"] for j in jobs])),
            source_manifest_sha256=digest(declaration),
        )
    )
    return declaration, plan, dict(items=prior)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "tokenizers", "development", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    declaration, plan, prior = prepare(a.corpus, a.tokenizers, a.development)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("declaration", declaration), ("plan", plan), ("prior-plan", prior)):
        (a.output / (name + ".json")).write_text(json.dumps(value, sort_keys=True) + "\n")
    print(
        json.dumps(
            dict(
                plan_sha256=plan["plan_sha256"],
                declaration_sha256=file_digest(a.output / "declaration.json"),
                model_requests=0,
            )
        )
    )


if __name__ == "__main__":
    main()
