"""Freeze unused public QA cases before cache-transfer candidate selection."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import urllib.request

import benchmark_qa as qa

QASPER_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
HOTPOT_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"


def words(text):
    return re.findall(r"\w+", text.casefold())


def fingerprint(text):
    return hashlib.sha256(" ".join(words(text)).encode()).hexdigest()


def context_from_case(row):
    before, _ = qa.PROMPTS[row["dataset"]].split("{context}")
    if not row["shared_text"].startswith(before):
        raise ValueError("unknown frozen prompt")
    return row["shared_text"][len(before):]


class Exclusions:
    def __init__(self, calibration, benchmark):
        self.ids = {str(row.get("source_id")) for row in calibration + benchmark}
        self.questions = {fingerprint(row["question"]) for row in calibration}
        self.contexts = set()
        self.blocks = set()
        for row in calibration + benchmark:
            text = row["text"] if "text" in row else context_from_case(row)
            self.contexts.add(fingerprint(text))
            tokens = words(text)
            self.blocks.update(tuple(tokens[i:i + 64])
                               for i in range(0, len(tokens) - 63, 32))

    def reason(self, source_id, context, question):
        if str(source_id) in self.ids:
            return "source_id"
        if fingerprint(question) in self.questions:
            return "calibration_question"
        if fingerprint(context) in self.contexts:
            return "normalized_context"
        tokens = words(context)
        if any(tuple(tokens[i:i + 64]) in self.blocks
               for i in range(len(tokens) - 63)):
            return "shared_64_word_span"
        if not 100 <= len(context) <= 48000:
            return "context_character_bound"
        return None


def qasper_answer(answer):
    if answer.get("unanswerable"):
        return "unanswerable"
    if answer.get("yes_no") is not None:
        return "yes" if answer["yes_no"] else "no"
    return answer.get("free_form_answer") or ", ".join(answer.get("extractive_spans", []))


def make_case(dataset, source_id, context, question, answers, revision, group):
    shared, suffix = qa.split_prompt(dataset, context, question)
    case_id = qa.stable_hash("transfer-iteration-unused-v1", dataset, source_id)
    return {"id": case_id, "dataset": dataset, "source_id": str(source_id),
            "source_revision": revision, "group": str(group), "shared_text": shared,
            "question_suffix": suffix, "answers": answers,
            "max_new_tokens": qa.MAX_NEW_TOKENS[dataset],
            "context_sha256": fingerprint(context),
            "case_sha256": qa.stable_hash(case_id, shared, suffix, qa.canonical_json(answers))}


def prepare(args):
    from datasets import load_dataset
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise ValueError("refusing to overwrite frozen iteration data")
    out.mkdir(parents=True, exist_ok=True)
    calibration = qa.read_jsonl(args.calibration)
    benchmark = qa.read_jsonl(args.benchmark)
    excluded = Exclusions(calibration, benchmark)
    rejected = Counter()
    pool = {"qasper": [], "hotpotqa": []}
    payload = urllib.request.urlopen(QASPER_URL, timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        member = next(m for m in archive.getmembers()
                      if m.name.endswith("qasper-train-v0.3.json"))
        qasper = json.load(archive.extractfile(member))
    for paper_id, paper in qasper.items():
        context = paper["title"] + "\n\n" + paper["abstract"] + "\n\n" + "\n\n".join(
            (section["section_name"] or "") + "\n" + "\n".join(section["paragraphs"])
            for section in paper["full_text"])
        for item in sorted(paper["qas"], key=lambda x: qa.stable_hash(x["question_id"], 17)):
            answers = [qasper_answer(a["answer"]) for a in item["answers"]]
            answers = list(dict.fromkeys(a for a in answers if a))
            reason = excluded.reason(item["question_id"], context, item["question"])
            if reason or not answers:
                rejected[f"qasper.{reason or 'no_answer'}"] += 1
                continue
            pool["qasper"].append(make_case("qasper", item["question_id"], context,
                item["question"], answers, "v0.3:" + qa.sha256_bytes(payload), paper_id))
            break  # one question per article, including across dev/confirmation
    hotpot = load_dataset("hotpotqa/hotpot_qa", "fullwiki", revision=HOTPOT_REVISION,
                          split="train", streaming=True)
    for i, row in enumerate(hotpot):
        if i >= 4096:
            break
        context = "\n\n".join("[" + title + "] " + "".join(sentences)
            for title, sentences in zip(row["context"]["title"], row["context"]["sentences"], strict=True))
        reason = excluded.reason(row["id"], context, row["question"])
        if reason:
            rejected[f"hotpotqa.{reason}"] += 1
            continue
        pool["hotpotqa"].append(make_case("hotpotqa", row["id"], context,
            row["question"], [row["answer"]], HOTPOT_REVISION, row["id"]))
    splits = {"dev": [], "confirmation": []}
    seen_contexts = set()
    for dataset, candidates in pool.items():
        chosen = []
        for case in sorted(candidates, key=lambda x: qa.stable_hash(x["id"], 17)):
            if case["context_sha256"] in seen_contexts:
                continue
            chosen.append(case)
            seen_contexts.add(case["context_sha256"])
            if len(chosen) == args.dev_per_task + args.confirm_per_task:
                break
        if len(chosen) != args.dev_per_task + args.confirm_per_task:
            raise ValueError(f"too few unused {dataset} cases")
        splits["dev"].extend(chosen[:args.dev_per_task])
        splits["confirmation"].extend(chosen[args.dev_per_task:])
    files = {}
    for name, cases in splits.items():
        path = out / f"{name}.jsonl"
        qa.write_jsonl(path, cases)
        files[name] = qa.file_metadata(path)
    qa._atomic_json(out / "manifest.json", {
        "schema": "transfer-iteration-unused-v1", "seed": 17, "files": files,
        "qasper_archive": {"url": QASPER_URL, "sha256": qa.sha256_bytes(payload)},
        "hotpot_revision": HOTPOT_REVISION, "hotpot_stream_rows": 4096,
        "pool_counts": {k: len(v) for k, v in pool.items()}, "exclusions": dict(rejected),
        "excluded_artifacts": [qa.file_metadata(args.calibration), qa.file_metadata(args.benchmark)],
        "selection": "hash order; one Qasper question per article; unique normalized contexts",
        "overlap_guard": "source IDs, normalized context, calibration questions; every candidate 64-word window against reference windows sampled at stride 32",
        "limitations": "not a semantic or pretraining contamination audit; Qasper format reconstructed",
        "counts": {k: dict(Counter(r['dataset'] for r in v)) for k, v in splits.items()},
    })
    print(json.dumps({"complete": True, "files": files}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dev-per-task", type=int, default=32)
    p.add_argument("--confirm-per-task", type=int, default=64)
    prepare(p.parse_args())
