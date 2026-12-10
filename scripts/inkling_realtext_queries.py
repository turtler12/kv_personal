"""Freeze real-text extraction questions with document-level decontamination."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm.inkling_pilot import _job, freeze_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_quality_tokens import content_span, render, token_window


def clean(text):
    roles = {"message_user": "User", "message_model": "Assistant", "message_system": "System"}
    return re.sub(r"<\|([^>]+)\|>", lambda m: "\n" + roles[m[1]] + ": " if m[1] in roles else "\n", text)


def words(text):
    return re.findall(r"\w+", text.lower())


def shingles(tokens, n=32):
    for i in range(len(tokens) - n + 1):
        part = tokens[i : i + n]
        if len(set(part)) >= 12:
            yield hashlib.blake2b(" ".join(part).encode(), digest_size=16).digest()


def text_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from text_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from text_values(v)


def screen(docs, references):
    index, exact = defaultdict(set), defaultdict(set)
    normalized = []
    for i, doc in enumerate(docs):
        t = clean(doc["prompt"])
        normalized.append(" " + " ".join(words(t)) + " ")
        exact[hashlib.sha256(t.encode()).hexdigest()].add(i)
        for gram in shingles(words(t)):
            index[gram].add(i)
    collisions, pins, seen = defaultdict(set), {}, set()
    for path in references:
        plan = json.loads(path.read_text())
        pins[str(path)] = file_digest(path)
        blocks = []
        for item in plan.get("quality", {}).get("manifest", {}).get("items", []):
            # Long shingles do not protect short math or factual questions.
            for question in text_values(item.get("question", "")):
                qw = words(question)
                if 8 <= len(qw) < 32 and len(set(qw)) >= 6:
                    needle = " " + " ".join(qw) + " "
                    for i, source in enumerate(normalized):
                        if needle in source:
                            collisions[i].add(item["uid"])
            for key in ("context", "question", "options", "history"):
                blocks.extend((item["uid"], t) for t in text_values(item.get(key, "")))
        if plan.get("synthetic"):
            blocks.extend((j["uid"], m["content"]) for j in plan["items"] for m in j["messages"])
        for uid, text in blocks:
            h = hashlib.sha256(clean(text).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            for i in exact.get(h, ()):
                collisions[i].add(uid)
            for gram in shingles(words(text)):
                for i in index.get(gram, ()):
                    collisions[i].add(uid)
        print("screened", path.parent.name, len(collisions), flush=True)
    return collisions, pins


def query(context, ordinal, family):
    pattern = r"[^\n]+" if family == "code" else r"[^\n!?]+?[.!?](?=\s|$)"
    choices = []
    for match in re.finditer(pattern, context):
        gold = match[0].strip()
        start = match.start() + len(match[0]) - len(match[0].lstrip())
        ws = list(re.finditer(r"\w+", gold))
        if not (40 <= len(gold) <= 260 and len(ws) >= 9 and 0.15 < start / len(context) < 0.78):
            continue
        if context.count(gold) != 1:
            continue
        a, b = max(0, len(ws) // 2 - 3), min(len(ws), len(ws) // 2 + 3)
        anchor = gold[ws[a].start() : ws[b - 1].end()]
        if context.count(anchor) != 1:
            continue
        target_fraction = (0.25, 0.48, 0.70)[ordinal % 3]
        choices.append((abs(start / len(context) - target_fraction), start, gold, anchor))
    if not choices:
        raise ValueError("no unique grounded span in deterministic training prefix")
    _, start, gold, anchor = min(choices)
    kind = "code_line" if family == "code" else "quote_sentence"
    unit = "source-code line" if family == "code" else "sentence"
    question = f"Using only the document above, quote the complete {unit} containing the phrase {json.dumps(anchor)}. Return only that {unit}, verbatim."
    if ordinal % 3 == 1 and family != "code":
        for _, candidate_start, sentence, _ in sorted(choices):
            for number in re.finditer(r"\b\d[\d,.]*(?:\s+(?:million|billion|percent|years?|dollars?))?\b", sentence):
                before = sentence[: number.start()].strip()
                cue, quantity = " ".join(before.split()[-7:]), number[0]
                if len(cue.split()) >= 5 and context.count(cue) == 1:
                    question = f"In the document, what quantity appears immediately after {json.dumps(cue)}? Return the quantity exactly as written, without explanation."
                    return question, quantity, candidate_start + number.start(), "quantity_lookup"
    return question, gold, start, kind


def build(a):
    raw = [json.loads(line) for line in a.documents.read_text().splitlines()]
    assert len({d["id"] for d in raw}) == len(raw)
    references = sorted((a.suite / "plans").glob("*/plan.json")) + a.extra_reference
    collisions, refs = screen(raw, references)
    models = {}
    manifest = json.loads((a.tokenizers / "train-manifest.json").read_text())["tokenizer_manifest"]["models"]
    for role in ("mini", "small"):
        folder = a.tokenizers / role.title()
        for name in ("tokenizer.json", "chat_template.jinja"):
            assert file_digest(folder / name) == manifest[role]["files"][name]["sha256"]
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        models[role] = tok, (folder / "chat_template.jinja").read_text()
    rows, jobs, rejected = [], [], []
    for i, doc in enumerate(raw):
        if i in collisions:
            rejected.append(
                dict(
                    source_id=doc["id"],
                    reason="shared normalized32-word span, short question, or exact context",
                    references=sorted(collisions[i]),
                )
            )
            continue
        split = "fit" if doc["split"] == "train" else "calibration"
        goal = 4096 if doc["family"] in ("puzzle", "chat") else 8192
        tok, template = models["small"]
        original = tok.encode(clean(doc["prompt"]), add_special_tokens=False).ids
        context = tok.decode(original[:goal], skip_special_tokens=False)
        q, gold, offset, kind = query(context, i, doc["family"])
        messages = [dict(role="user", content=context + "\n\n" + q)]
        rendered = render(messages, template)
        first, _ = content_span(messages, 0, template, rendered)
        encoded = tok.encode(rendered, add_special_tokens=False)
        other = models["mini"][0].encode(render(messages, models["mini"][1]), add_special_tokens=False)
        assert encoded.ids == other.ids and tok.decode(encoded.ids, skip_special_tokens=False) == rendered
        head, end, _ = token_window(encoded.offsets, first, first + len(context) + 2)
        assert head == 12
        prefix = end - min(64, (end - head) // 2)
        span = [
            j for j, (lo, hi) in enumerate(encoded.offsets) if lo < first + offset + len(gold) and hi > first + offset
        ]
        assert rendered[first + offset : first + offset + len(gold)] == gold and max(span) < prefix
        uid = f"inkling-realtext-v3/{split}/{doc['id']}"
        b = dict(
            uid=uid,
            input_ids=encoded.ids,
            input_ids_sha256=digest(encoded.ids),
            prompt_tokens=len(encoded.ids),
            eval_id="real_text_distillation",
            native_head_tokens=head,
            native_suffix_tokens=len(encoded.ids) - prefix,
            mapped_context_tokens=prefix - head,
            prompt_sha256=digest(messages),
            rendered_prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
            reasoning_effort="none",
            mini_small_exact_match=True,
        )
        generation = dict(
            temperature=0,
            seed=42,
            max_tokens=256,
            reasoning_effort="none",
            chat_template_kwargs={"reasoning_effort": "none"},
        )
        jobs.append(_job(uid, b, generation, item_id=uid, messages=messages))
        rows.append(
            dict(
                uid=uid,
                split=split,
                kind=kind,
                family=doc["family"],
                context=context,
                question=q,
                gold=gold,
                gold_token_span=[min(span), max(span) + 1],
                input_ids_sha256=b["input_ids_sha256"],
                source_id=doc["id"],
                source_prompt_sha256=hashlib.sha256(doc["prompt"].encode()).hexdigest(),
                source_units=doc["source_units"],
                original_source_tokens=len(original),
                context_tokens=len(original[:goal]),
                context_sha256=hashlib.sha256(context.encode()).hexdigest(),
                training_prefix_rule="first fixed4096/8192tokens before query choice; no inference selector",
            )
        )
    groups = {
        split: {u["group"] for row in rows if row["split"] == split for u in row["source_units"]}
        for split in ("fit", "calibration")
    }
    assert groups["fit"].isdisjoint(groups["calibration"]), "source group crosses fit/calibration"
    a.output.mkdir(parents=True, exist_ok=False)
    plan = freeze_plan(
        dict(
            kind="quality",
            items=jobs,
            synthetic=False,
            split="training_capture",
            training_queries=dict(
                format="inkling-realtext-queries-v3",
                fit=[r["uid"] for r in rows if r["split"] == "fit"],
                calibration=[r["uid"] for r in rows if r["split"] == "calibration"],
            ),
            repair_policy=dict(document_tail_tokens=64, native_head_tokens=12),
            quality=dict(
                manifest=dict(
                    items=[dict(uid=r["uid"], eval_id="real_text_distillation", gold=r["gold"]) for r in rows]
                )
            ),
        )
    )
    atomic_write(a.output / "capture-plan.json", plan)
    (a.output / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    info = dict(
        format="inkling-realtext-queries-v3",
        documents_sha256=file_digest(a.documents),
        source_builder_sha256=file_digest(Path(__file__)),
        plan_sha256=plan["plan_sha256"],
        questions_sha256=file_digest(a.output / "questions.jsonl"),
        fit=sum(r["split"] == "fit" for r in rows),
        calibration=sum(r["split"] == "calibration" for r in rows),
        tokens=sum(len(j["boundary"]["input_ids"]) for j in jobs),
        families={f: sum(r["family"] == f for r in rows) for f in sorted({r["family"] for r in rows})},
        source_groups_disjoint=True,
        reference_files=refs,
        rejected=rejected,
        screen="Normalized32-word shingles with>=12distinct words over full source documents; exact normalized8–31word questions with>=6distinct words; exact context hashes; benchmark answers never used, input fields only",
        limitation="Does not prove absence of paraphrases or pretraining overlap",
        dense_feature_bytes_estimate=sum(
            j["prefix_length"] * 8704 * 2 + len(j["boundary"]["input_ids"]) * 16384 * 2 for j in jobs
        ),
    )
    atomic_write(a.output / "manifest.json", info)
    print(json.dumps({k: v for k, v in info.items() if k not in ("reference_files", "rejected")}), flush=True)
    print("rejected", len(rejected), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("documents", "suite", "tokenizers", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--extra-reference", type=Path, nargs="+", default=[])
    build(p.parse_args())
