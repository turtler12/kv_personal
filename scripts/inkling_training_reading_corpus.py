"""Freeze document-disjoint natural reading questions from pinned training splits."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from kvt_vllm.inkling_pilot import _job, freeze_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_quality_tokens import content_span, render, token_window
from scripts.inkling_realtext_queries import query, screen

FORMAT = "inkling-training-queries-v4"


def sh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def source(f):
    return dict(
        file=f.name,
        revision=f.relative_to(next(p for p in f.parents if p.name == "snapshots")).parts[0],
        sha256=file_digest(f),
    )


def sample_sources(cache, seed):
    quality = next((cache / "datasets--tasksource--QuALITY").glob("snapshots/**/data/train-*.parquet"))
    contract = next((cache / "datasets--kiddothe2b--contract-nli").glob("snapshots/**/train/*.parquet"))
    wiki = sorted((cache / "datasets--Salesforce--wikitext").glob("snapshots/**/wikitext-103-raw-v1/train-*.parquet"))
    pins = {str(p): source(p) for p in (quality, contract, *wiki)}
    rows = defaultdict(list)
    human = defaultdict(list)
    for r in pq.read_table(quality).to_pylist():
        if r["gold_label"] in [1, 2, 3, 4] and len(r["options"]) == 4:
            human[r["article_id"]].append(r)
    for d, qs in human.items():
        r = min(qs, key=lambda x: digest([seed, x["question_unique_id"]]))
        opts = "\n".join(f"{chr(65 + i)}. {s}" for i, s in enumerate(r["options"]))
        question = f"{r['question'].strip()}\n{opts}\nAnswer with the letter of the best option."
        rows["quality_train"].append(
            dict(
                id="quality-" + str(d),
                context=r["article"].strip(),
                question=question,
                gold=chr(64 + r["gold_label"]),
                question_id=r["question_unique_id"],
                source=pins[str(quality)],
            )
        )
    for t in sorted(
        set(pq.read_table(contract, columns=["premise"]).column(0).to_pylist()), key=lambda x: digest([seed, sh(x)])
    )[:100]:
        rows["legal_train"].append(dict(id="contract-" + sh(t)[:22], context=t.strip(), source=pins[str(contract)]))
    for file in wiki:
        lines = []
        title = None
        for b in pq.ParquetFile(file).iter_batches(batch_size=8192, columns=["text"]):
            for raw in b.column(0).to_pylist():
                t = raw.strip()
                if re.fullmatch(r"= (?![=]).+? (?<!=)=", t):
                    if title and len(" ".join(lines)) >= 6500:
                        ctx = "\n".join(lines)
                        rows["wiki_train"].append(
                            dict(id="wiki-" + sh(title)[:22], context=ctx, source=pins[str(file)])
                        )
                    title = t
                    lines = [t]
                    continue
                if t and title:
                    lines.append(t)
            if len(rows["wiki_train"]) >= 165:
                break
        if len(rows["wiki_train"]) >= 165:
            break
    for family in rows:
        rows[family] = sorted(rows[family], key=lambda x: digest([seed, x["id"]]))
    return rows, pins


def build(a):
    candidates, pins = sample_sources(a.cache, a.seed)
    m = json.loads((a.tokenizers / "train-manifest.json").read_text())["tokenizer_manifest"]["models"]
    toks = {}
    for role in ("small", "mini"):
        root = a.tokenizers / role.title()
        for name in ("tokenizer.json", "chat_template.jinja"):
            assert file_digest(root / name) == m[role]["files"][name]["sha256"]
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        toks[role] = (tok, (root / "chat_template.jinja").read_text())
    tok, template = toks["small"]
    pool = []
    for family, records in candidates.items():
        for i, d in enumerate(records):
            ids = tok.encode(d["context"], add_special_tokens=False).ids
            if len(ids) < 768:
                continue
            natural = family == "quality_train"
            if natural and len(ids) > 16384:
                continue
            ctx = d["context"] if natural else tok.decode(ids[: [4096, 8192, 12288][i % 3]], skip_special_tokens=False)
            if natural:
                question, gold, kind = d["question"], d["gold"], "human_comprehension_multiple_choice"
            else:
                try:
                    question, gold, offset, kind = query(ctx, i, family)
                except ValueError:
                    continue
            pool.append(
                dict(
                    **{k: v for k, v in d.items() if k not in ("context", "question", "gold")},
                    family=family,
                    context=ctx,
                    question=question,
                    gold=gold,
                    kind=kind,
                    prompt=ctx + "\n\n" + question,
                )
            )
    refs = sorted((a.suite / "plans").glob("*/plan.json")) + a.extra_reference
    assert len(refs) >= 13
    collisions, ref_hashes = screen(pool, refs)
    eligible = defaultdict(list)
    for i, d in enumerate(pool):
        if i not in collisions:
            eligible[d["family"]].append(d)
    requested = {"quality_train": 72, "wiki_train": 64, "legal_train": 24}
    chosen = []
    for fam, n in requested.items():
        chosen.extend(eligible[fam][:n])
    seen = {d["id"] for d in chosen}
    reserve = [d for g in eligible.values() for d in g if d["id"] not in seen]
    chosen.extend(sorted(reserve, key=lambda d: digest([a.seed, "reserve", d["id"]]))[: 160 - len(chosen)])
    assert len({d["id"] for d in chosen}) == 160
    # Each family contributes approximately one fifth of its source documents to calibration.
    families = defaultdict(list)
    for d in chosen:
        families[d["family"]].append(d)
    calibrate = set()
    for g in families.values():
        calibrate.update(
            d["id"] for d in sorted(g, key=lambda d: digest([a.seed, "split", d["id"]]))[: round(len(g) * 0.2)]
        )
    jobs = []
    rows = []
    for i, d in enumerate(sorted(chosen, key=lambda d: digest([a.seed, "order", d["id"]]))):
        split = "calibration" if d["id"] in calibrate else "fit"
        ctx, question, gold = d["context"], d["question"], d["gold"]
        messages = [dict(role="user", content=ctx + "\n\n" + question)]
        rendered = render(messages, template)
        first, _ = content_span(messages, 0, template, rendered)
        continuation = gold if i % 2 else ""
        # Teacher-forced final tokens are training supervision. They occur strictly after the document.
        full = rendered + continuation
        enc = tok.encode(full, add_special_tokens=False)
        alt = toks["mini"][0].encode(render(messages, toks["mini"][1]) + continuation, add_special_tokens=False)
        assert enc.ids == alt.ids and tok.decode(enc.ids, skip_special_tokens=False) == full
        h, end, _ = token_window(enc.offsets, first, first + len(ctx) + 2)
        assert h == 12
        boundary = end - min(64, (end - h) // 2)
        uid = f"inkling-reading-v4/{split}/{d['id']}"
        b = dict(
            uid=uid,
            input_ids=enc.ids,
            input_ids_sha256=digest(enc.ids),
            prompt_tokens=len(enc.ids),
            eval_id="reading_distillation",
            native_head_tokens=h,
            native_suffix_tokens=len(enc.ids) - boundary,
            mapped_context_tokens=boundary - h,
            prompt_sha256=digest(messages),
            rendered_prompt_sha256=sh(full),
            reasoning_effort="none",
            mini_small_exact_match=True,
        )
        jobs.append(_job(uid, b, dict(temperature=0, seed=42, max_tokens=1), item_id=uid, messages=messages))
        rows.append(
            dict(
                uid=uid,
                source_id=d["id"],
                family=d["family"],
                source_units=[dict(group=d["id"], **d["source"])],
                split=split,
                context=ctx,
                question=question,
                gold=gold,
                kind=d["kind"],
                gold_token_span=None,
                position_sampling="uniform",
                teacher_forced_continuation=continuation,
                context_sha256=sh(ctx),
                source_prompt_sha256=sh(d["prompt"]),
                input_ids_sha256=digest(enc.ids),
            )
        )
    groups = {s: [r["uid"] for r in rows if r["split"] == s] for s in ("fit", "calibration")}
    assert {r["context_sha256"] for r in rows if r["split"] == "fit"}.isdisjoint(
        r["context_sha256"] for r in rows if r["split"] == "calibration"
    )
    plan = freeze_plan(
        dict(
            kind="quality",
            synthetic=False,
            split="training_capture",
            items=jobs,
            training_queries=dict(format=FORMAT, **groups),
            repair_policy=dict(document_tail_tokens=64, native_head_tokens=12),
            quality=dict(
                manifest=dict(items=[dict(uid=r["uid"], eval_id="reading_distillation", gold=r["gold"]) for r in rows])
            ),
        )
    )
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_write(a.output / "capture-plan.json", plan)
    f = a.output / "questions.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = dict(
        format=FORMAT,
        plan_sha256=plan["plan_sha256"],
        questions_sha256=file_digest(f),
        seed=a.seed,
        **{s: len(g) for s, g in groups.items()},
        actual_lengths=[len(j["boundary"]["input_ids"]) for j in jobs],
        sources=pins,
        reference_files=ref_hashes,
        sources_by_family={k: len(v) for k, v in families.items()},
        rejected_source_documents=len(collisions),
        input_candidates=len(pool),
        fit_cal_source_disjoint=True,
        pretraining_only=True,
        position_sampling="uniform",
        teacher_forced_examples=sum(bool(r["teacher_forced_continuation"]) for r in rows),
    )
    atomic_write(a.output / "manifest.json", report)
    print(
        {
            k: v
            for k, v in report.items()
            if k in ("fit", "calibration", "sources_by_family", "rejected_source_documents", "teacher_forced_examples")
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "tokenizers", "suite", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--extra-reference", nargs="+", type=Path, default=[])
    p.add_argument("--seed", type=int, default=357023)
    build(p.parse_args())
