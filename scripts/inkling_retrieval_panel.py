"""Generate disjoint, selector-free exact-retrieval probes for development.

The key/value pairs, target placement and filler depend only on split and seed.
The evaluated document is never shortened or reordered during model execution.
These probes have their own exact-string score and never enter the official macro.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm.inkling_pilot import _job, check_plan, freeze_plan
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_quality_tokens import content_span, render, token_window


def nonce(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def content(split, index, kind, target_tokens, tokenizer):
    rng = random.Random(nonce("inkling-associative-v2", split, index, kind, target_tokens))
    key = nonce(split, index, "reference")[:8]
    other = nonce(split, index, "secondary")[:8]
    items = rng.sample(range(100000, 1000000), 1200)
    gold, decoy = map(str, items[:2])
    available = iter(items[2:])
    header = "The following dated records come from a municipal inventory. Keep every reference distinct.\n"
    if kind == "binding":
        facts = [f"Reference {key} has confirmation number {gold}."]
        question = f"What is the confirmation number for reference {key}?"
    elif kind == "revision":
        facts = [
            f"The earlier confirmation for reference {key} was {decoy}.",
            f"A later notice changes reference {key} to confirmation {gold}; this replaces the earlier entry.",
        ]
        question = f"What is the most recent confirmation number for reference {key}?"
    elif kind == "two_hop":
        facts = [
            f"Mailbox {key} is assigned to reference {other}.",
            f"Reference {other} has confirmation number {gold}.",
        ]
        question = f"Which confirmation number belongs to the reference assigned to mailbox {key}?"
    else:
        raise ValueError(kind)
    districts = ["east", "west", "north", "south", "central", "river", "harbor", "hill"]
    nouns = ["library", "signal", "pump", "park", "transit", "water", "street", "clinic"]
    filler = []
    while True:
        # Measure full text, including tokenizer joins, before freezing the original.
        for _ in range(8):
            ref = f"{rng.getrandbits(32):08x}"
            if ref in {key, other}:
                continue
            filler.append(
                f"Reference {ref} has confirmation number {next(available)}. It belongs to the {rng.choice(districts)} {rng.choice(nouns)} office."
            )
        if len(tokenizer.encode(header + "\n".join(filler), add_special_tokens=False).ids) >= target_tokens:
            break
    fractions = (
        ([0.17, 0.43, 0.71, 0.84][index % 4],)
        if len(facts) == 1
        else ((0.16, 0.43), (0.39, 0.71), (0.14, 0.78), (0.28, 0.84))[index % 4]
    )
    for part, fraction in reversed(list(zip(facts, fractions, strict=True))):
        filler.insert(int(len(filler) * fraction), part)
    document = header + "\n".join(filler)
    assert document.count(gold) == 1
    return document, question + " Reply with only the six-digit number.", gold


def correct(text, gold):
    """Require the expected six-digit value in the parsed final and reject competing IDs."""
    return set(re.findall(r"(?<!\d)\d{6}(?!\d)", text or "")) == {gold}


def build(root, output, split, per_kind, tail):
    refs = json.loads((root / "manifest.json").read_text())["models"]
    toks = {}
    for model in ("mini", "small"):
        for name, ref in refs[model]["files"].items():
            assert hashlib.sha256((root / model / name).read_bytes()).hexdigest() == ref["sha256"]
        tok = Tokenizer.from_file(str(root / model / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        toks[model] = (tok, (root / model / "chat_template.jinja").read_text())
    rows = []
    jobs = []
    for index in range(per_kind):
        for kind in ("binding", "revision", "two_hop"):
            goal = (2048, 8192, 16384, 4096)[index % 4]
            doc, query, gold = content(split, index, kind, goal, toks["small"][0])
            uid = f"inkling-retrieval-{split}/{kind}/{index}"
            messages = [dict(role="user", content=doc + "\n\n" + query)]
            text = render(messages, toks["small"][1])
            first, _ = content_span(messages, 0, toks["small"][1], text)
            raw = toks["small"][0].encode(text, add_special_tokens=False)
            other = toks["mini"][0].encode(render(messages, toks["mini"][1]), add_special_tokens=False)
            assert raw.ids == other.ids and toks["small"][0].decode(raw.ids, skip_special_tokens=False) == text
            head, end, _ = token_window(raw.offsets, first, first + len(doc) + 2)
            assert head == 12
            native = min(tail, (end - head) // 2)
            prefix = end - native
            gstart = text.index(gold, first)
            covered = [i for i, (a, b) in enumerate(raw.offsets) if a < gstart + len(gold) and b > gstart]
            assert covered and max(covered) < end and min(covered) >= head
            b = dict(
                uid=uid,
                input_ids=raw.ids,
                input_ids_sha256=digest(raw.ids),
                prompt_tokens=len(raw.ids),
                eval_id="synthetic_retrieval",
                native_head_tokens=head,
                native_suffix_tokens=len(raw.ids) - prefix,
                mapped_context_tokens=prefix - head,
                prompt_sha256=digest(messages),
                rendered_prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                reasoning_effort="none",
                mini_small_exact_match=True,
            )
            job = _job(
                uid,
                b,
                dict(
                    temperature=0,
                    seed=42,
                    max_tokens=192,
                    reasoning_effort="none",
                    chat_template_kwargs={"reasoning_effort": "none"},
                ),
                item_id=uid,
                messages=messages,
            )
            rows.append(
                dict(
                    uid=uid,
                    kind=kind,
                    split=split,
                    context=doc,
                    question=query,
                    gold=gold,
                    input_ids_sha256=b["input_ids_sha256"],
                    gold_token_span=[min(covered), max(covered) + 1],
                    in_translated_prefix=max(covered) < prefix,
                    nominal_tokens=goal,
                )
            )
            jobs.append(job)
    plan = freeze_plan(
        dict(
            kind="quality",
            items=jobs,
            repair_policy={"document_tail_tokens": tail, "native_head_tokens": 12},
            synthetic=True,
            split=split,
            quality={
                "manifest": {"items": [dict(uid=r["uid"], eval_id="synthetic_retrieval", gold=r["gold"]) for r in rows]}
            },
        )
    )
    check_plan(plan)
    output.mkdir(parents=True, exist_ok=True)
    atomic_write(output / f"{split}-tail{tail}-plan.json", plan)
    with (output / f"{split}-tail{tail}-gold.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(split, len(rows), plan["plan_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("fit", "dev", "confirmation"), required=True)
    p.add_argument("--per-kind", type=int, default=4)
    p.add_argument("--tail", type=int, default=64)
    a = p.parse_args()
    build(a.tokenizers, a.output, a.split, a.per_kind, a.tail)
