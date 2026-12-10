"""Locate LoCoMo's annotated dialogue turns in the actual translated and native token ranges."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from kvt.evals.benches.locomo import CATEGORY, LOCOMO_SHA256
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha

ROLES = {"mini": "small", "transfer": "mapped", "small": "big"}


def locate_turns(conversation, messages, prompt):
    # Adjacent turns of one speaker across a session boundary share a formatted
    # message. Record that entire message, including the date and photo caption.
    history = []
    sessions = sorted(int(k.split("_")[1]) for k in conversation if re.fullmatch(r"session_\d+", k))
    for session in sessions:
        for turn in conversation[f"session_{session}"]:
            if not history or history[-1][0] != turn["speaker"]:
                history.append((turn["speaker"], []))
            history[-1][1].append(turn)
    if history[-1][0] == history[0][0]:
        history.pop()
    assert len(history) == len(messages)
    out = {}
    cursor = 0
    for (speaker, turns), msg in zip(history, messages, strict=True):
        assert msg["role"] == ("user" if speaker == history[0][0] else "assistant")
        content = msg["content"]
        start = prompt.find(content, cursor)
        assert start >= 0, ("missing rendered turn", turns[0]["dia_id"])
        cursor = start + len(content)
        for turn in turns:
            assert turn["text"] in content
            if "blip_caption" in turn:
                assert turn["blip_caption"] in content
            assert turn["dia_id"] not in out
            out[turn["dia_id"]] = (start, cursor)
    return out


def summarize(rows):
    return dict(
        n=len(rows),
        documents=len({r["document"] for r in rows}),
        scores={arm: mean(r["scores"][arm] for r in rows) for arm in ROLES},
        capped={arm: sum(r["capped"][arm] for r in rows) for arm in ROLES},
    )


def run(a):
    assert sha(a.dataset) == LOCOMO_SHA256
    source = {d["sample_id"]: d for d in read(a.dataset)}
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    plan = read(a.plan)
    with a.paired.open() as f:
        ledger = [r for line in f if '"locomo@off"' in line and (r := json.loads(line))["dataset"] == "locomo@off"]
    jobs = {j["uid"]: j for j in plan["items"]}
    assert len(ledger) == len({r["uid"] for r in ledger}) == len(jobs) == 100

    def dec(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    rows = []
    for r in ledger:
        uid = r["uid"]
        doc, index = r["doc"].removeprefix("document:"), int(uid.rsplit("-", 1)[1])
        assert uid == f"locomo@off:{doc}-{index}"
        sample = source[doc]
        qa = sample["qa"][index]
        j = jobs[uid]
        b = j["boundary"]
        n, h = j["prefix_length"], b["native_head_tokens"]
        ids = b["input_ids"]
        assert n == r["actual_translated_prefix_tokens"] and r["original_input_ids_sha256"] == b["input_ids_sha256"]
        assert qa["question"] in r["question"] and j["messages"][-1]["content"] == r["question"]
        head, prefix, tail = dec(ids[:h]), dec(ids[:n]), dec(ids[n:])
        prompt = dec(ids)
        assert prompt == prefix + tail and prompt.startswith(head)
        loc = locate_turns(sample["conversation"], j["messages"][:-1], prompt)
        evidence = list(dict.fromkeys(re.findall(r"D\d+:\d+", " ".join(map(str, qa["evidence"])))))
        placement = {}
        for turn in evidence:
            if turn not in loc:
                placement[turn] = "unresolved"
                continue
            l, u = loc[turn]
            if len(head) <= l and u <= len(prefix):
                placement[turn] = "translated"
            elif u <= len(head) or l >= len(prefix):
                placement[turn] = "native"
            else:
                placement[turn] = "crossing"
        labels = set(placement.values())
        if not labels:
            group = "no annotated turns"
        elif "unresolved" in labels:
            group = "unresolved annotation"
        elif len(labels) == 1 and "crossing" not in labels:
            group = "all annotated turns " + next(iter(labels))
        else:
            group = "mixed or boundary-crossing"
        rows.append(
            dict(
                uid=uid,
                document=doc,
                category=CATEGORY[str(qa["category"])],
                evidence_group=group,
                evidence=placement,
                head=h,
                boundary=n,
                original_tokens=len(ids),
                scores={role: r["answers"][k]["score"] for role, k in ROLES.items()},
                capped={role: r["answers"][k]["finish"] == "length" for role, k in ROLES.items()},
            )
        )
    dest = dict(
        complete=True,
        n=len(rows),
        source=sha(a.dataset),
        tokenizer=sha(a.tokenizer),
        plan=sha(a.plan),
        official_rows_sha256=digest(ledger),
        definition="Source-annotated turns located in the complete rendered chat message, including date and photo caption. Other messages can contain redundant evidence. Category 5 is adversarial.",
        counts=dict(Counter(r["evidence_group"] for r in rows)),
        rows=rows,
    )
    for key in ["evidence_group", "category"]:
        dest[key] = {k: summarize([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
    dest["answerable_all_mapped"] = summarize(
        [r for r in rows if r["category"] != "adversarial" and r["evidence_group"] == "all annotated turns translated"]
    )
    save(a.output, dest)
    for k, val in dest["evidence_group"].items():
        print(k, val)
    print("Answerable all mapped", dest["answerable_all_mapped"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["plan", "paired", "tokenizer", "dataset", "output"]:
        parser.add_argument("--" + k, type=Path, required=True)
    run(parser.parse_args())
