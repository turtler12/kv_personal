"""Identify the actual conversation turns quoted in each native and transferred MRCR output."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from scripts.inkling_official_inventory import read, save, sha

WORD = re.compile(r"\w+", re.UNICODE)
ROLES = {"mini": "small", "small": "big", "transfer": "mapped"}


def words(text):
    return tuple(WORD.findall(text.casefold()))


def grams(tokens, k=8):
    return {tokens[i : i + k] for i in range(len(tokens) - k + 1)}


def identify(answers, target, raw):
    counts = Counter(g for a in answers for g in a)
    unique = [{g for g in a if counts[g] == 1} for a in answers]
    assert len(unique[target]) >= 4
    text = grams(words(raw))
    coverage = [len(text & g) / len(g) if len(g) >= 4 else 0 for g in unique]
    copied = [i for i, c in enumerate(coverage) if c >= 0.5]
    if target in copied:
        label = "target and another turn" if len(copied) > 1 else "target"
    elif copied:
        label = "another turn"
    else:
        label = "no half-turn quotation"
    best = max(range(len(coverage)), key=coverage.__getitem__)
    return dict(
        classification=label,
        target_coverage=coverage[target],
        best_turn=best if coverage[best] > 0 else None,
        best_coverage=coverage[best],
        copied_turns=copied,
        target_unique_grams=len(unique[target]),
        target_grams_seen=len(unique[target] & text),
    )


def run(a):
    jobs = {}
    for path in a.plans:
        plan = read(path)
        for j in plan["items"]:
            assert j["uid"] not in jobs
            jobs[j["uid"]] = j
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    allrows = {}
    with a.paired.open() as f:
        for line in f:
            if '"mrcr@off"' in line:
                row = json.loads(line)
                if row["dataset"] == "mrcr@off":
                    assert row["uid"] not in allrows
                    allrows[row["uid"]] = row
    assert len(allrows) == 100 and allrows.keys() == jobs.keys()
    results = []
    for uid, j in jobs.items():
        row = allrows[uid]
        b = j["boundary"]
        ids = b["input_ids"]
        n = j["prefix_length"]
        assert row["original_input_ids_sha256"] == b["input_ids_sha256"] and row["actual_translated_prefix_tokens"] == n
        q = j["messages"][-1]["content"]
        assert q == row["question"]
        prefix = re.search(r"\bprepend\s+(\S+)\s+to\b", q, re.I).group(1)
        gold = row["gold"]
        assert gold.startswith(prefix)
        target_words = words(gold[len(prefix) :])
        turns = [(i, words(m["content"])) for i, m in enumerate(j["messages"][:-1]) if m["role"] == "assistant"]
        matches = [k for k, (_, t) in enumerate(turns) if t == target_words]
        assert len(matches) == 1, (uid, len(matches))
        target = matches[0]
        allgrams = [grams(t) for _, t in turns]
        assert len(allgrams[target]) > 0
        h, end = b["mapped_token_slice"]
        context = [
            grams(words(tokenizer.decode(ids[lo:hi], skip_special_tokens=False))) for lo, hi in [(h, n), (n, end)]
        ]
        regions = [len(allgrams[target] & z) / len(allgrams[target]) for z in context]
        parent = j["messages"][turns[target][0] - 1]["content"]
        arm = {}
        for name, internal in ROLES.items():
            ans = row["answers"][internal]
            found = identify(allgrams, target, ans.get("raw_output_text") or ans["answer_raw"] or "")
            same = [
                i
                for i in found["copied_turns"]
                if i != target and words(j["messages"][turns[i][0] - 1]["content"]) == words(parent)
            ]
            arm[name] = dict(
                **found,
                gold_score=ans["score"],
                cap=ans["finish"] == "length",
                final_present=bool(ans["answer_raw"]),
                copied_other_turn_from_same_request=bool(same),
            )
        results.append(
            dict(
                uid=uid,
                prompt_tokens=len(ids),
                target_turn=target,
                conversation_assistant_turns=len(turns),
                target_word_count=len(target_words),
                target_gram_fraction_mapped_region=regions[0],
                target_gram_fraction_native_document_tail=regions[1],
                answers=arm,
            )
        )
    summary = {}
    for key in ROLES:
        data = [r["answers"][key] for r in results]
        summary[key] = dict(
            classes=dict(Counter(x["classification"] for x in data)),
            capped=sum(x["cap"] for x in data),
            zero_unique_target_grams=sum(x["target_grams_seen"] == 0 for x in data),
            copied_wrong_turn_same_request=sum(x["copied_other_turn_from_same_request"] for x in data),
        )
    save(
        a.output,
        dict(
            n=100,
            scope="Retrospective MRCR diagnostic. Full generated text, including analysis. Each turn is represented by its 8-word sequences unique among this conversation's assistant turns. A half-turn quotation covers at least half of its unique sequences. The official scores are preserved separately.",
            plans=[sha(p) for p in a.plans],
            tokenizer=sha(a.tokenizer),
            summary=summary,
            rows=results,
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans", type=Path, nargs="+", required=True)
    for k in ("paired", "tokenizer", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
