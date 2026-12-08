"""Offline literal answer-fragment locations; never input to retrieval or generation."""

from __future__ import annotations

import argparse
import bisect
import re
from pathlib import Path

from scripts.inkling_confirmation_run import publish_file, read, save, sha


def inside(span, ranges):
    cursor = span[0]
    for a, b in sorted(ranges):
        if b <= cursor:
            continue
        if a > cursor:
            return False
        cursor = b
        if cursor >= span[1]:
            return True
    return False


def fragments(option, text):
    words = re.findall(r"\w+", option)
    found = []
    covered = []
    for width in range(min(12, len(words)), 2, -1):
        for i in range(len(words) - width + 1):
            phrase = words[i : i + width]
            if sum(len(w) > 3 for w in phrase) < 2:
                continue
            pattern = re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, phrase)) + r"(?!\w)", re.IGNORECASE)
            hits = list(pattern.finditer(text))
            if len(hits) > 12:
                continue
            for hit in hits:
                a, b = hit.span()
                if any(x <= a and b <= y for x, y in covered):
                    continue
                found.append(dict(chars=[a, b], literal=text[a:b], option_words=width))
                covered.append((a, b))
                if len(found) == 40:
                    return found
    return found


def audit(root, baseline, tokenizer):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    bundle = read(root / "runtime-only.json")
    old = read(baseline / "runtime-only.json")
    geometry = read(root / "geometry.json")
    assert bundle["natural"] == old["natural"]
    refs = {r["uid"]: r for r in read(root / "offline-scoring/references.json")}
    rows = []
    for job in bundle["natural"]["plan"]["items"]:
        uid = job["uid"]
        h = job["boundary"]["native_head_tokens"]
        end = job["prefix_length"]
        ids = job["boundary"]["input_ids"][h:end]
        text = tok.decode(ids, skip_special_tokens=False)
        encoded = tok.encode(text, add_special_tokens=False)
        exact = encoded.ids == ids
        ref = refs[uid]
        gold = ref["gold"].strip()
        assert gold in "ABCD" and len(gold) == 1
        option = ref["options"][ord(gold) - ord("A")]
        locations = fragments(option, text)
        if exact:
            starts = [a for a, b in encoded.offsets]
            ends = [b for a, b in encoded.offsets]
            for loc in locations:
                a, b = loc["chars"]
                span = [h + bisect.bisect_right(ends, a), h + bisect.bisect_left(starts, b)]
                loc.update(
                    original_token_range=span,
                    old3072_native_evidence=inside(span, old["freeze"][uid]["spans"]),
                    new8192_native_evidence=inside(span, bundle["freeze"][uid]["spans"]),
                    new_bounded_donor=inside(span, geometry[uid]["source_spans"]),
                    new_dropped_by_both=inside(span, geometry[uid]["dropped_by_both"]),
                )
        for loc in locations:
            a, b = loc["chars"]
            loc["surrounding_excerpt"] = text[max(0, a - 200) : min(len(text), b + 200)]
        rows.append(
            dict(
                uid=uid,
                question=ref["question"],
                correct_option_letter=gold,
                correct_option_text=option,
                original_context_token_range=[h, end],
                decoded_document_sha256=__import__("hashlib").sha256(text.encode()).hexdigest(),
                exact_token_roundtrip=exact,
                literal_matches=locations,
                semantic_fact_omission_proven=False,
                interpretation="Exact literal fragments of the correct option; overlap is not an entailment or causal omission proof. Empty matches require semantic review.",
            )
        )
    out = root / "posthoc-evidence-audit.json"
    save(
        out,
        dict(
            scope="offline-only answer-fragment coverage audit",
            rows=rows,
            model_queries=0,
            used_by_selector=False,
            policy_changed=False,
            runtime_sha256=sha(root / "runtime-only.json"),
            baseline_runtime_sha256=sha(baseline / "runtime-only.json"),
            geometry_sha256=sha(root / "geometry.json"),
            reference_sha256=sha(root / "offline-scoring/references.json"),
        ),
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--archive")
    a = p.parse_args()
    out = audit(a.root, a.baseline, a.tokenizer)
    if a.archive:
        publish_file(out, a.archive.rstrip("/") + "/posthoc-evidence-audit.json")
