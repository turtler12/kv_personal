"""Prepare pinned, transfer-bearing Inkling self-study inputs for answer distillation."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from kvt.config.load import load_prompts, to_dict
from kvt.data.prompts import assemble
from kvt_vllm.inkling_periodic_aux import layout_positions
from kvt_vllm.inkling_transfer import digest, file_digest
from scripts.inkling_quality_tokens import content_span, render, token_window
from scripts.inkling_realtext_queries import screen


def read_source(directory):
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    path = directory / "contexts.jsonl"
    expected = next(f for f in manifest["files"] if f["path"] == path.name)
    if file_digest(path) != expected["sha256"] or path.stat().st_size != expected["size"]:
        raise ValueError(f"source data differs from manifest: {path}")
    cfg = load_prompts(manifest["pin"])
    if manifest["provenance"] != to_dict(cfg.provenance):
        raise ValueError(f"source provenance differs from configured pin: {manifest['pin']}")
    rows = [assemble(cfg, json.loads(line)) for line in path.open()]
    return rows, dict(pin=manifest["pin"], contexts_sha256=expected["sha256"],
                      manifest_sha256=file_digest(directory / "MANIFEST.json"))


def messages_for(row):
    history = []
    for m in row.history:
        item = dict(role=m.role, content=m.content)
        if m.reasoning:
            item["reasoning_content"] = m.reasoning
        history.append(item)
    return history + [dict(role="user", content=row.instruction if history else row.context + row.instruction)]


def cap_prompt(row, tokenizer, template, cap):
    """Retain the final question and trim only context using native token offsets."""
    messages = messages_for(row)
    context = row.context
    removed_turns = 0
    original_context_chars = len(context)
    while True:
        text = render(messages, template)
        enc = tokenizer.encode(text, add_special_tokens=False)
        if len(enc.ids) <= cap:
            return messages, text, enc, context, dict(
                removed_history_turns=removed_turns,
                removed_context_characters=original_context_chars - len(context),
            )
        if row.history:
            if len(messages) <= 3:
                raise ValueError("one history exchange exceeds the native training cap")
            messages = messages[2:]
            removed_turns += 2
            continue
        start, _ = content_span(messages, 0, template, text)
        context_tokens = [i for i, (lo, hi) in enumerate(enc.offsets)
                          if lo >= start and hi <= start + len(context)]
        keep = len(context_tokens) - (len(enc.ids) - cap) - 8
        if keep < 1:
            raise ValueError("question alone exceeds the native training cap")
        stop = enc.offsets[context_tokens[keep - 1]][1] - start
        context = context[:stop].rstrip() + "\n\n"
        messages = [dict(role="user", content=context + row.instruction)]


def render_row(row, tokenizers, templates, cap=31744):
    messages, text, encoded, context, trimmed = cap_prompt(row, tokenizers["small"], templates["small"], cap)
    other_text = render(messages, templates["mini"])
    other = tokenizers["mini"].encode(other_text, add_special_tokens=False)
    if text != other_text or encoded.ids != other.ids or encoded.offsets != other.offsets:
        raise ValueError(f"Mini/Small native rendering mismatch: {row.id}")
    head_char, _ = content_span(messages, 0, templates["small"], text)
    if row.history:
        prefix_text = render(messages[:-1], templates["small"])
        if not text.startswith(prefix_text):
            raise ValueError("history is not a native rendered prompt prefix")
        context_end = len(prefix_text)
    else:
        context_end = head_char + len(context)
    head, end, crossing = token_window(encoded.offsets, head_char, context_end)
    older_end = max(head, end - 1024)
    if older_end - head <= 56:
        return None, dict(id=row.id, family=row.family, reason="native_tail_covers_context",
                          context_tokens=end - head, original_prefix_tokens=older_end)
    positions = layout_positions(older_end, head, "periodic8")
    if len(positions) <= head:
        raise ValueError("eligible transfer has no compressed prefix positions")
    ids = encoded.ids
    item = dict(
        uid="inkling-full-answer/" + row.id, source_id=row.id, source_group=row.id.split("#", 1)[0],
        family=row.family, messages=messages, input_ids=ids, input_ids_sha256=digest(ids),
        prompt_sha256=digest(messages), rendered_prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        prompt_tokens=len(ids), native_head_tokens=head, context_end=end, prefix_length=older_end,
        mapped_context_tokens=older_end - head, native_suffix_tokens=len(ids) - older_end,
        compact_positions=positions, compact_prefix_ids=[ids[i] for i in positions],
        native_suffix_ids=ids[older_end:], reasoning_effort="none", token_crossings=crossing,
        source_thinking=row.thinking, trim=trimmed,
    )
    return item, None


def interleave(rows):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    result = []
    for i in range(max(map(len, by_family.values()), default=0)):
        for family in sorted(by_family):
            if i < len(by_family[family]):
                result.append(by_family[family][i])
    return result


def split_groups(rows, train_count=1536, heldout_count=120, pilot_count=256, seed=7316):
    """Reserve complete source groups; each family receives its held-out quota."""
    if not rows or not 0 < pilot_count <= train_count or heldout_count <= 0:
        raise ValueError("require source rows, positive split sizes, and pilot_count <= train_count")
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_group"]].append(row)
    families = sorted({r["family"] for r in rows})
    if heldout_count % len(families):
        raise ValueError("held-out count must divide the represented family count")
    held_groups = set()
    for family in families:
        candidates = sorted((g for g, rs in groups.items() if rs[0]["family"] == family),
                            key=lambda g: digest([seed, g]))
        # Bounded subset-sum keeps all versions of a source together and meets the exact quota.
        quota = heldout_count // len(families)
        possible = {0: ()}
        for group in candidates:
            for count, chosen in sorted(list(possible.items()), reverse=True):
                size = count + len(groups[group])
                if size <= quota and size not in possible:
                    possible[size] = (*chosen, group)
            if quota in possible:
                break
        if quota not in possible:
            raise ValueError(f"cannot reserve {quota} held-out {family} rows by source group")
        held_groups.update(possible[quota])
    held = interleave([r for r in rows if r["source_group"] in held_groups])
    train = interleave([r for r in rows if r["source_group"] not in held_groups])[:train_count]
    if len(held) != heldout_count or len(train) != train_count:
        raise ValueError(f"insufficient transfer-bearing rows: train={len(train)}, heldout={len(held)}")
    if {r["source_group"] for r in train} & {r["source_group"] for r in held}:
        raise ValueError("training/held-out source leakage")
    if {r.get("input_ids_sha256") for r in train if "input_ids_sha256" in r} & {
        r.get("input_ids_sha256") for r in held if "input_ids_sha256" in r
    }:
        raise ValueError("training/held-out rendered prompt leakage")
    for split, cohort in (("heldout", held), ("train", train)):
        for i, row in enumerate(cohort):
            row.update(split=split, split_index=i, pilot=split == "train" and i < pilot_count)
    return held + train


def build(args):
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer_manifest = json.loads((args.tokenizers / "manifest.json").read_text())
    for role in ("mini", "small"):
        for name in ("tokenizer.json", "chat_template.jinja"):
            if file_digest(args.tokenizers / role / name) != tokenizer_manifest["models"][role]["files"][name]["sha256"]:
                raise ValueError(f"released {role} tokenizer artifact changed: {name}")
    tokenizers = {role: Tokenizer.from_file(str(args.tokenizers / role / "tokenizer.json"))
                  for role in ("mini", "small")}
    templates = {role: (args.tokenizers / role / "chat_template.jinja").read_text() for role in tokenizers}
    candidates, exclusions, sources = [], [], []
    source_ids = set()
    for directory in args.source:
        raw, pin = read_source(directory)
        sources.append(pin)
        for row in raw:
            if row.id in source_ids:
                continue
            try:
                item, excluded = render_row(row, tokenizers, templates, args.prompt_cap)
            except ValueError as error:
                exclusions.append(dict(id=row.id, family=row.family, reason=str(error)))
                continue
            if excluded:
                exclusions.append(excluded)
                continue
            item["source_pin"] = pin["pin"]
            item["source_contexts_sha256"] = pin["contexts_sha256"]
            source_ids.add(row.id)
            candidates.append(item)
    print("rendered", len(candidates), "transfer-bearing candidates", flush=True)
    docs = [dict(prompt="\n".join(m["content"] for m in r["messages"])) for r in candidates]
    refs = sorted((args.suite / "plans").glob("*/plan.json")) + args.extra_reference
    if not refs:
        raise ValueError("no frozen evaluation plans supplied for overlap screening")
    collisions, reference_hashes = screen(docs, refs)
    for i, uids in sorted(collisions.items()):
        exclusions.append(dict(id=candidates[i]["source_id"], reason="evaluation_text_overlap", uids=sorted(uids)))
    blocked_groups = {candidates[i]["source_group"] for i in collisions}
    clean = [r for r in candidates if r["source_group"] not in blocked_groups]
    (args.output / "exclusions.json").write_text(json.dumps(exclusions, indent=2) + "\n")
    rows = split_groups(clean, args.train, args.heldout, args.pilot, args.seed)
    data_file = args.output / "prompts.jsonl"
    data_file.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
    manifest = dict(
        format="inkling-full-answer-data-v1", complete=True, teacher_answers_available=False,
        sources=sources, data_file=data_file.name, data_sha256=file_digest(data_file),
        models={role: {k: tokenizer_manifest["models"][role][k] for k in ("repo", "revision")}
                for role in tokenizers},
        tokenizers={role: {name: file_digest(args.tokenizers / role / name)
                           for name in ("tokenizer.json", "chat_template.jinja")} for role in tokenizers},
        policy=dict(native_document_tail=1024, compact_block=64, compact_keep=8,
                    native_bypass_rows=0, reasoning_effort="none", prompt_cap=args.prompt_cap,
                    teacher="native Inkling Small", supervised_answer_cap=1024,
                    supervision="teacher-forced native Small generated token IDs; full-vocabulary forward KL"),
        split=dict(seed=args.seed, train=args.train, heldout=args.heldout, pilot=args.pilot,
                   policy="source-group-disjoint heldout, equal heldout family quotas, round-robin training",
                   ids={name: [r["uid"] for r in rows if r["split"] == name] for name in ("train", "heldout")},
                   pilot_ids=[r["uid"] for r in rows if r["pilot"]]),
        family_counts={name: dict(Counter(r["family"] for r in rows if r["split"] == name))
                       for name in ("train", "heldout")},
        decontamination=dict(reference_sha256=reference_hashes, blocked_source_groups=sorted(blocked_groups),
                             rule="existing screen: exact texts, diverse 32-word shingles, 8–31-word questions"),
        exclusions_sha256=file_digest(args.output / "exclusions.json"),
        total_input_tokens=sum(r["prompt_tokens"] for r in rows),
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("data_sha256", "family_counts", "total_input_tokens")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--tokenizers", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-reference", type=Path, nargs="+", default=[])
    parser.add_argument("--prompt-cap", type=int, default=31744)
    parser.add_argument("--train", type=int, default=1536)
    parser.add_argument("--heldout", type=int, default=120)
    parser.add_argument("--pilot", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7316)
    build(parser.parse_args())
