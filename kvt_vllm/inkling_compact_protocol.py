"""Validate deterministic compact receiver inputs against their full source prompts.

This is a separate contract from full-position cache transfer. It never treats
the shorter receiver token sequence as the original benchmark input.
"""

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def policy(uncapped=False):
    return dict(
        format="inkling-compact-grid-v1",
        block=64,
        keep=8,
        document_tail=1024,
        maximum_document_fraction=None if uncapped else 0.5,
        native_full_if_older_document_tokens_le=56 if uncapped else None,
    )


def positions(length, head):
    require(type(length) is int and type(head) is int and 0 < head <= length, "invalid original prefix")
    return list(range(head)) + [i for i in range(head, length) if (i - head) % 64 >= 56]


def validate(source, physical, mapping, declared):
    require(declared in (policy(), policy(True)), "unsupported compact routing policy")
    pilot.check_plan(source)
    pilot.check_plan(physical)
    require(physical["parent_plan_sha256"] == source["plan_sha256"], "compact parent plan differs")
    require(mapping["plan_sha256"] == physical["plan_sha256"], "compact mapping belongs to another plan")
    require(
        digest(source["quality"]["manifest"]) == digest(physical["quality"]["manifest"]),
        "compact benchmark/gold changed",
    )
    require(
        [j["uid"] for j in source["items"]] == [j["uid"] for j in physical["items"]],
        "compact questions reordered or missing",
    )
    originals = {b["uid"]: b for b in source["quality"]["ledger"]["items"]}
    ledger = {b["uid"]: b for b in physical["quality"]["ledger"]["items"]}
    require(set(mapping["items"]) == {j["uid"] for j in physical["items"]}, "compact state membership differs")
    result = {}
    for original, trial in zip(source["items"], physical["items"], strict=True):
        uid = original["uid"]
        old, before, after = originals[uid], original["boundary"], trial["boundary"]
        ids = old["input_ids"]
        require(
            ids == before["input_ids"] and digest(ids) == old["input_ids_sha256"] == before["input_ids_sha256"],
            "source no longer contains original full input",
        )
        require(
            original["generation"] == trial["generation"] and original["messages"] == trial["messages"],
            "compact generation budget or original messages changed",
        )
        require(
            after == ledger[uid] and digest(after["input_ids"]) == after["input_ids_sha256"], "physical ledger differs"
        )
        h, doc, suffix = (old[k] for k in ("native_head_tokens", "mapped_context_tokens", "native_suffix_tokens"))
        require(h > 0 and doc > 0 and suffix > 0 and h + doc + suffix == len(ids), "invalid original partition")
        tail = min(1024, int(doc * 0.5)) if declared["maximum_document_fraction"] == 0.5 else min(1024, doc)
        older = doc - tail
        cutoff = declared["native_full_if_older_document_tokens_le"]
        native = cutoff is not None and older <= cutoff
        entry = mapping["items"][uid]
        if native:
            require(
                entry.get("route") == "native_small"
                and not entry.get("artifact")
                and entry["original_input_ids_sha256"] == digest(ids),
                "native compact fallback must bypass injection",
            )
            require(after["input_ids"] == ids, "native compact fallback shortened the prompt")
            n, selected, route = 0, [], "native_small"
        else:
            n = h + older
            require(
                original["prefix_length"] == n
                and before["native_head_tokens"] == h
                and before["mapped_context_tokens"] == older
                and before["native_suffix_tokens"] == suffix + tail,
                "source prefix differs from declared fixed tail",
            )
            selected = positions(n, h)
            require(len(selected) > h, "compact grid has no document slot; requires explicitly declared native routing")
            require(
                trial["original_input_ids_sha256"] == digest(ids)
                and trial["original_prefix_length"] == n
                and trial["original_positions"] == selected,
                "compact original-position audit differs",
            )
            expected = [ids[i] for i in selected] + ids[n:]
            require(
                after["input_ids"] == expected
                and trial["prefix_length"] == len(selected)
                and after["native_head_tokens"] == h
                and after["mapped_context_tokens"] == len(selected) - h
                and after["native_suffix_tokens"] == suffix + tail,
                "compact physical input or untouched suffix differs",
            )
            require(
                bool(entry.get("artifact")) and entry.get("route", "compact") == "compact",
                "missing compact target cache",
            )
            t = entry["translation"]
            require(
                not t.get("distilled_embedding_tokens"), "distilled compact route needs a separate declared contract"
            )
            require(
                t["original_source_input_ids_sha256"] == digest(ids)
                and t["original_prefix_sha256"] == digest(ids[:n])
                and t["compact_prefix_sha256"] == digest(expected[: len(selected)])
                and t["native_grid_tokens"] == len(selected)
                and t["original_prefix_tokens"] == n
                and t["mini_projected_tokens"] in (0, n),
                "compact capture provenance differs",
            )
            route = "compact_transfer" if t["mini_projected_tokens"] else "compact_native_control"
        result[uid] = dict(
            route=route,
            original_input_ids_sha256=digest(ids),
            receiver_input_ids_sha256=after["input_ids_sha256"],
            original_prompt_tokens=len(ids),
            receiver_prompt_tokens=len(after["input_ids"]),
            original_document_tokens=doc,
            original_older_document_tokens=older,
            original_prefix_tokens=n,
            physical_prefix_tokens=len(selected),
            native_tail_document_tokens=doc if native else tail,
            fallback_reason="older_document_tokens<=56_after_uncapped1024" if native else None,
        )
    return result
