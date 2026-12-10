"""Compare fixed, equal-cost contiguous Small reads with and without true Mini value memory."""

import argparse
import copy
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, token_features
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_decoder_queue import matched_evaluation
from scripts.inkling_dev_grid_memory import compact_plan, full_mini_projection
from scripts.inkling_fixed_block_resume import available
from scripts.inkling_official_dev_screen import checked_load, decode
from scripts.inkling_official_inventory import read, save, sha


def span_groups(n, head, positions, layout):
    """Distribute original tokens in order across the non-opening memory slots."""
    slots = len(positions) - head
    assert slots > 0 and n - head >= slots
    owner = torch.arange(n)
    chunks = [(head, n, head, slots)]
    if layout == "span128":
        chunks = []
        past = head
        for start in range(head, n, 1024):
            stop = min(n, start + 1024)
            count = int(((positions >= start) & (positions < stop)).sum())
            chunks.append((start, stop, past, count))
            past += count
        assert past == len(positions)
    else:
        assert layout == "bookends8"
    for start, stop, offset, count in chunks:
        owner[start:stop] = (offset + torch.arange(stop - start) * count // (stop - start)) if count else offset - 1
    assert owner[-1] == len(positions) - 1 and torch.all(owner[1:] >= owner[:-1])
    return owner


def fractional_tail(original, numerator, denominator):
    """Increase Small's final contiguous document span by a length-only rule."""
    pilot.check_plan(original)
    assert 0 < numerator < denominator
    plan = copy.deepcopy(original)
    del plan["plan_sha256"]
    plan["prior_tail_plan_sha256"] = original["plan_sha256"]
    plan["repair_policy"] = dict(numerator=numerator, denominator=denominator, keep_existing_tail=True)
    rows = []
    for j in plan["items"]:
        boundary = j["boundary"]
        h = boundary["native_head_tokens"]
        start, stop = boundary["mapped_token_slice"]
        prior = j["repair"]["native_recomputed_original_tokens"]
        doc_length = boundary["mapped_context_tokens"] + prior
        assert start == h and stop - start == doc_length and stop - prior == j["prefix_length"]
        tail = max(prior, doc_length * numerator // denominator)
        n = stop - tail
        boundary.update(mapped_context_tokens=n - h, native_suffix_tokens=len(boundary["input_ids"]) - n)
        j.update(prefix_length=n, source_artifact="mini-" + digest(boundary["input_ids"][:n]))
        j["repair"] = dict(
            native_recomputed_original_tokens=tail,
            source_prefix_tokens=n,
            native_recomputed_document_fraction=tail / doc_length,
            input_ids_unchanged=True,
        )
        assert 0 < n - h and h + boundary["mapped_context_tokens"] + boundary["native_suffix_tokens"] == len(
            boundary["input_ids"]
        )
        rows.append(boundary)
    ledger = plan["quality"]["ledger"]
    ledger["items"] = rows
    ledger["n"] = len(rows)
    if "ledger_sha256" in ledger:
        ledger["ledger_sha256"] = digest({k: v for k, v in ledger.items() if k != "ledger_sha256"})
    return pilot.freeze_plan(plan)


def project(a):
    """Extract the genuine, already-frozen Mini activations once, before decoding."""
    orig, exp, meta = read(a.plan), read(a.exports), read(a.weights / "index.json")
    pilot.check_plan(orig)
    assert meta["complete"] and sha(a.weights / "weights.pt") == meta["weights_sha256"]
    w = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    assert exp["complete"] and exp["plan_sha256"] == orig["plan_sha256"]
    assert w["key"].count_nonzero() == 0
    a.output.mkdir(parents=True, exist_ok=False)
    entries = {}
    for j, row in zip(orig["items"], exp["records"], strict=True):
        n = j["prefix_length"]
        emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        checksum = digest(j["boundary"]["input_ids"][:n])
        assert row["uid"] == j["uid"] and emb["prefix_sha256"] == checksum
        file = a.output / (digest(j["uid"]) + ".pt")
        torch.save(full_mini_projection(row, emb, w["projection"], n), file)
        entries[j["uid"]] = dict(file=file.name, sha256=sha(file), original_sha256=checksum)
    save(
        a.output / "manifest.json",
        dict(
            complete=True,
            plan_sha256=orig["plan_sha256"],
            entries=entries,
            mini_identity=exp["mini"]["identity"],
            weight_index=sha(a.weights / "index.json"),
            source=sha(a.exports),
        ),
    )


def prepare(engine, a, orig, layout, w, source, *, source_plan=None, label=None):
    llm, info = engine
    source_plan = orig if source_plan is None else source_plan
    label = layout if label is None else label
    dest = a.output / label
    physical = compact_plan(orig, Tokenizer.from_file(str(a.model / "tokenizer.json")), layout=layout)
    matched_evaluation(orig, physical)
    save(dest / "plan.json", physical)
    variants = {}
    for mode in ("native", "value"):
        name = f"{label}-{mode}"
        recipe = dict(
            name=name,
            layout=layout,
            selector=False,
            source=sha(a.features / "manifest.json"),
            weight_index_sha256=source["weight_index"] if mode == "value" else None,
            code_sha256=sha(Path(__file__)),
            plan_sha256=physical["plan_sha256"],
        )
        save(dest / name / "variant.json", dict(recipe=recipe))
        save(dest / name / "plan.json", physical)
        variants[mode] = dict(plan_sha256=physical["plan_sha256"], mapper_digest=digest(recipe), items={})
    root = a.output / "small"
    for j, o, original_capture in zip(physical["items"], orig["items"], source_plan["items"], strict=True):
        uid = j["uid"]
        ids = j["boundary"]["input_ids"][: j["prefix_length"]]
        n = o["prefix_length"]
        h = o["boundary"]["native_head_tokens"]
        ref = source["entries"][uid]
        p = a.features / ref["file"]
        original_ids = original_capture["boundary"]["input_ids"]
        captured_n = original_capture["prefix_length"]
        assert original_ids == o["boundary"]["input_ids"] and uid == original_capture["uid"] and n <= captured_n
        assert sha(p) == ref["sha256"] and ref["original_sha256"] == digest(original_ids[:captured_n])
        z = torch.load(p, mmap=True, weights_only=True)
        pos = torch.tensor(j["original_positions"])
        assert z.shape == (captured_n, 64) and z.dtype == torch.bfloat16
        groups = group_indices(n, h, pos) if layout == "periodic8" else span_groups(n, h, pos, layout)
        phi = token_features(z[:n], pos, groups)
        raw = "span-" + digest([label, uid, ids])
        raw, existing = available(root, raw, info["identity"], ids)
        if existing is None:
            pilot.native_generate(
                llm, ids, {}, transfer=dict(inkling_action="capture", inkling_artifact=raw), capture=True
            )
            pilot.wait_capture_receipts(root, raw, 8)
        envs = read_envelopes(root, raw, info["identity"], ids)
        for mode in ("native", "value"):
            art = raw if mode == "native" else "val-" + digest([label, uid, ids, source["weight_index"]])
            if mode == "value":
                for rank, env in enumerate(envs):
                    for b in range(8):
                        vals = env["snapshot"]["states"][6 * b + 5]["groups"]
                        k, v = (vals[s].flatten(1) for s in ("cached_k", "cached_v"))
                        init = torch.stack([k, v], 1)
                        cell = b * 8 + rank
                        fit = apply_weights(phi, init, h, w["key"][cell], w["value"][cell])
                        assert torch.equal(fit[:, 0], k) and torch.equal(fit[:h, 1], v[:h])
                        v.copy_(fit[:, 1])
                art, receipts = available(root, art, info["identity"], ids)
                if receipts is None:
                    receipts = save_translated(root, art, envs)["rank_receipts"]
            else:
                receipts = [env["rank_receipt"] for env in envs]
            variants[mode]["items"][uid] = dict(
                artifact=art,
                rank_receipts=receipts,
                translation=dict(
                    source_identity=source["mini_identity"] if mode == "value" else info["identity"],
                    target_identity=info["identity"],
                    original_prefix_sha256=digest(original_ids[:n]),
                    feature_capture_prefix_sha256=ref["original_sha256"],
                    mini_projected_tokens=n if mode == "value" else 0,
                    native_prefix_tokens=len(ids),
                ),
            )
    for mode, obj in variants.items():
        name = f"{label}-{mode}"
        save(dest / name / "mapping.json", obj)
        case = a.output / name
        case.mkdir(exist_ok=True)
        link = case / name
        if not link.exists():
            link.symlink_to(dest / name, target_is_directory=True)
        assert link.resolve() == (dest / name).resolve()
        save(case / "plan.json", physical)
        save(case / "mapping-complete.json", dict(n=len(physical["items"]), variants=[name]))
    return [a.output / f"{label}-{mode}" for mode in variants]


def run(a):
    orig = read(a.plan)
    pilot.check_plan(orig)
    source = read(a.features / "manifest.json")
    assert source["complete"] and source["plan_sha256"] == orig["plan_sha256"]
    assert source["weight_index"] == sha(a.weights / "index.json")
    assert sha(a.weights / "weights.pt") == read(a.weights / "index.json")["weights_sha256"]
    w = torch.load(a.weights / "weights.pt", mmap=True, weights_only=True)
    assert w["key"].count_nonzero() == 0
    engine = pilot.open_engine(
        SimpleNamespace(
            arm="big",
            tp=8,
            batch_tokens=2048,
            gpu_memory_utilization=0.96,
            quality_batch=8,
            model=str(a.model),
            revision=a.revision,
            engine_config=a.engine_config,
            max_model_len=None,
        ),
        a.output / "small",
        orig,
    )
    cases = []
    layouts = [("bookends8", "bookends8", orig), ("span128", "span128", orig)]
    if a.fractional or a.combined:
        fractions = [(f"tail-{d}", "periodic8", fractional_tail(orig, 1, d)) for d in (2, 4)]
        layouts = [layouts[0], fractions[0], layouts[1], fractions[1]] if a.combined else fractions
    for label, layout, plan in layouts:
        if time.time() + a.minimum > a.deadline:
            break
        prepared = prepare(engine, a, plan, layout, w, source, source_plan=orig, label=label)
        for case in prepared:
            name = case.name
            if time.time() + a.minimum > a.deadline:
                return
            if not (case / "summary.json").exists():
                decode(
                    SimpleNamespace(
                        root=case,
                        receiver_root=a.output / "small",
                        model=a.model,
                        revision=a.revision,
                        engine_config=a.engine_config,
                        quality_batch=8,
                        followup_root=None,
                    ),
                    engine,
                )
            output = read(case / "summary.json")
            assert output["complete"] and len(output["rows"]) == len(orig["items"])
            cases.append(
                dict(
                    name=name,
                    summary_sha256=sha(case / "summary.json"),
                    scores=[r["scoring"]["score"] for r in output["rows"]],
                )
            )
            save(a.output / "progress.json", dict(cases=cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("project", "run"))
    for arg in ("plan", "weights", "output", "features", "model", "engine-config", "exports"):
        p.add_argument("--" + arg, type=Path, required=arg in ("plan", "weights", "output"))
    p.add_argument("--revision", default="885d78bfca61a7e9a498e33cfa7ad35850533b8c")
    p.add_argument("--deadline", type=float)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--fractional", action="store_true")
    group.add_argument("--combined", action="store_true")
    p.add_argument("--minimum", type=int, default=160)
    args = p.parse_args()
    torch.set_num_threads(8)
    (project if args.action == "project" else run)(args)
