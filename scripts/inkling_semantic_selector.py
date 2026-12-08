"""Bounded CPU semantic evidence distillation on existing pinned native captures.

Late Small Q/K+relative-bias+sink sampled attention is a proxy, not full native
attention. Heldout six and long32 Mini content-QK coverage are separate tests.
No answer labels, model forwards, router changes or GPU operations are used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean

import torch
from tokenizers import Tokenizer

from kvt_vllm.inkling_semantic_selector import choose, design, mass_in
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_fit import aligned_rows, load_shard, validate_manifest

VISITS = (29, 35, 41, 47)
STRENGTHS = (0.0, 0.25, 0.5, 1.0)


def read(path):
    return json.loads(Path(path).read_text())


def project(table, width):
    # Fixed Gaussian projection of frozen embeddings, no heldout or label fit.
    generator = torch.Generator().manual_seed(81208)
    basis = torch.randn(width, 64, generator=generator) / math.sqrt(64)
    result = torch.empty(len(table), 64, dtype=torch.bfloat16)
    for a in range(0, len(table), 4096):
        result[a : a + 4096] = (table[a : a + 4096, :width].float() @ basis).bfloat16()
    return result


def sampled_attention(q, keys, relative, bases, sinks, query_positions, key_positions):
    distance = query_positions[:, None] - key_positions[None, :]
    bias = (relative @ bases).gather(-1, distance.clamp(0, bases.shape[-1] - 1).expand(q.shape[1], -1, -1))
    bias = bias.masked_fill(distance >= bases.shape[-1], 0)
    valid = key_positions[None, :] < query_positions[:, None] - 31
    scores = torch.einsum("qhd,khd->hqk", q, keys) * (q.shape[-1] ** -0.5) + bias
    scores = scores.masked_fill(~valid[None], float("-inf"))
    return torch.cat((scores, sinks[..., None]), -1).softmax(-1)[..., :-1].mean(0)


def teacher_document(uid, manifest, root, doc, queries, seen):
    shared = load_shard(root, doc["shared"], seen)
    ids = shared["small_input_ids"][:8192].tolist()
    positions = shared["positions"]
    kp = positions[positions < 8192]
    stem = digest(uid)
    receipt = read(queries / (stem + ".json"))
    _require(
        receipt["uid"] == uid
        and receipt["prompt_sha256"] == digest(ids)
        and receipt["revision"] == manifest["provenance"]["small"]["revision"],
        "foreign native teacher prompt",
    )
    paths = [queries / (stem + f".rank{rank}.pt") for rank in range(8)]
    ranks = [torch.load(p, map_location="cpu", mmap=True, weights_only=True) for p in paths]
    _require(
        all(r["uid"] == uid and r["rank"] == i and r["length"] == 8192 for i, r in enumerate(ranks)),
        "teacher rank geometry differs",
    )
    masses = []
    for visit in VISITS:
        spec = next(s for s in manifest["maps"] if s["target_visit"] == visit and s["state"] == "cached_k")
        ref = next(r for r in spec["shards"] if r["document_id"] == uid)
        pair = load_shard(root, ref, seen)
        _, target, _ = aligned_rows(shared, pair, doc, spec)
        keys = target[positions < 8192].float().reshape(-1, 8, 128)
        entry = [r["visits"][visit] for r in ranks]
        qp = entry[0]["positions"]
        _require(all(torch.equal(e["positions"], qp) for e in entry), "native teacher query positions differ")
        keep = (qp >= 2048) & (qp % 256 == 0)
        selected = qp[keep]
        q = torch.stack([e["q"][keep] for e in entry], dim=1).float()
        rel = torch.stack([e["relative"][keep] for e in entry]).float()
        sinks = torch.stack([e["sinks"][keep] for e in entry]).float()
        bases = ranks[0]["bases"][visit].float()
        masses.append(sampled_attention(q, keys, rel, bases, sinks, selected, kp))
    average = torch.stack(masses).mean(0)
    groups = []
    for i, qpos in enumerate(selected.tolist()):
        end = qpos - 31
        bins = (end + 255) // 256
        p = torch.zeros(bins)
        live = kp < end
        p.scatter_add_(0, (kp[live] // 256).long(), average[i, live])
        p /= p.sum()
        groups.append(
            dict(
                uid=uid,
                query_position=qpos,
                input_ids=ids[: qpos + 1],
                head=0,
                end=end,
                truth=p,
                starts=list(range(0, end, 256)),
                ends=[min(end, a + 256) for a in range(0, end, 256)],
            )
        )
    return (
        ids,
        groups,
        dict(
            uid=uid,
            query_receipt_sha256=file_digest(queries / (stem + ".json")),
            query_rank_sha256=[file_digest(p) for p in paths],
            length=8192,
            sampled_key_positions_sha256=digest(kp.tolist()),
        ),
    )


def coverage(groups, weight, center, scale, strength):
    result = []
    with torch.no_grad():
        for group in groups:
            scores = ((group["features"] - center) / scale).clamp(-6, 6) @ weight
            selected = choose(group, scores, strength)
            result.append(mass_in(selected, group["starts"], group["ends"], group["truth"]))
    return mean(result)


def run(a):
    started = time.perf_counter()
    torch.set_num_threads(a.threads)
    torch.manual_seed(81208)
    _require(not a.output.exists(), "separate immutable selector output required")
    a.output.mkdir(parents=True)
    train, held = read(a.manifest), read(a.holdout)
    validate_manifest(train)
    validate_manifest(held, shard_split="selection")
    adapter = read(a.adapter / "index.json")["design"]
    fit, tune = adapter["fit"], adapter["hold"]
    docs = {
        d["id"]: (m, root, d)
        for m, root in [(train, a.manifest.parent), (held, a.holdout.parent)]
        for d in m["documents"]
        if d.get("shared")
    }
    excluded = sorted(set(docs) - set(fit) - set(tune))
    _require(
        [len(x) for x in (fit, tune, excluded)] == [18, 6, 6] and len(set(fit + tune + excluded)) == 30,
        "18/6/6 split differs",
    )
    table_path = a.adapter / "token-table.pt"
    _require(file_digest(table_path) == adapter["table_sha256"], "pinned token embeddings changed")
    table = project(torch.load(table_path, map_location="cpu", mmap=True, weights_only=True), adapter["width"])
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    declarations = dict(
        format="inkling-semantic-selector-v1",
        fit=fit,
        tune=tune,
        excluded=excluded,
        width=64,
        source_table_sha256=adapter["table_sha256"],
        tokenizer_sha256=file_digest(a.tokenizer),
        objective="document-balanced cross entropy against sampled late Small attention incl relative bias and sink",
        proxy="one sampled query head per KV head; keys stride16; conditional sampled-context chunk mass, not full attention",
        visits=VISITS,
        strength_candidates=STRENGTHS,
        seed=81208,
        maximum_epochs=30,
        no_answer_labels=True,
        no_gpu=True,
        router_changed=False,
        query_tokens=32,
        fit_tokens_per_document=8192,
        budget="unchanged frozen BM25 quarter seed and min8192,N/2 expansion",
    )
    atomic_write(a.output / "declaration.json", declarations)
    grouped = {}
    receipts = []
    seen = {}
    counts = torch.zeros(len(table))
    for uid in fit + tune + excluded:
        m, root, doc = docs[uid]
        ids, groups, receipt = teacher_document(uid, m, root, doc, a.queries, seen)
        if uid in fit:
            counts += torch.bincount(torch.tensor(ids), minlength=len(table))
        grouped[uid] = groups
        receipts.append(receipt)
        atomic_write(
            a.output / "status.json", dict(stage="reading_verified_native_features", documents=len(receipts), total=30)
        )
        print("teacher", len(receipts), uid, flush=True)
    idf = torch.log1p(counts.sum() / (1 + counts)).clamp(max=10)
    for groups in grouped.values():
        for group in groups:
            group.update(design(group["input_ids"], 0, group["end"], tokenizer, table, idf))
    train_groups = [g for uid in fit for g in grouped[uid]]
    tune_groups = [g for uid in tune for g in grouped[uid]]
    excluded_groups = [g for uid in excluded for g in grouped[uid]]
    x = torch.cat([g["features"] for g in train_groups])
    center, scale = x.mean(0), x.std(0).clamp_min(0.05)
    weight = torch.zeros(x.shape[1], requires_grad=True)
    optim = torch.optim.AdamW([weight], lr=0.03, weight_decay=0.02)
    best = (-float("inf"), None, None, None)
    for epoch in range(30):
        atomic_write(a.output / "status.json", dict(stage="cpu_fitting", epoch=epoch + 1, maximum=30))
        for uid in fit:
            loss = torch.stack(
                [
                    -(g["truth"] * ((g["features"] - center) / scale).clamp(-6, 6).matmul(weight).log_softmax(0)).sum()
                    for g in grouped[uid]
                ]
            ).mean()
            _require(bool(torch.isfinite(loss)), "nonfinite CPU distillation loss")
            optim.zero_grad()
            loss.backward()
            optim.step()
        for strength in STRENGTHS:
            value = coverage(tune_groups, weight, center, scale, strength)
            if value > best[0] + 1e-10:
                best = (value, weight.detach().clone(), strength, epoch + 1)
    _, weights, strength, epoch = best
    # Candidate chosen ONLY on the six tuning documents, before either test.
    checkpoint = dict(table=table, idf=idf, weight=weights, center=center, scale=scale, strength=strength, epoch=epoch)
    atomic_write(a.output / "selector.pt", checkpoint, tensor=True)
    report = dict(
        declaration=declarations,
        source_receipts=receipts,
        selection=dict(strength=strength, epoch=epoch, tune_coverage=best[0]),
        checkpoint_sha256=file_digest(a.output / "selector.pt"),
        small_proxy={},
    )
    for name, uids, groups in [
        ("fit", fit, train_groups),
        ("tune", tune, tune_groups),
        ("excluded", excluded, excluded_groups),
    ]:
        report["small_proxy"][name] = dict(
            documents=len(uids),
            query_groups=len(groups),
            bm25_coverage=coverage(groups, weights, center, scale, 0),
            semantic_coverage=coverage(groups, weights, center, scale, strength),
            per_document=[
                dict(
                    uid=uid,
                    bm25=coverage(grouped[uid], weights, center, scale, 0),
                    semantic=coverage(grouped[uid], weights, center, scale, strength),
                )
                for uid in uids
            ],
        )
    long = read(a.long_cases)
    _require(
        long["format"] == "inkling-unlabeled-long32-selector-v1" and len(long["items"]) == 32,
        "expected frozen unlabeled long32",
    )
    rows = []
    for case in long["items"]:
        before = time.perf_counter()
        row = design(case["input_ids"], case["head"], case["end"], tokenizer, table, idf)
        scores = ((row["features"] - center) / scale).clamp(-6, 6) @ weights
        selected = choose(row, scores, strength)
        _require(row["baseline_spans"] == case["baseline_spans"], "frozen cheap lexical evidence changed")
        elapsed = (time.perf_counter() - before) * 1000
        from kvt_vllm.inkling_selective_donor import lexical_evidence

        baseline_start = time.perf_counter()
        lexical_evidence(case["input_ids"], case["head"], case["end"], tokenizer)
        baseline_ms = (time.perf_counter() - baseline_start) * 1000
        probe = case["late_probe"]
        _require(
            probe["original_ids_sha256"] == digest(case["input_ids"])
            and probe["head"] == case["head"]
            and probe["end"] == case["end"]
            and probe["visits"] == list(VISITS),
            "late Mini probe differs",
        )
        starts = list(range(case["head"], case["end"], 256))
        ends = [min(case["end"], v + 256) for v in starts]
        masses = torch.tensor(probe["mass"]).mean(0)
        rows.append(
            dict(
                uid=case["uid"],
                prompt_tokens=len(case["input_ids"]),
                context_tokens=case["end"] - case["head"],
                input_ids_sha256=digest(case["input_ids"]),
                bm25_mass=mass_in(row["baseline_spans"], starts, ends, masses),
                semantic_mass=mass_in(selected, starts, ends, masses),
                bm25_spans=row["baseline_spans"],
                semantic_spans=selected,
                budget=row["budget"],
                bm25_tokens=sum(b - a for a, b in row["baseline_spans"]),
                semantic_tokens=sum(b - a for a, b in selected),
                cpu_selector_ms=elapsed,
                bm25_cpu_ms=baseline_ms,
            )
        )
    report["long32_mini_content_proxy"] = dict(
        scope="frozen real Mini late content-QK mass; excludes relative bias; independent of Small proxy",
        cases=rows,
        bm25_mass=mean(r["bm25_mass"] for r in rows),
        semantic_mass=mean(r["semantic_mass"] for r in rows),
        cpu_scope="resident64dim vocabulary table; includes BM25 tokenization, feature construction and semantic ranking; excludes load",
        long_cases_sha256=file_digest(a.long_cases),
    )
    held = report["small_proxy"]["excluded"]
    late = report["long32_mini_content_proxy"]
    passed = held["semantic_coverage"] > held["bm25_coverage"] and late["semantic_mass"] > late["bm25_mass"]
    report.update(
        both_gates_improve=passed,
        total_cpu_wall_seconds=time.perf_counter() - started,
        next_action="predeclare one first-per-long-task n4 answer test, matched same-evidence control, unchanged router"
        if passed
        else "negative result; stop without answer requests",
    )
    atomic_write(a.output / "report.json", report)
    atomic_write(
        a.output / "status.json",
        dict(stage="complete", both_gates_improve=passed, report_sha256=file_digest(a.output / "report.json")),
    )
    print(
        json.dumps(
            {k: report[k] for k in ("selection", "both_gates_improve", "total_cpu_wall_seconds", "next_action")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "holdout", "adapter", "queries", "tokenizer", "long-cases", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
