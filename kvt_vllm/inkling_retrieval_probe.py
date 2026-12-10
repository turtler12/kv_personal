"""Paired native-state capture and group-swap diagnostics on disjoint retrieval prompts.

Diagnostic arms that contain any native teacher prefix state are never serving
candidates. They isolate a failure at a fixed set of input positions and answer
budget. No teacher tensor is available to the learned route at inference.
"""

import argparse
import json
import os
import shutil
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_retrieval_panel import correct
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_shared_global_fit import GLOBAL, ORDER


def allocate(path, source, small, ids, lifetime):
    arena = depth.create_arena(path, source.metadata, small.metadata, ids)
    lifetime.callback(shutil.rmtree, arena.directory)
    lifetime.callback(arena.close)
    return arena


def close_link(link, path, lifetime):
    link.symlink_to(path)
    lifetime.callback(link.unlink, missing_ok=True)


def pair(args, job, gold, mini, small, storage):
    """Both models consume the identical prefix. Gold is used only by the fit sampler."""
    ids = job["boundary"]["input_ids"][: job["prefix_length"]]
    prefix = digest(ids)
    tag = uuid.uuid4().hex
    m, n = (digest([tag, k]) for k in ("mini", "teacher"))
    a = allocate(args.directory / "small" / m, mini, small, ids, storage)
    close_link(args.directory / "mini" / m, a.directory, storage)
    reference_ids = job["boundary"]["input_ids"] if args.dense_global else ids
    teacher = allocate(args.directory / "small" / n, small, small, reference_ids, storage)
    teacher_request = dict(artifact=n, nonce=tag, input_ids=reference_ids, purpose=args.action)
    if getattr(args, "capture_hidden", False):
        teacher_request["capture_local_hidden"] = True
    receipt = small.call("/teacher-capture", teacher_request)
    donor = mini.call("/capture", dict(artifact=m, nonce=tag, input_ids=ids))
    assert receipt["prefix_sha256"] == digest(reference_ids)
    assert len(receipt["rank_receipts"]) == len(donor["rank_receipts"]) == 8
    assert all(r["prefix_sha256"] == digest(reference_ids) for r in receipt["rank_receipts"])
    assert all(r["prefix_sha256"] == prefix for r in donor["rank_receipts"])
    trace = donor["donor_step_trace"]
    assert len(trace) == 8 and all(sum(x["tokens"] for x in rank) == len(ids) for rank in trace)
    return (
        a,
        teacher,
        dict(
            teacher=receipt,
            donor=donor,
            uid=job["uid"],
            prefix_tokens=len(ids),
            prefix_sha256=prefix,
            prompt_sha256=job["boundary"]["input_ids_sha256"],
        ),
    )


def select_positions(length, span, count):
    assert length > 0 and count > 0
    uniform = torch.linspace(0, length - 1, min(count, length), dtype=torch.double).round().long()
    if span is None:
        return uniform
    assert 0 <= span[0] < span[1]
    around = torch.arange(max(0, min(length, span[0] - 16)), max(0, min(length, span[1] + 16)))
    return torch.unique(torch.cat((uniform, around)), sorted=True)


def gather(arena, visit, state, pos):
    shards = []
    for rank in range(8):
        tensor = arena.tensor(f"source/{rank}/{visit}/{state}").flatten(1)
        assert tensor.shape[0] == arena.config["length"] and tensor.shape[1] == 128
        shards.append(tensor.index_select(0, pos.to(tensor.device)).cpu())
    return torch.cat(shards, 1)


def collect(path, a, teacher, job, row, args):
    ids = job["boundary"]["input_ids"][: job["prefix_length"]]
    pos = select_positions(len(ids), row["gold_token_span"], args.samples)
    sources = [gather(a, visit, state, pos) for state in ("cached_k", "cached_v") for visit in (5, 11)]
    embed = a.tensor("embeddings")
    e = embed.index_select(0, pos.to(embed.device)).cpu()
    y = torch.stack([gather(teacher, int(name.split(".")[0]), name.split(".")[1], pos) for name in ORDER], 1)
    x = torch.cat([*sources, e.flatten(1)], 1)
    assert x.dtype == y.dtype == torch.bfloat16 and x.shape == (len(pos), 8704) and y.shape == (len(pos), 16, 1024)
    atomic_save(
        path,
        dict(
            x=x,
            y=y,
            positions=pos,
            token_ids=torch.tensor(ids),
            id=job["uid"],
            text_sha256=digest(job["messages"]),
            component_widths=[1024] * 4 + [2304] * 2,
        ),
        tensor=True,
    )


def dense_capture(path, a, teacher, job):
    """Preserve every global donor prefix row and native target row, including the question."""
    end = job["prefix_length"]
    original = job["boundary"]["input_ids"]
    pref, full = torch.arange(end), torch.arange(len(original))
    x = torch.cat(
        [
            *(gather(a, v, s, pref) for s in ("cached_k", "cached_v") for v in (5, 11)),
            a.tensor("embeddings").flatten(1).cpu(),
        ],
        dim=1,
    )
    y = torch.stack([gather(teacher, int(n.split(".")[0]), n.split(".")[1], full) for n in ORDER], dim=1)
    assert x.shape == (end, 8704) and y.shape == (len(original), 16, 1024)
    atomic_save(
        path,
        dict(
            x=x,
            y=y,
            uid=job["uid"],
            token_ids=torch.tensor(original),
            prefix_length=end,
            head_length=job["boundary"]["native_head_tokens"],
            prompt_sha256=digest(original),
            output_order=ORDER,
        ),
        tensor=True,
    )


def swap_kind(visit, group, which):
    if which == "native_all":
        return True
    subsets = {
        "native_first_global": GLOBAL[:1],
        "native_second_global": GLOBAL[1:2],
        "native_third_global": GLOBAL[2:3],
        "native_lookup_pair": GLOBAL[1:3],
        "native_first_two_global": GLOBAL[:2],
        "native_first_four_global": GLOBAL[:4],
        "native_last_four_global": GLOBAL[4:],
        "native_alternating_global": GLOBAL[::2],
        "native_global_halfway": GLOBAL,
        "native_global_quarter": GLOBAL,
        "native_global_threequarters": GLOBAL,
    }
    if which in subsets:
        return visit in subsets[which] and group in {"cached_k", "cached_v"}
    if which == "native_local":
        return visit not in GLOBAL and group in {"cached_k", "cached_v"}
    if which == "native_conv":
        return group.startswith("conv_")
    if which in {"native_gk", "native_gv", "native_gkv"}:
        return (
            visit in GLOBAL
            and group
            in {"native_gk": {"cached_k"}, "native_gv": {"cached_v"}, "native_gkv": {"cached_k", "cached_v"}}[which]
        )
    if which == "native_local_conv":
        return visit not in GLOBAL or group.startswith("conv_")
    if which == "mapped":
        return False
    raise ValueError(which)


def hybrid(out, translated, teacher, arm, tag):
    groups = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
    touched = []
    for rank in range(8):
        teacher.ready("source", rank)
        translated.ready("target", rank)
        out.claim("target", rank)
        out.local_buffer(f"target/{rank}").copy_(translated.local_buffer(f"target/{rank}"))
        swapped = 0
        for visit in range(48):
            for group in groups:
                if swap_kind(visit, group, arm):
                    dst = out.tensor(f"target/{rank}/{visit}/{group}")
                    src = teacher.tensor(f"source/{rank}/{visit}/{group}")
                    assert dst.shape == src.shape and dst.dtype == src.dtype
                    weight = {
                        "native_global_halfway": 0.5,
                        "native_global_quarter": 0.25,
                        "native_global_threequarters": 0.75,
                    }.get(arm)
                    if weight is None:
                        dst.copy_(src)
                    else:
                        dst.copy_(torch.lerp(dst.float(), src.float(), weight))
                    swapped += 1
        torch.cuda.synchronize(out.local_buffer(f"target/{rank}").device)
        out.publish("target", rank, tag)
        touched.append(swapped)
    assert len(set(touched)) == 1
    return touched[0]


def diagnose(args, a, teacher, job, small, ridge, records, gold):
    ids = job["boundary"]["input_ids"]
    head = job["boundary"]["native_head_tokens"]
    end = job["prefix_length"]
    with ExitStack() as keep:
        h = digest([uuid.uuid4().hex, "head"])
        opening = allocate(args.directory / "small" / h, small, small, ids[:head], keep)
        small.call("/head-capture", dict(artifact=h, nonce=h, input_ids=ids[:head]))
        mapper = depth.FastMapper(ridge, a, provenance=ridge.index["run"]["provenance"], batch_rows=4096)
        mapper.run_head(a.directory.name, opening.envelopes("source"), head)
    ref = small.call("/quality", dict(nonce=uuid.uuid4().hex, job=job, max_tokens=0))
    assert ref["input_ids_sha256"] == digest(ids) and ref["generation"] == job["generation"]
    expected = ref["response"]["raw_output_ids"]
    records.append(dict(uid=job["uid"], arm="native", result=ref, correct=correct(ref["response"]["text"], gold)))
    # Full-reference reloading is an oracle control for the boundary, not a latency claim.
    for arm in ["native_all", "mapped", *args.swaps]:
        name = digest([uuid.uuid4().hex, arm])
        with ExitStack() as keep:
            mix = allocate(args.directory / "small" / name, small, small, ids[:end], keep)
            changed = hybrid(mix, a, teacher, arm, name)
            result = small.call("/quality", dict(nonce=name, job=job, max_tokens=0, artifact=name, prefix_length=end))
            assert result["input_ids_sha256"] == digest(ids) and result["generation"] == job["generation"]
            assert {x["rank"] for x in result["load_receipts"]} == set(range(8))
            records.append(
                dict(
                    uid=job["uid"],
                    arm=arm,
                    swapped_groups_per_rank=changed,
                    response=result["response"],
                    load_receipts=result["load_receipts"],
                    correct=correct(result["response"]["text"], gold),
                    native_token_ids_equal=result["response"]["raw_output_ids"] == expected,
                )
            )
    return records


@torch.inference_mode()
def run(a):
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    assert plan["synthetic"] and plan["split"] == ("fit" if a.action == "train" else "dev")
    items = plan["items"]
    gold = {v["uid"]: v for v in (json.loads(line) for line in a.gold.read_text().splitlines())}
    assert all(gold[j["uid"]]["input_ids_sha256"] == j["boundary"]["input_ids_sha256"] for j in items)
    mini, small = base.Client(a.mini_port), base.Client(a.small_port)
    assert (
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == depth.implementation_digest()
    )
    assert all(
        c.metadata["settings"]["enable_prefix_caching"] is False and c.metadata["hostname"] == os.uname().nodename
        for c in (mini, small)
    )
    if a.action == "train":
        assert int(os.environ["INKLING_DONOR_VISITS"]) >= 12
    else:
        assert not a.dense_global and not a.capture_queries
    a.output.mkdir(parents=True, exist_ok=True)
    index_path = a.output / "manifest.json"
    design = dict(
        plan=plan["plan_sha256"],
        action=a.action,
        cutoff=int(os.environ["INKLING_DONOR_VISITS"]),
        source_sha256=file_digest(Path(__file__)),
        checkpoint=file_digest(a.checkpoint / "index.json") if a.checkpoint else None,
        samples=a.samples,
        capture_queries=a.capture_queries,
        dense_global=a.dense_global,
        swaps=a.swaps,
    )
    index = (
        json.loads(index_path.read_text()) if index_path.exists() else dict(design=design, docs=[], split=plan["split"])
    )
    assert index["design"] == design
    try:
        with ExitStack() as run_scope:
            ridge = None
            if a.action == "oracle":
                prov = json.loads((a.checkpoint / "index.json").read_text())["run"]["provenance"]
                ridge = run_scope.enter_context(depth.resident_class(a.checkpoint, prov, device=a.device))
            for job in items[: a.limit]:
                uid = job["uid"]
                if any(d["id"] == uid for d in index["docs"]):
                    continue
                started = time.perf_counter()
                row = gold[uid]
                with ExitStack() as keep:
                    donor, teacher, audit = pair(a, job, row, mini, small, keep)
                    stem = digest(uid)
                    if a.action == "train":
                        path = a.output / (stem + ".pt")
                        collect(path, donor, teacher, job, row, a)
                        if a.dense_global:
                            dense_path = a.output / (stem + ".all-global.pt")
                            dense_capture(dense_path, donor, teacher, job)
                            audit["dense"] = dict(file=dense_path.name, sha256=file_digest(dense_path))
                        if a.capture_queries:
                            original = job["boundary"]["input_ids"]
                            positions = list(range(max(job["prefix_length"], len(original) - 32), len(original)))
                            audit["queries"] = small.call(
                                "/teacher-queries",
                                dict(uid=uid, purpose="train", input_ids=original, query_positions=positions),
                            )
                            assert audit["queries"]["prompt_sha256"] == job["boundary"]["input_ids_sha256"]
                    else:
                        path = a.output / (stem + ".answers.json")
                        answers = diagnose(a, donor, teacher, job, small, ridge, [], row["gold"])
                        atomic_write(path, dict(uid=uid, gold=row["gold"], question=row["question"], records=answers))
                    atomic_write(a.output / (stem + ".receipts.json"), audit)
                    index["docs"].append(
                        dict(
                            id=uid,
                            text_sha256=digest(job["messages"]),
                            file=path.name,
                            sha256=file_digest(path),
                            seconds=time.perf_counter() - started,
                        )
                    )
                atomic_write(index_path, index)
                print(uid, index["docs"][-1]["seconds"], flush=True)
        index["complete"] = len(index["docs"]) == len(items[: a.limit])
        atomic_write(index_path, index)
    finally:
        POOL.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "oracle"))
    for arg in ("plan", "gold", "directory", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--samples", type=int, default=768)
    p.add_argument("--dense-global", action="store_true")
    p.add_argument("--capture-queries", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--swaps", nargs="+", default=["native_gk", "native_gv", "native_gkv", "native_local_conv"])
    run(p.parse_args())
