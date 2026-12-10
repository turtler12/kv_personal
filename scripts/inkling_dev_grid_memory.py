"""Publish a native compressed control or a Mini-corrected compressed cache for paired evaluation."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, token_features
from kvt_vllm.inkling_grid_projection_student import entries, from_entries, load_student
from kvt_vllm.inkling_map import save_translated
from kvt_vllm.inkling_periodic_aux import layout_positions
from kvt_vllm.inkling_projection_equivalence import evidence
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


def compact_plan(original, tokenizer, routes=None, *, layout="periodic8"):
    pilot.check_plan(original)
    compact = copy.deepcopy(original)
    del compact["plan_sha256"]
    compact["parent_plan_sha256"] = original["plan_sha256"]
    compact["compact_memory_route"] = (
        "opening and last eight original tokens of every fixed block of 64; suffix unchanged"
    )
    if layout != "periodic8":
        compact["fixed_layout"] = layout
        compact["compact_memory_route"] = f"equal native token budget, fixed {layout} original positions; suffix unchanged"
    for j, orig in zip(compact["items"], original["items"], strict=True):
        b = j["boundary"]
        o = orig["boundary"]
        if routes and routes[j["uid"]]["route"] == "native_small":
            assert routes[j["uid"]]["original_input_ids_sha256"] == digest(o["input_ids"])
            continue
        h = o["native_head_tokens"]
        n = orig["prefix_length"]
        ids = o["input_ids"]
        a = layout_positions(n, h, layout)
        short = [ids[i] for i in a] + ids[n:]
        assert len(a) > h and len(short) < len(ids)
        j["original_input_ids_sha256"] = digest(ids)
        j["original_prefix_length"] = n
        j["original_positions"] = a
        j["prefix_length"] = len(a)
        j["source_artifact"] = "mini-" + digest(ids[:n])
        text = tokenizer.decode(short, skip_special_tokens=False)
        b.update(
            input_ids=short,
            input_ids_sha256=digest(short),
            prompt_tokens=len(short),
            rendered_prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
            prompt_sha256=digest([o["prompt_sha256"], a]),
            mapped_context_tokens=len(a) - h,
        )
    ledger = compact["quality"]["ledger"]
    ledger["items"] = [j["boundary"] for j in compact["items"]]
    ledger["n"] = len(ledger["items"])
    if "ledger_sha256" in ledger:
        ledger["ledger_sha256"] = digest({k: v for k, v in ledger.items() if k != "ledger_sha256"})
    return pilot.freeze_plan(compact)


def full_mini_projection(row, emb, projection, n):
    shards = [checked_load(ref, Path("/"), Path("/")) for ref in row["state_snapshots"]["source"]]
    assert [r["snapshot"]["rank"] for r in shards] == list(range(8))
    cols = [r["snapshot"]["states"][5]["groups"][s].flatten(1) for s in ("cached_k", "cached_v") for r in shards]
    cols.append(emb["embeddings"].flatten(1))
    assert all(r["prefix_sha256"] == emb["prefix_sha256"] for r in shards)
    assert all(len(t) == n for t in cols)
    return torch.cat([torch.cat([p[i : i + 512] for p in cols], 1) @ projection for i in range(0, n, 512)])


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    original, exp = read(a.plan), read(a.exports)
    routes_file = getattr(a, "registered_routes", None)
    routes = read(routes_file)["items"] if routes_file else None
    source_job = read(a.capture_plan) if getattr(a, "capture_plan", None) else original
    pilot.check_plan(source_job)
    if source_job is not original:
        assert source_job["parent_plan_sha256"] == original["plan_sha256"] and routes is not None
        assert source_job["items"] == [j for j in original["items"] if routes[j["uid"]]["route"] != "native_small"]
    assert exp["complete"] and exp["plan_sha256"] == source_job["plan_sha256"]
    p = compact_plan(original, Tokenizer.from_file(str(a.tokenizer)), routes)
    rows = {r["uid"]: r for r in exp["records"]}
    assert set(rows) == {j["uid"] for j in source_job["items"]}
    weight = None
    if a.weights:
        m = read(a.weights / "index.json")
        f = a.weights / "weights.pt"
        assert m["complete"] and sha(f) == m["weights_sha256"]
        weight = torch.load(f, weights_only=True, mmap=True)
    small_only = weight is not None and m.get("compact_features_only", False)
    student_dir = getattr(a, "projection_student", None)
    student = load_student(student_dir) if student_dir else None
    student_sha = sha(student_dir / "index.json") if student_dir else None
    if student is not None:
        assert weight is not None and not small_only and m.get("source_student_index_sha256") in (None, student_sha)
    elif weight is not None:
        assert not m.get("source_student_index_sha256")
    label = "grid-native-control" if weight is None else "grid-learned-memory"
    if student is not None:
        label = "grid-distilled-memory"
    if small_only:
        label = "grid-small-only-corrected"
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", p)
    save(a.output / label / "plan.json", p)
    recipe = dict(
        label=label,
        source_student_index_sha256=student_sha,
        train_weights_sha256=sha(a.weights / "index.json") if a.weights else None,
        plan_sha256=p["plan_sha256"],
        original_plan_sha256=original["plan_sha256"],
        model_code_sha256=sha(Path(__file__)),
        reduced_positions=True,
        kept_per_block=8,
        block=64,
        selector=False,
        native_grid_fraction=0.125,
    )
    projection_source = getattr(a, "projection_source_index", None)
    projection_hash = recipe["train_weights_sha256"]
    if projection_source:
        assert weight is not None and not small_only and student is None
        assert all("projected_mini" in row for row in rows.values())
        proof = evidence(projection_source, a.weights / "index.json")
        assert proof["target_index_sha256"] == recipe["train_weights_sha256"]
        projection_hash = proof["source_index_sha256"]
        proof_file = a.output / "projection-equivalence.json"
        save(proof_file, proof)
        recipe["projection_equivalence_sha256"] = sha(proof_file)
    key = digest(recipe)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    out = dict(plan_sha256=p["plan_sha256"], mapper_digest=key, items={})
    for j in p["items"]:
        uid = j["uid"]
        if routes and routes[uid]["route"] == "native_small":
            out["items"][uid] = dict(route="native_small", original_input_ids_sha256=digest(j["boundary"]["input_ids"]))
            continue
        r = rows[uid]
        aux = r["periodic_auxiliary"]
        assert r["input_ids_sha256"] == j["original_input_ids_sha256"]
        base = (
            Path(r["projected_mini"]["path"]).parent
            if "projected_mini" in r
            else Path(r["state_snapshots"]["embeddings"]["path"]).parent
        )
        t = checked_load(dict(path=str(base / aux["file"]), sha256=aux["sha256"]), Path("/"), Path("/"))
        pos = t["positions"]
        m = len(pos)
        n = j["original_prefix_length"]
        h = j["boundary"]["native_head_tokens"]
        assert (
            t["uid"] == uid
            and pos.tolist() == j["original_positions"]
            and t["compressed_input_ids"] == j["boundary"]["input_ids"][:m]
        )
        native = [
            checked_load(dict(path=str(base / v["file"]), sha256=v["sha256"]), Path("/"), Path("/"))
            for v in aux["native_ranks"]
        ]
        assert [v["snapshot"]["rank"] for v in native] == list(range(8))
        assert all(
            v["prefix_sha256"] == t["compressed_sha256"] and v["identity"] == exp["small"]["identity"] for v in native
        )
        if weight is not None:
            if small_only:
                assert weight["key"][:, :128].count_nonzero() == weight["value"][:, :128].count_nonzero() == 0
                mini = torch.zeros(n, 64, dtype=torch.bfloat16)
            elif student is not None:
                emb = checked_load(r["state_snapshots"]["embeddings"], Path("/"), Path("/"))
                assert emb["prefix_sha256"] == t["original_prefix_sha256"] and emb["embeddings"].shape == (n, 2, 2304)
                mini = from_entries(entries(emb["embeddings"][:, 0], student), student)
            elif "projected_mini" in r:
                obj = checked_load(r["projected_mini"], Path("/"), Path("/"))
                assert obj["uid"] == uid and obj["prefix_sha256"] == t["original_prefix_sha256"]
                assert obj["checkpoint_index_sha256"] == projection_hash
                mini = obj["projected"]
                assert mini.shape == (n, weight["projection"].shape[1]) and mini.dtype == torch.bfloat16
            else:
                emb = checked_load(r["state_snapshots"]["embeddings"], Path("/"), Path("/"))
                mini = full_mini_projection(r, emb, weight["projection"], n)
            phi = token_features(mini, pos, group_indices(n, h, pos))
            for rank, envelope in enumerate(native):
                for bank in range(8):
                    groups = envelope["snapshot"]["states"][5 + 6 * bank]["groups"]
                    k, v = [groups[s].flatten(1) for s in ("cached_k", "cached_v")]
                    initial = torch.stack([k, v], 1)
                    assert torch.equal(initial, t["y"][:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128])
                    cell = bank * 8 + rank
                    fitted = apply_weights(phi, initial, h, weight["key"][cell], weight["value"][cell])
                    k.copy_(fitted[:, 0])
                    v.copy_(fitted[:, 1])
        art = "grid-" + digest([uid, key])
        provenance = dict(
            source_identity=exp["mini" if weight is not None and not small_only else "small"]["identity"],
            target_identity=exp["small"]["identity"],
            original_source_input_ids_sha256=r["input_ids_sha256"],
            compact_prefix_sha256=t["compressed_sha256"],
            original_prefix_sha256=t["original_prefix_sha256"],
            small_only_learned_correction=small_only,
            native_grid_tokens=m,
            original_prefix_tokens=n,
            mini_projected_tokens=n if weight is not None and student is None and not small_only else 0,
            distilled_embedding_tokens=n if student is not None else 0,
            compact_small_capture_sha256=digest(aux["capture"]),
            compact_small_rank_sha256=[item["sha256"] for item in aux["native_ranks"]],
            projected_mini_ref=r.get("projected_mini")
            if weight is not None and student is None and not small_only
            else None,
            donor_capture_sha256=digest(r["donor_capture"])
            if weight is not None and student is None and not small_only
            else None,
        )
        out["items"][uid] = dict(
            artifact=art, recipe=recipe, translation=provenance, **save_translated(a.output / "small", art, native)
        )
        save(a.output / label / "mapping.json", out)
        print(uid, n, m, flush=True)
    save(a.output / label / "mapping.json", out)
    save(a.output / "mapping-complete.json", dict(n=len(out["items"]), transfers=len(rows), variants=[label]))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "exports", "output", "tokenizer", "weights"):
        arg.add_argument("--" + name, type=Path, required=name != "weights")
    arg.add_argument("--registered-routes", type=Path)
    arg.add_argument("--capture-plan", type=Path)
    arg.add_argument("--projection-student", type=Path)
    arg.add_argument("--projection-source-index", type=Path)
    arg.add_argument("--threads", type=int, default=8)
    run(arg.parse_args())
