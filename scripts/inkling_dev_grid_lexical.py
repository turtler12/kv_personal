"""Test per-token global K/V using reusable token tables, with all Small local states from its fixed grid."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_expand import expand_envelope
from kvt_vllm.inkling_grid_lexical import coarse_rows, gather_globals, lexical_rows
from kvt_vllm.inkling_grid_memory import group_indices
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_periodic_map import PeriodicWeights
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_decoder_queue import matched_evaluation
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


def local_vocabulary(ids, embeddings):
    distinct, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    last = torch.zeros(len(distinct), dtype=torch.long).scatter_reduce_(
        0, inverse, torch.arange(len(ids)), reduce="amax"
    )
    words = embeddings[last, 0]
    assert (
        torch.equal(words[inverse], embeddings[:, 0])
        and torch.equal(embeddings[1:, 1], embeddings[:-1, 0])
        and embeddings[0, 1].count_nonzero() == 0
    )
    return inverse, words


def run(a):
    torch.set_num_threads(a.threads)
    orig = read(a.plan)
    phys = read(a.control / "plan.json")
    matched_evaluation(orig, phys)
    base = read(a.control / "grid-native-control/mapping.json")
    exp = read(a.exports)
    rows = {r["uid"]: r for r in exp["records"]}
    assert exp["complete"] and exp["plan_sha256"] == orig["plan_sha256"] and set(rows) == set(base["items"])
    fitted = PeriodicWeights(a.weights, "cpu")
    assert not fitted.local_mini
    w = fitted.w
    label = "full-grid-lexical-table"
    recipe = dict(
        kind=label,
        weights_index_sha256=fitted.sha256,
        base_mapping_sha256=sha(a.control / "grid-native-control/mapping.json"),
        code_sha256=sha(Path(__file__)),
        lookup_code_sha256=sha(Path(__file__).resolve().parents[1] / "kvt_vllm/inkling_grid_lexical.py"),
        original_positions=True,
        native_small_grid="opening12+last8of64",
        mini_transformer_visits=0,
        selector=False,
    )
    key = digest(recipe)
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", orig)
    save(a.output / label / "plan.json", orig)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    out = dict(plan_sha256=orig["plan_sha256"], mapper_digest=key, items={})
    for o, c in zip(orig["items"], phys["items"], strict=True):
        uid = o["uid"]
        rec = rows[uid]
        old = base["items"][uid]
        h = o["boundary"]["native_head_tokens"]
        n = o["prefix_length"]
        ids = o["boundary"]["input_ids"][:n]
        short = c["boundary"]["input_ids"][: c["prefix_length"]]
        pos = torch.tensor(c["original_positions"])
        grp = group_indices(n, h, pos)
        emb = checked_load(rec["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == digest(ids)
        lookup, words = local_vocabulary(torch.tensor(ids), emb["embeddings"])
        cur, pre = lexical_rows(words, w)
        aux = rec["periodic_auxiliary"]
        folder = Path(rec["state_snapshots"]["embeddings"]["path"]).parent
        t = checked_load(dict(path=str(folder / aux["file"]), sha256=aux["sha256"]), Path("/"), Path("/"))
        assert t["positions"].tolist() == pos.tolist() and t["compressed_input_ids"] == short
        coarse = coarse_rows(t["y"], w)
        info = old["translation"]
        native = read_envelopes(a.control / "small", old["artifact"], info["target_identity"], short)
        art = "word-" + digest([uid, key])
        expanded = [expand_envelope(v, ids, short, grp, art) for v in native]
        for i in range(h, n, 512):
            end = min(n, i + 512)
            result = gather_globals(lookup, cur, pre, pos, coarse, w["word_bias"], i, end).reshape(
                end - i, 8, 2, 8, 128
            )
            for rank, env in enumerate(expanded):
                for bank in range(8):
                    states = env["snapshot"]["states"][5 + 6 * bank]["groups"]
                    for q, name in enumerate(("cached_k", "cached_v")):
                        states[name][i:end].flatten(1).copy_(result[:, bank, q, rank])
        out["items"][uid] = dict(
            artifact=art,
            recipe=recipe,
            translation=dict(
                info,
                source_identity=exp["mini"]["identity"],
                mini_projected_tokens=0,
                static_token_rows=n,
                distinct_token_rows=len(cur),
                native_small_prefix_tokens=len(short),
                physical_prefix_tokens=n,
            ),
            **save_translated(a.output / "small", art, expanded),
        )
        save(a.output / label / "mapping.json", out)
        print(uid, n, len(cur), len(short), flush=True)
    save(a.output / "mapping-complete.json", dict(n=len(rows), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("plan", "exports", "control", "weights", "output"):
        p.add_argument("--" + s, type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args())
