"""Prepare paired pure-Mini development caches on CPU for later real Small decoding."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_associative_mapper as assoc
from kvt_vllm.inkling_lexical_mapper import LexicalWeights, apply_lexical
from kvt_vllm.inkling_map import _tensor_digest, save_translated, translate
from kvt_vllm.inkling_official_auxiliary import DiskArena
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_associative_global import AssociativeGlobal
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_ridge_apply import ResidentRidge


class DonorArena(DiskArena):
    def __init__(self, targets, emb, source):
        super().__init__(targets, emb, source[0]["identity"], source[0]["snapshot"]["signature"])
        self.source = source

    def tensor(self, key):
        if key.startswith("source/"):
            _, rank, visit, state = key.split("/")
            return self.source[int(rank)]["snapshot"]["states"][int(visit)]["groups"][state]
        return super().tensor(key)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    plan = read(a.plan)
    exports = read(a.exports)
    check_plan(plan)
    assert exports["plan_sha256"] in {plan["plan_sha256"], plan.get("parent_plan_sha256")}
    assert exports["complete"] and exports["source_visit_limit"] == 48
    records = {d["uid"]: d for d in exports["records"]}
    assert set(records) == {j["uid"] for j in plan["items"]} and len(records) == len(plan["items"]) > 0
    check = read(a.base / "index.json")
    base_hash = sha(a.base / "index.json")
    assert check["source_visit_limit"] == 6 and check["complete"]
    if a.base_only:
        lexical, am = None, {}
    else:
        lexical = LexicalWeights(a.lexical, "cpu", base_hash)
        am = read(a.associative / "complete.json")
        assert (
            am["recipe"]["base_sha256"] == base_hash
            and am["recipe"]["depth"] == 6
            and sha(a.associative / "weights.pt") == am["sha256"]
        )
        obj = torch.load(a.associative / "weights.pt", weights_only=True, mmap=True)
        st = obj["state"]
        mem = AssociativeGlobal(len(st["loc"]), obj["recipe"]["width"], st["loc"], st["inv"], st["scale"])
        mem.load_state_dict(st)
        mem.eval()
    specs = {
        name: dict(
            base_index_sha256=base_hash,
            base_mapper_digest=digest(check),
            donor_visits=6,
            arithmetic="Intel CPU BF16, calibration and screening only",
            map_device="cpu",
            fixed_policy=plan["repair_policy"],
            selector=False,
            all_original_positions=True,
            original_source_exports_sha256=sha(a.exports),
            plan_sha256=plan["plan_sha256"],
            mapper_code_sha256=sha(Path(__file__)),
            **extra,
        )
        for name, extra in [
            ("base6", {"correction": "none"}),
            (
                "full-history6",
                {
                    "correction": "associative",
                    "weights_sha256": am.get("sha256"),
                    "runtime_sha256": sha(Path(assoc.__file__)),
                },
            ),
            (
                "lexical6",
                {"correction": "receiver-vocabulary", "lexical_sha256": lexical.index_sha256 if lexical else None},
            ),
        ]
        if not a.base_only or name == "base6"
    }
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", plan)
    maps = {}
    for name, conf in specs.items():
        conf["recipe_digest"] = digest(conf)
        save(a.output / name / "variant.json", dict(recipe=conf))
        save(a.output / name / "plan.json", plan)
        maps[name] = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(check), items={})
    with ResidentRidge(a.base, check["run"]["provenance"], device="cpu", dtype=torch.bfloat16) as resident:
        for j in plan["items"]:
            proofs = records[j["uid"]]
            refs = proofs["state_snapshots"]
            groups = {k: [checked_load(v, Path("/"), Path("/")) for v in refs[k]] for k in ("source", "head")}
            emb = checked_load(refs["embeddings"], Path("/"), Path("/"))
            ids, n, h = j["boundary"]["input_ids"], j["prefix_length"], j["boundary"]["native_head_tokens"]
            assert proofs["input_ids_sha256"] == digest(ids) and emb["prefix_sha256"] == digest(ids[:n])
            emb = emb["embeddings"]
            bundle = dict(
                identity=groups["source"][0]["identity"],
                embeddings=emb,
                info=dict(token_hash=digest(ids[:n]), stride=1, shape=list(emb.shape), sha256=_tensor_digest(emb)),
            )
            targets, receipt = translate(
                resident,
                groups["source"],
                provenance=check["run"]["provenance"],
                source_input_ids=ids[:n],
                target_input_ids=ids[:n],
                embedding_bundle=bundle,
                target_identity=groups["head"][0]["identity"],
                target_signature=groups["head"][0]["snapshot"]["signature"],
                head_input_ids=ids[:h],
                heads=groups["head"],
                batch_rows=8192,
                device="cpu",
                output_device="cpu",
            )
            arena = DonorArena(targets, emb, groups["source"])
            frozen = (
                {}
                if a.base_only
                else {
                    (rank, v, s): arena.tensor(f"target/{rank}/{v}/{s}").clone()
                    for rank in range(8)
                    for v in range(5, 48, 6)
                    for s in ("cached_k", "cached_v")
                }
            )
            for name, conf in specs.items():
                if name != "base6":
                    for (rank, v, s), t in frozen.items():
                        arena.tensor(f"target/{rank}/{v}/{s}").copy_(t)
                if name == "full-history6":
                    context = SimpleNamespace(
                        arena=arena,
                        depth=6,
                        resident=SimpleNamespace(
                            device=torch.device("cpu"),
                            associative=mem,
                            index={"associative_global": {"sha256": am["sha256"]}},
                        ),
                    )
                    change = assoc.FastMapper.correct(context, {}, h)
                elif name == "lexical6":
                    change = apply_lexical(arena, ids[:n], h, lexical)
                else:
                    change = {}
                artifact = "donor-dev-" + digest([conf["recipe_digest"], j["uid"]])
                maps[name]["items"][j["uid"]] = dict(
                    artifact=artifact,
                    translation={**receipt, **change, "recipe_digest": conf["recipe_digest"]},
                    recipe=conf,
                    **save_translated(a.output / "small", artifact, targets),
                )
                save(a.output / name / "mapping.json", maps[name])
            print("mapped", j["uid"], flush=True)
    save(a.output / "mapping-complete.json", dict(n=len(records), variants=list(specs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "exports", "base", "associative", "lexical", "output"):
        p.add_argument("--" + key, type=Path, required=key not in {"associative", "lexical"})
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--threads", type=int, default=32)
    run(p.parse_args())
