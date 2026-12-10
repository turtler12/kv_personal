"""Disk-staged official evaluation of the identical native-Small auxiliary recipe.

The auxiliary executes once on every original prefix position and is archived
with eight rank traces. Mapping reuses the live AuxMapper replacement function;
only persistence differs. No source context selection or serving latency claim.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_map import read_envelopes, save_translated, translate
from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_small_aux import SmallAuxMixin
from kvt_vllm.inkling_small_aux_map import AuxMapper, AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import ResidentRidge


class AuxiliaryWorker(SmallAuxMixin, InklingRPCWorkerExtension):
    pass


def recipe(base, auxiliary, *, capture_early, document_tail, base_map_batch_rows=8192):
    """Canonical composition identity shared by quality and speed implementations."""
    _require(type(capture_early) is bool and document_tail in (0, 64, 1024), "invalid fixed auxiliary policy")
    _require(base_map_batch_rows in (4096, 8192), "unsupported fixed base-map row chunk")
    base, auxiliary = Path(base), Path(auxiliary)
    index, aux = [json.loads((p / "index.json").read_text()) for p in [base, auxiliary]]
    _require(index["complete"] and aux["complete"], "incomplete recipe checkpoint")
    _require(
        index.get("source_visit_limit", index["run"].get("source_visit_limit", 48)) == 6,
        "Small auxiliary requires trained Mini6 baseline",
    )
    _require(aux["source_visit_limit"] == 6 and aux["exact_global_visit"] in (5, 11, 17), "auxiliary contract differs")
    ref = aux["selected"]
    _require(file_digest(auxiliary / ref["path"]) == ref["sha256"], "auxiliary selected weight changed")
    body = dict(
        format="inkling-official-composite-recipe-v1",
        base_index_sha256=file_digest(base / "index.json"),
        base_mapper_digest=digest(index),
        auxiliary_index_sha256=file_digest(auxiliary / "index.json"),
        auxiliary_weight_sha256=ref["sha256"],
        source_visit_limit=6,
        auxiliary_anchor_visit=aux["exact_global_visit"],
        auxiliary_capture_early=bool(capture_early),
        auxiliary_truncate=True,
        auxiliary_global_conv_policy="mapped",
        document_tail=document_tail,
        maximum_document_fraction=0.5,
        selector=False,
        native_head_chat=12,
        native_head_choice=1,
        base_weight_dtype="torch.bfloat16",
        base_map_batch_rows=base_map_batch_rows,
        auxiliary_weight_dtype="torch.bfloat16",
        auxiliary_map_batch_rows=512,
        auxiliary_implementation_sha256=file_digest(Path(__file__).with_name("inkling_small_aux_map.py")),
        auxiliary_capture_implementation_sha256=file_digest(Path(__file__).with_name("inkling_small_aux.py")),
    )
    return {**body, "recipe_digest": digest(body)}


def check_capture(capture, job, anchor, early):
    prefix = job["prefix_length"]
    _require(
        capture["tokens"] == prefix and capture["prompt_sha256"] == digest(job["boundary"]["input_ids"][:prefix]),
        "auxiliary capture prompt changed",
    )
    _require(
        capture["anchor_visit"] == anchor
        and capture["capture_early"] == early
        and capture["truncate"]
        and capture["capture"],
        "auxiliary capture policy changed",
    )
    _require(sorted(r["rank"] for r in capture["ranks"]) == list(range(8)), "auxiliary ranks incomplete")
    for rank in capture["ranks"]:
        trace = rank["trace"]
        position = 0
        for step in trace:
            _require(
                step["start"] == position and step["stop"] > position and step["stop"] <= prefix,
                "auxiliary positions are not contiguous",
            )
            _require(
                step["constructed_global_kv_visit"] == anchor
                and step["complete_blocks"] == anchor
                and not step["final_global_attention_executed"],
                "auxiliary executed a different depth",
            )
            position = step["stop"]
        _require(position == prefix, "auxiliary did not process the entire prefix")


def capture(args, plan, root):
    from vllm import LLM

    aux = json.loads((args.aux_checkpoint / "index.json").read_text())
    anchor = aux["exact_global_visit"]
    _require(anchor in (5, 11, 17) and args.tp == 8, "unsupported official auxiliary geometry")
    args.role = "small"
    args.quality_batch = 1
    stage = root / "aux"
    stage.mkdir(exist_ok=True)
    settings = pilot.engine_kwargs(args, stage, plan)
    settings["worker_extension_cls"] = "kvt_vllm.inkling_official_auxiliary.AuxiliaryWorker"
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", "")
    llm = LLM(**settings)
    replies = llm.collective_rpc("inkling_geometry", args=(args.revision,))
    _require(sorted(r["rank"] for r in replies) == list(range(8)), "missing auxiliary model ranks")
    info = {k: v for k, v in replies[0].items() if k != "rank"}
    _require(
        all(digest({k: v for k, v in r.items() if k != "rank"}) == digest(info) for r in replies),
        "auxiliary model identities differ",
    )
    atomic_write(stage / "engine.json", info)
    atomic_write(stage / "launch.json", dict(settings=settings, source_sha256=file_digest(Path(__file__))))
    for job in plan["items"]:
        path = stage / (digest(job["uid"]) + ".json")
        _require(not path.exists(), "partial auxiliary phase needs explicit audit; cannot regenerate")
        ids = job["boundary"]["input_ids"][: job["prefix_length"]]
        store = args.result_root / root.relative_to("/run") / "aux/shards" / digest(job["uid"])
        llm.collective_rpc(
            "inkling_aux_begin", args=(job["uid"], len(ids), digest(ids), True, True, anchor, args.aux_early_states)
        )
        try:
            output = pilot.native_generate(llm, ids, dict(max_tokens=1, temperature=0, seed=42))
        finally:
            ranks = llm.collective_rpc("inkling_aux_end", args=(str(store),))
        _require(output.finished and list(output.prompt_token_ids) == ids, "auxiliary prompt changed")
        row = dict(
            uid=job["uid"],
            tokens=len(ids),
            prompt_sha256=digest(ids),
            ranks=ranks,
            anchor_visit=anchor,
            capture_early=args.aux_early_states,
            truncate=True,
            capture=True,
            actual_identity=info["identity"],
            unused_sampler_output=True,
        )
        check_capture(row, job, anchor, args.aux_early_states)
        atomic_write(path, row)
        print(job["uid"], "auxiliary captured", flush=True)


class DiskArena:
    """Expose already-created rank tensors to the unchanged live overlay."""

    def __init__(self, envelopes, embeddings, source_identity, source_signature):
        first = envelopes[0]
        self.envelopes, self.embeddings = envelopes, embeddings
        self.config = dict(
            length=first["snapshot"]["prefix_length"],
            prefix_sha256=first["prefix_sha256"],
            source=dict(identity=source_identity, signature=source_signature),
            target=dict(identity=first["identity"], signature=first["snapshot"]["signature"]),
        )
        self.buffers = {
            f"target/{rank}": e["snapshot"]["states"][0]["groups"]["cached_k"] for rank, e in enumerate(envelopes)
        }

    def tensor(self, key):
        if key == "embeddings":
            return self.embeddings
        role, rank, visit, state = key.split("/")
        _require(role == "target", "offline auxiliary requested unexpected state")
        return self.envelopes[int(rank)]["snapshot"]["states"][int(visit)]["groups"][state]


@torch.inference_mode()
def map_stage(args, plan, root):
    contract = recipe(
        args.checkpoint,
        args.aux_checkpoint,
        capture_early=args.aux_early_states,
        document_tail=args.document_tail,
        base_map_batch_rows=args.batch_rows,
    )
    _require(
        args.batch_rows in (4096, 8192) and args.map_dtype == "bfloat16", "composite mapper numerical policy changed"
    )
    index = json.loads((args.checkpoint / "index.json").read_text())
    provenance = index["run"]["provenance"]
    mini = json.loads((root / "mini/engine.json").read_text())
    small = json.loads((root / "small/engine.json").read_text())
    target = [{**s, "streams": [tuple(p) for p in s["streams"]]} for s in small["signature"]]
    auxinfo = json.loads((root / "aux/engine.json").read_text())
    _require(
        auxinfo["identity"] == small["identity"] and digest(auxinfo["signature"]) == digest(small["signature"]),
        "auxiliary and receiver models differ",
    )
    auxiliary = AuxWeights(args.aux_checkpoint, args.device)
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(index), recipe=contract, items={})
    with ResidentRidge(args.checkpoint, provenance, device=args.device, dtype=torch.bfloat16) as resident:
        for job in plan["items"]:
            ids, n, h = job["boundary"]["input_ids"], job["prefix_length"], job["boundary"]["native_head_tokens"]
            artifact = "mapped-" + digest([contract["recipe_digest"], ids[:n], small["identity"]])
            _require(not (root / "small" / (artifact + ".rank0.json")).exists(), "partial composite map requires audit")
            sources = read_envelopes(root / "mini", job["source_artifact"], mini["identity"], ids[:n])
            heads = read_envelopes(root / "small", job["head_artifact"], small["identity"], ids[:h]) if h else None
            bundle = torch.load(
                root / "mini" / (job["source_artifact"] + ".embeddings.pt"),
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
            bundle["identity"] = mini["identity"]
            envelopes, receipt = translate(
                resident,
                sources,
                provenance=provenance,
                source_input_ids=ids[:n],
                target_input_ids=ids[:n],
                embedding_bundle=bundle,
                target_identity=small["identity"],
                target_signature=target,
                head_input_ids=ids[:h],
                heads=heads,
                device=args.device,
                output_device=args.device,
                batch_rows=args.batch_rows,
            )
            cap = json.loads((root / "aux" / (digest(job["uid"]) + ".json")).read_text())
            check_capture(cap, job, auxiliary.anchor, args.aux_early_states)
            arena = DiskArena(envelopes, bundle["embeddings"], mini["identity"], mini["signature"])
            context = SimpleNamespace(arena=arena, auxiliary=auxiliary, capture=cap, result_root=args.result_root)
            overlay = AuxMapper.replace_globals(context, h)
            receipt.update(
                auxiliary=overlay,
                recipe_digest=contract["recipe_digest"],
                quality_implementation="disk-staged-native-small-auxiliary",
            )
            entry = dict(
                artifact=artifact,
                translation=receipt,
                auxiliary_capture=cap,
                recipe=contract,
                **save_translated(root / "small", artifact, envelopes),
            )
            report["items"][job["uid"]] = entry
            atomic_write(root / "mapping.json", report)
            print(job["uid"], "composite mapped", flush=True)
            del arena, context, envelopes, sources, heads, bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["capture", "map"])
    for key in ["plan", "directory", "aux-checkpoint"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--result-root", type=Path, default=Path("/result"))
    p.add_argument("--aux-early-states", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--document-tail", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--map-dtype", default="bfloat16")
    p.add_argument("--batch-rows", type=int, default=8192)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    p.add_argument("--engine-config", type=Path)
    p.add_argument("--max-model-len", type=int)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    root = pilot.bind_root(a.directory, plan)
    (capture if a.phase == "capture" else map_stage)(a, plan, root)


if __name__ == "__main__":
    main()
