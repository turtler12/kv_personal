"""Audit unchanged live auxiliary overlay against disk evaluation, state by state."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_map import _tensor_digest, translate
from kvt_vllm.inkling_official_auxiliary import DiskArena, check_capture, recipe
from kvt_vllm.inkling_small_aux_map import AuxMapper, AuxWeights
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_official_parity import StreamingBF16Ridge, compare


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def checked_snapshot(root, ref, original):
    path = root / Path(ref["path"]).relative_to(original)
    if sha(path) != ref["sha256"]:
        raise ValueError("live snapshot changed")
    return load(path)


def compare_envelopes(actual, expected, visits):
    rows = []
    for rank, (left, right) in enumerate(zip(actual, expected, strict=True)):
        for key in ["identity", "prefix_sha256"]:
            if left[key] != right[key]:
                raise ValueError("model identity or prefix changed")
        for visit in range(visits):
            a, b = [obj["snapshot"]["states"][visit] for obj in [left, right]]
            if (a["kv_start"], a["conv_start"]) != (b["kv_start"], b["conv_start"]):
                raise ValueError("state position changed")
            for state in STATES:
                rows.append(
                    dict(rank=rank, visit=visit, state=state, **compare(a["groups"][state], b["groups"][state]))
                )
    return rows


@torch.inference_mode()
def run(args):
    if torch.device(args.device).type != "cuda":
        raise ValueError("production BF16 GEMM requires CUDA")
    index = read(args.checkpoint / "index.json")
    contract = recipe(
        args.checkpoint,
        args.auxiliary,
        capture_early=True,
        document_tail=64,
        base_map_batch_rows=args.base_map_batch_rows,
        attention=args.aux_attention,
    )
    weights_type, mapper_type = AuxWeights, AuxMapper
    if args.aux_attention:
        from kvt_vllm.inkling_attention_aux_map import AuxMapper as AttentionMapper
        from kvt_vllm.inkling_attention_aux_map import AuxWeights as AttentionWeights

        weights_type, mapper_type = AttentionWeights, AttentionMapper
    weights = weights_type(args.auxiliary, args.device)
    audits = []
    for row in [r for r in read(args.proof / "summary.json")["records"] if r.get("state_snapshots")]:
        export = args.reference / digest(row["uid"])
        manifest, job = read(export / "manifest.json"), read(export / "job.json")
        if sha(args.checkpoint / "index.json") != manifest["checkpoint_index_sha256"]:
            raise ValueError("base checkpoint changed")
        ids, n, h = manifest["input_ids"], manifest["prefix_length"], manifest["native_head_tokens"]
        if digest(ids) != row["input_ids_sha256"]:
            raise ValueError("proof and reference prompt differs")
        snapshots = row["state_snapshots"]
        live = {
            role: [checked_snapshot(args.proof, r, args.original_proof_root) for r in snapshots[role]]
            for role in ["source", "head", "target"]
        }
        sources = [load(export / f"source-{r}.pt") for r in range(8)]
        heads = [load(export / f"head-{r}.pt") for r in range(8)]
        embedding = checked_snapshot(args.proof, snapshots["embeddings"], args.original_proof_root)
        if isinstance(embedding, dict):
            if embedding["prefix_sha256"] != digest(ids[:n]):
                raise ValueError("embedding bundle prompt differs")
            embedding = embedding["embeddings"]
        source_rows = compare_envelopes(sources, live["source"], 6)
        head_rows = compare_envelopes(heads, live["head"], 48)
        embedding_check = compare(load(export / "embeddings.pt"), embedding)
        precheck = dict(source_states=source_rows, head_states=head_rows, embeddings=embedding_check)
        save(args.output / (digest(row["uid"]) + "-inputs.json"), precheck)
        if not all(r["exact"] for r in source_rows + head_rows) or not embedding_check["exact"]:
            raise ValueError("cross-host retained input states differ; mapping not attempted")
        bundle = dict(
            identity=sources[0]["identity"],
            embeddings=embedding,
            info=dict(
                token_hash=digest(ids[:n]), stride=1, shape=list(embedding.shape), sha256=_tensor_digest(embedding)
            ),
        )
        with StreamingBF16Ridge(
            args.checkpoint, index["run"]["provenance"], device=args.device, dtype=torch.bfloat16
        ) as ridge:
            envelopes, receipt = translate(
                ridge,
                sources,
                provenance=index["run"]["provenance"],
                source_input_ids=ids[:n],
                target_input_ids=ids[:n],
                embedding_bundle=bundle,
                target_identity=live["target"][0]["identity"],
                target_signature=live["target"][0]["snapshot"]["signature"],
                head_input_ids=ids[:h],
                heads=heads,
                batch_rows=args.base_map_batch_rows,
                device=args.device,
                output_device=args.device,
            )
        cap = row["auxiliary_capture"]
        check_capture(cap, job, weights.anchor, True)
        arena = DiskArena(envelopes, embedding, sources[0]["identity"], sources[0]["snapshot"]["signature"])
        context = SimpleNamespace(arena=arena, auxiliary=weights, capture=cap, result_root=args.result_root)
        overlay = mapper_type.replace_globals(context, h)
        states = compare_envelopes(envelopes, live["target"], 48)
        audit = dict(
            uid=row["uid"],
            all_equal=all(r["exact"] for r in states),
            states=states,
            recipe=contract,
            translation=receipt,
            overlay=overlay,
            source_input_audit_sha256=sha(args.output / (digest(row["uid"]) + "-inputs.json")),
            input_ids_sha256=digest(ids),
            proof_summary_sha256=sha(args.proof / "summary.json"),
            runner_sha256=sha(Path(__file__)),
            latency_claim=False,
            decode_equivalence_claim=False,
        )
        save(args.output / (digest(row["uid"]) + "-audit.json"), audit)
        audits.append(dict(uid=row["uid"], all_equal=audit["all_equal"], checked_states=len(states)))
        save(args.output / "summary.json", dict(complete=len(audits) == 2, records=audits, recipe=contract))
        if not audit["all_equal"]:
            raise ValueError("auxiliary disk/live states differ; per-state diagnostics saved")
        print(row["uid"], len(states), "exact states", flush=True)
        del arena, context, envelopes, live, sources, heads, embedding


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["proof", "original-proof-root", "reference", "checkpoint", "auxiliary", "result-root", "output"]:
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--base-map-batch-rows", type=int, choices=[4096, 8192], required=True)
    p.add_argument("--aux-attention", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
