"""Capture missing full-bank teacher targets after the bounded oracle passes.

Reuses the dense experiment's frozen18/6/6 declaration and Mini visit46 causal
current-position normalized K stream as source. This command captures ONLY missing
Small targets. It does not train, select on benchmark answers, or launch itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_layer_stitch_screen import SMALL_REVISION


def capture(args):
    oracle = json.loads(args.oracle.read_text())
    _require(
        oracle.get("complete") and oracle.get("passed") and oracle.get("cut") == 36,
        "released Small full-bank oracle must pass before teacher collection",
    )
    design = json.loads(args.design.read_text())
    _require(file_digest(args.documents) == design["documents_sha256"], "frozen training documents changed")
    split = {
        uid: kind for kind, key in (("fit", "fit"), ("tune", "tune"), ("excluded", "excluded")) for uid in design[key]
    }
    _require(
        [len(design[k]) for k in ("fit", "tune", "excluded")] == [18, 6, 6] and len(split) == 30,
        "training declaration must be18/6/6 disjoint",
    )
    docs = [json.loads(line) for line in args.documents.read_text().splitlines()]
    _require(
        {d["id"] for d in docs} == set(split) and len(docs) == 30 and all(len(d["input_ids"]) == 32768 for d in docs),
        "teacher inputs differ from frozen original documents",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    index = dict(
        format="inkling-layer-stitch-teacher-index-v1",
        complete=False,
        oracle_sha256=file_digest(args.oracle),
        design_sha256=file_digest(args.design),
        documents_sha256=file_digest(args.documents),
        cut=36,
        stride=16,
        rows_per_document=2048,
        source="existing dense-hidden-local32k Mini visit46 k at t only, width2304; normalized AttnRes input; existing four-lag capture can supply this exact row",
        targets="seven native Small block-bank streams plus fused next-attention input; all predicted at inference",
        training_status="capture only; no fitted or evaluated learned adapter",
        records={},
    )
    atomic_write(args.output / "index.json", index)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=str(args.model),
        revision=SMALL_REVISION,
        tensor_parallel_size=8,
        worker_extension_cls="kvt_vllm.inkling_layer_stitch.StitchTrainingWorker",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        speculative_config=None,
        max_num_seqs=1,
        max_model_len=32769,
        max_num_batched_tokens=1024,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.9,
        language_model_only=True,
        generation_config="vllm",
    )
    for row in docs:
        uid = row["id"]
        item = dict(
            id=uid, length=32768, split=split[uid], input_ids_sha256=digest(row["input_ids"]), revision=SMALL_REVISION
        )
        _require(
            item["input_ids_sha256"] == design["documents"][uid]["input_ids_sha256"], "document token hash differs"
        )
        with (args.output / (digest(uid) + ".intent.json")).open("x") as f:
            json.dump(item, f)
        llm.collective_rpc("inkling_stitch_training_begin", args=(item,))
        out = llm.generate(
            [TokensPrompt(prompt_token_ids=row["input_ids"])],
            SamplingParams(temperature=0, max_tokens=1, detokenize=False),
            use_tqdm=False,
        )[0]
        _require(out.finished and list(out.prompt_token_ids) == row["input_ids"], "teacher prompt changed")
        receipts = llm.collective_rpc("inkling_stitch_training_end", args=(str(args.output),))
        _require(
            sorted(r["rank"] for r in receipts) == list(range(8)) and len({r["targets_sha256"] for r in receipts}) == 1,
            "replicated teacher streams differ acrossTP ranks",
        )
        index["records"][uid] = dict(**item, receipts=receipts)
        index["complete"] = len(index["records"]) == 30
        atomic_write(args.output / "index.json", index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "oracle", "documents", "design", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    capture(p.parse_args())
