"""Staged real packed-vLLM Mini/native-Small/mapped-Small pilot coordinator.

GPU stages are explicit CLI commands on dedicated, idle devices; importing this
module, preparing plans, and exporting reports do not initialize vLLM. Typical
order: prepare; capture --role mini; capture --role small; map; generate --arm
big/mapped; selection-report. For quality, generate the three requested arms
(small=Mini, big=Small, mapped=translated Small), then export-quality through the
existing frozen-ledger scorer. Native controls may instead be reused through
the repository's separately audited native-import workflow.

Quality uses the ledger's exact 12-token native opening and variable question
suffix. Mini reads opening+document at their ORIGINAL absolute positions; only
document rows are translated. Identical native openings are captured once and
reused by token digest. Raw latency maps N-1 tokens with zero native opening,
then executes one native prompt token and generates exactly one output token.
Selection maps L-2 tokens, runs one native prompt token and scores the held-out
last token using the official selection helper, separately from public quality.

This is a FUNCTIONAL DISK-STAGED path. All real CUDA forwards, rank file writes,
reads, mapping, and suffix/decode wall times are preserved separately. There is
no live streaming TTFT measurement or synthesized speedup. Mapping supports
ResidentRidge on a separately available GPU; model lifecycle belongs to the
caller/process and no engine is silently stopped or another service reused.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated, translate
from kvt_vllm.inkling_rpc import WORKER_EXTENSION
from kvt_vllm.inkling_training import tensor_digest
from kvt_vllm.inkling_transfer import atomic_write, digest, load_rank, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import VERSION, _require, from_model
from scripts import inkling_quality as quality
from scripts.inkling_quality_tokens import validate_ledger
from scripts.inkling_ridge_apply import ResidentRidge

FORMAT = "inkling-packed-pilot-plan-v1"


def _job(uid, boundary, generation, **extra):
    ids = boundary["input_ids"]
    h, n, s = (boundary[k] for k in ("native_head_tokens", "mapped_context_tokens", "native_suffix_tokens"))
    _require(all(type(t) is int and t >= 0 for t in ids) and all(type(v) is int for v in (h, n, s))
             and h >= 0 and n > 0 and s > 0
             and h + n + s == len(ids), "invalid exact head/context/suffix partition")
    _require(boundary["input_ids_sha256"] == digest(ids), "input ID digest mismatch")
    return {"uid": uid, "boundary": boundary, "generation": generation,
            "prefix_length": h + n, "source_artifact": "mini-" + digest(ids[:h + n]),
            "head_artifact": "head-" + digest(ids[:h]) if h else None, **extra}


def prepare_quality(manifest, ledger, config):
    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    from kvt.evals.protocol import api_messages

    quality.validate_manifest(manifest)
    quality.validate_config(config)
    boundaries = validate_ledger(ledger, manifest)
    _require(config["arms"]["small"]["revision"] == ledger["models"]["mini"]["revision"]
             and config["arms"]["big"]["revision"] == ledger["models"]["small"]["revision"], "ledger model pin mismatch")
    jobs = []
    for item in manifest["items"]:
        boundary = boundaries[item["uid"]]
        spec = manifest["provenance"]["evals"][item["eval_id"]]["spec"]
        _require(spec["think"] == "off" and boundary["native_head_tokens"] == 12
                 and boundary["reasoning_effort"] == "none", "quality requires the actual 12-token thinking-off opening")
        _require(quality.input_payload(item, spec)["prompt_sha256"] == boundary["prompt_sha256"],
                 "ledger canonical prompt differs from frozen item")
        generation = dict(temperature=0, seed=manifest["seed"], max_tokens=spec["budget_first"])
        generation.update(config.get("generation", {}))
        messages = list(api_messages(build(EvalSpec, spec), quality._item(item), qonly=False))
        jobs.append(_job(item["uid"], boundary, generation, item_id=item["id"], messages=messages))
    return freeze_plan({"kind": "quality", "items": jobs,
                        "quality": {"manifest": manifest, "ledger": ledger, "config": config}})


def prepare_raw(rows, *, kind, window="daytime"):
    _require(kind in {"latency", "selection"}, "invalid raw plan kind")
    _require(window in {"daytime", "overnight"} and (kind == "latency" or window == "daytime"), "invalid raw plan window")
    jobs = []
    for row in rows:
        ids = row["prompt_ids"] if kind == "selection" else row["input_ids"]
        _require(1 < len(ids) <= (262144 if window == "daytime" else 1048575), f"raw {window} prompt exceeds its timing window")
        if window == "overnight":
            _require(len(ids) in {524288, 1048575}, "overnight requires exact 524288 or 1048575 IDs; never truncate")
        if kind == "selection":
            _require(row["prefix_length"] == len(ids) - 1, "selection must hold out last token and retain one native token")
            _require(type(row["target_token_id"]) is int and row["target_token_id"] >= 0
                     and row["input_ids_sha256"] == digest([*ids, row["target_token_id"]]),
                     "selection held-out document digest differs")
        elif "input_ids_sha256" in row:
            _require(row["input_ids_sha256"] == digest(ids), "latency input digest differs")
        boundary = {"input_ids": ids, "input_ids_sha256": digest(ids), "prompt_tokens": len(ids),
                    "native_head_tokens": 0, "mapped_context_tokens": len(ids) - 1, "native_suffix_tokens": 1}
        generation = {"temperature": 1.0 if kind == "selection" else 0.0, "seed": 42, "max_tokens": 1}
        if kind == "selection":
            generation.update(top_p=1.0, top_k=-1, logprob_token_ids=[row["target_token_id"]])
        jobs.append(_job(row["id"], boundary, generation, selection_case=row if kind == "selection" else None))
    return freeze_plan({"kind": kind, "items": jobs, **({"window": "overnight"} if window == "overnight" else {})})


def freeze_plan(body):
    _require(body["items"] and len({j["uid"] for j in body["items"]}) == len(body["items"]), "duplicate/empty pilot items")
    value = {"format": FORMAT, **body}
    return {**value, "plan_sha256": digest(value)}


def check_plan(plan):
    _require(plan["format"] == FORMAT and plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"}),
             "pilot plan digest mismatch")


def bind_root(root, plan):
    check_plan(plan)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "plan.json"
    if path.exists():
        _require(json.loads(path.read_text()) == plan, "directory belongs to another frozen pilot plan")
    else:
        atomic_write(path, plan)
    return root


def worker_geometry(worker, revision):
    """Actual worker RPC; no document/model forward or replacement buffers."""
    bridge = from_model(worker.model_runner.get_model())
    config = worker.vllm_config.model_config
    identity = {"runtime": VERSION, "model": str(config.model), "model_revision": revision,
                "world": bridge.world, "config_sha256": digest(config.hf_config.to_dict()), "precision": str(config.dtype)}
    return {"identity": identity, "signature": bridge._signature(), "rank": bridge.rank}


def engine_kwargs(args, root, plan, *, max_chunk_tokens=8192):
    _require(args.tp > 0 and 0 < args.batch_tokens <= max_chunk_tokens,
             f"require positive TP and <={max_chunk_tokens} prefill chunks")
    needed = max(len(j["boundary"]["input_ids"]) + j["generation"]["max_tokens"] for j in plan["items"])
    maximum = args.max_model_len or needed
    _require(maximum >= needed, "engine context limit truncates a frozen request or its output budget")
    result = dict(model=str(Path(args.model).resolve()), revision=args.revision, tensor_parallel_size=args.tp,
                  worker_extension_cls=WORKER_EXTENSION,
                  dtype="bfloat16", kv_cache_dtype="bfloat16", enforce_eager=True, enable_prefix_caching=False,
                  async_scheduling=False, speculative_config=None, logprobs_mode="raw_logprobs", enable_sleep_mode=False,
                  max_num_seqs=getattr(args,"quality_batch",1), max_model_len=maximum,
                  max_num_batched_tokens=args.batch_tokens, enable_chunked_prefill=True, generation_config="vllm",
                  gpu_memory_utilization=args.gpu_memory_utilization, seed=42,
                  kv_transfer_config={"kv_connector": "InklingNativeConnector", "kv_role": "kv_both",
                      "kv_connector_module_path": "kvt_vllm.inkling_connector",
                      "kv_connector_extra_config": {"directory": str(root), "model_revision": args.revision}})
    if getattr(args, "quality_batch", 1) > 1:
        result["kv_transfer_config"]["kv_connector_extra_config"]["per_request_batch_proofs"] = True
    if args.engine_config:
        extra = json.loads(args.engine_config.read_text())
        _require(not set(extra).intersection(result), "engine overrides change pilot safeguards")
        result.update(extra)
    return result


def open_engine(args, root, plan):
    if plan["kind"] == "quality":
        arm = getattr(args, "arm", None) or ("small" if args.role == "mini" else "big")
        _require(args.revision == plan["quality"]["config"]["arms"][arm]["revision"],
                 "requested model revision differs from frozen quality arm")
    _require(importlib.metadata.version("vllm") == VERSION, "pinned vLLM required")
    from vllm import LLM

    root.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", "")
    settings = engine_kwargs(args, root, plan)
    began = time.perf_counter()
    llm = LLM(**settings)
    replies = llm.collective_rpc("inkling_geometry", args=(args.revision,))
    _require(sorted(r["rank"] for r in replies) == list(range(args.tp))
             and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in replies}) == 1,
             "worker geometry/identity disagreement")
    # JSON metadata is reused by later processes; stream tuples must not make
    # the same native layout compare unequal after a serialization round trip.
    info = json.loads(json.dumps({k: v for k, v in replies[0].items() if k != "rank"}))
    path = root / "engine.json"
    if path.exists():
        _require(json.loads(path.read_text()) == info, "deployment identity/layout changed between stages")
    else:
        atomic_write(path, info)
    atomic_write(root / "latest-launch.json", {"settings": settings, "startup_wall_seconds": time.perf_counter() - began,
                                              "scope": "dedicated native CUDA engine startup, outside per-item timing"})
    return llm, info


def native_generate(llm, ids, generation, *, transfer=None, capture=False):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    settings = dict(generation)
    template = settings.pop("chat_template_kwargs", None)
    _require(template in (None, {"reasoning_effort": "none"}), "frozen thinking-off template cannot be overridden")
    effort = settings.pop("reasoning_effort", None)
    _require(effort in (None, "none"), "native token prompts require frozen thinking-off reasoning effort")
    allowed = {"temperature", "seed", "max_tokens", "top_p", "top_k", "min_p", "repetition_penalty", "logprob_token_ids"}
    _require(set(settings) <= allowed, "unsupported frozen generation setting")
    if capture:
        settings = {"max_tokens": 1, "temperature": 0, "ignore_eos": True, "detokenize": False}
    else:
        settings.update(skip_special_tokens=False, spaces_between_special_tokens=False)
    params = SamplingParams(**settings, extra_args={"kv_transfer_params": transfer} if transfer else None)
    result = llm.generate([TokensPrompt(prompt_token_ids=ids)], [params], use_tqdm=False)[0]
    _require(list(result.prompt_token_ids) == ids and result.finished and len(result.outputs) == 1,
             "native generation did not consume the exact requested prompt or finish")
    return result


def capture_stage(args, plan, root):
    stage = root / args.role
    llm, info = open_engine(args, stage, plan)
    records = []
    for job in plan["items"]:
        ids = job["boundary"]["input_ids"]
        n = job["prefix_length"] if args.role == "mini" else job["boundary"]["native_head_tokens"]
        if not n:
            continue  # Small geometry was collected without a native context forward.
        artifact = job["source_artifact"] if args.role == "mini" else job["head_artifact"]
        began = time.perf_counter()
        reused = (stage / f"{artifact}.rank0.json").exists()
        if not reused:
            native_generate(llm, ids[:n], {}, capture=True,
                            transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            wait_capture_receipts(stage, artifact, args.tp)
        receipts = verify_ranks(stage, artifact, info["identity"], n, digest(ids[:n]), args.tp)
        if args.role == "mini":
            path = stage / f"{artifact}.embeddings.pt"
            if not path.exists():
                replies = llm.collective_rpc("inkling_embeddings", args=(ids[:n], 1, str(stage), artifact))
                _require(sorted(r["rank"] for r in replies) == list(range(args.tp))
                         and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in replies}) == 1,
                         "native embedding TP replicas disagree")
            bundle = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            _require(bundle["info"]["token_hash"] == digest(ids[:n]) and bundle["info"]["stride"] == 1
                     and tensor_digest(bundle["embeddings"]) == bundle["info"]["sha256"], "native embedding artifact mismatch")
        records.append({"uid": job["uid"], "artifact": artifact, "prefix_length": n, "reused": reused,
                        "rank_receipts": receipts, "capture_and_disk_wall_seconds": time.perf_counter() - began})
        atomic_write(stage / "capture.json", {"plan_sha256": plan["plan_sha256"], "records": records,
                                              "scope": "real CUDA forwards plus synchronous disk, not serving TTFT"})


def map_stage(args, plan, root):
    index = json.loads((args.checkpoint / "index.json").read_text())
    provenance = index["run"]["provenance"]
    small = json.loads((root / "small" / "engine.json").read_text())
    mini = json.loads((root / "mini" / "engine.json").read_text())
    target_signature = [{**s, "streams": [tuple(pair) for pair in s["streams"]]} for s in small["signature"]]
    report = {"plan_sha256": plan["plan_sha256"], "mapper_digest": digest(index), "items": {}}
    adapter = None
    _require(not getattr(args, "attention_adapter", None) or getattr(args, "adapter", None), "attention correction requires base adapter")
    if getattr(args, "adapter", None):
        settings = json.loads((args.adapter / "index.json").read_text())
        if settings.get("design", {}).get("format") in {"inkling-lexical-kv-v1", "inkling-joint-lexical-kv-v1"}:
            from kvt_vllm.inkling_lexical import ResidentLexical as Adapter
        else:
            from kvt_vllm.inkling_residual import ResidentResidual as Adapter
        adapter = Adapter(args.adapter, args.checkpoint, provenance, device=args.device)
        if getattr(args, "attention_adapter", None):
            from kvt_vllm.inkling_attention_adapter import ResidentAttention
            adapter = ResidentAttention(args.attention_adapter, adapter)
        report["mapper_digest"] = digest([digest(index), adapter.adapter_sha256])
    _require(getattr(args, "map_dtype", "float32") == "float32" or args.resident, "BF16 mapping requires resident weights")
    _require(getattr(args, "map_dtype", "float32") == "float32" or adapter is None, "BF16 mapping requires a folded checkpoint")
    resident = ResidentRidge(args.checkpoint, provenance, device=args.device,
                             dtype=getattr(torch, getattr(args, "map_dtype", "float32"))) if args.resident else None
    try:
        for job in plan["items"]:
            began = time.perf_counter()
            ids, n, h = job["boundary"]["input_ids"], job["prefix_length"], job["boundary"]["native_head_tokens"]
            artifact = "mapped-" + digest([report["mapper_digest"], ids[:n], small["identity"]])
            if (root / "small" / f"{artifact}.rank0.json").exists():
                ranks = verify_ranks(root / "small", artifact, small["identity"], n, digest(ids[:n]), small["identity"]["world"])
                receipt = load_rank(root / "small", artifact, ranks[0])["translation"]
                _require(receipt["mapper_sha256"] == report["mapper_digest"], "reused map checkpoint differs")
                stage_receipt = {"reused": True, "translation": receipt, "rank_receipts": ranks}
            else:
                sources = read_envelopes(root / "mini", job["source_artifact"], mini["identity"], ids[:n])
                heads = read_envelopes(root / "small", job["head_artifact"], small["identity"], ids[:h]) if h else None
                bundle = torch.load(root / "mini" / f"{job['source_artifact']}.embeddings.pt", weights_only=True,
                                    map_location="cpu", mmap=True)
                bundle["identity"] = mini["identity"]
                envelopes, receipt = translate(resident or args.checkpoint, sources, provenance=provenance,
                    source_input_ids=ids[:n], target_input_ids=ids[:n], embedding_bundle=bundle,
                    target_identity=small["identity"], target_signature=target_signature,
                    head_input_ids=ids[:h], heads=heads, device=args.device, batch_rows=args.batch_rows, adapter=adapter)
                stage_receipt = {"reused": False, "translation": receipt,
                                 **save_translated(root / "small", artifact, envelopes)}
            report["items"][job["uid"]] = {"artifact": artifact, **stage_receipt,
                "map_stage_wall_seconds": time.perf_counter() - began, "includes_disk_io": True}
            atomic_write(root / "mapping.json", report)
    finally:
        if resident:
            resident.close()
        if adapter:
            adapter.close()


def loaded_request_id(result, artifact, prefix_length, prompt_length):
    """Correlate the externally named output with its scheduler completion reply."""
    reply = getattr(result, "kv_transfer_params", None)
    _require(isinstance(reply, dict)
             and reply.get("inkling_loaded") == artifact
             and reply.get("injected_tokens") == prefix_length
             and reply.get("native_prompt_tokens") == prompt_length - prefix_length
             and isinstance(reply.get("internal_request_id"), str)
             and bool(reply["internal_request_id"]), "missing/mismatched scheduler load completion reply")
    return reply["internal_request_id"]


def verify_loaded(root, artifact, ranks, job, request_id, started_ns):
    ids, n = job["boundary"]["input_ids"], job["prefix_length"]
    results = []
    for rank in ranks:
        path = root / f"{artifact}.loaded.rank{rank['rank']}.json"
        _require(path.stat().st_mtime_ns >= started_ns, "stale load receipt predates this generation")
        loaded = json.loads(path.read_text())
        expected = {"request_id": request_id, "artifact": artifact, "identity": rank["identity"], "rank": rank["rank"],
                    "prefix_sha256": digest(ids[:n]), "prefix_length": n, "rank_sha256": rank["sha256"],
                    "prompt_length": len(ids), "native_prompt_start": n, "native_prompt_stop": len(ids),
                    "native_tokens_expected": len(ids) - n, "native_tokens_scheduled": len(ids) - n,
                    "native_tokens_observed": len(ids) - n, "prefill_complete": True}
        _require(all(loaded.get(k) == v for k, v in expected.items()), "incomplete/mismatched native suffix receipt")
        position = n
        for i, chunk in enumerate(loaded["native_prefill_chunks"]):
            _require(chunk["start"] == position and chunk["stop"] > position
                     and chunk["scheduled"] == chunk["observed"] == chunk["stop"] - position
                     and chunk["restored_prefix"] == (i == 0), "native suffix overlap/gap/repeated restore")
            position = chunk["stop"]
        _require(position == len(ids), "native suffix lacks final chunk")
        results.append(loaded)
    return results


def parsed_quality(llm, job, output, revision):
    """Use the installed official Inkling parser, never invented delimiter rules."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager

    tokenizer = llm.get_tokenizer()
    parser = ReasoningParserManager.get_reasoning_parser("inkling")(tokenizer)
    request = ChatCompletionRequest(model="inkling", messages=job["messages"], reasoning_effort="none")
    parser.adjust_request(request)
    parser.set_prompt_token_ids(job["boundary"]["input_ids"])
    parser.adjust_initial_state_from_prompt(job["boundary"]["input_ids"])
    raw = tokenizer.decode(list(output.token_ids), skip_special_tokens=False)
    reasoning, content = parser.extract_reasoning(raw, request)
    response = quality.parse_openai_response({"choices": [{"message": {"role": "assistant", "content": content,
        "reasoning": reasoning}, "finish_reason": output.finish_reason}],
        "usage": {"prompt_tokens": len(job["boundary"]["input_ids"]), "completion_tokens": len(output.token_ids)},
        "served": {"revision": revision, "thinking": False, "thinking_basis": "exact frozen thinking-off template IDs"}})
    response.update({key: job["boundary"][key] for key in ("input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256")})
    response["context_tokens"] = job["boundary"]["mapped_context_tokens"]
    response["raw_output_text"], response["raw_output_ids"] = raw, list(output.token_ids)
    return response


def recomputed_context_tokens(boundary, original, *, mapping_entry=None):
    """Count exact frozen context moved into native opening and/or suffix."""
    _require(boundary["input_ids_sha256"] == original["input_ids_sha256"]
             and boundary["input_ids"] == original["input_ids"]
             and digest(boundary["input_ids"]) == original["input_ids_sha256"],
             "repair must preserve the exact frozen prompt IDs")
    for value in (boundary, original):
        parts = [value[k] for k in ("native_head_tokens", "mapped_context_tokens", "native_suffix_tokens")]
        _require(all(type(p) is int for p in parts) and parts[0] >= 0 and min(parts[1:]) > 0
                 and sum(parts) == len(value["input_ids"]), "repair native suffix/head partition is invalid")
    head = boundary["native_head_tokens"] - original["native_head_tokens"]
    suffix = boundary["native_suffix_tokens"] - original["native_suffix_tokens"]
    count = original["mapped_context_tokens"] - boundary["mapped_context_tokens"]
    _require(head >= 0 and suffix >= 0 and 0 <= count == head + suffix,
             "repair must move mapped context into the native suffix/head")
    if head:
        _require(isinstance(mapping_entry, dict) and "interior" in mapping_entry,
                 "expanded native head requires physical interior audit")
        audit, receipt = mapping_entry["interior"], mapping_entry["translation"]
        a, b = boundary["native_head_tokens"], len(boundary["input_ids"]) - boundary["native_suffix_tokens"]
        identity = receipt["target_identity"]
        world = identity["world"]
        _require(audit["coverage"]["native_head"] == [0, a]
                 and audit["coverage"]["translated"] == [a, b]
                 and audit["coverage"]["native_suffix"] == [b, len(boundary["input_ids"])]
                 and audit["coverage"]["original_ids_sha256"] == original["input_ids_sha256"]
                 and receipt["native_head_tokens"] == a and receipt["translated_context_tokens"] == b-a
                 and len(audit["bitwise_native_rows_per_rank"]) == world
                 and all(n > 0 for n in audit["bitwise_native_rows_per_rank"]), "interior native head coverage mismatch")
        for field, length in (("native_head_rank_receipts", a), ("translated_rank_receipts", b)):
            ranks = audit[field]
            _require(len(ranks) == world and all(r["rank"] == i and r["world"] == world
                     and r["identity"] == identity and r["prefix_length"] == length
                     and r["prefix_sha256"] == digest(boundary["input_ids"][:length])
                     and r["bytes"] > 0 and len(r["sha256"]) == 64 for i, r in enumerate(ranks)),
                     "interior physical rank receipts mismatch")
        _require(audit["translated_rank_receipts"] == mapping_entry["rank_receipts"],
                 "interior audit describes another mapped artifact")
    return count


def generate_stage(args, plan, root, *, engine=None, receiver_root=None):
    originals = {b["uid"]: b for b in plan["quality"]["ledger"]["items"]} if plan["kind"] == "quality" else {}
    role = "mini" if args.arm == "small" else "small"
    receiver_root = root / role if receiver_root is None else receiver_root
    llm, info = engine or open_engine(args, receiver_root, plan)
    mapping = json.loads((root / "mapping.json").read_text()) if args.arm == "mapped" else None
    if mapping:
        _require(mapping["plan_sha256"] == plan["plan_sha256"], "mapping belongs to another plan")
    directory = root / "responses" / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    for job in plan["items"]:
        path = directory / (digest(job["uid"]) + ".json")
        if path.exists():
            previous = json.loads(path.read_text())
            _require(previous["plan_sha256"] == plan["plan_sha256"] and previous["identity"] == info["identity"],
                     "archived response belongs to another plan/deployment")
            continue  # Failed attempts remain failures; explicit new output root is required to retry.
        attempt = {"format": "inkling-packed-pilot-attempt-v1", "plan_sha256": plan["plan_sha256"], "uid": job["uid"],
                   "arm": args.arm, "generation": job["generation"], "identity": info["identity"], "status": "error",
                   "scope": "disk-staged native CUDA execution; no live serving speedup", "client_ttft_ms": None}
        began, started_ns = time.perf_counter(), time.time_ns()
        try:
            transfer, ranks = None, None
            if mapping:
                entry = mapping["items"][job["uid"]]
                artifact = entry["artifact"]
                ranks = verify_ranks(receiver_root, artifact, info["identity"], job["prefix_length"],
                                     digest(job["boundary"]["input_ids"][:job["prefix_length"]]), args.tp)
                transfer = {"inkling_action": "load", "inkling_artifact": artifact,
                            "inkling_prefix_length": job["prefix_length"]}
            result = native_generate(llm, job["boundary"]["input_ids"], job["generation"], transfer=transfer)
            output = result.outputs[0]
            attempt["raw_generation"] = {"request_id": result.request_id, "token_ids": list(output.token_ids),
                                         "text": output.text, "finish_reason": output.finish_reason,
                                         "stop_reason": output.stop_reason,
                                         "kv_transfer_params": getattr(result, "kv_transfer_params", None)}
            if getattr(output, "logprobs", None):
                attempt["raw_generation"]["logprobs"] = [
                    {str(k): float(v.logprob) for k, v in row.items()} for row in output.logprobs]
            if mapping:
                internal_id = loaded_request_id(result, artifact, job["prefix_length"], len(job["boundary"]["input_ids"]))
                attempt["load_receipts"] = verify_loaded(receiver_root, artifact, ranks, job, internal_id, started_ns)
                attempt["mapping_receipt"] = entry
            if plan["kind"] == "quality":
                response = parsed_quality(llm, job, output, args.revision)
                if mapping:
                    response["transfer"] = {"mapper_digest": mapping["mapper_digest"],
                        "source_revision": entry["translation"]["source_identity"]["model_revision"],
                        "target_revision": args.revision, "target_native_context_tokens":
                            recomputed_context_tokens(job["boundary"], originals[job["uid"]], mapping_entry=entry),
                        **{k: job["boundary"][k] for k in ("mapped_context_tokens", "native_head_tokens",
                           "native_suffix_tokens", "input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256")}}
                attempt["response"] = response
            elif plan["kind"] == "selection":
                from scripts.inkling_selection import boundary_score
                _require(len(output.token_ids) == 1 and output.logprobs and len(output.logprobs) == 1,
                         "selection must return one native token logprob row")
                attempt["selection"] = boundary_score(job["selection_case"], output.logprobs[0])
                attempt["raw_logprobs"] = {str(k): float(v.logprob) for k, v in output.logprobs[0].items()}
            else:
                _require(len(output.token_ids) == 1, "raw latency must generate exactly one token")
            attempt["status"] = "ok"
        except Exception as exc:
            attempt["error"] = f"{type(exc).__name__}: {exc}"
        attempt["native_generation_and_receipts_wall_seconds"] = time.perf_counter() - began
        atomic_write(path, attempt)
        print(json.dumps({"uid": job["uid"], "arm": args.arm, "status": attempt["status"], "error": attempt.get("error")}), flush=True)


def archived_response(*, item, eval_spec, backend, generation):
    key = digest([item["id"], item["prompt_sha256"]])
    uid = backend["item_uid_by_prompt"][key]
    record = json.loads((Path(backend["responses_dir"]) / (digest(uid) + ".json")).read_text())
    _require(record["plan_sha256"] == backend["plan_sha256"] and record["generation"] == generation,
             "archived response plan/generation mismatch")
    _require(record["uid"] == uid and record["identity"]["model_revision"] == backend["revision"],
             "archived response item/model identity mismatch")
    if record["status"] != "ok":
        raise quality.ResponseError(record.get("error", "staged generation failed"), record)
    response = copy.deepcopy(record["response"])
    _require(response["prompt_sha256"] == item["prompt_sha256"], "archived canonical prompt differs")
    response["packed_pilot_receipt"] = {k: v for k, v in record.items() if k != "response"}
    return response


def selection_report_stage(plan, root):
    from scripts.inkling_selection import selection_report
    _require(plan["kind"] == "selection", "selection report requires held-out plan")
    records = {}
    for arm in ("big", "mapped"):
        records[arm] = [json.loads((root / "responses" / arm / (digest(j["uid"]) + ".json")).read_text()) for j in plan["items"]]
        _require(all(r["status"] == "ok" and r["plan_sha256"] == plan["plan_sha256"] for r in records[arm]),
                 "selection has failed/incompatible attempts")
    mapping = json.loads((root / "mapping.json").read_text())
    _require(mapping["plan_sha256"] == plan["plan_sha256"], "selection mapping belongs to another plan")
    identities = {digest(r["identity"]) for arm in records.values() for r in arm}
    _require(len(identities) == 1, "selection native and mapped Small deployments differ")
    for job, record in zip(plan["items"], records["mapped"], strict=True):
        _require(record["uid"] == job["uid"] and record["mapping_receipt"] == mapping["items"][job["uid"]]
                 and record["mapping_receipt"]["translation"]["mapper_sha256"] == mapping["mapper_digest"],
                 "selection response mapper differs")
    report = selection_report([j["selection_case"] for j in plan["items"]],
                              [r["selection"] for r in records["big"]], [r["selection"] for r in records["mapped"]])
    result = {"plan_sha256": plan["plan_sha256"], "mapper_digest": mapping["mapper_digest"],
              "target_identity": records["big"][0]["identity"], "report": report, "attempts_sha256": digest(records)}
    result["report_sha256"] = digest(result)
    atomic_write(root / "selection-report.json", result)
    return result


def export_quality(args, plan, root):
    _require(plan["kind"] == "quality", "quality export requires frozen quality plan")
    frozen = plan["quality"]
    config = copy.deepcopy(frozen["config"])
    mapping = json.loads((root / "mapping.json").read_text()) if "mapped" in args.arms else None
    if mapping:
        selection = json.loads(args.selection_report.read_text())
        _require(mapping["plan_sha256"] == plan["plan_sha256"], "quality mapping belongs to another plan")
        _require(selection["report_sha256"] == digest({k: v for k, v in selection.items() if k != "report_sha256"})
                 and selection["mapper_digest"] == mapping["mapper_digest"] and len(selection["report"]["documents"]) == 6
                 and selection["target_identity"] == json.loads((root / "small" / "engine.json").read_text())["identity"],
                 "public mapped export requires matching six-document selection report")
        config["arms"]["mapped"]["mapper_digest"] = mapping["mapper_digest"]
    ids = {digest([j["item_id"], j["boundary"]["prompt_sha256"]]): j["uid"] for j in plan["items"]}
    _require(len(ids) == len(plan["items"]), "ambiguous item IDs in archive callback")
    for arm in args.arms:
        config["arms"][arm].update(kind="python", entrypoint="kvt_vllm.inkling_pilot:archived_response",
            response_format=quality.FINAL_CONTENT, responses_dir=str(root / "responses" / arm),
            plan_sha256=plan["plan_sha256"], item_uid_by_prompt=ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(Path(str(args.output) + ".config.json"), config)
    quality.run(frozen["manifest"], config, args.output, arms=args.arms, token_ledger=frozen["ledger"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--kind", choices=["quality", "latency", "selection"], required=True)
    prep.add_argument("--window", choices=["daytime", "overnight"], default="daytime")
    for name in ("manifest", "ledger", "config", "inputs", "documents"):
        prep.add_argument("--" + name, type=Path)
    prep.add_argument("--output", type=Path, required=True)
    for name in ("capture", "map", "generate", "selection-report", "export-quality"):
        command = sub.add_parser(name)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--directory", type=Path, required=True)
        if name in {"capture", "generate"}:
            command.add_argument("--role", choices=["mini", "small"], required=True) if name == "capture" else command.add_argument(
                "--arm", choices=["small", "big", "mapped"], required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--revision", required=True)
            command.add_argument("--tp", type=int, required=True)
            command.add_argument("--max-model-len", type=int)
            command.add_argument("--batch-tokens", type=int, default=1024)
            command.add_argument("--gpu-memory-utilization", type=float, default=0.85)
            command.add_argument("--engine-config", type=Path)
        elif name == "map":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--adapter", type=Path)
            command.add_argument("--attention-adapter", type=Path)
            command.add_argument("--device", default="cpu")
            command.add_argument("--resident", action="store_true")
            command.add_argument("--map-dtype", choices=("float32", "bfloat16"), default="float32")
            command.add_argument("--batch-rows", type=int, default=512)
        elif name == "export-quality":
            command.add_argument("--arm", choices=quality.ARMS, action="append", dest="arms", required=True)
            command.add_argument("--selection-report", type=Path)
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.kind == "quality":
            plan = prepare_quality(*(json.loads(p.read_text()) for p in (args.manifest, args.ledger, args.config)))
        elif args.kind == "selection":
            from scripts.inkling_selection import selection_cases
            plan = prepare_raw(selection_cases(args.documents), kind="selection")
        else:
            with args.inputs.open() as stream:
                rows = list(map(json.loads, stream))
            if args.window == "daytime":
                rows = [r for r in rows if len(r["input_ids"]) <= 262144]
            plan = prepare_raw(rows, kind="latency", window=args.window)
        _require(not args.output.exists(), "frozen plan already exists")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(args.output, plan)
        return
    plan = json.loads(args.plan.read_text())
    root = bind_root(args.directory, plan)
    if args.command == "capture":
        capture_stage(args, plan, root)
    elif args.command == "map":
        map_stage(args, plan, root)
    elif args.command == "generate":
        generate_stage(args, plan, root)
    elif args.command == "selection-report":
        selection_report_stage(plan, root)
    else:
        _require("mapped" not in args.arms or args.selection_report is not None, "mapped export requires --selection-report")
        export_quality(args, plan, root)


if __name__ == "__main__":
    main()
