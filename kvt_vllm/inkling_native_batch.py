"""Bounded batched native controls on exact frozen token IDs; no cache transfer.

Each batch has an exclusive pre-forward intent. An uncertain/failed batch is
never silently regenerated. Responses use the existing pilot archive contract.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from scripts.inkling_quality import digest


def run(args):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    assert plan["kind"] == "quality" and 1 <= args.batch_size <= 8
    assert 1 <= len(plan["items"]) <= 100 and args.arm in ("small", "big")
    assert args.revision == plan["quality"]["config"]["arms"][args.arm]["revision"]
    assert importlib.metadata.version("vllm") == pilot.VERSION
    role = "mini" if args.arm == "small" else "small"
    root = pilot.bind_root(args.directory, plan)
    weights = Path(args.model)
    pin_files = [weights / "config.json", *sorted(weights.glob("*.safetensors"))]
    assert len(pin_files) >= 2
    pins = {}
    for path in pin_files:
        metadata = weights / ".cache/huggingface/download" / (path.name + ".metadata")
        text = metadata.read_text()
        assert text.splitlines()[0] == args.revision
        pins[path.name] = {"bytes": path.stat().st_size, "download_metadata": text}
    stage = root / role
    stage.mkdir(parents=True, exist_ok=True)
    settings = pilot.engine_kwargs(args, stage, plan)
    settings["max_num_seqs"] = args.batch_size
    # Native controls have no load/capture transfer parameters; connector is
    # retained solely for the existing actual worker geometry/identity RPC.
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", "")
    started = time.monotonic()
    llm = LLM(**settings)
    replies = llm.collective_rpc("inkling_geometry", args=(args.revision,))
    assert sorted(r["rank"] for r in replies) == list(range(args.tp))
    assert len({digest({k: v for k, v in r.items() if k != "rank"}) for r in replies}) == 1
    info = json.loads(json.dumps({k: v for k, v in replies[0].items() if k != "rank"}))
    pilot.atomic_write(stage / "engine.json", info)
    pilot.atomic_write(
        stage / "launch.json",
        {
            "settings": settings,
            "pins": pins,
            "startup_seconds": time.monotonic() - started,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "claim": "Native quality only; no latency comparison.",
        },
    )
    responses = root / "responses" / args.arm
    responses.mkdir(parents=True, exist_ok=True)
    intents = root / "batch-intents"
    intents.mkdir(exist_ok=True)
    jobs = plan["items"]
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start : start + args.batch_size]
        paths = [responses / (digest(j["uid"]) + ".json") for j in batch]
        if all(p.exists() for p in paths):
            for p in paths:
                r = json.loads(p.read_text())
                assert r["plan_sha256"] == plan["plan_sha256"] and r["identity"] == info["identity"]
            continue
        assert not any(p.exists() for p in paths), "partial batch needs audit; no automatic regeneration"
        intent = intents / f"{args.arm}-{start:03d}.json"
        with intent.open("x") as f:
            json.dump({"uids": [j["uid"] for j in batch], "plan_sha256": plan["plan_sha256"], "utc": time.time()}, f)
        parameters = []
        for job in batch:
            generation = dict(job["generation"])
            assert generation.pop("reasoning_effort", None) in (None, "none")
            assert generation.pop("chat_template_kwargs", None) in (None, {"reasoning_effort": "none"})
            assert set(generation) <= {"temperature", "seed", "max_tokens"}
            assert generation["temperature"] == 0 and generation["seed"] == 42
            parameters.append(
                SamplingParams(**generation, skip_special_tokens=False, spaces_between_special_tokens=False)
            )
        began = time.monotonic()
        results = llm.generate(
            [TokensPrompt(prompt_token_ids=j["boundary"]["input_ids"]) for j in batch], parameters, use_tqdm=False
        )
        assert len(results) == len(batch)
        for job, result, path in zip(batch, results, paths, strict=True):
            assert (
                list(result.prompt_token_ids) == job["boundary"]["input_ids"]
                and result.finished
                and len(result.outputs) == 1
            )
            out = result.outputs[0]
            raw = {
                "request_id": result.request_id,
                "token_ids": list(out.token_ids),
                "text": out.text,
                "finish_reason": out.finish_reason,
                "stop_reason": out.stop_reason,
                "kv_transfer_params": getattr(result, "kv_transfer_params", None),
            }
            # Persist the actual generated bytes even if parsing subsequently fails.
            pilot.atomic_write(
                path.with_suffix(".raw.json"),
                {"uid": job["uid"], "plan_sha256": plan["plan_sha256"], "raw_generation": raw},
            )
            attempt = {
                "format": "inkling-packed-pilot-attempt-v1",
                "plan_sha256": plan["plan_sha256"],
                "uid": job["uid"],
                "arm": args.arm,
                "generation": job["generation"],
                "identity": info["identity"],
                "status": "error",
                "raw_generation": raw,
                "scope": "Genuine native full-prompt batched generation, no cache injection.",
                "client_ttft_ms": None,
                "batch_wall_seconds": time.monotonic() - began,
                "batch_size": len(batch),
            }
            try:
                attempt["response"] = pilot.parsed_quality(llm, job, out, args.revision)
                attempt["status"] = "ok"
            except Exception as exc:
                attempt["error"] = repr(exc)
            pilot.atomic_write(path, attempt)
            print(json.dumps({"uid": job["uid"], "status": attempt["status"], "arm": args.arm}), flush=True)
    pilot.atomic_write(
        root / "native-complete.json", {"arm": args.arm, "n": len(jobs), "plan_sha256": plan["plan_sha256"]}
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--arm", choices=["small", "big"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--engine-config", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
