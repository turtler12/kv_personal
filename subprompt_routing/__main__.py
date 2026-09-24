"""CLI for real model routing and paired benchmarks (no synthetic timings)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

from .data import case_hash, load_functional, make_cases, score


def hardware_metadata() -> dict:
    result: dict[str, str | int] = {"machine": platform.machine(), "processor": platform.processor()}
    if platform.system() == "Darwin":
        for key in ("machdep.cpu.brand_string", "hw.model", "hw.memsize", "hw.logicalcpu"):
            try:
                value = subprocess.check_output(["sysctl", "-n", key], text=True,
                    stderr=subprocess.DEVNULL, timeout=5).strip()
                result[key] = int(value) if value.isdecimal() else value
            except (subprocess.SubprocessError, OSError):
                result[key] = "unavailable"
    return result


def load_router(args, config):
    from .runtime import Backend, ModelSpec, Transfer, synchronize
    from .workflow import Router

    if (config.get("reader", "source"), config.get("worker", "target"),
            config.get("checker", "source")) != ("source", "target", "source"):
        raise ValueError("This prototype uses source reader/checker and target workers; select their model pins.")
    if config.get("transfer") not in {"direct_approximate", "mapped"}:
        raise ValueError("transfer must explicitly select direct_approximate or mapped")
    if (config["transfer"] == "mapped") != bool(config.get("mapper_path")):
        raise ValueError("mapped transfer requires a mapper_path; direct transfer must not specify one")
    started = time.perf_counter()
    attention = config.get("attention_implementation", "sdpa")
    source = Backend(ModelSpec(**config["source"]), device=args.device,
                     dtype=config["dtype"], local_files_only=True,
                     attention_implementation=attention)
    target_spec = ModelSpec(**config["target"])
    target = (source if target_spec == source.spec else Backend(target_spec, device=args.device,
                     dtype=config["dtype"], local_files_only=True,
                     attention_implementation=attention))
    transfer = Transfer(source, target, config.get("mapper_path"))
    synchronize(source.device, target.device)
    return Router(source, target, transfer, config), (time.perf_counter() - started) * 1000


def metadata(args, config, cases, load_ms):
    import torch
    import transformers

    result = {"schema": "subprompt-routing-benchmark/v1", "config": config,
              "args": vars(args), "case_sha256": case_hash(cases), "case_count": len(cases),
              "model_load_ms": load_ms, "torch": torch.__version__,
              "transformers": transformers.__version__, "python": platform.python_version(),
              "platform": platform.platform(), "hardware": hardware_metadata(), "started_unix": time.time(),
              "timing": "synchronized request wall time; warm model weights, fresh prefix per request, serial branches",
              "flops": "Analytical matmul operations; not hardware counters. See README.",
              "quality": "Task scorer independent of model checker; truncations score zero.",
              "scope": "Experimental task-quality evaluation; not trajectory equivalence or production certification."}
    result["task_modes"] = sorted({"closed_choice" if t.get("choices") else "free_generation"
                                   for case in cases for t in case["tasks"]})
    result["peak_memory_available"] = args.device.startswith("cuda")
    if torch.cuda.is_available():
        result["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        result["gpu_memory"] = [torch.cuda.get_device_properties(i).total_memory
                                for i in range(torch.cuda.device_count())]
    try:
        result["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                     text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        result["git_head"] = None
    files = sorted(Path(__file__).parent.glob("*.py"))
    result["code_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    research = Path("research/router/research/real_kv_transfer")
    result["research_code_sha256"] = {name: hashlib.sha256((research / name).read_bytes()).hexdigest()
        for name in ("cache_adapter.py", "mapper.py", "modeling.py", "layer_selection.py", "ridge.py",
                     "functional_benchmark.py")}
    return result


def benchmark(args, config):
    from .evaluation import write_report

    if args.choice_mode and args.suite != "ledger" and not args.cases:
        raise ValueError("--choice-mode requires --suite ledger or explicit choice cases")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "rows.jsonl").exists():
        raise ValueError("Choose a new output directory; completed rows are immutable.")
    if args.cases:
        cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    elif args.suite == "functional":
        cases = load_functional(Path("benchmarks/kv_transfer_functional_v1/cases.jsonl"))
    else:
        cases = make_cases(args.count, seed=args.seed, records=args.records, choice_mode=args.choice_mode,
                           categories=tuple(args.categories.split(",")))
    if args.limit:
        cases = cases[:args.limit]
    arms = args.arms.split(",")
    if not cases or len(set(arms)) != len(arms) or args.repeats < 1:
        raise ValueError("nonempty cases, unique arms and positive repetitions required")
    if config.get("checker_mode") == "ledger_evidence":
        from .data import validate_ledger_cases
        if args.suite != "ledger" and not args.cases:
            raise ValueError("ledger_evidence requires the ledger suite or validated explicit cases")
        if not config.get("canonical_answers", False):
            raise ValueError("ledger_evidence requires canonical_answers")
        validate_ledger_cases(cases)
    (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    (out / "protocol.json").write_text(json.dumps({"args": vars(args), "config": config,
        "case_sha256": case_hash(cases), "arms": arms,
        "gate": "At least 40 unique cases, quality >=80%, paired 95% quality delta lower bound >=-5pp, p50 speedup >=1.1x and p95 >=1.0x versus native_cached; no-context <=20% where measured. This is an MVP task-quality screen only."}, indent=2) + "\n")
    router, load_ms = load_router(args, config)
    (out / "metadata.json").write_text(json.dumps(metadata(args, config, cases, load_ms), indent=2) + "\n")
    warm = make_cases(1, seed=0, records=min(args.records, 32),
                      choice_mode=all(t.get("choices") for t in cases[0]["tasks"]))[0]
    warm_router = router
    if args.warmup_tokens is not None:
        from .workflow import Router
        warm_router = Router(router.source, router.target, router.transfer,
                             {**config, "max_new_tokens": min(args.warmup_tokens, config["max_new_tokens"])})
    for arm in arms:
        warm_result = warm_router.run(warm["context"], [t["question"] for t in warm["tasks"]], arm=arm,
                   choices=[t.get("choices") for t in warm["tasks"]])
        print(json.dumps({"event": "warmup_arm_complete", "arm": arm,
                          "generated_tokens": warm_result["generated_tokens"],
                          "excluded_from_scoring": True}), flush=True)
    print(json.dumps({"event": "warmup_complete", "arms": arms}), flush=True)
    rows = []
    rng = random.Random(args.seed)
    with (out / "rows.jsonl").open("x") as handle:
        for repeat in range(args.repeats):
            order = list(cases)
            rng.shuffle(order)
            for case in order:
                arm_order = list(arms)
                rng.shuffle(arm_order)
                for arm in arm_order:
                    row = router.run(case["context"], [t["question"] for t in case["tasks"]], arm=arm,
                                     choices=[t.get("choices") for t in case["tasks"]])
                    quality, answers = score(case, row["answers"])
                    row.update(case_id=case["id"], category=case["category"], repeat=repeat,
                               quality=quality, answers=answers)
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    print(json.dumps({"event": "row", "case_id": case["id"], "arm": arm,
                                      "quality": quality, "total_ms": round(row["total_ms"], 1),
                                      "completed": len(rows), "expected": len(cases)*len(arms)*args.repeats}), flush=True)
    write_report(out, rows)
    print(json.dumps({"event": "complete", "output": str(out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "benchmark", "report", "make-data"])
    parser.add_argument("--config", default="subprompt_routing/config.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="subprompt_routing/results/run")
    parser.add_argument("--context-file")
    parser.add_argument("--question", action="append")
    parser.add_argument("--arm", default="native_cached", choices=["native_cached", "mapped", "adaptive", "singleB"])
    parser.add_argument("--arms", default="native_cached,mapped,adaptive,singleB,no_context,shuffled")
    parser.add_argument("--suite", choices=["functional", "ledger"], default="functional")
    parser.add_argument("--cases")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--records", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--warmup-tokens", type=int,
                        help="Optional smaller worker token cap for excluded warmups only")
    parser.add_argument("--choice-mode", action="store_true",
                        help="Explicit 8-choice ledger classification, not free generation")
    parser.add_argument("--categories", default="lookup,addition,comparison")
    args = parser.parse_args()
    if args.warmup_tokens is not None and args.warmup_tokens < 1:
        parser.error("--warmup-tokens must be positive")
    if args.command == "make-data":
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(c) + "\n" for c in make_cases(args.count, seed=args.seed,
            records=args.records, choice_mode=args.choice_mode, categories=tuple(args.categories.split(",")))))
        return
    if args.command == "report":
        from .evaluation import write_report
        path = Path(args.output)
        rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
        write_report(path, rows)
        return
    config = json.loads(Path(args.config).read_text())
    if args.max_new_tokens:
        config["max_new_tokens"] = args.max_new_tokens
    if args.command == "benchmark":
        benchmark(args, config)
    else:
        if not args.context_file or not args.question:
            parser.error("run requires --context-file and at least one --question")
        router, load_ms = load_router(args, config)
        row = router.run(Path(args.context_file).read_text(), args.question, arm=args.arm)
        row["model_load_ms"] = load_ms
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
