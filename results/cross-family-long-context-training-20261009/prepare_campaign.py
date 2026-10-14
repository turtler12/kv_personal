"""Offline CPU preparation; historical freshness requires a separate host audit.

Only projection.json and terminal/count/hash metadata may leave this executing
host. private/*.jsonl contain new private text and labels. This entrypoint neither
loads model parameters nor authorizes training or transfer of prior artifacts.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice
from types import ModuleType
from typing import Any

SCHEMA = "scale72-long-context-preparation/v1"
PROJECTION_SCHEMA = "scale72-long-context-fresh-identity-projection/v1"
FRESHNESS_SCHEMA = "scale72-long-context-original-host-freshness/v1"
SOURCE_VERSION = "long-context-preparation-src-v1"
SPLITS = {"smoke": (202610091, 2), "train": (202610092, 64),
          "development": (202610093, 64), "final": (202610094, 64)}
BUDGETS = (8192, 16384, 32768, 49152, 65536)
GENERATOR_SHA256 = "7d806b59b98a90b94541538e634229170243e12e37adcd428eba36df53b1d32c"
HELPER_SHA256 = "21c7d8b2b102a09130288c80d055a3c78206854397f385f90768cf09ab95616c"
PUBLIC_MANIFEST_SHA256 = "3afe5d99b403a36af77a8e0c7e5709091bc4543a9f30d329a2b38109020b20ea"
HISTORICAL_UNION_SHA256 = "bfbe5510baeee746808e4496e9f94404ca7c48c1e6799e27ea18850caf616aac"
EXTENSION_AUDIT_SHA256 = "50c262591e18259d13fdab57e5c17cb648a8a040d660221b34510dc63bb9a0f4"
MODELS = {
    "source": ("NousResearch/Meta-Llama-3.1-8B-Instruct", "d10aef7999a2b5ba950ab3974312feeedbfe0b77", 131072),
    "target": ("Qwen/Qwen2.5-72B-Instruct", "1793d8dc84ca3da170f80213bdb82b082f9a65c0", 32768),
}
RUNTIME_TARGET = {"max_position_embeddings": 65536,
                  "rope_scaling": {"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768}}
SOURCE_FILES = {"prepare_campaign.py", "prepare_cases.py", "cross_family_prefill.py"}
_WORKER: tuple[Any, Any, Any] | None = None


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def write_new(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(canonical(value))
    path.chmod(0o400)


def verify_cpu() -> None:
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA must be hidden for CPU preparation")
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "offline tokenizer access required")
    torch = sys.modules.get("torch")
    require(torch is None or not torch.cuda.is_initialized(), "CUDA was initialized")


def verify_sources(manifest_path: Path, expected_sha256: str) -> dict[str, str]:
    require(is_digest(expected_sha256) and sha(manifest_path) == expected_sha256,
            "source manifest digest differs")
    manifest = read(manifest_path)
    require(manifest.get("version") == SOURCE_VERSION and set(manifest.get("files", {})) == SOURCE_FILES,
            "source manifest inventory differs")
    require(Path(__file__).resolve() == manifest_path.parent.resolve() / "prepare_campaign.py", "preparer origin differs")
    files = manifest["files"]
    require(all(is_digest(digest) and sha(manifest_path.parent / name) == digest for name, digest in files.items()),
            "source bytes changed")
    require(files["prepare_cases.py"] == HELPER_SHA256 and files["cross_family_prefill.py"] == GENERATOR_SHA256,
            "frozen helper/generator bytes differ")
    return files


def load_helpers(folder: Path) -> tuple[Any, Any]:
    """Load the verified pure sibling and only the original generator definition.

    Extracting the two literal vocabularies and make_cases avoids importing the
    predecessor's model classes. The complete generator file is hash-pinned.
    """
    helper_bytes = (folder / "prepare_cases.py").read_bytes()
    generator_bytes = (folder / "cross_family_prefill.py").read_bytes()
    require(hashlib.sha256(helper_bytes).hexdigest() == HELPER_SHA256
            and hashlib.sha256(generator_bytes).hexdigest() == GENERATOR_SHA256, "helper/generator bytes differ")
    helper = ModuleType("_long_context_pure_cases")
    helper.__file__ = str(folder / "prepare_cases.py")
    exec(compile(helper_bytes, helper.__file__, "exec"), helper.__dict__)
    tree = ast.parse(generator_bytes)
    namespace: dict[str, Any] = {"random": random}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"COLORS", "NAMES"}:
                namespace[node.targets[0].id] = ast.literal_eval(node.value)
    selected: list[ast.stmt] = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_cases"]
    require(len(selected) == 1 and set(namespace) == {"random", "COLORS", "NAMES"}, "generator ABI differs")
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(folder / "cross_family_prefill.py"), "exec"), namespace)
    return helper, namespace["make_cases"]


def verify_model_files(public_path: Path, source_model: Path, target_model: Path,
                       eos_ids: list[int]) -> dict[str, Any]:
    require(sha(public_path) == PUBLIC_MANIFEST_SHA256, "pinned public model manifest differs")
    public, bindings = read(public_path), {}
    require(bool(eos_ids) and all(type(value) is int and value >= 0 for value in eos_ids)
            and len(set(eos_ids)) == len(eos_ids), "explicit generation-config EOS IDs required")
    for which, folder in (("source", source_model), ("target", target_model)):
        model = public[which]
        repository, revision, maximum = MODELS[which]
        require((model.get("repository"), model.get("revision")) == (repository, revision), "model snapshot differs")
        required = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}
        required |= {"special_tokens_map.json"} if which == "source" else {"merges.txt", "vocab.json"}
        selected = [entry for entry in model["files"] if entry["file"] in required]
        files = {entry["file"]: entry["sha256"] for entry in selected}
        require(len(selected) == len(required) and set(files) == required, "public tokenizer inventory differs")
        optional = {"special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_template.json",
                    "vocab.json", "merges.txt", "tokenizer.model", "chat_templates"} - required
        require(not any((folder / name).exists() for name in optional), "unbound tokenizer sidecar exists")
        require(all(is_digest(digest) and sha(folder / name) == digest for name, digest in files.items()),
                "public model/tokenizer bytes differ")
        config = read(folder / "config.json")
        require(type(config.get("max_position_embeddings")) is int and config["max_position_embeddings"] == maximum,
                "original model position capacity differs")
        if which == "target":
            require(config.get("rope_scaling") is None, "original target config must remain unchanged")
            stored_eos = read(folder / "generation_config.json")["eos_token_id"]
            stored_eos = stored_eos if isinstance(stored_eos, list) else [stored_eos]
            require(all(type(value) is int for value in stored_eos) and stored_eos == eos_ids,
                    "explicit EOS IDs differ from pinned target generation config")
        bindings[which] = {"path": str(folder.resolve()), "repository": repository, "revision": revision,
                           "files_sha256": files, "original_max_position_embeddings": maximum}
    return bindings


def load_tokenizers(source_model: Path, target_model: Path, eos_ids: list[int]) -> tuple[Any, Any]:
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    source = AutoTokenizer.from_pretrained(str(source_model), local_files_only=True, use_fast=True, trust_remote_code=False)
    target = AutoTokenizer.from_pretrained(str(target_model), local_files_only=True, use_fast=True, trust_remote_code=False)
    require(target.eos_token_id == eos_ids[0] and type(target.eos_token_id) is int,
            "tokenizer EOS differs from training generation-config EOS")
    return source, target


def fixed_bases(helper: Any, generator: Any, target_tokenizer: Any) -> dict[str, list[dict[str, Any]]]:
    """Choose every split's identity before any long-context tokenization."""
    result, seen = {}, set()
    for split, (seed, count) in SPLITS.items():
        bases = helper.generate_training_bases(generator, target_tokenizer, seed=seed, count=count,
                                               excluded_identities=seen)
        for index, base in enumerate(bases):
            base.update(id=f"{split}-{seed}-{index:04d}", base_id=f"{split}-{seed}-{index:04d}",
                        split=split, base_index=index, filler_placement=index % 3)
            seen.update((base["original_identity"], base["wrong_identity"]))
        result[split] = bases
    require(len(seen) == 388, "new split identity coverage differs")
    return result


def initialize_worker(source_folder: Path, source_model: Path, target_model: Path, eos_ids: list[int]) -> None:
    global _WORKER
    verify_cpu()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.dont_write_bytecode = True
    helper, _ = load_helpers(source_folder)
    source, target = load_tokenizers(source_model, target_model, eos_ids)
    _WORKER = (helper, source, target)
    verify_cpu()


def extend_in_worker(task: tuple[dict[str, Any], int, int]) -> list[dict[str, Any]]:
    require(_WORKER is not None, "preparation worker was not initialized")
    assert _WORKER is not None
    helper, source, target = _WORKER
    return helper.extend_training_base(*task, source, target)


def ordered_contexts(pool: Any, tasks: list[tuple[dict[str, Any], int, int]], workers: int) -> Any:
    """Bound pending private results while preserving exact submission order."""
    remaining = iter(tasks)
    pending = deque(pool.submit(extend_in_worker, task) for task in islice(remaining, 2 * workers))
    while pending:
        yield pending.popleft().result()
        for task in islice(remaining, 1):
            pending.append(pool.submit(extend_in_worker, task))


def write_cases(output: Path, helper: Any, generator: Any, source: Any, target: Any,
                eos_ids: list[int], *, workers: int = 1,
                worker_paths: tuple[Path, Path, Path] | None = None) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    require(type(workers) is int and 1 <= workers <= 16, "preparation workers must be 1..16")
    bases = fixed_bases(helper, generator, target)
    identity_rows, artifacts, summary = [], {}, {}
    (output / "private").mkdir(mode=0o700)
    with ExitStack() as stack:
        pool = None
        if workers > 1:
            require(worker_paths is not None, "parallel workers require verified tokenizer/source paths")
            assert worker_paths is not None
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker, initargs=(*worker_paths, eos_ids)))
        for split, items in bases.items():
            path = output / "private" / f"{split}-cases.jsonl"
            ranges: dict[str, Any] = {}
            tasks = [(base, budget, base["filler_placement"]) for base in items for budget in BUDGETS]
            results = (ordered_contexts(pool, tasks, workers) if pool is not None else (
                helper.extend_training_base(*task, source, target) for task in tasks))
            for base in items:
                identity_rows.append({"split": split, "base_index": base["base_index"],
                                      "base_id_sha256": hashlib.sha256(base["base_id"].encode()).hexdigest(),
                                      "original_identity_sha256": base["original_identity"],
                                      "wrong_identity_sha256": base["wrong_identity"],
                                      "filler_placement": base["filler_placement"]})
            with path.open("x") as stream:
                for (_, budget, _), contexts in zip(tasks, results, strict=True):
                    require(len(contexts) == 4 and [case["context_name"] for case in contexts] == list(helper.CONTEXT_ORDER),
                            "four-context order differs")
                    for case in contexts:
                        # All nongold candidates must preserve the same single-token boundary too.
                        colors = {color for _, color in helper.FACT.findall(case["prefix"])}
                        require(len(case["questions"]) == 8, "eight questions required")
                        for question in case["questions"]:
                            suffix = target.encode(question["suffix"], add_special_tokens=False)
                            for color in colors:
                                ids = target.encode(color, add_special_tokens=False)
                                require(len(ids) == 1 and ids[0] not in eos_ids
                                        and target.encode(question["suffix"] + color, add_special_tokens=False) == suffix + ids,
                                        "candidate-color/EOS supervision boundary differs")
                        stream.write(json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                        stats = ranges.setdefault(str(budget), {"contexts": 0, "source_tokens": [], "target_prefix_tokens": [],
                                                              "max_question_suffix_tokens": [], "unused_budget_tokens": []})
                        stats["contexts"] += 1
                        for key in ("source_tokens", "target_prefix_tokens", "max_question_suffix_tokens", "unused_budget_tokens"):
                            stats[key].append(case[key])
            path.chmod(0o400)
            artifacts[str(path.relative_to(output))] = sha(path)
            for stats in ranges.values():
                for key in ("source_tokens", "target_prefix_tokens", "max_question_suffix_tokens", "unused_budget_tokens"):
                    stats[key] = {"min": min(stats[key]), "max": max(stats[key])}
            summary[split] = {"bases": len(items), "factual_identities": 2 * len(items), "contexts": len(items) * 20,
                              "questions": len(items) * 160, "supervised_tokens": len(items) * 320,
                              "placement_counts": {str(key): value for key, value in sorted(Counter(
                                  base["filler_placement"] for base in items).items())}, "per_budget": ranges}
    return identity_rows, artifacts, summary


def verify_freshness_attestation(attestation: dict[str, Any], projection_path: Path, done_path: Path,
                                 expected_auditor_sha256: str) -> None:
    """Admission primitive: caller must pin the independently reviewed auditor SHA."""
    require(is_digest(expected_auditor_sha256) and attestation.get("auditor_sha256") == expected_auditor_sha256,
            "untrusted freshness auditor")
    require(attestation.get("schema_version") == FRESHNESS_SCHEMA and attestation.get("validation_passed") is True
            and attestation.get("historical_union_sha256") == HISTORICAL_UNION_SHA256
            and attestation.get("extension_generation_audit_sha256") == EXTENSION_AUDIT_SHA256
            and type(attestation.get("excluded_identities")) is int and attestation["excluded_identities"] == 2326
            and type(attestation.get("fresh_identities")) is int and attestation["fresh_identities"] == 388
            and type(attestation.get("historical_overlap")) is int and attestation["historical_overlap"] == 0,
            "freshness attestation did not pass the required coverage")
    require(attestation.get("projection_sha256") == sha(projection_path)
            and attestation.get("preparation_done_sha256") == sha(done_path), "freshness proof belongs to different preparation")
    done = read(done_path)
    projection = read(projection_path)
    require(done.get("schema_version") == SCHEMA and done.get("status") == "prepared_pending_freshness"
            and done.get("training_admissible") is False and done.get("projection_sha256") == sha(projection_path),
            "preparation projection/terminal changed")
    require(done.get("config_sha256") == sha(done_path.parent / "config.json") == projection.get("config_sha256")
            == attestation.get("config_sha256") and done.get("source_manifest_sha256") == projection.get("source_manifest_sha256")
            == attestation.get("fresh_preparation_source_manifest_sha256"), "preparation config/source binding changed")
    for relative, digest in done["private_artifacts_sha256"].items():
        require(relative in {f"private/{split}-cases.jsonl" for split in SPLITS}
                and (done_path.parent / relative).resolve() == done_path.parent.resolve() / relative
                and sha(done_path.parent / relative) == digest, "private prepared cases changed")
    require(set(done["private_artifacts_sha256"]) == {f"private/{split}-cases.jsonl" for split in SPLITS},
            "private prepared inventory differs")


def run(*, output: Path, source_manifest: Path, source_manifest_sha256: str, public_manifest: Path,
        source_model: Path, target_model: Path, eos_ids: list[int], workers: int = 1) -> dict[str, Any]:
    verify_cpu()
    require(type(workers) is int and 1 <= workers <= 16, "preparation workers must be 1..16")
    source_files = verify_sources(source_manifest, source_manifest_sha256)
    bindings = verify_model_files(public_manifest, source_model, target_model, eos_ids)
    config = {"schema_version": SCHEMA, "splits": {name: {"seed": seed, "bases": count}
              for name, (seed, count) in SPLITS.items()}, "budgets": list(BUDGETS), "max_new_tokens": 8,
              "source": bindings["source"]["path"], "target": bindings["target"]["path"],
              "tokenizer_bindings": bindings, "public_model_manifest_sha256": PUBLIC_MANIFEST_SHA256,
              "target_generation_eos_ids": eos_ids, "target_runtime_config": RUNTIME_TARGET,
              "source_manifest_sha256": source_manifest_sha256, "source_files_sha256": source_files,
              "historical_freshness_policy": {"required_original_host_audit": True, "expected_excluded_identities": 2326,
                  "historical_union_sha256": HISTORICAL_UNION_SHA256, "extension_generation_audit_sha256": EXTENSION_AUDIT_SHA256},
              "placement_policy": "base_index % 3, shared across all budgets", "no_generation_or_geometry_retries": True}
    require(output.absolute() == output.resolve() and not output.exists(), "new canonical output directory required")
    output.mkdir(mode=0o700)
    started = time.time()
    runtime = {"preparation_workers": workers, "process_start_method": "spawn" if workers > 1 else "serial",
               "maximum_pending_tasks": 2 * workers if workers > 1 else 1, "shared_tokenizer_threads": False}
    write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "started_at": started, "runtime": runtime,
                                        "config_content_sha256": hash_json(config), "source_manifest_sha256": source_manifest_sha256})
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        write_new(output / "config.json", config)
        helper, generator = load_helpers(source_manifest.parent)
        source, target = load_tokenizers(source_model, target_model, eos_ids)
        identities, private_artifacts, summary = write_cases(output, helper, generator, source, target, eos_ids,
                                                            workers=workers, worker_paths=(source_manifest.parent, source_model, target_model))
        require(verify_sources(source_manifest, source_manifest_sha256) == source_files
                and verify_model_files(public_manifest, source_model, target_model, eos_ids) == bindings,
                "input bytes changed during preparation")
        verify_cpu()
        projection = {"schema_version": PROJECTION_SCHEMA, "identities": identities, "runtime": runtime,
                      "identity_projection_sha256": hash_json(identities), "fresh_bases": 194, "fresh_identities": 388,
                      "config_sha256": sha(output / "config.json"), "source_manifest_sha256": source_manifest_sha256,
                      "private_artifacts_sha256": private_artifacts, "summary": summary,
                      "reservation_sha256": sha(output / "RESERVED.json"), "cpu_only": True,
                      "cuda_initialized": False, "model_parameters_loaded": False,
                      "prior_private_cases_read": False, "historical_freshness": "pending",
                      "old_registry_transferred": False, "private_case_text_or_tokens_in_projection": False}
        write_new(output / "projection.json", projection)
        done = {key: value for key, value in projection.items() if key not in {"identities"}}
        done.update(schema_version=SCHEMA, status="prepared_pending_freshness", training_admissible=False,
                    projection_sha256=sha(output / "projection.json"), finished_at=time.time())
        write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished_at": time.time(),
                  "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                  "reservation_sha256": sha(output / "RESERVED.json")})
        raise
    finally:
        sys.dont_write_bytecode = previous_bytecode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("output", "source-manifest", "public-manifest", "source-model", "target-model"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--eos-id", type=int, action="append", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        result = run(output=args.output, source_manifest=args.source_manifest,
                     source_manifest_sha256=args.source_manifest_sha256, public_manifest=args.public_manifest,
                     source_model=args.source_model, target_model=args.target_model, eos_ids=args.eos_id, workers=args.workers)
    except BaseException as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__,
                          "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()}), file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps({key: result[key] for key in ("status", "projection_sha256", "training_admissible")}))


if __name__ == "__main__":
    main()
