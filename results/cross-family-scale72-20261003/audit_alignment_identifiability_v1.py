"""CPU-only, original-host audit of frozen token-alignment identifiability."""
from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = "alignment-identifiability-src-v1"
OUTPUT = "alignment-identifiability-v1"
EVALUATION = "record-order-evaluation-v2"
SCHEMA = "scale72-alignment-identifiability/v1"
SOURCE_FILES = {"audit_alignment_identifiability_v1.py", "ALIGNMENT-IDENTIFIABILITY-v1-PLAN.md"}
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
STRICT_AUDIT_SHA256 = "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
PRODUCTION_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
CONFIG_SHA256 = "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
PUBLIC_SHA256 = "3afe5d99b403a36af77a8e0c7e5709091bc4543a9f30d329a2b38109020b20ea"
ALIGNMENT = "research/router/research/real_kv_transfer/cross_family_alignment_fast.py"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "counterfactual", "permuted", "permuted_counterfactual")
FACT = re.compile(r"The (\w+) box is (\w+)\.")
QUESTION = re.compile(r"What color is the (\w+) box\?")
COUNTS = ("rows", "endpoint_rows", "zero_width_rows", "multi_source_rows",
          "distinct_id_collision_rows", "collision_groups", "early_endpoint_rows", "lookahead_rows")
MASSES = ("early_endpoint_mass", "equal_endpoint_mass", "lookahead_mass")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_host(root: Path) -> None:
    require(root.resolve() == Path("/home/ubuntu/cross-family-scale72-20261003")
            and sha(Path("/etc/machine-id")) == MACHINE_ID_SHA256, "original host identity differs")


def require_no_final(root: Path) -> None:
    paths = [root / EVALUATION / "final"]
    paths.extend(root / f"{EVALUATION}-final{suffix}" for suffix in (
        "-supervisor.json", "-FAILED.json", "-exit.json", ".log", "-launch.json", "-launch-reserved.json"))
    require(not any(path.exists() for path in paths), "final evaluation must remain unused")


def verify_source(root: Path) -> dict[str, Any]:
    directory = root / SOURCE
    require(Path(__file__).resolve() == directory / "audit_alignment_identifiability_v1.py",
            "diagnostic must run from its immutable original-host source directory")
    manifest = read(directory / "deployment-manifest.json")
    require(manifest.get("version") == SOURCE and set(manifest.get("files", {})) == SOURCE_FILES,
            "diagnostic source inventory differs")
    require(all(sha(directory / name) == digest for name, digest in manifest["files"].items()),
            "diagnostic source hash differs")
    return {"source_version": SOURCE, "source_manifest_sha256": sha(directory / "deployment-manifest.json"),
            "source_sha256": manifest["files"]}


def admission(root: Path) -> dict[str, Any]:
    """Verify metadata and private-input hashes without opening checkpoint payloads."""
    require_no_final(root)
    audit_path = root / EVALUATION / "independent-development-validation.json"
    require(sha(audit_path) == STRICT_AUDIT_SHA256, "completed strict audit pin differs")
    audit = read(audit_path)
    gates = audit.get("acceptance_gates")
    require(audit.get("schema_version") == "independent-scale72-length-adaptation-development-validation/v1"
            and audit.get("campaign") == EVALUATION and audit.get("protocol_valid") is True
            and audit.get("cases") == 256 and audit.get("raw_rows") == 3840
            and isinstance(gates, dict) and len(gates) == 79
            and all(type(flag) is bool for flag in gates.values())
            and audit.get("scientific_acceptance_passed") is all(gates.values()),
            "completed strict development protocol proof differs")
    paths = {
        f"{EVALUATION}/independent-development-validation.json": STRICT_AUDIT_SHA256,
        f"{EVALUATION}/development/selection.json": audit["selection_sha256"],
        f"{EVALUATION}/development/paired-rows.jsonl": audit["paired_rows_sha256"],
        f"{EVALUATION}/development/paired-summary.json": audit["paired_summary_sha256"],
        f"{EVALUATION}/development/{audit['verdict']}": audit["verdict_sha256"],
        f"{EVALUATION}/provenance.json": audit["provenance_sha256"],
        "campaign-v13/development/paired-cases.json": audit["paired_cases_sha256"],
        f"{EVALUATION}/development/paired-cases.json": audit["paired_cases_sha256"],
        "record-order-v1/train/DONE.json": audit["candidate_train_done_sha256"],
        "record-order-v1/config.json": CONFIG_SHA256,
        "public-model-manifest.json": PUBLIC_SHA256,
        "src-v10/deployment-manifest.json": PRODUCTION_SHA256,
        f"{EVALUATION}/audits-v2/completed-cpu-audits.json":
            audit["completed_cpu_audit_sha256"]["completed_audits"],
    }
    for name, expected in paths.items():
        require(sha(root / name) == expected, "bound development/source metadata changed")
    completed = read(root / EVALUATION / "audits-v2/completed-cpu-audits.json")
    proof = completed["record_order_augmentation_validation"]
    require(completed.get("final_completed") is False and completed.get("final_data_bytes_read") is False
            and proof.get("validation_passed") is True and proof.get("cpu_only") is True
            and proof.get("updates") == 128 and proof.get("total_contexts") == 512
            and proof.get("questions") == 4096 and proof.get("private_arrays_emitted") is False,
            "original-host private-array audit proof differs")
    paths.update({
        "record-order-v1/prepare/DONE.json": proof["prepare_done_sha256"],
        "record-order-v1/prepare/independent-audit.json": proof["preparation_audit_sha256"],
        "record-order-v1/prepare/schedule.json": proof["schedule_sha256"],
        "record-order-v1/prepare/record-order-augmentations.json": proof["record_order_augmentations_sha256"],
        "record-order-v1/prepare/record-order-augmentation-audit.json": proof["record_order_augmentation_audit_sha256"],
    })
    for name, expected in paths.items():
        require(sha(root / name) == expected, "bound preparation/private-input hash differs")
    prepared_audit = read(root / "record-order-v1/prepare/independent-audit.json")
    paths["campaign-v10/data/train.json"] = prepared_audit["frozen_train_sha256"]
    require(sha(root / "campaign-v10/data/train.json") == paths["campaign-v10/data/train.json"],
            "frozen train-only data changed")
    config = read(root / "record-order-v1/config.json")
    selection = read(root / EVALUATION / "development/selection.json")
    train = read(root / "record-order-v1/train/DONE.json")
    checkpoint = f"step-{selection['step']:05d}.pt"
    require(selection.get("checkpoint_sha256") == audit["selected_checkpoint_sha256"]
            == train["checkpoint_sha256"][checkpoint]
            and selection.get("step") == audit["selected_adaptation_step"]
            and selection.get("checkpoint") == str(root / "record-order-v1/train/checkpoints" / checkpoint)
            and proof["record_order_augmentations_sha256"] == audit["record_order_augmentations_sha256"]
            == config["record_order_augmentations_sha256"], "selected checkpoint/private-array metadata differs")
    manifest = read(root / "src-v10/deployment-manifest.json")
    for name, digest in manifest["files"].items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts, "production manifest path differs")
        require(sha(root / "src-v10" / path) == digest, "frozen production source changed")
    public = read(root / "public-model-manifest.json")
    tokenizers = {}
    for role in ("source", "target"):
        directory = Path(config[role])
        require(directory == Path(public[role]["path"]) and directory.is_relative_to(root / "models"),
                "frozen tokenizer directory differs")
        expected = {item["file"]: item["sha256"] for item in public[role]["files"]
                    if item["file"] in {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                        "vocab.json", "merges.txt", "config.json", "generation_config.json"}}
        require({"tokenizer.json", "tokenizer_config.json", "config.json"} <= set(expected),
                "tokenizer manifest is incomplete")
        for name, digest in expected.items():
            require(sha(directory / name) == digest, "pinned tokenizer file changed")
        tokenizers[role] = {"path": str(directory), "files_sha256": expected}
    return {"artifact_sha256": paths, "tokenizers": tokenizers,
            "selected_checkpoint_sha256": selection["checkpoint_sha256"], "selected_step": selection["step"],
            "scientific_acceptance_passed": audit["scientific_acceptance_passed"],
            "alignment_source_sha256": manifest["files"][ALIGNMENT]}


def load_alignment(root: Path, expected: str) -> Any:
    path = root / "src-v10" / ALIGNMENT
    require(sha(path) == expected, "alignment source changed before import")
    name = "verified_identifiability_alignment"
    require(name not in sys.modules, "alignment module name is already occupied")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen CPU alignment helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    require(Path(module.__file__ or "").resolve() == path.resolve(), "alignment import origin differs")
    return module


def row_geometry(plan: Any, source_offsets: list[Any], target_offsets: list[Any], target_ids: list[int]) -> list[dict[str, Any]]:
    """Compare exact sparse rows, preserving the production FP32 edge weights."""
    require(len(target_offsets) == len(target_ids) == plan.target_tokens
            and len(source_offsets) == plan.source_tokens, "alignment token geometry differs")
    require(all(tensor.device.type == "cpu" for tensor in (plan.target_index, plan.source_index, plan.weight)),
            "alignment plan must remain on CPU")
    edges: list[list[tuple[int, float]]] = [[] for _ in target_ids]
    for target, source, weight in zip(plan.target_index.tolist(), plan.source_index.tolist(), plan.weight.tolist(), strict=True):
        edges[target].append((source, weight))
    groups: dict[Any, list[int]] = defaultdict(list)
    for index, row in enumerate(edges):
        require(bool(row) and math.isclose(sum(weight for _, weight in row), 1.0, abs_tol=1e-6),
                "production alignment row is not stochastic")
        groups[tuple((source, float(weight).hex()) for source, weight in row)].append(index)
    collision = {}
    for group, members in enumerate(groups.values()):
        if len({target_ids[index] for index in members}) > 1:
            for index in members:
                collision[index] = (group, len(members))
    result = []
    for index, ((start, end), row) in enumerate(zip(target_offsets, edges, strict=True)):
        early = equal = ahead = 0.0
        if start != end:
            for source, weight in row:
                endpoint = source_offsets[source][1]
                early += weight if endpoint < end else 0.0
                equal += weight if endpoint == end else 0.0
                ahead += weight if endpoint > end else 0.0
        result.append({"regular": start != end, "degree": len(row),
                       "collision": collision.get(index),
                       "early_endpoint_mass": early, "equal_endpoint_mass": equal, "lookahead_mass": ahead})
    return result


def region_stats(rows: list[dict[str, Any]], indices: list[int]) -> dict[str, int | float]:
    chosen = [rows[index] for index in indices]
    return {
        "rows": len(chosen), "endpoint_rows": sum(row["regular"] for row in chosen),
        "zero_width_rows": sum(not row["regular"] for row in chosen),
        "multi_source_rows": sum(row["degree"] > 1 for row in chosen),
        "distinct_id_collision_rows": sum(row["collision"] is not None for row in chosen),
        "collision_groups": len({row["collision"][0] for row in chosen if row["collision"] is not None}),
        "early_endpoint_rows": sum(row["early_endpoint_mass"] > 0 for row in chosen),
        "lookahead_rows": sum(row["lookahead_mass"] > 0 for row in chosen),
        **{field: sum(row[field] for row in chosen) for field in MASSES},
    }


def facts(prefix: str) -> list[Any]:
    found = list(FACT.finditer(prefix))
    require(len(found) == 8 and len({match.group(1) for match in found}) == 8, "expected eight distinct records")
    return found


def prefix_geometry(prefix: str, source: Any, target: Any, alignment: Any) -> dict[str, Any]:
    source_tokens = source(prefix, add_special_tokens=False, return_offsets_mapping=True)
    target_tokens = target(prefix, add_special_tokens=False, return_offsets_mapping=True)
    source_offsets, target_offsets = source_tokens["offset_mapping"], target_tokens["offset_mapping"]
    plan = alignment.token_overlap_plan(source_offsets, target_offsets, text_length=len(prefix))
    rows = row_geometry(plan, source_offsets, target_offsets, target_tokens["input_ids"])
    spans = facts(prefix)
    per_fact = [region_stats(rows, [index for index, (left, right) in enumerate(target_offsets)
                                  if max(left, match.start()) < min(right, match.end())]) for match in spans]
    require(all(item["rows"] > 0 for item in per_fact), "fact span has no target tokens")
    return {"prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
            "source_tokens": len(source_tokens["input_ids"]), "target_tokens": len(target_tokens["input_ids"]),
            "tokenization_sha256": hash_json([dict(source_tokens), dict(target_tokens)]),
            "all_tokens": region_stats(rows, list(range(len(rows)))), "fact_regions": per_fact}


def permute(prefix: str, permutation: list[int]) -> str:
    require(len(permutation) == 8 and all(type(index) is int for index in permutation)
            and sorted(permutation) == list(range(8))
            and all(slot != index for slot, index in enumerate(permutation))
            and all(right != left + 1 for left, right in zip(permutation, permutation[1:])),
            "frozen record permutation differs")
    spans = facts(prefix)
    output, cursor = [], 0
    for slot, source in enumerate(permutation):
        output.extend((prefix[cursor:spans[slot].start()], spans[source].group(0)))
        cursor = spans[slot].end()
    output.append(prefix[cursor:])
    return "".join(output)


def normalized(text: str) -> str:
    return text.lower().strip(". !\n")


def question_record(geometry: dict[str, Any], index: int, *, case_id: str | None,
                    outcomes: list[dict[str, Any]] | None) -> dict[str, Any]:
    return {"case_id": case_id, "query_index": index,
            "queried_fact": geometry["fact_regions"][index],
            "preceding_fact": geometry["fact_regions"][index - 1] if index else None,
            "outcomes": outcomes}


def collect(root: Path, source: Any, target: Any, alignment: Any) -> list[dict[str, Any]]:
    records = []
    schedule = read(root / "record-order-v1/prepare/schedule.json")
    augmentations = read(root / "record-order-v1/prepare/record-order-augmentations.json")
    require(len(schedule) == len(augmentations) == 128
            and {row["update"] for row in schedule} == set(range(1, 129))
            and len({row["base_id"] for row in schedule}) == 128
            and Counter(row["assigned_length"] for row in schedule) == Counter({length: 32 for length in LENGTHS}),
            "training schedule coverage differs")
    for item, augmentation in zip(schedule, augmentations, strict=True):
        case = item["case"]
        base_hash = hashlib.sha256(item["base_id"].encode()).hexdigest()
        require(augmentation["base_id_sha256"] == base_hash and augmentation["update"] == item["update"]
                and augmentation["assigned_length"] == item["assigned_length"]
                and augmentation["context_order"] == list(CONTEXTS), "augmentation schedule binding differs")
        prefixes = (case["prefix"], case["wrong_prefix"], permute(case["prefix"], augmentation["permutation"]),
                    permute(case["wrong_prefix"], augmentation["permutation"]))
        for index, (context, prefix) in enumerate(zip(CONTEXTS, prefixes, strict=True)):
            geometry = prefix_geometry(prefix, source, target, alignment)
            require(geometry["source_tokens"] == augmentation["source_tokens"][index]
                    and geometry["target_tokens"] == augmentation["target_tokens"][index]
                    and geometry["prefix_sha256"] == augmentation["context_prefix_sha256"][index],
                    "actual training token geometry differs")
            questions = [question_record(geometry, query, case_id=None, outcomes=None) for query in range(8)]
            records.append({"split": "train", "length": item["assigned_length"], "context": context,
                            "factset_sha256": base_hash, "update": item["update"],
                            **{key: value for key, value in geometry.items() if key != "fact_regions"},
                            "questions": questions})
    cases = read(root / "campaign-v13/development/paired-cases.json")
    rows = [json.loads(line) for line in (root / EVALUATION / "development/paired-rows.jsonl").read_text().splitlines()]
    require(len(cases) == 256 and len({case["id"] for case in cases}) == 256 and len(rows) == 3840,
            "development case/row coverage differs")
    outcomes = {(row["case"], row["arm"], row["repeat"]): row for row in rows}
    require(len(outcomes) == len(rows), "duplicate development outcome rows")
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[(case["bucket"], case["base_id"])].append(case)
    require(Counter(length for length, _ in grouped) == Counter({length: 8 for length in LENGTHS}),
            "development factset coverage differs")
    for (length, base_id), group in sorted(grouped.items()):
        require(len(group) == 8 and len({case["prefix"] for case in group}) == 1
                and len({case["wrong_prefix"] for case in group}) == 1, "development shared-prefix grouping differs")
        for context, field, arms in (("original", "prefix", ("native", "dense", "sparse")),
                                     ("counterfactual", "wrong_prefix", ("wrong_native", "wrong_source"))):
            prefix = group[0][field]
            matches = facts(prefix)
            names = [match.group(1) for match in matches]
            geometry = prefix_geometry(prefix, source, target, alignment)
            questions = []
            for case in group:
                query = QUESTION.search(case["suffix"])
                require(query is not None and query.group(1) in names, "development query record differs")
                assert query is not None
                index = names.index(query.group(1))
                gold = matches[index].group(2)
                require(gold == case["answer" if context == "original" else "wrong_answer"], "active context answer differs")
                answer_changed = normalized(case["answer"]) != normalized(case["wrong_answer"])
                observed = []
                for arm in arms:
                    row = outcomes[(case["id"], arm, 0)]
                    correct = row["terminated"] and normalized(row["answer"]) == normalized(gold)
                    require(type(row["terminated"]) is bool and type(correct) is bool
                            and row["correct" if context == "original" else "counterfactual_correct"] is correct
                            and row["counterfactual_answer_changed"] is answer_changed,
                            "validated development outcome differs")
                    preceding = bool(index and not correct and row["terminated"]
                                     and normalized(row["answer"]) == normalized(matches[index - 1].group(2)))
                    observed.append({"arm": arm, "correct": correct, "preceding_record_color_error": preceding})
                questions.append({**question_record(geometry, index, case_id=case["id"], outcomes=observed),
                                  "counterfactual_answer_changed": answer_changed})
            require({question["query_index"] for question in questions} == set(range(8)), "development query product differs")
            records.append({"split": "development", "length": length, "context": context,
                            "factset_sha256": hashlib.sha256(base_id.encode()).hexdigest(),
                            **{key: value for key, value in geometry.items() if key != "fact_regions"},
                            "questions": questions})
    require(len(records) == 576, "complete training/development prefix product differs")
    return records


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    contexts: dict[Any, Any] = {}
    questions: dict[Any, Any] = {}
    def add(total: dict[str, Any], values: dict[str, Any] | None) -> None:
        if values is not None:
            for field in (*COUNTS, *MASSES):
                total[field] = total.get(field, 0) + values[field]
    for record in records:
        key = (record["split"], record["length"], record["context"])
        entry = contexts.setdefault(key, {"context_records": 0, "factsets": set(), "all_tokens": {}})
        entry["context_records"] += 1
        entry["factsets"].add(record["factset_sha256"])
        add(entry["all_tokens"], record["all_tokens"])
        for question in record["questions"]:
            strata = question["outcomes"] if question["outcomes"] is not None else [{"arm": "unscored_training", "correct": None}]
            for outcome in strata:
                label = "unscored" if outcome["correct"] is None else ("correct" if outcome["correct"] else "error")
                question_key = (*key, outcome["arm"], label)
                item = questions.setdefault(question_key, {"questions": 0, "factsets": set(), "queried_fact": {},
                                                           "preceding_fact": {}, "no_preceding_fact": 0,
                                                           "preceding_record_color_errors": 0})
                item["questions"] += 1
                item["factsets"].add(record["factset_sha256"])
                item["no_preceding_fact"] += question["preceding_fact"] is None
                item["preceding_record_color_errors"] += int(outcome.get("preceding_record_color_error", False))
                add(item["queried_fact"], question["queried_fact"])
                add(item["preceding_fact"], question["preceding_fact"])
    def finish(groups: dict[Any, Any], labels: tuple[str, ...]) -> list[dict[str, Any]]:
        result = []
        for key, item in sorted(groups.items()):
            result.append({**dict(zip(labels, key, strict=True)),
                           **{name: value for name, value in item.items() if name != "factsets"},
                           "unique_factsets": len(item["factsets"])})
        return result
    return {"contexts_by_length": finish(contexts, ("split", "length", "context")),
            "question_outcome_strata": finish(questions, ("split", "length", "context", "arm", "outcome"))}


def run(root: Path, bindings: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch
    require(not torch.cuda.is_initialized(), "CPU diagnostic cannot begin with CUDA initialized")
    source = AutoTokenizer.from_pretrained(bindings["tokenizers"]["source"]["path"],
                                         local_files_only=True, trust_remote_code=False, use_fast=True)
    target = AutoTokenizer.from_pretrained(bindings["tokenizers"]["target"]["path"],
                                         local_files_only=True, trust_remote_code=False, use_fast=True)
    require(source.is_fast and target.is_fast, "fast tokenizer offsets are required")
    alignment = load_alignment(root, bindings["alignment_source_sha256"])
    records = collect(root, source, target, alignment)
    require(admission(root) == bindings, "bound evidence changed during diagnostic")
    require(not torch.cuda.is_initialized(), "CPU diagnostic initialized CUDA")
    return {"schema_version": SCHEMA, "validation_passed": True, "cpu_only": True,
            "cuda_initialized": False, "model_parameters_loaded": False, "checkpoint_payloads_loaded": False,
            "final_data_bytes_read": False, "private_payloads_emitted": False,
            "training_outcomes_observed": False, "outcome_repeats_used": [0],
            "prefix_counts": {"train": 512, "development": 64},
            "query_counts": {"train": 4096, "development": 512},
            "bindings": bindings, "factsets": records, **aggregate(records),
            "limitations": ["Descriptive alignment geometry does not establish the cause of answer errors.",
                            "Source KV already contains causal history; endpoint mass is not a measure of latent information.",
                            "Distinct target IDs with identical sparse rows force identical mapper inputs, not necessarily wrong answers.",
                            "Collisions use exact FP32 sparse weights; BF16 application or contextual states may create additional numerical collisions.",
                            "Questions share eight factsets per development length and are dependent.",
                            "All 1K–8K lengths were trained; development is adaptive, and final data remain unused.",
                            "Four training contexts double exposure; no matched-compute record-permutation control.",
                            "Recorded termination was validated previously; omitted terminal EOS IDs remain unobserved."]}


def main() -> None:
    verify_host(ROOT)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only visibility is required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      USE_TF="0", USE_FLAX="0", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    with (ROOT / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = verify_source(ROOT)
        bindings = admission(ROOT)
        output = ROOT / OUTPUT
        output.mkdir()
        reserved = {"schema_version": SCHEMA, "status": "reserved", "pid": os.getpid(),
                    "started": time.time(), "lock_inode": os.fstat(lock.fileno()).st_ino,
                    "strict_audit_sha256": STRICT_AUDIT_SHA256, "original_host_machine_id_sha256": MACHINE_ID_SHA256,
                    **source}
        write(output / "RESERVED.json", reserved)
        try:
            result = run(ROOT, bindings)
            require(verify_source(ROOT) == source, "diagnostic source changed during execution")
            result.update(source, attempt_reservation_sha256=sha(output / "RESERVED.json"))
            write(output / "RESULT.json", result)
            done = {**reserved, "status": "complete", "finished": time.time(),
                    "validation_passed": True, "cpu_only": True, "final_data_bytes_read": False,
                    "result_sha256": sha(output / "RESULT.json"),
                    "attempt_reservation_sha256": sha(output / "RESERVED.json")}
            write(output / "DONE.json", done)
            print(json.dumps({"status": "complete", "done_sha256": sha(output / "DONE.json")}))
        except BaseException as exc:
            write(output / "FAILED.json", {**reserved, "status": "failed", "finished": time.time(),
                                          "error_type": type(exc).__name__,
                                          "attempt_reservation_sha256": sha(output / "RESERVED.json")})
            raise SystemExit("alignment diagnostic failed; immutable failure receipt preserved") from None


if __name__ == "__main__":
    main()
