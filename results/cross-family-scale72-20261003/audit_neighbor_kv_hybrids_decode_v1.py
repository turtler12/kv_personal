"""Original-host CPU audit of completed hybrid answer IDs and observed EOS IDs."""
from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
OUTPUT = ROOT / "neighbor-kv-hybrid-v1"
TARGET = "Qwen/Qwen2.5-72B-Instruct"
REVISION = "1793d8dc84ca3da170f80213bdb82b082f9a65c0"
CHECKPOINT = "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2"


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str) -> str:
    return text.casefold().strip().strip(". !\n")


def hash_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def inspect_row(row, cases, tokenizer, eos_ids) -> list[str]:
    errors = []
    ids = row.get("generated_ids")
    if not isinstance(ids, list) or any(type(token) is not int for token in ids):
        return ["invalid generated IDs"]
    decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
    if row.get("answer") != decoded:
        errors.append("saved answer differs from decoded IDs")
    terminated = row.get("terminated")
    terminal = row.get("terminal_eos_id")
    if type(terminated) is not bool:
        errors.append("termination flag is not boolean")
    elif terminated:
        if type(terminal) is not int or terminal not in eos_ids:
            errors.append("observed EOS is not allowed")
    elif terminal is not None or len(ids) != 8:
        errors.append("nonterminated generation did not reach fixed limit")
    if any(token in eos_ids for token in ids):
        errors.append("saved nonterminal answer IDs contain EOS")
    if row.get("first_token_id") != (ids[0] if ids else terminal):
        errors.append("first-token ID differs from saved generation")
    case = cases.get(row.get("case"))
    if case is None or row.get("context") not in ("original", "swapped"):
        return errors + ["unknown case/context"]
    gold = case["answer"] if row["context"] == "original" else case["wrong_answer"]
    prefix = case["prefix"] if row["context"] == "original" else case["wrong_prefix"]
    tokens = len(tokenizer.encode(prefix, add_special_tokens=False))
    expected_geometry = {"layers": 80, "tokens": tokens, "key_shape": [1, 8, tokens, 128],
                         "value_shape": [1, 8, tokens, 128], "dtype": "torch.bfloat16"}
    if row.get("cache_geometry") != expected_geometry:
        errors.append("cache geometry differs from tokenized active prefix")
    if len(tokenizer.encode(gold, add_special_tokens=False)) != 1:
        errors.append("expected answer is not a single token")
    correct = terminated is True and normalize(decoded) == normalize(gold)
    if type(row.get("correct")) is not bool or row["correct"] is not correct:
        errors.append("correctness differs from active-context answer")
    return errors


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("audit must hide all CUDA devices")
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read(ROOT / "neighbor-kv-hybrid-v1-supervisor.json")
    if receipt.get("status") != "complete" or receipt["completed"]["exit_code"] != 0:
        raise RuntimeError("diagnostic supervisor has not completed successfully")
    done_path, rows_path = OUTPUT / "DONE.json", OUTPUT / "rows.jsonl"
    provenance_path = OUTPUT / "provenance.json"
    selection_path = ROOT / "neighbor-margin-evaluation-v1/development/selection.json"
    cases_path = ROOT / "neighbor-margin-evaluation-v1/development/paired-cases.json"
    manifest_path = ROOT / "kv-hybrid-src-v1/deployment-manifest.json"
    done, provenance, selection, manifest = map(read, (
        done_path, provenance_path, selection_path, manifest_path))
    checkpoint_path = ROOT / "neighbor-margin-v1/train/checkpoints/step-00064.pt"
    if (sha(checkpoint_path) != CHECKPOINT or selection["checkpoint_sha256"] != CHECKPOINT
            or provenance["checkpoint_sha256"] != CHECKPOINT
            or done.get("status") != "complete" or done.get("requests") != 2048
            or done.get("rows_sha256") != sha(rows_path)
            or receipt["completed"].get("done_sha256") != sha(done_path)
            or receipt.get("source_manifest_sha256") != sha(manifest_path)
            or provenance.get("paired_cases_sha256") != sha(cases_path)
            or provenance.get("selection_sha256") != sha(selection_path)):
        raise ValueError("completed diagnostic hashes differ")
    for name, digest in manifest["files"].items():
        if sha(manifest_path.parent / name) != digest:
            raise ValueError("deployed diagnostic source differs")
    import torch
    transformers = importlib.import_module("transformers")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audit unexpectedly initialized CUDA")
    public = read(ROOT / "public-model-manifest.json")["target"]
    if public["repository"] != TARGET or public["revision"] != REVISION:
        raise ValueError("pinned public model identity differs")
    target_path = Path(public["path"])
    needed = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}
    target_files = {item["file"]: item["sha256"] for item in public["files"] if item["file"] in needed}
    if set(target_files) != needed or any(sha(target_path / name) != digest
                                         for name, digest in target_files.items()):
        raise ValueError("pinned tokenizer/config files differ")
    tokenizer = transformers.AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    generation = transformers.GenerationConfig.from_pretrained(target_path, local_files_only=True)
    eos = generation.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    if not eos_ids:
        raise ValueError("pinned model has no EOS token")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    cases = {case["id"]: case for case in read(cases_path)}
    if len(rows) != 2048 or len(cases) != 256:
        raise ValueError("completed row/case count differs")
    failures = []
    for index, row in enumerate(rows):
        errors = inspect_row(row, cases, tokenizer, eos_ids)
        if errors:
            failures.append({"row": index, "case": row.get("case"), "errors": errors})
    result = {
        "schema_version": "scale72-neighbor-kv-hybrid-cpu-decode-audit/v1",
        "status": "passed" if not failures else "failed", "failures": failures,
        "cpu_only": True, "final_data_used": False,
        "checkpoint_payloads_transferred": False, "frozen_dataset_contents_transferred": False,
        "target_files_sha256": target_files, "cache_geometry_verified": not failures,
        "expected_answer_single_token_verified": not failures,
        "decoded_sequence_sha256": hash_json([
            [row["case"], row["context"], row["arm"], row["generated_ids"], row["answer"],
             row["terminated"], row["terminal_eos_id"]] for row in rows]),
        "cuda_initialized": torch.cuda.is_initialized(), "rows_checked": len(rows),
        "unique_token_sequences_decoded": len({tuple(row["generated_ids"]) for row in rows}),
        "rows_sha256": sha(rows_path), "paired_cases_sha256": sha(cases_path),
        "selection_sha256": sha(selection_path), "checkpoint_sha256": CHECKPOINT,
        "diagnostic_done_sha256": sha(done_path), "provenance_sha256": sha(provenance_path),
        "source_manifest_sha256": sha(manifest_path), "target_model_id": TARGET,
        "target_revision": REVISION, "terminal_eos_ids_allowed": sorted(eos_ids),
        "auditor_sha256": sha(Path(__file__)),
    }
    directory = OUTPUT / "audits-v1"
    directory.mkdir(exist_ok=False)
    with (directory / "cpu-decode-audit.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if failures or result["cuda_initialized"]:
        raise RuntimeError("completed CPU decode audit failed")
    print(json.dumps({"status": "passed", "rows_checked": len(rows), "cuda_initialized": False}))


if __name__ == "__main__":
    main()
