"""CPU-only token/answer audit of the completed V7 precision diagnostic."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def norm(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU audit requires an empty CUDA_VISIBLE_DEVICES")
    lock = (root / "h100-campaign.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from transformers import AutoTokenizer
    import torch

    result_dir = root / "precision-diagnostic-v2"
    assert not (root / "campaign-v7/final").exists()
    done = read(result_dir / "DONE.json")
    result = read(result_dir / "result.json")
    receipt = read(root / "precision-diagnostic-v2-exit.json")
    supervisor = read(root / "precision-diagnostic-v2-supervisor.json")
    assert receipt["exit_code"] == 0
    assert supervisor["status"] == "complete" and supervisor["exit_code"] == 0
    assert not (result_dir / "ERROR.json").exists()
    assert done["result_sha256"] == sha(result_dir / "result.json")
    assert done["rows_sha256"] == result["rows_sha256"] == sha(result_dir / "rows.jsonl")
    public_path = root / "public-model-manifest.json"
    assert sha(public_path) == result["public_model_manifest_sha256"]
    public = read(public_path)
    tokenizers = {}
    file_hashes = {}
    for name in ("source", "target"):
        model = public[name]
        model_path = Path(model["path"])
        expected = {entry["file"]: entry["sha256"] for entry in model["files"]}
        for filename in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
            assert (model_path / filename).is_file() and filename in expected
        checked = {}
        for filename in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            path = model_path / filename
            if path.exists():
                assert filename in expected and sha(path) == expected[filename]
                checked[filename] = expected[filename]
        file_hashes[name] = checked
        tokenizers[name] = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    eos = read(Path(public["target"]["path"]) / "generation_config.json")["eos_token_id"]
    eos_ids = [eos] if isinstance(eos, int) else eos
    cases_path = root / "campaign-v7/development/paired-cases.json"
    assert sha(cases_path) == result["paired_case_sha256"]["campaign-v7"]
    cases = {case["id"]: case for case in read(cases_path) if case["bucket"] in (1024, 8192)}
    assert len(cases) == 128
    geometry = {}
    for case_id, case in cases.items():
        target_tokens = len(tokenizers["target"].encode(case["prefix"], add_special_tokens=False))
        wrong_target_tokens = len(tokenizers["target"].encode(case["wrong_prefix"], add_special_tokens=False))
        assert target_tokens == wrong_target_tokens == case["target_prefix_tokens"]
        source_tokens = len(tokenizers["source"].encode(case["prefix"], add_special_tokens=False))
        wrong_source_tokens = len(tokenizers["source"].encode(case["wrong_prefix"], add_special_tokens=False))
        assert source_tokens == wrong_source_tokens
        geometry[case_id] = {
            "source_tokens": source_tokens,
            "target_prefix_tokens": target_tokens,
            "suffix_tokens": len(tokenizers["target"].encode(case["suffix"], add_special_tokens=False)),
        }
    rows = [json.loads(line) for line in (result_dir / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == done["request_count"] == 1280
    for row in rows:
        case = cases[row["case"]]
        assert row["generated_ids"] == row["generated_tokens"]
        assert not any(token in eos_ids for token in row["generated_ids"])
        decoded = tokenizers["target"].decode(row["generated_ids"], skip_special_tokens=True).strip()
        assert decoded == row["answer"]
        for field, count in geometry[row["case"]].items():
            assert row[field] == count
        assert row["correct"] == (row["terminated"] and norm(decoded) == norm(case["answer"]))
        assert row["counterfactual_correct"] == (row["terminated"] and norm(decoded) == norm(case["wrong_answer"]))
    assert not torch.cuda.is_initialized()
    report = {
        "schema_version": "scale72-precision-token-audit/v1",
        "valid": True,
        "rows": len(rows),
        "cases": len(cases),
        "decoded_answers_equal_recorded": True,
        "correctness_recomputed_from_decoded_ids": True,
        "actual_source_target_suffix_geometry_matches": True,
        "generated_ids_exclude_eos": True,
        "target_eos_ids": eos_ids,
        "cuda_initialized": False,
        "models_or_checkpoints_loaded": False,
        "final_data_read": False,
        "script_sha256": sha(Path(__file__)),
        "artifact_sha256": {
            "result": sha(result_dir / "result.json"),
            "rows": sha(result_dir / "rows.jsonl"),
            "done": sha(result_dir / "DONE.json"),
            "cases": sha(cases_path),
            "public_model_manifest": sha(public_path),
        },
        "tokenizer_file_sha256": file_hashes,
        "case_token_geometry": geometry,
        "limitation": "The generator records the EOS stop flag but omits the terminal EOS ID; termination is checked by the separate raw-row cache/forward geometry audit and reviewed producer code.",
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "sha256": sha(args.output), "rows": len(rows), "valid": True}))


if __name__ == "__main__":
    main()
