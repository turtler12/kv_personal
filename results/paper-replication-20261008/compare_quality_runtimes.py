"""Compare completed HeteroFold quality runtimes on the same frozen cases."""

import argparse
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/paper_replication"))
import benchmark_qa as qa  # noqa: E402


def load_run(directory: Path, expected_runtime: str) -> tuple[dict, dict]:
    report = json.loads((directory / "longbench-report.json").read_text())
    path = directory / "longbench-predictions.jsonl"
    observed = qa.file_metadata(path)
    for key in ("bytes", "sha256"):
        if observed[key] != report["generations"][key]:
            raise ValueError(f"{directory}: generation artifact differs from report")
    runtime = report.get("map_runtime", {}).get("name", "cpu-fp32")
    if runtime != expected_runtime:
        raise ValueError(f"Expected {expected_runtime}, found {runtime}")
    rows = qa.read_jsonl(path)
    indexed = {row["id"]: row for row in rows}
    if report["case_count"] != 400 or len(rows) != 400 or len(indexed) != 400:
        raise ValueError("Each run must contain all 400 unique cases")
    for dataset in qa.DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        if len(subset) != 200:
            raise ValueError(f"Expected 200 {dataset} cases")
        for arm in qa.ARMS:
            values = []
            for row in subset:
                value = qa.max_reference_f1(row["outputs"][arm], row["answers"])
                if not math.isclose(value, row["scores"][arm], abs_tol=1e-12):
                    raise ValueError("Stored per-case F1 differs from rescoring")
                values.append(value)
            reported = report["scores"]["by_dataset"][dataset]["f1"][arm]
            if not math.isclose(100 * sum(values) / len(values), reported, abs_tol=1e-10):
                raise ValueError("Reported F1 differs from independent rescoring")
    if any(row["prefill_contract"]["mapped"]["receiver_context_prefill_tokens"] != 0
           for row in rows):
        raise ValueError("Mapped arm reports receiver context prefill")
    return report, indexed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fp_report, fp_rows = load_run(args.fp32, "cpu-fp32")
    bf_report, bf_rows = load_run(args.bf16, "receiver-bf16")
    identity_keys = (
        "cases_sha256", "selected_case_ids_sha256", "folded_map_sha256",
        "sender_model", "receiver_model", "framing", "decoding_protocol",
        "decoding_protocol_sha256", "runtime", "scope",
    )
    for key in identity_keys:
        if fp_report["identity"][key] != bf_report["identity"][key]:
            raise ValueError(f"Comparison identity differs: {key}")
    if fp_rows.keys() != bf_rows.keys():
        raise ValueError("Evaluation case IDs differ")
    for identifier, row in fp_rows.items():
        for key in ("dataset", "case_sha256", "answers", "generation_seed",
                    "token_counts", "prefill_contract"):
            if row[key] != bf_rows[identifier][key]:
                raise ValueError(f"Paired case differs: {identifier}/{key}")

    results = {}
    for offset, dataset in enumerate(qa.DATASETS):
        ids = sorted(key for key, row in fp_rows.items() if row["dataset"] == dataset)
        arms = {}
        for arm_index, arm in enumerate(qa.ARMS):
            fp = [qa.max_reference_f1(fp_rows[i]["outputs"][arm], fp_rows[i]["answers"])
                  for i in ids]
            bf = [qa.max_reference_f1(bf_rows[i]["outputs"][arm], bf_rows[i]["answers"])
                  for i in ids]
            changed = [i for i in ids if fp_rows[i]["outputs"][arm] != bf_rows[i]["outputs"][arm]]
            arms[arm] = {
                "fp32_f1": 100 * sum(fp) / len(ids),
                "bf16_f1": 100 * sum(bf) / len(ids),
                "bf16_minus_fp32_f1": 100 * sum(b - f for b, f in zip(bf, fp, strict=True)) / len(ids),
                "paired_case_bootstrap_95_ci": qa.paired_bootstrap_ci(
                    bf, fp, samples=10000, seed=17 + offset * 10 + arm_index,
                ),
                "changed_answer_count": len(changed),
                "changed_answer_ids": changed,
            }
        results[dataset] = {"count": len(ids), "arms": arms}
    output = {
        "schema": "heterofold-quality-runtime-comparison.v1",
        "identity_keys_verified_equal": list(identity_keys),
        "reports": {
            "fp32": qa.file_metadata(args.fp32 / "longbench-report.json"),
            "bf16": qa.file_metadata(args.bf16 / "longbench-report.json"),
        },
        "comparison_code": qa.file_metadata(Path(__file__).resolve()),
        "bootstrap": {
            "samples": 10000,
            "base_seed": 17,
            "seed_offsets": "dataset_index * 10 + arm_index",
            "case_order": "sorted case IDs within each dataset",
            "resampling_unit": "paired question",
            "confidence_level": 0.95,
        },
        "by_dataset": results,
        "limitations": [
            "Runtime comparison changes both mapper dtype and placement; it does not isolate precision alone.",
            "Bootstrap resamples paired questions, not article clusters or model/decoding seeds.",
            "One trained HeteroFold checkpoint and one explicit generation seed.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
