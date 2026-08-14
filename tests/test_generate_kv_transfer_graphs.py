from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


def load_generator() -> Any:
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "figures"
        / "generate_kv_transfer_graphs.py"
    )
    spec = importlib.util.spec_from_file_location("generate_kv_transfer_graphs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def digest_tree(path: Path) -> str:
    h = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(str(file.relative_to(path)).encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_generate_writes_plot_sources_and_manifest_without_mutating_run_dir(tmp_path: Path) -> None:
    run = tmp_path / "run"
    out = tmp_path / "out"
    write_json(
        run / "fit" / "layer_scores.json",
        [
            {"source_layer": 0, "target_layer": 0, "mean_r2": 0.5, "key_r2": 0.4, "value_r2": 0.6},
            {"source_layer": 1, "target_layer": 0, "mean_r2": 0.2, "key_r2": 0.1, "value_r2": 0.3},
        ],
    )
    write_json(
        run / "fit" / "selection.json",
        {
            "selected_k": 1,
            "selected_layer_diagnostics_path": "/remote/artifacts/fit/layer_diagnostics-k1.json",
            "candidates": [{"k": 1}],
        },
    )
    write_json(
        run / "fit" / "layer_diagnostics-k1.json",
        {
            "target_layers": [
                {
                    "ranked_source_candidates": [
                        {"source_layer": 0, "target_layer": 0, "selected": True},
                        {"source_layer": 1, "target_layer": 0, "selected": False},
                    ]
                }
            ]
        },
    )
    write_json(
        run / "fit" / "selection_details.json",
        {
            "candidates": [
                {
                    "k": 1,
                    "mean_selection_nll": 2.0,
                    "mean_attention_output_cosine": 0.7,
                    "mean_mapping_ms": 3.0,
                    "samples": [
                        {
                            "sample_index": 0,
                            "next_token_nll": 2.2,
                            "attention_output_cosine": 0.6,
                            "mapping_ms": 3.1,
                            "prefix_tokens": 12,
                        }
                    ],
                }
            ]
        },
    )
    write_json(
        run / "evaluation" / "similarity_diagnostics.json",
        {
            "per_layer_attention_output_cosine": [
                {
                    "target_layer": 0,
                    "initial_direct_attention_output_cosine": 0.1,
                    "final_mapped_attention_output_cosine": 0.8,
                }
            ],
            "per_sample": [
                {
                    "sample_index": 0,
                    "next_token_kl_from_oracle": {"initial_direct": 4, "final_mapped": 1},
                    "next_token_top1_agreement": {"initial_direct": 0, "final_mapped": 1},
                    "next_token_top5_overlap": {"initial_direct": 0.2, "final_mapped": 0.8},
                    "attention_output_cosine": {"initial_direct": 0.1, "final_mapped": 0.8},
                }
            ],
        },
    )
    write_json(
        run / "evaluation.json",
        {
            "oracle": {"task_scores": {"piqa": 0.7}},
            "mapped": {"task_scores": {"piqa": 0.65}, "rollout_collapse": {"collapse_rate": 0.1}},
            "direct": {"rollout_collapse": {"collapse_rate": 0.9}},
            "mapped_task_retentions": {
                "piqa": {
                    "task": "piqa",
                    "candidate_score": 0.65,
                    "oracle_score": 0.7,
                    "chance_floor": 0.5,
                    "raw_retention": 0.93,
                    "floor_normalized_retention": 0.75,
                }
            },
            "mean_raw_task_retention": 0.93,
            "mean_floor_normalized_task_retention": 0.75,
        },
    )
    write_json(
        run / "latency.json",
        [
            {
                "prefix_length": 16,
                "mapper": {
                    "summary": {"mean_ms": 1.0, "mean_ms_ci95_low": 0.8, "mean_ms_ci95_high": 1.2},
                    "samples": [0.9, 1.1],
                },
                "boundary": {"summary": {"mean_ms": 0.5}, "samples": [0.5]},
                "transfer": {"summary": {"mean_ms": 2.0}, "samples": [2.0]},
                "baseline_prefill": {"summary": {"mean_ms": 4.0}, "samples": [4.0]},
            }
        ],
    )
    before = digest_tree(run)

    module = load_generator()
    manifest = module.generate(run, out)

    assert digest_tree(run) == before
    assert (out / "manifest.json").exists()
    assert len(manifest["plots"]) >= 7
    for plot in manifest["plots"]:
        for key in ["png", "svg", "csv", "json"]:
            assert Path(plot[key]).exists(), plot
    assert any(p["name"] == "layer_r2_heatmap" for p in manifest["plots"])
    assert any(
        "layer_diagnostics-k1.json" in src
        for p in manifest["plots"]
        for src in p["source_artifacts"]
    )

    retention = csv_rows(out / "task_accuracy_retention.csv")
    assert {"mapped_retention_raw", "mapped_retention_floor_normalized"} <= {
        r["variant"] for r in retention
    }
    assert not any(r["task"] == "piqa.raw_retention" for r in retention)

    eval_rows = csv_rows(out / "evaluation_sample_distributions.csv")
    assert eval_rows[0]["direct_kl"] == "4"
    assert eval_rows[0]["mapped_kl"] == "1"

    latency_rows = csv_rows(out / "latency_phase_speedup.csv")
    assert {"mapper", "boundary", "transfer", "baseline_prefill"} == {
        r["phase"] for r in latency_rows
    }
    assert latency_rows[0]["prefix_length"] == "16"


def test_generate_gracefully_skips_when_artifacts_missing(tmp_path: Path) -> None:
    module = load_generator()
    manifest = module.generate(tmp_path / "empty-run", tmp_path / "out")

    assert manifest["plots"] == []
    assert {s["name"] for s in manifest["skipped_plots"]} >= {
        "layer_r2_heatmap",
        "k_sweep_metrics",
        "task_accuracy_retention",
    }
    assert (tmp_path / "out" / "manifest.json").exists()
