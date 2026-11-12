from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from campaigns.expanded_api_bench_20261112.aggregate_report import (
    aggregate,
    classify_provenance,
    main,
    markdown,
    read_jsonl,
)


class AggregateReportTests(unittest.TestCase):
    def test_provenance_classes_are_distinct(self) -> None:
        rows = [
            {"model": "qwen3.8-27b-prefill", "variant": "mapped", "prefill": {"mapped": True}},
            {"model": "qwen/qwen3.8-27b", "variant": "native", "provider": "deepinfra"},
            {"model": "glm5.3", "variant": "native", "base_url": "http://127.0.0.1:8100/v1"},
            {"model": "glm5.3", "variant": "native", "base_url": "https://openrouter.ai/api/v1", "provider": "z-ai"},
        ]
        self.assertEqual(
            [classify_provenance(row)["identity"] for row in rows],
            ["qwen_mapped", "qwen_native", "glm_local_receiver", "glm_openrouter"],
        )

    def test_aggregation_canonical_scores_blocks_errors_and_pairs(self) -> None:
        raw = [
            {"type": "result", "task": "arc_chat", "item_id": "1", "arm": "mapped", "variant": "mapped",
             "model": "qwen3.8-27b-prefill", "score": 0, "correct": False, "status": "scored",
             "finish_reason": "stop", "prefill": {"mapped": True, "map_digest": "abc"}},
            {"type": "result", "task": "arc_chat", "item_id": "2", "arm": "mapped", "variant": "mapped",
             "model": "qwen3.8-27b-prefill", "status": "blocked_context", "score": None,
             "blocker": "estimated prompt+completion 40000 > endpoint context 32768"},
            {"type": "result", "task": "arc_chat", "item_id": "1", "arm": "native", "variant": "native",
             "model": "qwen/qwen3.8-27b", "score": 0, "correct": False, "status": "scored", "finish_reason": "length"},
            {"type": "result", "task": "arc_chat", "item_id": "3", "arm": "native", "variant": "native",
             "model": "qwen/qwen3.8-27b", "status": "error", "error": "Authorization: Bearer TEST_CREDENTIAL"},
        ]
        canonical = [
            {"task": "arc_chat", "item_id": "1", "variant": "mapped", "model": "qwen3.8-27b-prefill", "score": 0.25, "correct": False},
            {"task": "arc_chat", "item_id": "1", "variant": "native", "model": "qwen/qwen3.8-27b", "score": 0.75, "correct": True},
        ]
        report = aggregate(raw, canonical, [])
        summaries = {s["arm"]: s for s in report["summary"]}
        self.assertEqual(summaries["mapped"]["mean_score"], 0.25)
        self.assertEqual(summaries["native"]["accuracy"], 1.0)
        self.assertEqual(summaries["mapped"]["context_blocks"][0]["count"], 1)
        self.assertEqual(summaries["mapped"]["mapped_evidence"]["map_digests"], {"abc": 1})
        self.assertEqual(report["paired_deltas"][0]["mean_delta"], 0.5)
        rendered = json.dumps(report)
        self.assertNotIn("TEST_CREDENTIAL", rendered)
        self.assertIn("[REDACTED]", rendered)
        self.assertIn("Paired deltas", markdown(report))

    def test_healthy_retry_wins_over_later_error_row(self) -> None:
        common = {"type": "result", "task": "qmsum", "item_id": "same", "variant": "mapped",
                  "model": "qwen3.8-27b-prefill", "arm": "mapped"}
        healthy = {**common, "status": "scored", "score": 0.8, "finish_reason": "stop",
                   "prefill": {"mapped": True}, "_source": {"path": "retry.jsonl", "line": 1}}
        failed = {**common, "status": "error", "error": "connection refused",
                  "_source": {"path": "failed.jsonl", "line": 1}}
        report = aggregate([healthy, failed], [], [])
        summary = report["summary"][0]
        self.assertEqual(summary["counts"]["rows"], 1)
        self.assertEqual(summary["mean_score"], 0.8)
        self.assertEqual(summary["errors"], [])
        self.assertEqual(report["diagnostics"]["raw_duplicate_keys"][0]["kept"]["path"], "retry.jsonl")

    def test_equal_quality_repairs_preserve_original_success(self) -> None:
        common = {"type": "result", "task": "cowtext", "item_id": "same", "variant": "native",
                  "model": "z-ai/glm-5.3", "arm": "glm"}
        original = {**common, "status": "scored", "score": 0.9, "finish_reason": "stop",
                    "_source": {"path": "main.jsonl", "line": 1}}
        repair = {**common, "status": "scored", "score": 0.2, "finish_reason": "stop",
                  "_source": {"path": "repair.jsonl", "line": 1}}
        canonical = [
            {"task": "cowtext", "item_id": "same", "variant": "native", "model": "z-ai/glm-5.3",
             "score": 0.9, "_source": {"path": "main-scores.jsonl", "line": 1}},
            {"task": "cowtext", "item_id": "same", "variant": "native", "model": "z-ai/glm-5.3",
             "score": 0.2, "_source": {"path": "repair-scores.jsonl", "line": 1}},
        ]
        report = aggregate([repair, original], list(reversed(canonical)), [])
        self.assertEqual(report["summary"][0]["mean_score"], 0.9)
        self.assertEqual(report["diagnostics"]["raw_duplicate_keys"][0]["kept"]["path"], "main.jsonl")
        self.assertEqual(report["diagnostics"]["canonical_duplicate_keys"][0]["kept"]["path"],
                         "main-scores.jsonl")

    def test_jsonl_diagnostics_and_cli_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw.jsonl"
            scores = root / "scores.jsonl"
            raw.write_text(
                json.dumps({"type": "result", "task": "qmsum", "item_id": "a", "variant": "mapped",
                            "model": "glm5.3", "base_url": "http://user:pass@127.0.0.1:8100/v1?api_key=nope",
                            "status": "pending_external:qmsum_judge", "finish_reason": "stop"}) + "\n{broken\n"
            )
            scores.write_text("")
            rows, sources = read_jsonl([raw], "runner")
            self.assertEqual(len(rows), 1)
            self.assertEqual(sources[0]["rejected_rows"], 1)
            json_out, md_out = root / "report.json", root / "report.md"
            self.assertEqual(main(["--raw", str(raw), "--scores", str(scores), "--json-output", str(json_out),
                                   "--markdown-output", str(md_out)]), 0)
            report = json.loads(json_out.read_text())
            self.assertEqual(report["provenance"][0]["identity"], "glm_local_receiver")
            self.assertNotIn("user:pass", json_out.read_text())
            self.assertNotIn("api_key=nope", json_out.read_text())
            self.assertTrue(md_out.read_text().startswith("# Expanded API benchmark aggregate"))


if __name__ == "__main__":
    unittest.main()
