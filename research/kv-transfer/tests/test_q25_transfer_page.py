import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[3] / "campaign/q25-transfer-page/core.py"
SPEC = importlib.util.spec_from_file_location("q25_transfer_page_core", SCRIPT)
assert SPEC and SPEC.loader
core = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = core
SPEC.loader.exec_module(core)


class FakeBackend:
    def __init__(self, skip_at=None):
        self.calls = 0
        self.closed = False
        self.skip_at = skip_at

    def metadata(self):
        return {"name": "deterministic-fake", "version": 1}

    def feasibility(self, arm, context_length, config):
        return (False, "fake capacity limit") if context_length == self.skip_at else (True, None)

    def prepare(self, arm, context_length, config):
        pass

    def measure(self, arm, context_length, config):
        self.calls += 1
        row = {"total_latency_ms": 30.0, "target_first_token_ms": 4.0,
               "decode_tokens": 10, "decode_ms": 20.0, "peak_gpu_memory_bytes": 1234}
        if arm.kind == "transfer":
            row.update(source_prefill_ms=10.0, mapping_ms=2.0)
        return row

    def close(self):
        self.closed = True


def test_percentiles_and_accounting_are_explicit():
    stats = core.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["p50"] == 3.0
    assert stats["p95"] == 4.8
    sample = core.validate_measurement({"total_latency_ms": 40.0, "source_prefill_ms": 10.0,
        "mapping_ms": 2.0, "target_first_token_ms": 3.0, "decode_tokens": 8,
        "decode_ms": 20.0, "peak_gpu_memory_bytes": 9}, core.ARMS["transfer-3b-72b"])
    assert sample["cold_e2e_ttft_ms"] == 15.0
    assert sample["sunk_source_ttft_ms"] == 5.0
    assert sample["decode_tps"] == 400.0


def test_campaign_resumes_and_preserves_infeasible_rows(tmp_path):
    output, manifest = tmp_path / "rows.jsonl", tmp_path / "manifest.json"
    config = core.RunConfig(repetitions=3, warmups=1)
    backend = FakeBackend(skip_at=8192)
    rows = core.run_campaign(backend, output, manifest, tmp_path, config, [2048, 8192],
                             [core.ARMS["transfer-3b-72b"]])
    assert backend.calls == 4
    assert backend.closed
    assert len([row for row in rows if row["status"] == "ok"]) == 3
    assert len([row for row in rows if row["status"] == "skipped"]) == 1

    resumed = FakeBackend(skip_at=8192)
    rows2 = core.run_campaign(resumed, output, manifest, tmp_path, config, [2048, 8192],
                              [core.ARMS["transfer-3b-72b"]])
    assert len(rows2) == 4
    assert resumed.calls == 1  # warmup only; completed repetitions and skip are not duplicated


def test_aggregate_includes_p99_phases_tps_and_peak_memory(tmp_path):
    backend = FakeBackend()
    rows = core.run_campaign(backend, tmp_path / "r.jsonl", tmp_path / "m.json", tmp_path,
                             core.RunConfig(repetitions=3, warmups=0), [2048],
                             [core.ARMS["transfer-3b-72b"]])
    (summary,) = core.aggregate(rows)
    assert summary["metrics"]["cold_e2e_ttft_ms"]["p99"] == 16.0
    assert summary["metrics"]["source_prefill_ms"]["p50"] == 10.0
    assert summary["metrics"]["decode_tps"]["p50"] == 500.0
    assert summary["peak_gpu_memory_bytes"] == 1234
