import itertools
import json
from types import SimpleNamespace

from kvt_vllm import inkling_grid_reference_timing as timing
from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_transfer import file_digest


def test_fixed_grid_construction_is_inside_full_request_clock(tmp_path, monkeypatch):
    for name in ("weights", "distilled_weights", "student"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "index.json").write_text("{}")
    student_sha = file_digest(tmp_path / "student/index.json")
    monkeypatch.setattr(timing, "load_weights", lambda _: ({}, dict(source_student_index_sha256=student_sha)))
    monkeypatch.setattr(timing, "load_student", lambda _: {})
    monkeypatch.setattr(timing, "implementation_digest", lambda: "implementation")
    events = []
    ticks = itertools.count()

    def now():
        events.append("clock")
        return float(next(ticks))

    monkeypatch.setattr(timing.time, "perf_counter", now)
    actual = timing.compact_ids

    def prepare(*args):
        events.append("compact")
        return actual(*args)

    monkeypatch.setattr(timing, "compact_ids", prepare)

    class Client:
        metadata = dict(implementation_sha256="implementation", settings={"enable_prefix_caching": False})

        def __init__(self, port):
            pass

        def call(self, route, body):
            assert route == "/begin"
            events.append("begin")
            return {}

        def generate(self, body, first):
            first([42])
            return dict(
                original_prompt_tokens=len(body["input_ids"]),
                injected_tokens=0,
                native_prompt_tokens=len(body["input_ids"]),
                load_receipts=[],
            )

    monkeypatch.setattr(timing, "Client", Client)
    job = dict(uid="clock-fixture", prefix_length=150, boundary=dict(input_ids=list(range(180)), native_head_tokens=12))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(freeze_plan(dict(kind="latency", items=[job]))))
    a = SimpleNamespace(
        plan=path,
        output=tmp_path / "output",
        weights=tmp_path / "weights",
        distilled_weights=tmp_path / "distilled_weights",
        student=tmp_path / "student",
        directory=tmp_path / "arena",
        threads=1,
        mini_port=1,
        small_port=2,
        mini_metadata=None,
        vocabulary=None,
        true_reference=None,
        distilled_reference=None,
        full_mini=False,
        arms=["native-grid-direct"],
    )
    timing.run(a)
    assert events.index("clock") < events.index("compact") < events.index("begin")
    result = json.loads((a.output / "summary.json").read_text())["records"][0]
    assert result["status"] == "ok" and result["phase_ms"]["input_preparation"] == 1000
    assert result["client_ttft_ms"] == sum(result["phase_ms"].values())
