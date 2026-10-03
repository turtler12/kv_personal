from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("cache_error_v2_test", Path(__file__).with_name("run-v2.py"))
assert SPEC is not None and SPEC.loader is not None
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)


@pytest.mark.parametrize("fault", ["none", "small_roundoff", "different", "missing", "duplicate", "count"])
def test_chunked_compatibility_is_complete_and_count_normalized(fault: str) -> None:
    old = [{"case_id": f"case-{i}", "bucket": 90, "placement": "before", "layer": 0,
            "region": "all", "component": "K", "n": 100, "sse": 200.0} for i in range(4104)]
    current = [dict(row) for row in old]
    if fault == "small_roundoff":
        current[0]["sse"] += 1e-4
    elif fault == "different":
        current[0]["sse"] += 1.0
    elif fault == "missing":
        current.pop()
    elif fault == "duplicate":
        old[-1] = dict(old[0])
    elif fault == "count":
        current[0]["n"] = 1
    if fault in {"missing", "duplicate", "count"}:
        with pytest.raises(ValueError):
            RUN.compare_previous(current, old, ["sse"])
    else:
        result = RUN.compare_previous(current, old, ["sse"])
        assert result["passed"] is (fault != "different")
