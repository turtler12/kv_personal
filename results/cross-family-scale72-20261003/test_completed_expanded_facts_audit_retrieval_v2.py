from pathlib import Path
import importlib.util

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "expanded_cpu_retrieval_v2", HERE / "retrieve_completed_expanded_facts_audits_v2.py")
assert spec and spec.loader
retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval)


def test_exact_top_level_schedule_digest_is_metadata():
    retrieval.metadata_only({"artifact_sha256": {"schedule": "a" * 64}})


@pytest.mark.parametrize("value", [
    {"schedule": "a" * 64},
    {"nested": {"artifact_sha256": {"schedule": "a" * 64}}},
    {"artifact_sha256": {"schedule": [{"base_id": "private"}]}},
    {"artifact_sha256": {"schedule": "private training text"}},
    {"artifact_sha256": {"schedule": "g" * 64}},
    {"artifact_sha256": {"schedule": "a" * 64, "prefix": "private"}},
    {"artifact_sha256": {"schedule": "a" * 64}, "generated_ids": [42]},
])
def test_schedule_exception_does_not_allow_payloads(value):
    with pytest.raises(ValueError, match="private payload"):
        retrieval.metadata_only(value)


def test_generated_remote_retains_exact_field_check():
    script = retrieval.remote_script()
    compile(script, "remote-retrieval-v2", "exec")
    assert 'child_location == ("artifact_sha256", "schedule")' in script
    assert retrieval.FILES == {
        "run_completed_expanded_facts_audits_v1.py":
            "12f56af4a5b5849d35cdeb8c2f977f1b59b6f81ba04174519f0d32c4154f6da7",
        "run_completed_expanded_facts_decode_audit_v1.py":
            "ddbbc0ed458a732e654b16d3e7d8c87babdd5e813b153ba20d13fa15bbbd14f7",
    }
