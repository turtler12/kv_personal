import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def test_only_root_review_revision_changes_and_staged_name_stays_fixed():
    original = (ROOT / "freeze_evaluation_payload.py").read_bytes()
    assert hashlib.sha256(original).hexdigest() == (
        "8581a5ebbb4bf33cec0c7fb4dccda145c8f76bb5e19a7be8f8f2618fc68f92b4"
    )
    actual = (ROOT / "freeze_evaluation_payload_v2.py").read_bytes()
    assert actual == original.replace(
        b'read(ROOT / "evaluation-code-review-v1.json")',
        b'read(ROOT / "evaluation-code-review-v2.json")',
    )
    assert b'"evaluation-code-review-v1.json": code_review_raw' in actual
    compile(actual, str(ROOT / "freeze_evaluation_payload_v2.py"), "exec")
