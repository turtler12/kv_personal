import hashlib
from pathlib import Path


ROOT = Path(__file__).parent
ORIGINAL_SHA256 = "68928e491d5e4cccdcc59c8fa376cc880e33809aace5d6ddd5dabeaad0564d9e"


def test_v2_changes_only_dynamic_source_and_review_aliases() -> None:
    original = (ROOT / "freeze_training_payload.py").read_bytes()
    assert hashlib.sha256(original).hexdigest() == ORIGINAL_SHA256

    expected = original.replace(
        b'ROOT / "training-code-review-v1.json"',
        b'ROOT / "training-code-review-v2.json"',
    ).replace(
        b"codes = {name: read(ROOT / name) for name in NAMES}",
        b"codes = {\n"
        b"        name: read(\n"
        b'            ROOT / ("training_phase_v2.py" if name == "training_phase.py" else name)\n'
        b"        )\n"
        b"        for name in NAMES\n"
        b"    }",
    )
    actual = (ROOT / "freeze_training_payload_v2.py").read_bytes()
    assert actual == expected

    compile(actual, str(ROOT / "freeze_training_payload_v2.py"), "exec")
    assert b'"training_phase.py"' in actual
    assert b'"protocol-gh200-v1.json"' in actual
    assert b'"upload-v1"' in actual
