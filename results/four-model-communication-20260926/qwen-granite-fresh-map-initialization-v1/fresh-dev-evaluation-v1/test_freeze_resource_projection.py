from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load() -> Any:
    path = HERE / "freeze_evaluation_payload.py"
    spec = importlib.util.spec_from_file_location("fresh_eval_freezer_projection", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def fixture(subject: Any, tmp_path: Path) -> tuple[Path, Path]:
    projection = tmp_path / "resource-projection-final-v1.json"
    projection.write_bytes((STUDY / "resource-projection-final-v1.json").read_bytes())
    review_path = tmp_path / "resource-projection-final-independent-review-v1.json"
    review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-resource-projection-review/v1",
        "verdict": "APPROVE_FIXED_FRESH_DEV_EVALUATION_RESOURCE_PROJECTION",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "projection": subject.binding(projection.read_bytes(), projection),
        **subject.FLAGS,
    }
    review_path.write_bytes(dump(review))
    subject.PROJECTION_PATH = projection
    subject.PROJECTION_REVIEW_PATH = review_path
    return projection, review_path


def reader(subject: Any, observations: dict[Path, tuple[int, int, int, int]]):
    def read(path: Path) -> bytes:
        raw, observed = subject.read_regular(path)
        observations[path] = observed
        return raw

    return read


def test_exact_projection_and_local_review_are_accepted(tmp_path: Path) -> None:
    subject = load()
    fixture(subject, tmp_path)
    observations: dict[Path, tuple[int, int, int, int]] = {}
    subject.validate_resource_projection(reader(subject, observations))
    assert set(observations) == {
        subject.PROJECTION_PATH,
        subject.PROJECTION_REVIEW_PATH,
    }
    subject.revalidate(observations)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("verdict", "APPROVE_SOMETHING_ELSE"),
        ("reviewed_by", "/root/not-the-independent-reviewer"),
        ("approved", False),
        ("route_qualified", True),
    ),
)
def test_wrong_review_is_rejected(field: str, value: Any, tmp_path: Path) -> None:
    subject = load()
    _, review_path = fixture(subject, tmp_path)
    review = json.loads(review_path.read_bytes())
    review[field] = value
    review_path.write_bytes(dump(review))
    with pytest.raises(ValueError, match="exact independent resource projection"):
        subject.validate_resource_projection(lambda path: path.read_bytes())


def test_missing_review_fails_closed(tmp_path: Path) -> None:
    subject = load()
    _, review_path = fixture(subject, tmp_path)
    review_path.unlink()
    with pytest.raises(FileNotFoundError):
        subject.validate_resource_projection(lambda path: path.read_bytes())


def test_rebound_projection_binding_is_rejected(tmp_path: Path) -> None:
    subject = load()
    projection, review_path = fixture(subject, tmp_path)
    review = json.loads(review_path.read_bytes())
    review["projection"]["bytes"] += 1
    review_path.write_bytes(dump(review))
    with pytest.raises(ValueError, match="exact independent resource projection"):
        subject.validate_resource_projection(lambda path: path.read_bytes())
    assert projection.is_file()


def test_same_size_projection_replacement_after_review_is_caught(
    tmp_path: Path,
) -> None:
    subject = load()
    projection, _ = fixture(subject, tmp_path)
    observations: dict[Path, tuple[int, int, int, int]] = {}
    subject.validate_resource_projection(reader(subject, observations))
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b"x" * projection.stat().st_size)
    replacement.replace(projection)
    with pytest.raises(ValueError, match="input changed before publication"):
        subject.revalidate(observations)
