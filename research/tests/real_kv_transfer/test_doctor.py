"""Tests for the public experiment-host acceptance gates."""

from __future__ import annotations

from pathlib import Path

import pytest
from router.research.real_kv_transfer import doctor


def test_doctor_rejects_non_linux_and_non_x86_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(doctor.platform, "machine", lambda: "arm64")

    report = doctor.inspect_environment(tmp_path, import_torch=False)

    assert report.os_id is None
    assert report.os_version_id is None
    assert "need Linux for the CUDA experiment; found Darwin" in report.errors
    assert "need x86-64 architecture; found arm64" in report.errors


@pytest.mark.parametrize(
    ("os_id", "version", "expected_error"),
    [
        ("ubuntu", "22.04", None),
        ("ubuntu", "24.04", None),
        ("ubuntu", "20.04", "need Ubuntu 22.04 or 24.04; found ubuntu 20.04"),
        ("debian", "12", "need Ubuntu 22.04 or 24.04; found debian 12"),
    ],
)
def test_doctor_enforces_supported_linux_distribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    os_id: str,
    version: str,
    expected_error: str | None,
) -> None:
    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    monkeypatch.setattr(doctor.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        doctor,
        "_linux_os_release",
        lambda: {"ID": os_id, "VERSION_ID": version},
    )

    report = doctor.inspect_environment(tmp_path, import_torch=False)

    assert report.os_id == os_id
    assert report.os_version_id == version
    platform_errors = tuple(error for error in report.errors if error.startswith("need Ubuntu"))
    if expected_error is None:
        assert platform_errors == ()
    else:
        assert platform_errors == (expected_error,)
