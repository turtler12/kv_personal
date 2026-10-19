"""TeacherMemo implementation: GPU tier -> host tier -> hot disk for held-out teachers
(``_hot/teacher/<receiver>/<key>``). Owner: agent D (phase 2). STUB."""

from __future__ import annotations

from pathlib import Path

from kvt.train.base import TeacherOut

_OWNER = "agent D: kvt/train/teacher.py"


class TeacherCache:
    def __init__(self, *, gpu_gb: float, host_gb: float, disk_dir: Path | None) -> None:
        raise NotImplementedError(_OWNER)

    def get(self, key: str) -> TeacherOut | None:
        raise NotImplementedError(_OWNER)

    def put(self, key: str, out: TeacherOut, *, heldout: bool) -> None:
        raise NotImplementedError(_OWNER)

    def nbytes(self) -> int:
        raise NotImplementedError(_OWNER)
