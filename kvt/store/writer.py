"""One active pod per durable tree: ``runs/<pipeline>/WRITER`` (pod id + heartbeat) checked at start, manual
``--takeover`` (critic #15). Owner: agent J (phase 2). STUB."""

from __future__ import annotations

_OWNER = "agent J: kvt/store/writer.py"


class WriterHeld(RuntimeError):
    """Another pod holds the durable tree."""


def claim(pipeline: str, pod_id: str, *, takeover: bool) -> None:
    raise NotImplementedError(_OWNER)


def heartbeat(pipeline: str, pod_id: str) -> None:
    raise NotImplementedError(_OWNER)
