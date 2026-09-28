from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from router.research.real_kv_transfer import mesh_receiver


IDENTITY = "example/target@0123456789abcdef"


def manifest() -> dict[str, Any]:
    return {
        "models": {"target": {"identity": IDENTITY, "model_type": "toy", "path": "unused"}},
        "maximum_prefix_tokens": 16,
        "maximum_total_tokens": 32,
    }


def request(**changes: Any) -> dict[str, Any]:
    value = {
        "schema_version": mesh_receiver.REQUEST_SCHEMA,
        "target_alias": "target",
        "target_identity": IDENTITY,
        "suffix_token_ids": [3, 4],
        "max_new_tokens": 2,
    }
    value.update(changes)
    return value


class ToyTokenizer:
    def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return " ".join(str(token) for token in tokens)


class ToyModel:
    def __init__(self, runtime: "ToyRuntime") -> None:
        self.runtime = runtime
        self.config = SimpleNamespace(vocab_size=8)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        ids = kwargs["input_ids"]
        self.runtime.trace.append(
            {
                "model_id": self.runtime.alias,
                "process_id": 123,
                "input_tokens": int(ids.shape[-1]),
                "prefix_tokens_forwarded": 0,
                "used_native_prefix": False,
                "generated_native_prefix": False,
                "cache_present": True,
                "cache_seq_length": kwargs["past_key_values"].get_seq_length(),
                "input_ids_sha256": mesh_receiver.digest(ids.detach().cpu().tolist()),
            }
        )
        logits = torch.full((1, 1, 8), -10.0)
        # First suffix call generates token 5; next call emits EOS 7.
        logits[0, 0, 5 if len(self.calls) == 1 else 7] = 10.0
        kwargs["past_key_values"].length += int(ids.shape[-1])
        return SimpleNamespace(logits=logits, past_key_values=kwargs["past_key_values"])


class ToyRuntime:
    created: list[str] = []

    def __init__(self, _manifest: dict[str, Any], alias: str, device: str,
                 dtype: str, attention: str) -> None:
        del dtype, attention
        self.created.append(alias)
        self.alias = alias
        self.identity = IDENTITY
        self.device = torch.device(device)
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 99
        self.eos_ids = {7}
        self.tokenizer = ToyTokenizer()
        self.model = ToyModel(self)

    def ids(self, values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long)

    def sync(self) -> None:
        return None


def message() -> dict[str, Any]:
    return {
        "prefix_tokens": 4,
        "metadata": {
            "research_only": True,
            "certification": None,
            "current_alias": "target",
            "source_alias": "source",
            "path": ["source", "target"],
            "identities": {"target": IDENTITY},
        },
    }


class ToyCache:
    def __init__(self, length: int = 4) -> None:
        self.length = length

    def get_seq_length(self) -> int:
        return self.length


def test_receive_decodes_native_cache_directly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cache = ToyCache()
    message_path = tmp_path / "message.pt"
    message_path.write_bytes(b"transported-cache")
    observed: dict[str, Any] = {}

    monkeypatch.setattr(mesh_receiver, "ModelRuntime", ToyRuntime)
    monkeypatch.setattr(mesh_receiver, "load_message", lambda path, frozen: message())
    monkeypatch.setattr(mesh_receiver, "cache_digest", lambda payload: "c" * 64)

    def restore(payload: dict[str, Any], codec: Any, device: torch.device) -> object:
        observed.update(payload=payload, codec=codec, device=device)
        return cache

    monkeypatch.setattr(mesh_receiver, "cache_from_message", restore)
    output = tmp_path / "result"
    report = mesh_receiver.receive(
        manifest(), message_path, request(), output,
        device="cpu", dtype="float32", attention="eager", research=True,
    )

    assert ToyRuntime.created == ["target"]
    assert observed["payload"] is message() or observed["payload"] == message()
    assert observed["codec"].calls[0]["past_key_values"] is cache
    assert observed["codec"].calls[0]["input_ids"].tolist() == [[3, 4]]
    assert report["token_ids"] == [5]
    assert report["terminated"] is True
    assert report["quality_certified"] is False
    assert report["loaded_cache_sha256"] == "c" * 64
    assert report["research_only"] is True
    assert all(row["prefix_tokens_forwarded"] == 0 for row in report["forward_trace"])
    logits_path = output / report["first_logits_artifact"]
    assert logits_path.is_file()
    assert report["first_logits_sha256"] == mesh_receiver._file_sha256(logits_path)
    assert json.loads((output / "result.json").read_text()) == report


@pytest.mark.parametrize(
    "bad_request, match",
    [
        ({**request(), "document": "secret"}, "prohibited"),
        (request(target_identity="wrong"), "identity"),
        (request(suffix_token_ids=[]), "non-empty"),
        (request(suffix_token_ids=[True]), "non-empty"),
        (request(suffix_token_ids=[8]), "vocabulary"),
    ],
)
def test_request_and_suffix_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_request: dict[str, Any],
    match: str,
) -> None:
    message_path = tmp_path / "message.pt"
    message_path.write_bytes(b"cache")
    monkeypatch.setattr(mesh_receiver, "ModelRuntime", ToyRuntime)
    monkeypatch.setattr(mesh_receiver, "load_message", lambda path, frozen: message())
    monkeypatch.setattr(mesh_receiver, "cache_digest", lambda payload: "c" * 64)
    monkeypatch.setattr(mesh_receiver, "cache_from_message", lambda *args: ToyCache())
    with pytest.raises(ValueError, match=match):
        mesh_receiver.receive(
            manifest(), message_path, bad_request, tmp_path / "out",
            device="cpu", dtype="float32", attention="eager", research=True,
        )


def test_receive_refuses_implicit_research_and_context_overflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    message_path = tmp_path / "message.pt"
    message_path.write_bytes(b"cache")
    with pytest.raises(PermissionError, match="explicit research"):
        mesh_receiver.receive(
            manifest(), message_path, request(), tmp_path / "no-research",
            device="cpu", dtype="float32", attention="eager", research=False,
        )

    oversized = message()
    oversized["prefix_tokens"] = 31
    monkeypatch.setattr(mesh_receiver, "load_message", lambda path, frozen: oversized)
    monkeypatch.setattr(mesh_receiver, "cache_digest", lambda payload: "c" * 64)
    with pytest.raises(ValueError, match="prefix exceeds"):
        mesh_receiver.receive(
            manifest(), message_path, request(), tmp_path / "overflow",
            device="cpu", dtype="float32", attention="eager", research=True,
        )
