from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from router.research.real_kv_transfer import mesh_sender


ALIASES = ("source", "middle", "target", "other")


def manifest() -> dict[str, Any]:
    return {
        "models": {
            alias: {
                "identity": f"example/{alias}@{'a' * 40}",
                "model_type": f"type-{alias}",
                "path": f"/models/{alias}",
            }
            for alias in ALIASES
        },
        "maximum_prefix_tokens": 32,
        "maximum_total_tokens": 96,
        "maximum_hops": 2,
    }


def case() -> dict[str, str]:
    return {
        "instruction": "Use the supplied facts.",
        "document": "K1 maps to amber.",
        "question": "What does K1 map to?",
    }


class FakeModel:
    def __init__(self, runtime: "FakeRuntime") -> None:
        self.runtime = runtime

    def __call__(self, **kwargs: Any) -> Any:
        assert "past_key_values" not in kwargs
        return SimpleNamespace(past_key_values={"source_native": True})


class FakeRuntime:
    created: list[str] = []

    def __init__(self, frozen: dict[str, Any], alias: str, device: str,
                 dtype: str, attention: str) -> None:
        del dtype, attention
        self.created.append(alias)
        self.alias = alias
        self.identity = frozen["models"][alias]["identity"]
        self.device = torch.device(device)
        self.tokenizer = SimpleNamespace(alias=alias)
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self.model = FakeModel(self)

    def ids(self, values: list[int]) -> torch.Tensor:
        return torch.tensor([values])


@pytest.fixture
def fake_stack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    FakeRuntime.created.clear()
    state: dict[str, Any] = {"codec_aliases": [], "targets": [], "transfer_options": []}
    monkeypatch.setattr(mesh_sender, "ModelRuntime", FakeRuntime)
    monkeypatch.setattr(
        mesh_sender.AutoTokenizer,
        "from_pretrained",
        lambda path, **kwargs: SimpleNamespace(alias=Path(path).name),
    )
    monkeypatch.setattr(
        mesh_sender.AutoConfig,
        "from_pretrained",
        lambda path, **kwargs: SimpleNamespace(alias=Path(path).name),
    )

    def codec(config: Any, dtype: torch.dtype, device: str) -> Any:
        del dtype, device
        state["codec_aliases"].append(config.alias)
        return config

    monkeypatch.setattr(mesh_sender, "make_codec", codec)
    monkeypatch.setattr(
        mesh_sender,
        "load_adapter",
        lambda path, device, **identities: (
            SimpleNamespace(eval=lambda: SimpleNamespace(path=str(path))),
            {"quality_certified": False},
        ),
    )
    monkeypatch.setattr(
        mesh_sender,
        "file_digest",
        lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        mesh_sender,
        "render_case",
        lambda tokenizer, semantic: {
            "prefix_ids": [1, 2, 3],
            "suffix_ids": [4, 5],
            "geometry": {"schema_version": "mesh-render-geometry/v1", "alias": tokenizer.alias},
        },
    )

    def make_message(cache: Any, origin: str, geometries: dict[str, Any],
                     frozen: dict[str, Any], context: str) -> dict[str, Any]:
        del cache, frozen
        return {
            "prefix_tokens": 3,
            "layers": ((torch.ones(1, 1, 3, 2), torch.ones(1, 1, 3, 2)),),
            "metadata": {
                "source_alias": origin,
                "current_alias": origin,
                "geometries": geometries,
                "context_sha256": context,
            },
        }

    def transfer(message: dict[str, Any], target: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        state["transfer_options"].append(kwargs)
        state["targets"].append(target)
        return {**message, "metadata": {**message["metadata"], "current_alias": target}}

    def save(message: dict[str, Any], path: Path) -> Path:
        state["saved_message"] = message
        path.write_bytes(b"native-cache-only")
        return path

    monkeypatch.setattr(mesh_sender, "make_message", make_message)
    monkeypatch.setattr(mesh_sender, "transfer_message", transfer)
    monkeypatch.setattr(mesh_sender, "save_message", save)
    monkeypatch.setattr(mesh_sender, "cache_digest", lambda message: "c" * 64)
    for name in ("source-middle.pt", "middle-target.pt"):
        (tmp_path / name).write_bytes(name.encode())
    return state


def test_source_only_sender_builds_independent_receiver_artifacts(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    checkpoints = [tmp_path / "source-middle.pt", tmp_path / "middle-target.pt"]
    result = mesh_sender.send(
        manifest(),
        ["source", "middle", "target"],
        checkpoints,
        case(),
        output,
        device="cpu",
        dtype="float32",
        attention="eager",
        max_new_tokens=4,
    )
    assert FakeRuntime.created == ["source"]
    assert set(fake_stack["codec_aliases"]) == {"middle", "target", "other"}
    assert fake_stack["targets"] == ["middle", "target"]
    request = json.loads((output / "receiver-request.json").read_text())
    assert request == {
        "schema_version": "four-model-receiver-request/v1",
        "target_alias": "target",
        "target_identity": manifest()["models"]["target"]["identity"],
        "suffix_token_ids": [4, 5],
        "max_new_tokens": 4,
    }
    wire = fake_stack["saved_message"]
    serialized = json.dumps(wire["metadata"])
    assert all(secret not in serialized for secret in case().values())
    assert "gold" not in serialized and "answer" not in serialized
    assert result["research_only"] is True
    assert result["quality_certified"] is False
    assert result["alignment_backend"] == "reference"
    assert fake_stack["transfer_options"] == [{"research": True}, {"research": True}]
    assert result["final_cache_sha256"] == "c" * 64
    assert result["edge_checkpoint_sha256s"] == [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoints
    ]


def test_sender_records_and_propagates_opt_in_sparse_backend(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "sparse-output"
    output.mkdir()
    checkpoint = tmp_path / "source-middle.pt"
    result = mesh_sender.send(
        manifest(), ["source", "middle"], [checkpoint], case(), output,
        device="cpu", dtype="float32", attention="eager", max_new_tokens=4,
        alignment_backend="sparse",
    )
    assert result["alignment_backend"] == "sparse"
    assert fake_stack["transfer_options"] == [
        {"research": True, "alignment_backend": "sparse"}
    ]


def test_sender_rejects_benchmark_labels_and_never_loads_target_lm(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    sender = mesh_sender.MeshSender(
        manifest(),
        ["source", "target"],
        [tmp_path / "source-middle.pt"],
        device="cpu",
        dtype="float32",
        attention="eager",
    )
    with pytest.raises(ValueError, match="benchmark labels"):
        sender.produce(case() | {"answer": "amber"})
    assert FakeRuntime.created == ["source"]


def test_sender_verifies_every_non_lm_snapshot_before_tokenizer_or_codec_load(
    fake_stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frozen = manifest()
    frozen["require_model_integrity"] = True
    for spec in frozen["models"].values():
        spec["artifact_manifest"] = {"manifest_sha256": "b" * 64}
    verified: list[str] = []
    monkeypatch.setattr(
        mesh_sender,
        "verify_model_spec",
        lambda spec: verified.append(spec["identity"]) or dict(spec),
    )
    mesh_sender.MeshSender(
        frozen,
        ["source", "target"],
        [tmp_path / "source-middle.pt"],
        device="cpu",
        dtype="float32",
        attention="eager",
    )
    assert set(verified) == {
        frozen["models"][alias]["identity"] for alias in ("middle", "target", "other")
    }

    missing = manifest()
    missing["require_model_integrity"] = True
    with pytest.raises(ValueError, match="non-LM model .* frozen artifact_manifest"):
        mesh_sender.MeshSender(
            missing,
            ["source", "target"],
            [tmp_path / "source-middle.pt"],
            device="cpu",
            dtype="float32",
            attention="eager",
        )
