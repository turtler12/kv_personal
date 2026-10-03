from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
ABSENT = object()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


routing = load("routing", HERE / "routing.py")
adapter_api = load("routing_adapter", HERE / "routing_adapter.py")
recipient = load("routing_recipient", HERE / "routing_recipient.py")


class Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dimensions = {"source_layers": 3, "target_layers": 1, "rank": 1}
        self.register_buffer("selected", torch.tensor([0], dtype=torch.long))
        self.register_buffer("x_mean", torch.zeros(1, 1, 2))
        self.register_buffer("x_scale", torch.ones(1, 1, 2))
        self.register_buffer("y_scale", torch.ones(1, 1, 1))
        self.encoder = nn.Parameter(torch.ones(1, 2, 1))

    def align_latent(self, latent, _plan):
        return latent

    def decode(self, latent):
        return latent


def candidate():
    base = Base()
    return adapter_api.RoutedPositionAdapter(
        base, routing.ProjectedSimplexRouter(3, base.selected)
    )


def test_endpoint_roundtrip_preserves_base_and_router(tmp_path: Path) -> None:
    adapter = candidate()
    with torch.no_grad():
        adapter.base.encoder.add_(2)
        adapter.router.route_weights.copy_(torch.tensor([[0.5, 0.5, 0.0]]))
    path = tmp_path / "endpoint.pt"
    binding = recipient.save_endpoint(torch, path, adapter, arm="routed")
    restored = recipient.load_endpoint(
        torch,
        path,
        binding,
        Base(),
        routing=routing,
        routing_adapter=adapter_api,
    )

    assert torch.equal(restored.base.encoder, adapter.base.encoder)
    assert torch.equal(restored.router.route_weights, adapter.router.route_weights)
    assert binding["step"] == 128 and binding["parent_checkpoint_sha256"] == recipient.PARENT_SHA256
    with pytest.raises(recipient.RoutingRecipientError):
        recipient.save_endpoint(torch, path, adapter, arm="routed")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("schema", "learned-source-layer-routing-endpoint/v0"),
        ("step", 127),
        ("arm", "unknown"),
        ("parent_checkpoint_sha256", "0" * 64),
        ("source_identity", "wrong-source"),
        ("target_identity", "wrong-target"),
    ),
)
def test_endpoint_loader_rejects_each_changed_logical_binding(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "endpoint.pt"
    binding = recipient.save_endpoint(torch, path, candidate(), arm="fixed")
    binding[field] = value

    with pytest.raises(recipient.RoutingRecipientError, match="binding"):
        recipient.load_endpoint(
            torch,
            path,
            binding,
            Base(),
            routing=routing,
            routing_adapter=adapter_api,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("schema", "learned-source-layer-routing-endpoint/v0"),
        ("step", 127),
        ("arm", "routed"),
        ("parent_checkpoint_sha256", "0" * 64),
        ("source_identity", "wrong-source"),
        ("target_identity", "wrong-target"),
    ),
)
def test_endpoint_loader_rejects_each_payload_binding_mismatch(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "endpoint.pt"
    binding = recipient.save_endpoint(torch, path, candidate(), arm="fixed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload[field] = value
    torch.save(payload, path)
    binding["sha256"] = recipient.file_sha256(path)
    binding["bytes"] = path.stat().st_size

    with pytest.raises(recipient.RoutingRecipientError, match="logical binding"):
        recipient.load_endpoint(
            torch,
            path,
            binding,
            Base(),
            routing=routing,
            routing_adapter=adapter_api,
        )


@pytest.mark.parametrize("mutation", ("extra-optimizer-state", "missing-quality-field"))
def test_endpoint_loader_requires_exact_optimizer_free_payload_keyset(
    tmp_path: Path, mutation: str
) -> None:
    path = tmp_path / "endpoint.pt"
    binding = recipient.save_endpoint(torch, path, candidate(), arm="fixed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if mutation == "extra-optimizer-state":
        payload["optimizer_state"] = {"state": {}}
    else:
        del payload["quality_certified"]
    torch.save(payload, path)
    binding["sha256"] = recipient.file_sha256(path)
    binding["bytes"] = path.stat().st_size

    with pytest.raises(recipient.RoutingRecipientError, match="logical binding"):
        recipient.load_endpoint(
            torch,
            path,
            binding,
            Base(),
            routing=routing,
            routing_adapter=adapter_api,
        )


def test_capture_store_verifies_sequentially_and_limits_pair_residency() -> None:
    pairs = [
        {
            "case_id": "a",
            "variants": {
                name: {"source_geometry": {"content_shape": [2, 1, 1]}}
                for name in ("original", "counterfactual")
            },
        }
    ]
    captures = [
        {
            "case_id": "a", "variant": name,
            "artifact": {"path": name, "bytes": 8},
        }
        for name in ("original", "counterfactual")
    ]
    manifest = {"captures": captures, "raw_content_bytes": 16}

    class Capture:
        @staticmethod
        def validate_capture_manifest(*_args, **_kwargs):
            return manifest

    class Cache:
        loads = 0

        @classmethod
        def load_content(cls, *_args, **_kwargs):
            cls.loads += 1
            return torch.ones(2, 1, 1)

    store = recipient.VerifiedCaptureStore(
        {"pairs": pairs}, Path("manifest.json"), routing_capture=Capture, runtime_cache=Cache
    )
    assert store.verify_all()["captures"] == 128
    with store.open_pair("a", lambda record, sources: (record, sources)) as opened:
        assert set(opened[1]) == {"original", "counterfactual"}
        with pytest.raises(recipient.RoutingRecipientError):
            with store.open_pair("a", lambda *_args: None):
                pass
    assert Cache.loads == 4


def test_recipient_build_requires_frozen_model(tmp_path: Path) -> None:
    model = nn.Linear(2, 2).requires_grad_(False)
    runtime = SimpleNamespace(model=model)

    class Device:
        @staticmethod
        def build_runtime(*_args):
            return runtime

        @staticmethod
        def parameter_manifest(*_args):
            return {"finite": True, "marker": "recipient"}

    coverage = SimpleNamespace(_validate_recipient_runtime=lambda value: value is runtime)
    built, manifest = recipient.build_frozen_recipient(
        torch, {}, {"coverage_stage": coverage}, Device, tmp_path
    )
    assert built is runtime and manifest["marker"] == "recipient"
    model.weight.requires_grad_(True)
    with pytest.raises(recipient.RoutingRecipientError, match="not frozen"):
        recipient.build_frozen_recipient(
            torch, {}, {"coverage_stage": coverage}, Device, tmp_path
        )


@pytest.mark.parametrize("finite", (pytest.param(ABSENT, id="absent"), False, None, 0, 1, "true"))
def test_recipient_build_requires_manifest_finite_exact_true(
    tmp_path: Path, finite: object
) -> None:
    runtime = SimpleNamespace(model=nn.Linear(2, 2).requires_grad_(False))

    class Device:
        @staticmethod
        def build_runtime(*_args):
            return runtime

        @staticmethod
        def parameter_manifest(*_args):
            manifest: dict[str, object] = {"marker": "recipient"}
            if finite is not ABSENT:
                manifest["finite"] = finite
            return manifest

    coverage = SimpleNamespace(_validate_recipient_runtime=lambda value: value is runtime)
    with pytest.raises(recipient.RoutingRecipientError, match="nonfinite"):
        recipient.build_frozen_recipient(
            torch, {}, {"coverage_stage": coverage}, Device, tmp_path
        )


def test_parent_loader_requires_exact_rank1_binding(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "parent.pt"
    path.write_bytes(b"parent")
    monkeypatch.setattr(recipient, "file_sha256", lambda _path: recipient.PARENT_SHA256)
    base = Base()
    saved = {"schema": "mesh-directed-adapter/v2", "step": 116}
    campaign = SimpleNamespace(load_adapter=lambda *_args, **_kwargs: (base, saved))
    binding = {
        "path": str(path), "sha256": recipient.PARENT_SHA256, "bytes": path.stat().st_size
    }
    loaded, manifest = recipient.load_fresh_parent(
        torch,
        path,
        binding,
        campaign=campaign,
        device="cpu",
        parameter_manifest=lambda _adapter: {"state": "parent"},
    )
    assert loaded is base and manifest == {"state": "parent"}
    binding["sha256"] = "0" * 64
    with pytest.raises(recipient.RoutingRecipientError, match="physical"):
        recipient.load_fresh_parent(
            torch,
            path,
            binding,
            campaign=campaign,
            device="cpu",
            parameter_manifest=lambda _adapter: {},
        )
