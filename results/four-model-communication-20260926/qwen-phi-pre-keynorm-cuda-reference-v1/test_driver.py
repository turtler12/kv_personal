from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


probe = load("pre_keynorm_driver", HERE / "multi_source_probe.py")
features = load("pre_keynorm_features_for_driver", HERE / "pre_keynorm_features.py")
builder = load("pre_keynorm_builder", HERE / "build_bundle.py")


class Plan:
    def __init__(self, tokens: int = 8) -> None:
        self.target_tokens = tokens
        self.source_tokens = tokens
        self.target_index = torch.arange(tokens, dtype=torch.long)
        self.source_index = torch.arange(tokens, dtype=torch.long)
        self.weight = torch.ones(tokens, dtype=torch.float32)
        self.edge_geometry = torch.zeros(tokens, 8, dtype=torch.float32)

    def to_dense(self) -> torch.Tensor:
        return torch.eye(self.target_tokens, self.source_tokens, dtype=torch.float32)


def geometry(tokens: int = 8) -> dict[str, object]:
    return {
        "schema_version": "mesh-render-geometry/v1",
        "token_count": tokens,
        "character_count": tokens,
        "region_count": 1,
        "regions": [{
            "name": "document", "kind": "semantic", "char_start": 0,
            "char_end": tokens, "added_points": [],
            "token_pieces": [
                {"token": index, "start": index, "end": index + 1}
                for index in range(tokens)
            ],
        }],
    }


def test_actual_content_boundary_is_fp32_with_fp16_native_hook() -> None:
    generator = torch.Generator().manual_seed(23)
    saved = torch.randn(36, 8, 2048, generator=generator).float()
    fresh = saved.clone()
    pre = torch.randn(36, 8, 8, 128, generator=generator).half()
    gamma = torch.randn(36, 128, generator=generator).half()
    inverse = torch.rsqrt(pre.float().square().mean(-1, keepdim=True) + 1e-6)
    post = (pre.float() * inverse).half() * gamma[:, None, None]
    captured = SimpleNamespace(pre_key=pre, post_key=post, gamma=gamma, epsilon=1e-6)
    seen_devices = []
    setattr(features, "_native_keynorm_reference", (
        lambda pre, gamma, epsilon, device, torch: (
            seen_devices.append(device)
            or ((pre.float() * torch.rsqrt(pre.float().square().mean(-1) + epsilon)[..., None])
                .half() * gamma[:, None, None])
        )
    ))
    result = features.extract_features(
        saved, fresh, captured, probe.PRIMARY_MAPPING, Plan(), geometry(), list(range(8)),
        native_device="cuda:0",
        torch=torch,
    )
    assert features.ARM_ORDER == probe.ARM_ORDER == ("A", "C", "T", "R")
    assert tuple(result["aligned_features"].shape) == (4, 2, 32, 8, 2048)
    assert result["aligned_features"].dtype == torch.float32
    assert result["d"].dtype == torch.float32
    assert result["parity"]["fresh_historical_key"]["passed"] is True
    assert seen_devices == ["cuda:0"]
    assert result["parity"]["native_keynorm_cuda_formula"]["reference_device"] == "cuda:0"


def test_target_load_is_impossible_before_durable_source_freeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = []
    monkeypatch.setattr(probe, "_load_target", lambda *_args: called.append(True))
    with pytest.raises(RuntimeError, match="freeze must precede"):
        probe._load_target_after_freeze({}, {}, {"target_samples_loaded": False}, torch)
    assert called == []
    freeze = {
        "schema": "qwen-phi-pre-keynorm-source-features-frozen/v1",
        "cases": 128,
        "all_source_guards_passed": True,
        "target_samples_loaded": False,
    }
    probe._load_target_after_freeze({}, {}, freeze, torch)
    assert called == [True]


def test_feature_payload_roundtrip_binds_tensors(tmp_path: Path) -> None:
    d = torch.ones(36, 5, 8, dtype=torch.float32)
    aligned = torch.arange(4 * 2 * 32 * 8 * 4, dtype=torch.float32).reshape(4, 2, 32, 8, 4)
    path = tmp_path / "case.pt"
    payload = {
        "schema": "qwen-phi-pre-keynorm-feature/v1", "case_id": "case",
        "article_sha256": "a" * 64, "source_input_ids_sha256": "b" * 64,
        "source_capture_identity_sha256": "c" * 64,
        "epsilon": 1e-6, "arm_order": list(probe.ARM_ORDER),
        "block_order": list(probe.BLOCK_ORDER), "d": d, "aligned_features": aligned,
    }
    torch.save(payload, path)
    row = {
        "case_id": "case", "article_sha256": "a" * 64,
        "source_input_ids_sha256": "b" * 64,
        "source_capture_identity_sha256": "c" * 64,
        "feature_file": probe.binding(path), "d": {"sha256": probe._tensor_sha(d)},
        "aligned_features": {"sha256": probe._tensor_sha(aligned)},
    }
    assert torch.equal(probe._load_frozen_feature(row, torch), aligned)
    row["aligned_features"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="feature changed"):
        probe._load_frozen_feature(row, torch)


def test_production_extractor_crosslinks_native_input_ids_and_capture_identity(
    tmp_path: Path,
) -> None:
    generator = torch.Generator().manual_seed(29)
    saved = torch.randn(36, 8, 2048, generator=generator).float()
    source_path = tmp_path / "source.pt"
    case = {
        "case_id": "case", "article_sha256": "a" * 64, "audit_split": "fit",
        "capture": {"file": {"path": str(source_path)}},
        "source_render": {"prefix_ids": list(range(8)), "geometry": geometry()},
        "target_render": {"geometry": geometry()}, "probe_positions": list(range(8)),
        "raw_case": {},
    }
    torch.save({
        "case_id": "case", "article_sha256": "a" * 64,
        "source_geometry": geometry(), "source": saved,
    }, source_path)
    pre = torch.randn(36, 8, 8, 128, generator=generator).half()
    gamma = torch.randn(36, 128, generator=generator).half()
    inverse = torch.rsqrt(pre.float().square().mean(-1, keepdim=True) + 1e-6)
    captured = SimpleNamespace(
        pre_key=pre, post_key=(pre.float() * inverse).half() * gamma[:, None, None],
        gamma=gamma, epsilon=1e-6,
    )

    class Hooks:
        def __init__(self, _torch): pass
        def install(self, _model): pass
        def finish(self): return captured
        def close(self): pass

    runtime = SimpleNamespace(
        model=object(), trace=[],
        render=lambda _raw: case["source_render"],
    )
    expected_ids_sha = probe.canonical([case["source_render"]["prefix_ids"]])

    def prefix_cache(runtime_value, _rendered, _purpose):
        runtime_value.trace[:] = [{"input_ids_sha256": expected_ids_sha}]
        return object()

    output = tmp_path / "output"
    (output / "probe_features").mkdir(parents=True)
    source_identity = {
        "path": str(source_path), "bytes": source_path.stat().st_size,
        "sha256": probe.digest(source_path), "device": source_path.stat().st_dev,
        "inode": source_path.stat().st_ino, "mtime_ns": source_path.stat().st_mtime_ns,
    }
    row = probe._extract_source_feature(
        runtime, case, source_identity, {"path": "sample"}, output, torch,
        SimpleNamespace(prefix_cache=prefix_cache),
        SimpleNamespace(cache_to_content=lambda *_args: saved.clone()),
        SimpleNamespace(alignment_plan=lambda *_args, **_kwargs: Plan()),
        SimpleNamespace(KeyNormHooks=Hooks), features,
    )
    assert row["source_input_ids_sha256"] == expected_ids_sha
    assert row["source_capture_identity_sha256"] == probe.canonical(source_identity)
    payload = torch.load(Path(row["feature_file"]["path"]), weights_only=True)
    assert payload["source_input_ids_sha256"] == expected_ids_sha
    assert payload["source_capture_identity_sha256"] == probe.canonical(source_identity)


def test_score_layer_exposes_all_four_arms_and_controls() -> None:
    cases = [{"audit_split": "fit"}, {"audit_split": "selection"}]
    feature = torch.ones(4, 2, 32, 8, 4)
    target = torch.arange(32 * 8 * 6, dtype=torch.float32).reshape(32, 8, 6) + 1
    extracts = [{"features": feature, "target": target} for _ in cases]

    def fake_fit(fit_blocks, eval_blocks, *_args, **_kwargs):
        return {"features": {"combined_width": sum(x.shape[1] for x in fit_blocks)}}

    normalization = SimpleNamespace(
        widths=(4, 4), means=(torch.zeros(4), torch.zeros(4)),
        scales=(torch.ones(4), torch.ones(4)),
    )
    math = SimpleNamespace(
        fit_evaluate_kv=fake_fit,
        fit_block_normalization=lambda blocks, _torch: (torch.cat(blocks, 1), normalization),
    )
    result, normalization_rows = probe._score_layer(
        extracts, cases, 0, {"fit"}, "selection", torch, math, device="cpu"
    )
    assert set(result) == {"A", "C", "T", "R", "anchor", "fit_target_mean"}
    assert all(normalization_rows[arm]["fit_only"] for arm in probe.ARM_ORDER)
    assert result["anchor"]["features"]["combined_width"] == 4


def test_alignment_plan_hash_is_tensor_content_bound() -> None:
    original = Plan()
    changed = Plan()
    changed.weight[0] = 0.5
    assert probe._plan_sha(original) != probe._plan_sha(changed)


def test_source_cleanup_failure_preserves_primary(tmp_path: Path) -> None:
    primary = ValueError("feature parity failed")
    roster = SimpleNamespace(
        _final_cleanup=lambda *_args: (_ for _ in ()).throw(RuntimeError("cleanup failed"))
    )
    secondary = probe._cleanup_after_source_failure(
        SimpleNamespace(), roster, object(), tmp_path, primary, "primary trace"
    )
    assert isinstance(secondary, RuntimeError)
    record = json.loads((tmp_path / "source-cleanup-error.json").read_text())
    assert record["primary_error_type"] == "ValueError"
    assert record["primary_error"] == "feature parity failed"
    assert record["cleanup_error"] == "cleanup failed"


def test_bundle_protocol_roundtrip_and_plan_is_unchanged(tmp_path: Path) -> None:
    assert probe.digest(HERE / "PLAN.md") == "d21cc5d053d534b20be50ada01c9051d6ee54984954500489565e45b503aba13"
    manifest = builder.build()
    protocol_path = HERE / "protocol-gh200-v1.json"
    protocol = json.loads(protocol_path.read_text())
    upload = HERE / "upload-v1"
    localized = json.loads(json.dumps(protocol))
    for section in ("code", "inputs"):
        for name, value in localized[section].items():
            source_name = Path(value["path"]).name
            value["path"] = str(upload / source_name)
    local_protocol = tmp_path / "protocol.json"
    local_protocol.write_text(json.dumps(localized, indent=2, sort_keys=True) + "\n")
    probe.validate_protocol(localized, local_protocol, probe.digest(local_protocol))
    assert manifest["schema"] == "selected-layer-upload/v1"
    assert protocol["feature_freeze"]["arm_order"] == ["A", "C", "T", "R"]
    assert protocol["inputs"]["pre_keynorm_parent_protocol"]["sha256"] == (
        "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d"
    )
    assert protocol["inputs"]["pre_keynorm_parent_failed"]["sha256"] == (
        "10afb13d50cfa4f5820ae5a9f3abf19e55a866733aa5db32be5a5d474d46aa26"
    )
    assert protocol["inputs"]["pre_keynorm_parent_failure_closure"]["sha256"] == (
        "5d0af210f10bb5e68ace0eaa2a5536e6050a07ae530be67d555b80a032067cf3"
    )
    assert protocol["inputs"]["cuda_diagnostic_acceptance"]["sha256"] == (
        "093048b618fafc98f72a31929b941e8f09d98792ba4e24f2f932c80f8403a665"
    )
