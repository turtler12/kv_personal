# pyright: reportMissingImports=false
import argparse
import gc
import json
import weakref
from typing import cast

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from router.research.real_kv_transfer.mesh_adapter import (
    DirectedAdapter,
    PositionAwareAdapter,
    map_content,
    map_content_layers,
)
from router.research.real_kv_transfer.mesh_architectures import (
    cache_to_content,
    content_layers_to_cache,
    content_to_cache,
)
from router.research.real_kv_transfer.mesh_campaign import (
    ModelRuntime,
    scaled_query_loss,
    selection_score,
    training_queries,
    training_query,
)
from router.research.real_kv_transfer import mesh_campaign
from router.research.real_kv_transfer.mesh_data import make_cases
from router.research.real_kv_transfer.mesh_rendering import alignment_plan


def runtime_fixture():
    torch.manual_seed(9)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=3, num_key_value_heads=1, max_position_embeddings=256,
        attn_implementation="eager",
    )).eval().requires_grad_(False)
    runtime = ModelRuntime.__new__(ModelRuntime)
    runtime.model = model
    runtime.device = torch.device("cpu")
    runtime.alias = "receiver"
    runtime.trace = []
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None

    def record(_module, _args, kwargs):
        entry = {"model_id": "receiver", "input_tokens": kwargs["input_ids"].shape[-1],
                 "used_native_prefix": bool(runtime._native_prefix_length),
                 "prefix_tokens_forwarded": runtime._native_prefix_length}
        if runtime._forward_purpose is not None:
            entry["purpose"] = runtime._forward_purpose
        runtime.trace.append(entry)

    model.register_forward_pre_hook(record, with_kwargs=True)
    return runtime


def test_campaign_alignment_backend_is_explicit_and_defaults_to_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def reference(*_args, **_kwargs):
        calls.append("reference")
        return "reference-plan"

    def sparse(*_args, **_kwargs):
        calls.append("sparse")
        return "sparse-plan"

    monkeypatch.setattr(mesh_campaign, "alignment_plan", reference)
    monkeypatch.setattr(mesh_campaign, "sparse_alignment_plan", sparse)
    assert mesh_campaign._alignment_plan({}, {}, device="cpu", backend="reference") == "reference-plan"
    assert mesh_campaign._alignment_plan({}, {}, device="cpu", backend="sparse") == "sparse-plan"
    assert calls == ["reference", "sparse"]
    with pytest.raises(ValueError, match="alignment backend"):
        mesh_campaign._alignment_plan({}, {}, device="cpu", backend="unknown")


def test_development_rows_and_summary_record_sparse_alignment_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    class Runtime:
        device = torch.device("cpu")

        def render(self, _case):
            return {"geometry": {"model": "target"}}

        def capture(self, _rendered):
            return torch.ones(1, 1, 1)

        def answer(self, _rendered, **_kwargs):
            return {
                "response": "amber",
                "terminated": True,
                "first_logits": torch.ones(1),
                "forward_trace": [{"used_native_prefix": False}],
            }

    source = Runtime()
    target = Runtime()
    monkeypatch.setattr(mesh_campaign, "_alignment_plan", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(mesh_campaign, "map_content", lambda _adapter, content, _plan: content)
    output = tmp_path / "rows.jsonl"
    summary = mesh_campaign.evaluate_adapter(
        cast(ModelRuntime, target),
        cast(ModelRuntime, source),
        cast(DirectedAdapter, object()),
        [{"id": "case", "category": "lookup", "answer": "amber"}],
        output,
        alignment_backend="sparse",
    )
    row = json.loads(output.read_text())
    assert row["alignment_backend"] == "sparse"
    assert summary["alignment_backend"] == "sparse"


def source_capture_fixture(tmp_path):
    from test_mesh_rendering import _single_region_geometry

    root = tmp_path / "source"
    root.mkdir(parents=True)
    case = {"id": "source-case", "document": "ct"}
    content = torch.randn(2, 1, 3)
    torch.save({"content": content}, root / "content.pt")
    (root / "cases.json").write_text(json.dumps([case]))
    (root / "DONE.json").write_text(json.dumps({"finished": 1}))
    (root / "config.json").write_text(
        json.dumps(
            {
                "arguments": {"model": "source", "mode": "capture"},
                "models": {
                    "source": {
                        "identity": "source@rev",
                        "artifact_manifest": {"manifest_sha256": "artifacts"},
                    }
                },
            }
        )
    )
    geometry = _single_region_geometry([(0, 2)])
    (root / "index.json").write_text(
        json.dumps(
            [
                {
                    "case_id": case["id"],
                    "case_sha256": mesh_campaign.digest(case),
                    "file": "content.pt",
                    "tensor_sha256": mesh_campaign.file_digest(root / "content.pt"),
                    "geometry": geometry,
                    "prefix_tokens": 1,
                }
            ]
        )
    )
    return root, case, geometry


def test_initialize_runtime_mps_fraction_is_optional_and_mps_only(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.mps, "set_per_process_memory_fraction", lambda value: calls.append(value)
    )

    mesh_campaign.initialize_runtime("cpu", 0.3)
    assert calls == []
    mesh_campaign.initialize_runtime("mps", 0.3, 0.6)
    assert calls == [0.6]
    for invalid in (0.0, -0.1, 1.01):
        with pytest.raises(ValueError, match="MPS memory fraction"):
            mesh_campaign.initialize_runtime("mps", 0.3, invalid)


def test_mps_cleanup_cadence_is_explicit_and_cpu_is_unchanged(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("empty"))

    assert not mesh_campaign.cleanup_mps_allocator(torch.device("mps"), 1, 2)
    assert mesh_campaign.cleanup_mps_allocator(torch.device("mps"), 2, 2)
    assert not mesh_campaign.cleanup_mps_allocator(torch.device("cpu"), 2, 2)
    assert calls == ["empty"]
    with pytest.raises(ValueError, match="cadence"):
        mesh_campaign.cleanup_mps_allocator(torch.device("mps"), 1, 0)


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [(torch.float32, 2e-6, 2e-7), (torch.float64, 1e-12, 1e-12)],
)
def test_normalized_cache_mse_matches_reference_value_and_gradient(dtype, rtol, atol):
    torch.manual_seed(21)
    predicted = torch.randn(4, 7, 9, dtype=dtype, requires_grad=True)
    target = torch.randn_like(predicted)
    scale = torch.rand(4, 1, 9, dtype=dtype).add_(0.2)
    upstream = torch.tensor(3.7, dtype=dtype)

    reference_predicted = predicted.detach().clone().requires_grad_(True)
    reference = ((reference_predicted - target) / scale).square().mean()
    (reference * upstream).backward()

    actual = mesh_campaign.normalized_cache_mse(predicted, target, scale)
    (actual * upstream).backward()

    torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        predicted.grad, reference_predicted.grad, rtol=rtol, atol=atol
    )


def test_normalized_cache_mse_gradcheck_and_frozen_inputs():
    torch.manual_seed(22)
    predicted = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    target = torch.randn_like(predicted)
    scale = torch.rand(2, 1, 4, dtype=torch.float64).add_(0.5)
    assert torch.autograd.gradcheck(
        lambda value: mesh_campaign.normalized_cache_mse(value, target, scale),
        (predicted,),
    )

    with pytest.raises(ValueError, match="target and scale must be frozen"):
        mesh_campaign.normalized_cache_mse(
            predicted, target.requires_grad_(True), scale
        )
    target.requires_grad_(False)
    with pytest.raises(ValueError, match="target and scale must be frozen"):
        mesh_campaign.normalized_cache_mse(
            predicted, target, scale.requires_grad_(True)
        )


def test_full_continuation_nll_matches_native_split_and_uses_only_suffix():
    runtime = runtime_fixture()
    rendered = {"prefix_ids": [1, 4, 3, 8, 5], "continuation_ids": [i % 29 + 1 for i in range(65)]}
    native = runtime.continuation_nll(rendered)
    assert native["scored_tokens"] == 64
    assert native["forward_trace"][0]["prefix_tokens_forwarded"] == 5
    prefix = runtime.model(input_ids=runtime.ids(rendered["prefix_ids"]), use_cache=True)
    cached = runtime.continuation_nll(rendered, prefix.past_key_values)
    assert cached["nll"] == pytest.approx(native["nll"], abs=1e-6)
    assert cached["forward_trace"] == [{"model_id": "receiver", "input_tokens": 64,
                                         "used_native_prefix": False, "prefix_tokens_forwarded": 0}]
    assert runtime._native_prefix_length == 0


def test_continuation_training_gradient_reaches_translated_cache_only():
    runtime = runtime_fixture()
    rendered = {"prefix_ids": [1, 4, 3], "continuation_ids": [i % 29 + 1 for i in range(65)]}
    prefix = runtime.model(input_ids=runtime.ids(rendered["prefix_ids"]), use_cache=True)
    content = cache_to_content(prefix.past_key_values, runtime.model).detach().requires_grad_()
    logits = runtime.continuation_logits(rendered, content_to_cache(content, runtime.model))
    labels = runtime.ids(rendered["continuation_ids"][1:])
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten()).backward()
    assert content.grad is not None and torch.isfinite(content.grad).all()
    assert content.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in runtime.model.parameters())


def test_online_target_supervision_matches_legacy_teacher_and_native_capture():
    runtime = runtime_fixture()
    rendered = {"prefix_ids": [1, 4, 3, 8, 5]}
    suffix_ids = [7, 11, 13]
    answer_ids = [17, 19]
    with torch.no_grad():
        expected_logits = runtime.model(
            input_ids=runtime.ids(rendered["prefix_ids"] + suffix_ids),
            use_cache=False,
            logits_to_keep=len(answer_ids),
        ).logits.float()
        expected_content = (
            runtime.capture(rendered).to(runtime.model.dtype).float()
        )

    teacher, target = mesh_campaign.online_target_supervision(
        runtime, rendered, suffix_ids, answer_ids
    )
    torch.testing.assert_close(teacher, expected_logits, rtol=0, atol=0)
    torch.testing.assert_close(target, expected_content, rtol=2e-5, atol=5e-7)
    assert len(runtime.trace) == 1
    assert runtime.trace[0]["purpose"] == "training_supervision"
    assert runtime.trace[0]["prefix_tokens_forwarded"] == len(rendered["prefix_ids"])


def test_online_natural_supervision_uses_one_teacher_forward_and_mapped_suffix_only():
    runtime = runtime_fixture()
    rendered = {
        "prefix_ids": [1, 4, 3, 8],
        "continuation_ids": [index % 29 + 1 for index in range(65)],
    }
    teacher, target = mesh_campaign.online_target_supervision(
        runtime,
        rendered,
        rendered["continuation_ids"][:-1],
        rendered["continuation_ids"][1:],
    )
    assert teacher.shape[:2] == (1, 64)
    assert len(runtime.trace) == 1
    assert runtime.trace[0]["input_tokens"] == len(rendered["prefix_ids"]) + 64
    mapped = runtime.continuation_logits(
        rendered, content_to_cache(target.requires_grad_(), runtime.model)
    )
    assert mapped.shape[:2] == (1, 64)
    assert runtime.trace == [
        {
            "model_id": "receiver",
            "input_tokens": 64,
            "used_native_prefix": False,
            "prefix_tokens_forwarded": 0,
        }
    ]


def test_online_target_supervision_rejects_phi3_longrope_boundary_crossing():
    runtime = runtime_fixture()
    runtime.model.config.model_type = "phi3"
    runtime.model.config.original_max_position_embeddings = 4
    with pytest.raises(ValueError, match="LongRoPE"):
        mesh_campaign.online_target_supervision(
            runtime,
            {"prefix_ids": [1, 2, 3, 4]},
            [5],
            [6],
        )


def test_nll_rejects_short_continuation_and_selection_prefers_preservation():
    runtime = runtime_fixture()
    with pytest.raises(ValueError, match="64 scored"):
        runtime.continuation_logits({"prefix_ids": [1], "continuation_ids": [2] * 64})
    baseline = {"native_regressions": 0, "mapped_correct": 30, "mean_nll_delta": 0.01, "natural_documents": 8}
    losing_fact = {**baseline, "native_regressions": 1, "mapped_correct": 31, "mean_nll_delta": 0.0}
    worse_language = {**baseline, "mapped_correct": 31, "mean_nll_delta": 0.1}
    assert selection_score(baseline) > selection_score(losing_fact)
    assert selection_score(baseline) > selection_score(worse_language)
    with pytest.raises(ValueError, match="natural-text"):
        selection_score({**baseline, "mean_nll_delta": None})


def test_training_terminator_follows_generation_order_not_padding_id(monkeypatch):
    model = runtime_fixture().model
    model.generation_config.eos_token_id = [27, 1, 0]
    monkeypatch.setattr(mesh_campaign.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model)
    monkeypatch.setattr(mesh_campaign.AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    manifest = {"models": {"receiver": {"identity": "fixture@revision", "path": "unused", "model_type": "llama"}},
                "maximum_prefix_tokens": 128, "maximum_total_tokens": 256}
    runtime = ModelRuntime(manifest, "receiver", "cpu", "float32", "eager")
    assert runtime.eos_ids == {27, 1, 0}
    assert runtime.primary_eos_id == 27


def test_query_augmentation_trains_all_facts_without_changing_source_document():
    cases = make_cases(8, 42, record_counts=(8,))
    for case in cases:
        if case["category"] == "comparison":
            assert training_query(case, 2) is case
            continue
        views = [training_query(case, visit) for visit in range(1, 9)]
        assert views[0]["question"] == case["question"]
        assert views[0]["answer"] == case["answer"]
        assert {view["training_query_key"] for view in views} == {r["key"] for r in case["records"]}
        values = {r["key"]: r["value"] for r in case["records"]}
        for view in views:
            assert view["document"] == case["document"] and view["instruction"] == case["instruction"]
            assert view["answer"] == values[view["training_query_key"]]
            assert view["training_query_key"] in view["question"]


def test_multiquery_windows_cover_8_16_32_record_facts_in_four_visits():
    cases = make_cases(24, 91, record_counts=(8, 16, 32))
    for case in cases:
        if case["category"] == "comparison":
            assert training_queries(case, 3, 8) == [case]
            continue
        assert training_queries(case, 2, 1)[0] == training_query(case, 2)
        views = [
            view
            for visit in range(1, 5)
            for view in training_queries(case, visit, 8)
        ]
        expected = {record["key"] for record in case["records"]}
        assert {view["training_query_key"] for view in views} == expected
        if len(case["records"]) == 32:
            assert len(views) == len(expected)
        for view in views:
            assert view["document"] == case["document"]
            assert view["instruction"] == case["instruction"]
    natural = {
        "id": "natural",
        "category": "natural",
        "document": "prefix",
        "continuation": " suffix",
    }
    assert training_queries(natural, 4, 8) == [natural]
    with pytest.raises(ValueError, match="positive"):
        training_queries(cases[0], 1, 0)


def test_accumulated_equal_query_loss_matches_joint_reference_with_mse_once():
    torch.manual_seed(37)
    initial = torch.randn(7)
    teacher_logits = [torch.randn(length, 7) for length in (1, 3, 5)]
    labels = [torch.arange(length) % 7 for length in (1, 3, 5)]

    def terms(parameter, teacher, target):
        positions = torch.arange(teacher.shape[0], dtype=parameter.dtype).unsqueeze(1)
        mapped = parameter.unsqueeze(0) + positions * parameter[-1]
        ce = torch.nn.functional.cross_entropy(mapped, target)
        kl = torch.nn.functional.kl_div(
            mapped.log_softmax(-1), teacher.softmax(-1), reduction="batchmean"
        ) / teacher.shape[0]
        return ce, kl

    micro = initial.clone().requires_grad_()
    for index, (teacher, target) in enumerate(zip(teacher_logits, labels, strict=True)):
        ce, kl = terms(micro, teacher, target)
        mse = micro.square().mean() if index == 0 else None
        scaled_query_loss(
            ce,
            kl,
            mse,
            query_index=index,
            query_count=3,
            kl_weight=0.7,
            mse_weight=0.2,
        ).backward()

    joint = initial.clone().requires_grad_()
    joint_terms = [
        terms(joint, teacher, target)
        for teacher, target in zip(teacher_logits, labels, strict=True)
    ]
    joint_loss = (
        sum(ce for ce, _ in joint_terms) / 3
        + 0.7 * sum(kl for _, kl in joint_terms) / 3
        + 0.2 * joint.square().mean()
    )
    joint_loss.backward()
    torch.testing.assert_close(micro.grad, joint.grad, rtol=1e-6, atol=1e-7)

    ce, kl, mse = (torch.tensor(value) for value in (1.2, 0.3, 0.4))
    unchanged = scaled_query_loss(
        ce,
        kl,
        mse,
        query_index=0,
        query_count=1,
        kl_weight=0.7,
        mse_weight=0.2,
    )
    torch.testing.assert_close(unchanged, ce + 0.7 * kl + 0.2 * mse)


@pytest.mark.parametrize("query_count", [1, 3])
def test_split_mse_matches_joint_objective_through_position_adapter_and_receiver(
    query_count: int,
):
    from test_mesh_rendering import _single_region_geometry

    runtime = runtime_fixture()
    prefix = runtime.model(input_ids=runtime.ids([1, 4, 3]), use_cache=True)
    native = cache_to_content(prefix.past_key_values, runtime.model).detach()
    queries = [
        ([5, 6], [7]),
        ([8, 9, 10], [11, 12]),
        ([13, 14, 15, 16], [17, 18, 19]),
    ][:query_count]

    with torch.no_grad():
        teachers = []
        for suffix, answers in queries:
            teacher = runtime.model(
                input_ids=runtime.ids(suffix + answers[:-1]),
                past_key_values=content_to_cache(native, runtime.model),
                use_cache=False,
                logits_to_keep=len(answers),
            ).logits.float()
            teachers.append(teacher)

    geometry = _single_region_geometry([(0, 1), (1, 2), (2, 3)])
    plan = alignment_plan(geometry, geometry, device="cpu")
    source = torch.randn(2, 3, native.shape[-1])
    split = PositionAwareAdapter(
        2, native.shape[-1], 2, native.shape[-1], rank=6, residual_rank=3
    )
    with torch.no_grad():
        for parameter in split.parameters():
            parameter.normal_(std=0.12)
        split.x_mean.normal_(std=0.1)
        split.x_scale.uniform_(0.4, 1.6)
        split.y_mean.normal_(std=0.1)
        split.y_scale.uniform_(0.4, 1.6)
    joint = PositionAwareAdapter(**split.dimensions)
    joint.load_state_dict(split.state_dict())

    def query_terms(adapter, suffix, answers, teacher, *, layerwise):
        bulk_content = None
        if layerwise:
            layers = map_content_layers(adapter, source, plan)
            cache = content_layers_to_cache(layers, runtime.model)
        else:
            bulk_content = map_content(adapter, source, plan)
            cache = content_to_cache(bulk_content, runtime.model)
        logits = runtime.model(
            input_ids=runtime.ids(suffix + answers[:-1]),
            past_key_values=cache,
            use_cache=False,
            logits_to_keep=len(answers),
        ).logits.float()
        labels = runtime.ids(answers)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.flatten()
        )
        kl = torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher.softmax(-1), reduction="batchmean"
        ) / len(answers)
        return ce, kl, bulk_content

    split_optimizer = torch.optim.AdamW(
        split.parameters(), lr=1e-3, weight_decay=0.0, foreach=False
    )
    joint_optimizer = torch.optim.AdamW(
        joint.parameters(), lr=1e-3, weight_decay=0.0, foreach=False
    )
    split_optimizer.zero_grad(set_to_none=True)
    split_target = native.clone()
    target_reference = weakref.ref(split_target)
    detached_mse = mesh_campaign.backward_prefix_mse(
        split, source, plan, split_target, 0.1
    )
    del split_target
    gc.collect()
    assert target_reference() is None
    for index, ((suffix, answers), teacher) in enumerate(zip(queries, teachers, strict=True)):
        ce, kl, _ = query_terms(split, suffix, answers, teacher, layerwise=True)
        scaled_query_loss(
            ce,
            kl,
            detached_mse if index == 0 else None,
            query_index=index,
            query_count=len(queries),
            kl_weight=0.6,
            mse_weight=0.1,
        ).backward()

    joint_optimizer.zero_grad(set_to_none=True)
    joint_losses = []
    for index, ((suffix, answers), teacher) in enumerate(zip(queries, teachers, strict=True)):
        ce, kl, content = query_terms(joint, suffix, answers, teacher, layerwise=False)
        assert content is not None
        mse = (
            mesh_campaign.normalized_cache_mse(content, native, joint.y_scale)
            if index == 0
            else None
        )
        joint_losses.append(
            scaled_query_loss(
                ce,
                kl,
                mse,
                query_index=index,
                query_count=len(queries),
                kl_weight=0.6,
                mse_weight=0.1,
            )
        )
    torch.stack(joint_losses).sum().backward()
    for (split_name, split_parameter), (joint_name, joint_parameter) in zip(
        split.named_parameters(), joint.named_parameters(), strict=True
    ):
        assert split_name == joint_name
        assert split_parameter.grad is not None and joint_parameter.grad is not None
        torch.testing.assert_close(
            split_parameter.grad, joint_parameter.grad, rtol=3e-5, atol=3e-7
        )
    split_norm = torch.nn.utils.clip_grad_norm_(split.parameters(), 1.0)
    joint_norm = torch.nn.utils.clip_grad_norm_(joint.parameters(), 1.0)
    torch.testing.assert_close(split_norm, joint_norm, rtol=3e-5, atol=3e-7)
    split_optimizer.step()
    joint_optimizer.step()
    for split_parameter, joint_parameter in zip(
        split.parameters(), joint.parameters(), strict=True
    ):
        torch.testing.assert_close(
            split_parameter, joint_parameter, rtol=3e-5, atol=3e-7
        )


def test_prefix_mse_target_release_drops_capture_and_query_aliases():
    target = torch.randn(2, 3, 4)
    reference = weakref.ref(target)
    query_target = target
    captured_target = target
    del target
    query_target, captured_target = mesh_campaign.release_prefix_mse_targets(
        0, query_target, captured_target
    )
    gc.collect()
    assert query_target is None and captured_target is None
    assert reference() is None


def test_split_prefix_mse_rejects_nonfinite_before_backward():
    from test_mesh_rendering import _single_region_geometry

    adapter = DirectedAdapter(2, 3, 2, 4, rank=5, residual_rank=2)
    source = torch.randn(2, 2, 3)
    target = torch.randn(2, 2, 4)
    target[0, 0, 0] = float("nan")
    geometry = _single_region_geometry([(0, 1), (1, 2)])
    plan = alignment_plan(geometry, geometry, device="cpu")
    with pytest.raises(FloatingPointError, match="prefix MSE"):
        mesh_campaign.backward_prefix_mse(adapter, source, plan, target, 0.2)
    assert all(parameter.grad is None for parameter in adapter.parameters())


def test_position_checkpoint_roundtrip_and_schema_rejection(tmp_path):
    from router.research.real_kv_transfer.mesh_adapter import DirectedAdapter, upgrade_adapter
    from router.research.real_kv_transfer.mesh_rendering import alignment_plan
    from test_mesh_rendering import _single_region_geometry

    torch.manual_seed(11)
    original = DirectedAdapter(2, 3, 2, 5, rank=4, residual_rank=2)
    with torch.no_grad():
        original.decoder.normal_()
    adapter = upgrade_adapter(original)
    plan = alignment_plan(_single_region_geometry([(0, 2)]),
                          _single_region_geometry([(0, 1), (1, 2)]))
    source = torch.randn(2, 1, 3)
    path = tmp_path / "position.pt"
    mesh_campaign.checkpoint(adapter, path, step=7,
                             provenance={"source_identity": "s@rev", "target_identity": "t@rev"})
    loaded, saved = mesh_campaign.load_adapter(path, "cpu", source_identity="s@rev", target_identity="t@rev")
    assert saved["schema"] == "mesh-directed-adapter/v2"
    assert saved["quality_certified"] is False
    torch.testing.assert_close(loaded(source, plan), adapter(source, plan), rtol=0, atol=0)
    saved["position_feature_width"] = 9
    torch.save(saved, path)
    with pytest.raises(ValueError, match="geometry schema"):
        mesh_campaign.load_adapter(path, "cpu", source_identity="s@rev", target_identity="t@rev")


def test_capture_pair_keeps_raw_source_positions_and_verified_provenance(tmp_path):
    import json
    from test_mesh_rendering import _single_region_geometry

    case = {"id": "split", "document": "ct"}
    tensors = [torch.randn(2, 1, 3), torch.randn(3, 2, 4)]
    roots = [tmp_path / "source", tmp_path / "target"]
    geometries = [_single_region_geometry([(0, 2)]),
                  _single_region_geometry([(0, 1), (1, 2)])]
    for root, content, geometry in zip(roots, tensors, geometries):
        root.mkdir()
        torch.save({"content": content}, root / "content.pt")
        (root / "DONE.json").write_text("{}")
        (root / "cases.json").write_text(json.dumps([case]))
        (root / "index.json").write_text(json.dumps([{
            "case_id": case["id"], "case_sha256": mesh_campaign.digest(case),
            "file": "content.pt", "tensor_sha256": mesh_campaign.file_digest(root / "content.pt"),
            "geometry": geometry, "prefix_tokens": content.shape[1]}]))
        (root / "config.json").write_text(json.dumps({
            "arguments": {"model": root.name, "mode": "capture"},
            "models": {root.name: {"identity": root.name + "@rev",
                                   "artifact_manifest": {"manifest_sha256": root.name}}}}))
    captures = mesh_campaign.CapturePair(roots[0], roots[1], "cpu")
    captures.require_identities("source@rev", "target@rev", source_artifacts_sha256="source",
                                target_artifacts_sha256="target")
    sample = captures.load(case)
    assert sample["source"].shape == (2, 1, 3)
    assert sample["target"].shape == (3, 2, 4)
    assert sample["alignment"].target_tokens == 2
    assert sample["alignment"].source_tokens == 1
    source_only = mesh_campaign.SourceCaptureSet(roots[0], "cpu")
    source_only.require_identity("source@rev", artifacts_sha256="source")
    source_sample = source_only.load(case, geometries[1])
    torch.testing.assert_close(source_sample["source"], sample["source"])
    torch.testing.assert_close(
        source_sample["alignment"].to_dense(), sample["alignment"].to_dense()
    )
    assert set(source_only.lineage) == {
        "config_sha256",
        "cases_sha256",
        "index_sha256",
        "done_sha256",
    }
    with pytest.raises(ValueError, match="immutable cases"):
        captures.load({**case, "document": "bad"})
    with pytest.raises(ValueError, match="artifacts"):
        captures.require_identities("source@rev", "target@rev", source_artifacts_sha256="wrong")
    torch.save({"content": tensors[0] + 1}, roots[0] / "content.pt")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        mesh_campaign.CapturePair(roots[0], roots[1], "cpu").load(case)


def test_source_capture_rejects_done_path_hash_and_token_count_failures(tmp_path):
    from test_mesh_rendering import _single_region_geometry

    root, case, _ = source_capture_fixture(tmp_path)
    target_geometry = _single_region_geometry([(0, 1), (1, 2)])
    captures = mesh_campaign.SourceCaptureSet(root, "cpu")
    with pytest.raises(ValueError, match="identity"):
        captures.require_identity("wrong@rev", artifacts_sha256="artifacts")
    with pytest.raises(ValueError, match="artifacts"):
        captures.require_identity("source@rev", artifacts_sha256="wrong")
    captures.require_identity("source@rev", artifacts_sha256="artifacts")
    with pytest.raises(ValueError, match="immutable cases"):
        captures.load({**case, "document": "changed"}, target_geometry)

    (root / "DONE.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        mesh_campaign.SourceCaptureSet(root, "cpu")
    (root / "DONE.json").write_text("{}")

    index = json.loads((root / "index.json").read_text())
    index[0]["file"] = "../escape.pt"
    (root / "index.json").write_text(json.dumps(index))
    captures = mesh_campaign.SourceCaptureSet(root, "cpu")
    captures.require_identity("source@rev", artifacts_sha256="artifacts")
    with pytest.raises(ValueError, match="escapes"):
        captures.load(case, target_geometry)

    root, case, _ = source_capture_fixture(tmp_path / "hash")
    index = json.loads((root / "index.json").read_text())
    index[0]["tensor_sha256"] = "0" * 64
    (root / "index.json").write_text(json.dumps(index))
    captures = mesh_campaign.SourceCaptureSet(root, "cpu")
    captures.require_identity("source@rev", artifacts_sha256="artifacts")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        captures.load(case, target_geometry)

    root, case, _ = source_capture_fixture(tmp_path / "tokens")
    index = json.loads((root / "index.json").read_text())
    index[0]["prefix_tokens"] = 2
    (root / "index.json").write_text(json.dumps(index))
    captures = mesh_campaign.SourceCaptureSet(root, "cpu")
    captures.require_identity("source@rev", artifacts_sha256="artifacts")
    with pytest.raises(ValueError, match="token count"):
        captures.load(case, target_geometry)


def test_target_supervision_capture_arguments_are_mode_specific():
    base = {
        "source_capture": None,
        "target_capture": None,
        "dev_source_capture": None,
        "dev_target_capture": None,
    }
    capture = argparse.Namespace(target_supervision="capture", **base)
    with pytest.raises(ValueError, match="source/target"):
        mesh_campaign.validate_training_capture_args(capture)

    online = argparse.Namespace(
        target_supervision="online",
        **{
            **base,
            "source_capture": "source",
            "dev_source_capture": "dev-source",
            "target_capture": "forbidden",
        },
    )
    with pytest.raises(ValueError, match="rejects target"):
        mesh_campaign.validate_training_capture_args(online)
    online.target_capture = None
    mesh_campaign.validate_training_capture_args(online)

    online.switch_target_supervision = True
    with pytest.raises(ValueError, match="parent checkpoint"):
        mesh_campaign.validate_training_capture_args(online)
    online.checkpoint = "parent.pt"
    mesh_campaign.validate_training_capture_args(online)
    online.target_supervision = "capture"
    with pytest.raises(ValueError, match="capture-to-online"):
        mesh_campaign.validate_training_capture_args(online)


def test_target_supervision_transition_requires_explicit_forward_migration():
    parent_hash = "a" * 64
    with pytest.raises(ValueError, match="mode differs"):
        mesh_campaign.target_supervision_transition(
            "capture", "online", switch=False, parent_checkpoint_sha256=parent_hash
        )
    migration = mesh_campaign.target_supervision_transition(
        "capture", "online", switch=True, parent_checkpoint_sha256=parent_hash
    )
    assert migration == {
        "from": "capture",
        "to": "online",
        "parent_checkpoint_sha256": parent_hash,
    }
    assert (
        mesh_campaign.target_supervision_transition(
            "online", "online", switch=False, parent_checkpoint_sha256=parent_hash
        )
        is None
    )
    with pytest.raises(ValueError, match="must change"):
        mesh_campaign.target_supervision_transition(
            "online", "online", switch=True, parent_checkpoint_sha256=parent_hash
        )
    with pytest.raises(ValueError, match="capture-to-online"):
        mesh_campaign.target_supervision_transition(
            "online", "capture", switch=True, parent_checkpoint_sha256=parent_hash
        )
    with pytest.raises(ValueError, match="unknown"):
        mesh_campaign.target_supervision_transition(
            "legacy", "online", switch=True, parent_checkpoint_sha256=parent_hash
        )


def test_causal_checkpoint_roundtrip_and_staged_gradient_ownership(tmp_path):
    from router.research.real_kv_transfer.mesh_mixer import CausalMixerAdapter, MIXER_CONFIG
    from router.research.real_kv_transfer.mesh_rendering import alignment_plan
    from test_mesh_rendering import _single_region_geometry

    adapter = CausalMixerAdapter(2, 3, 2, 5, rank=4, residual_rank=2)
    with torch.no_grad():
        adapter.decoder.normal_()
    plan = alignment_plan(_single_region_geometry([(0, 1), (1, 2), (2, 3)]),
                          _single_region_geometry([(0, 1), (1, 2), (2, 3)]))
    source = torch.randn(2, 3, 3)
    assert mesh_campaign.set_training_phase(adapter, 1, 2) == "mixer_only"
    assert all(p.requires_grad == name.startswith("mixer_blocks.")
               for name, p in adapter.named_parameters())
    adapter(source, plan).square().mean().backward()
    assert all(p.grad is None for name, p in adapter.named_parameters()
               if not name.startswith("mixer_blocks."))
    assert any(p.grad is not None and bool(p.grad.abs().sum()) for p in adapter.mixer_parameters())
    assert mesh_campaign.set_training_phase(adapter, 3, 2) == "full_adapter"
    assert all(p.requires_grad for p in adapter.parameters())
    path = tmp_path / "causal.pt"
    mesh_campaign.checkpoint(adapter, path, step=3,
                             provenance={"source_identity": "s@rev", "target_identity": "t@rev"})
    loaded, saved = mesh_campaign.load_adapter(path, "cpu", source_identity="s@rev", target_identity="t@rev")
    assert saved["schema"] == "mesh-directed-adapter/v3" and saved["mixer_config"] == MIXER_CONFIG
    assert mesh_campaign.adapter_kind(loaded) == "causal"
    torch.testing.assert_close(loaded(source, plan), adapter(source, plan), rtol=0, atol=0)
    saved["mixer_config"]["dilations"] = [1, 2]
    torch.save(saved, path)
    with pytest.raises(ValueError, match="mixer configuration"):
        mesh_campaign.load_adapter(path, "cpu", source_identity="s@rev", target_identity="t@rev")
