"""Real native HF Inkling2 cache gradients; released packed checkpoint requires its own GPU gate."""

import importlib

import pytest
import torch

from kvt_vllm.inkling_full_answer_receiver import NativeAnswerReceiver, forward_kl, prepare_example


def native_model(*, full_geometry=False):
    try:
        config_module = importlib.import_module("transformers.models.inkling2.configuration_inkling2")
        module = importlib.import_module("transformers.models.inkling2.modeling_inkling2")
    except ImportError as exc:
        pytest.skip(f"pinned native Inkling2 backend unavailable: {exc}")
    torch.set_num_threads(1)
    heads, dim, depth = (8, 128, 48) if full_geometry else (1, 8, 6)
    config = config_module.Inkling2TextConfig(
        vocab_size=32, unpadded_vocab_size=32, hidden_size=16, num_hidden_layers=depth,
        num_attention_heads=heads, num_key_value_heads=heads, head_dim=dim,
        swa_num_attention_heads=heads, swa_num_key_value_heads=heads, swa_head_dim=dim,
        sliding_window_size=4, d_rel=2, rel_extent=4, conv_kernel_size=3,
        n_layers_per_attn_res_block=6, moe_intermediate_size=16, n_routed_experts=2,
        num_experts_per_tok=1, eos_token_id=2,
        layer_types=(["hybrid_sliding"] * 5 + ["hybrid"]) * (depth // 6),
    )
    config._attn_implementation = "eager"
    torch.manual_seed(52)
    return module.Inkling2ForCausalLM(config).eval()


def native_mapper_receiver():
    model = native_model(full_geometry=True).bfloat16()
    # Match from_pretrained's explicit FP32 exceptions, including router inputs.
    for name, param in model.named_parameters():
        if any(part in name for part in model._keep_in_fp32_modules_strict):
            param.data = param.data.float()
    return NativeAnswerReceiver(model)


def test_full_vocabulary_kl_chunking_and_teacher_detachment():
    generator = torch.Generator().manual_seed(3)
    student = torch.randn(7, 19, generator=generator, requires_grad=True)
    teacher = torch.randn(7, 19, generator=generator, requires_grad=True)
    first = forward_kl(student, teacher, row_chunk=2)
    expected = torch.nn.functional.kl_div(student.log_softmax(-1), teacher.detach().softmax(-1), reduction="batchmean")
    torch.testing.assert_close(first, expected)
    first.backward()
    assert student.grad is not None and teacher.grad is None
    with pytest.raises(ValueError, match="matching"):
        forward_kl(student[:0], teacher[:0])


@pytest.mark.parametrize("suffix", [[7], [7, 8, 9]])
def test_native_cache_reload_and_global_input_gradient(suffix):
    receiver = NativeAnswerReceiver(native_model())
    prefix = [1, 2, 3, 4, 5, 6]
    snapshot = receiver.capture(prefix)
    native = receiver.globals_from(snapshot, device="cpu")
    expected = receiver.logits(snapshot, suffix)
    actual = receiver.logits(snapshot, suffix, global_kv=native)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    updated = native.clone().requires_grad_(True)
    logits = receiver.logits(snapshot, suffix, global_kv=updated)
    logits.float().square().mean().backward()
    assert updated.grad is not None and torch.isfinite(updated.grad).all()
    assert (updated.grad.abs().sum(dim=(0, 1, 3, 4)) > 0).all()
    assert all(p.grad is None for p in receiver.model.parameters())
    # Every call restores fresh state; native continuation cannot mutate the saved prefix.
    torch.testing.assert_close(receiver.globals_from(snapshot, device="cpu"), native, rtol=0, atol=0)


def test_prepared_answer_rows_align_teacher_forcing():
    receiver = NativeAnswerReceiver(native_model())
    kwargs = dict(uid="held/1", original_prefix_ids=[1, 2, 3, 4, 5, 6], compact_prefix_ids=[1, 4, 6],
                  suffix_ids=[7, 8, 9, 10], answer_start=1, answer_ids=[9, 10, 11],
                  features=torch.zeros(3, 128), head=1)
    item = prepare_example(receiver, **kwargs)
    assert item["teacher_logits"].shape == (3, 32)
    assert item["prefix_snapshot"]["prefix_length"] == 3
    with pytest.raises(ValueError, match="teacher-force"):
        prepare_example(receiver, **(kwargs | {"answer_ids": [8, 10, 11]}))


def test_chunked_native_prefill_parity_and_answer_head_selection():
    receiver = NativeAnswerReceiver(native_model(), prefill_chunk_size=2)
    prefix, suffix = [1, 2, 3, 4, 5, 6], [7, 8, 9]
    result = receiver.parity_canary(prefix, suffix, atol=1e-5, rtol=1e-5)
    assert result["argmax_agreement"] == 1
    snapshot = receiver.capture(prefix)
    full = receiver.logits(snapshot, suffix)
    selected = receiver.logits(snapshot, suffix, logits_to_keep=2)
    torch.testing.assert_close(selected, full[-2:])
    answer = receiver.generate(snapshot, suffix, max_new_tokens=3)
    assert len(answer) == 3 and answer[0] == int(full[-1].argmax())
    assert receiver.generate(snapshot, suffix, max_new_tokens=3, eos_token_ids=[answer[0]]) == answer[:1]


def test_packed_receiver_loader_wrapper_and_chunked_canary(tmp_path):
    from kvt_vllm.inkling_full_answer_receiver import load_receiver
    from tests.inkling.test_checkpoint_convert import backend
    from tests.inkling.test_full_answer_packed import packed_source

    backend()
    source = packed_source(tmp_path / "packed")
    receiver = load_receiver(source, devices=("cpu",), expert_storage="device", prefill_chunk_size=2)
    assert receiver.prefill_chunk_size == 2
    result = receiver.parity_canary([1, 3, 4, 5, 6, 7], [8, 9])
    assert result["tokens"] == 8 and result["max_absolute_error"] < 0.05


def test_all_16_mapper_pairs_receive_real_receiver_kl_gradients():
    from kvt_vllm.inkling_full_answer_mapper import FullAnswerMapper
    from scripts.inkling_full_answer_train import gradient_check

    receiver = native_mapper_receiver()
    weights = {"projection": torch.zeros(6656, 64, dtype=torch.bfloat16),
               "key": torch.zeros(64, 385, 128), "value": torch.zeros(64, 385, 128)}
    mapper = FullAnswerMapper(weights)
    item = prepare_example(receiver, uid="fit/1", original_prefix_ids=[1, 2, 3, 4, 5, 6],
                           compact_prefix_ids=[1, 4, 6], suffix_ids=[7, 8, 9, 10], answer_start=1,
                           answer_ids=[9, 10, 11], features=torch.randn(3, 128), head=1)
    check = gradient_check(mapper, receiver, item)
    assert check["parameters"] == 131328
    assert all(x > 0 for row in check["gradient_norms"]["b"] for x in row)
    assert all(x == 0 for row in check["gradient_norms"]["a"] for x in row)


def test_training_resume_and_serving_export_with_real_receiver(tmp_path):
    import argparse
    import json

    from kvt_vllm.inkling_full_answer_mapper import FullAnswerMapper
    from kvt_vllm.inkling_transfer import atomic_write, file_digest
    from scripts.inkling_full_answer_train import FORMAT, run

    receiver = native_mapper_receiver()
    weights = {"projection": torch.zeros(6656, 64, dtype=torch.bfloat16),
               "key": torch.zeros(64, 385, 128), "value": torch.zeros(64, 385, 128)}
    parent = tmp_path / "parent"
    FullAnswerMapper(weights).export(parent, training={"test": True})
    rows = []
    for split, last in (("train", 6), ("validation", 12)):
        item = prepare_example(receiver, uid=split, original_prefix_ids=[1, 2, 3, 4, 5, last],
                               compact_prefix_ids=[1, 4, last], suffix_ids=[7, 8, 9], answer_start=1,
                               answer_ids=[9, 10], features=torch.randn(3, 128), head=1)
        path = tmp_path / f"{split}.pt"
        atomic_write(path, item, tensor=True)
        rows.append(dict(uid=split, split=split, file=path.name, sha256=file_digest(path)))
    manifest = tmp_path / "manifest.json"
    atomic_write(manifest, dict(format=FORMAT, parent_index_sha256=file_digest(parent / "index.json"), rows=rows))
    args = argparse.Namespace(manifest=manifest, parent=parent, output=tmp_path / "run", model="native-unit-test",
                              revision=None, device_map=None, adapter_device="cpu", steps=2, batch=1,
                              lr=0.003, warmup=0, eval_every=1, patience=4, seed=0, generation_tokens=2)
    run(args, receiver=receiver)
    complete = json.loads((args.output / "complete.json").read_text())
    state = torch.load(args.output / "state.pt", weights_only=True)
    assert complete["stopped_at"] == 2 and len(state["validation"]) == 3
    assert state["mapper"]["b"].abs().sum() > 0
    generated = json.loads((args.output / "quality-before.json").read_text())["rows"]["validation"]
    assert generated["answers"]["parent"] == generated["answers"]["current"]
    assert set(generated["answers"]) == {"native", "parent", "current"}
    after = json.loads((args.output / "quality-after.json").read_text())["rows"]["validation"]
    assert after["answers"]["native"] == generated["answers"]["native"]
    assert all("generation" not in check["rows"][0] for check in state["validation"])
    assert (args.output / "native-parity.json").exists()
    before = file_digest(args.output / "selected" / "index.json")
    run(args, receiver=receiver)
    assert file_digest(args.output / "selected" / "index.json") == before
    args.lr = 0.004
    with pytest.raises(ValueError, match="resume configuration"):
        run(args, receiver=receiver)
