import copy
from types import SimpleNamespace

import pytest
import torch
from test_vllm_map import worker

from kvt_vllm.inkling_layer_stitch import BoundaryBank, instrument_forward, merge_fixed_lower


def test_complete_bank_and_fused_inputs_round_trip_including_signed_zero():
    bank = BoundaryBank(6, 3, 5)
    originals = []
    for a, b in ((0, 2), (2, 5)):
        stack = torch.arange(4 * (b - a) * 4).reshape(4, b - a, 4).bfloat16()
        stack[0, 0, 0] = -0.0
        inputs = [stack[0].clone(), stack[1].clone()]
        bank.boundary("capture", torch.arange(a, b), stack, 2, inputs, 0, b - a, b - a)
        originals.append((stack, inputs))
    assert bank.finish()["streams"] == 3
    bank.visited = []
    for (a, b), (expected, inputs) in zip(((0, 2), (2, 5)), originals, strict=True):
        actual = torch.zeros_like(expected)
        blocks, replay = bank.boundary("replay", torch.arange(a, b), actual, 0, None, 0, b - a, b - a)
        assert blocks == 2
        assert torch.equal(actual[:3].view(torch.uint8), expected[:3].view(torch.uint8))
        assert all(torch.equal(x, y) for x, y in zip(inputs, replay, strict=True))
    bank.finish()


def test_boundary_rejects_sharding_repeated_positions_and_single_stream():
    bank = BoundaryBank(6, 3, 4)
    with pytest.raises(ValueError, match="unsharded"):
        bank.boundary("capture", torch.arange(4), torch.zeros(4, 2, 4), 2, None, 2, 4, 2)
    bank.boundary("capture", torch.arange(4), torch.zeros(4, 4, 4), 2, None, 0, 4, 4)
    bank.visited = []
    bank.chunks[0]["bank"] = bank.chunks[0]["bank"][-1:]
    with pytest.raises(ValueError, match="full-bank"):
        bank.boundary("replay", torch.arange(4), torch.zeros(4, 4, 4), 0, None, 0, 4, 4)


def test_native_loop_patch_skips_lower_only_in_replay():
    source = """
def forward(self, positions, inputs_embeds):
    begin, end, capacity = 0, len(positions), len(positions)
    stack = inputs_embeds.new_zeros(4, capacity, inputs_embeds.shape[-1])
    stack[0].copy_(inputs_embeds)
    num_blocks, inputs = 0, None
    for i, layer in enumerate(self.layers):
        self.calls.append(i)
        stack[num_blocks].add_(i+1)
        if i % 2 == 0:
            num_blocks += 1
            stack[num_blocks].copy_(stack[num_blocks-1])
    return stack[:num_blocks+1].sum(0)
"""
    forward = instrument_forward(source, {})
    state = BoundaryBank(2, 2, 3)
    obj = SimpleNamespace(layers=list(range(4)), calls=[], _stitch_mode="capture", _stitch_cut=2)
    obj._stitch_boundary = lambda *a: state.boundary(obj._stitch_mode, *a)
    expected = forward(obj, torch.arange(3), torch.ones(3, 4))
    assert obj.calls == [0, 1, 2, 3]
    state.visited = []
    obj._stitch_mode = "replay"
    obj.calls = []
    assert torch.equal(forward(obj, torch.arange(3), torch.ones(3, 4)), expected)
    assert obj.calls == [2, 3]
    obj._stitch_mode = "off"
    obj.calls = []
    assert torch.equal(forward(obj, torch.arange(3), torch.ones(3, 4)), expected)
    assert obj.calls == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="loop changed"):
        instrument_forward(source.replace("enumerate(self.layers)", "enumerate(self.other)"), {})


def test_lower_all_six_states_stay_fixed_and_upper_must_be_bitwise():
    native, tables = worker(0, 1)
    reference = native.export_request(tables, 12, request_id="native")
    replay = copy.deepcopy(reference)
    replay["request_id"] = "replay"
    for layer in replay["states"][:2]:
        for value in layer["groups"].values():
            value.fill_(float("nan"))
    merged, receipt = merge_fixed_lower(reference, replay, 2)
    assert merged["states"][:2] == reference["states"][:2]
    assert receipt["upper_state_tensors_bitwise_equal"] == 12
    replay["states"][2]["groups"]["conv_mlp"].add_(1)
    with pytest.raises(ValueError, match="upper state differs"):
        merge_fixed_lower(reference, replay, 2)


def test_real_upstream_small_full_bank_replay_and_full_depth_decode():
    """CPU architecture oracle; random tiny weights, not released-model quality."""
    import ast
    import importlib
    import inspect
    import textwrap
    import types

    try:
        module = importlib.import_module("transformers.models.inkling2.modeling_inkling2")
        config_module = importlib.import_module("transformers.models.inkling2.configuration_inkling2")
    except ImportError:
        pytest.skip("real upstream Inkling CPU runtime unavailable")
    cfg = config_module.Inkling2TextConfig(
        vocab_size=32,
        unpadded_vocab_size=32,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=8,
        sliding_window_size=4,
        d_rel=2,
        rel_extent=4,
        conv_kernel_size=3,
        n_layers_per_attn_res_block=1,
        moe_intermediate_size=16,
        n_routed_experts=2,
        num_experts_per_tok=1,
        eos_token_id=2,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(91)
    model = module.Inkling2TextModel(cfg).eval()
    saved = {}

    def capture(layer, args, kwargs):
        saved["hidden"], saved["blocks"] = args[0].clone(), args[1].clone()

    hook = model.layers[2].register_forward_pre_hook(capture, with_kwargs=True)
    ids = torch.arange(1, 10)[None]
    with torch.no_grad():
        native = model(ids, use_cache=True)
    hook.remove()
    original = model.forward
    function = inspect.unwrap(original)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    node = tree.body[0]
    node.decorator_list = []
    loops = [n for n in node.body if isinstance(n, ast.For) and ast.unparse(n.target) == "decoder_layer"]
    assert len(loops) == 1
    loop = loops[0]
    loop.target = ast.parse("stitch_i, decoder_layer = value").body[0].targets[0]
    loop.iter = ast.parse("enumerate(self.layers)", mode="eval").body
    loop.body[:0] = ast.parse("""
if stitch_i < 2:
    continue
if stitch_i == 2:
    hidden_states = self.oracle_hidden.clone()
    block_states = self.oracle_blocks.clone()
""").body
    ast.fix_missing_locations(tree)
    scope = dict(function.__globals__)
    exec(compile(tree, "<tiny-native-stitch-test>", "exec"), scope)
    model.oracle_hidden, model.oracle_blocks = saved["hidden"], saved["blocks"]
    model.forward = types.MethodType(scope["forward"], model)
    with torch.no_grad():
        replay = model(ids, use_cache=True)
    torch.testing.assert_close(replay.last_hidden_state, native.last_hidden_state, rtol=0, atol=0)
    # Upper native layers execute all original tokens; lower full-depth decoding
    # receives the exact held-fixed six-state native lower caches.
    replay.cache.layers[:2] = copy.deepcopy(native.cache.layers[:2])
    from scripts.inkling_state_bridge import export_state

    expected, actual = export_state(native.cache, cfg), export_state(replay.cache, cfg)

    def exact(left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                exact(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            for x, y in zip(left, right, strict=True):
                exact(x, y)
        else:
            assert left == right

    exact(expected["layers"], actual["layers"])
    model.forward = original
    with torch.no_grad():
        full = model(torch.tensor([[10, 11]]), cache=native.cache, use_cache=True).last_hidden_state
        stitched = model(torch.tensor([[10, 11]]), cache=replay.cache, use_cache=True).last_hidden_state
    torch.testing.assert_close(full, stitched, rtol=0, atol=0)


def test_sparse_teacher_captures_eight_streams_only_at_exact_anchors():
    from kvt_vllm.inkling_layer_stitch import SparseBoundaryBank

    bank = SparseBoundaryBank()
    stacked = torch.arange(8 * 32 * 4608, dtype=torch.float32).reshape(8, 32, 4608).bfloat16()
    inputs = [stacked[7].clone()]
    blocks, out = bank.boundary("capture", torch.arange(32), stacked, 6, inputs, 0, 32, 32)
    assert blocks == 6 and out is inputs
    assert bank.chunks[0]["positions"].tolist() == [0, 16]
    assert bank.chunks[0]["targets"].shape == (8, 2, 4608)
    assert torch.equal(bank.chunks[0]["targets"][:7], stacked[:7, ::16])
    assert torch.equal(bank.chunks[0]["targets"][7], inputs[0][::16])
    with pytest.raises(ValueError, match="incomplete"):
        bank.finish()
