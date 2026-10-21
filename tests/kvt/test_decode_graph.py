from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from kvt.decode_graph import (
    DEFAULT_BUCKET_CAPACITIES,
    DecodeGraphInvariantError,
    DecodeGraphManager,
    seed_static_cache,
    select_capacity,
    static_cache_pointers,
)
from kvt.serve import ChatRequest, ClientDisconnected, KVTChatRuntime, PreparedChat


class FakeTensor:
    _next_pointer = 10_000

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        values: list[int | float] | None = None,
        dtype: str = "float32",
        device: str = "cpu",
        pointer: int | None = None,
        storage: list[int | float] | None = None,
        payload: list[Any] | None = None,
        argmax_value: int = 0,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = device
        if pointer is None:
            pointer = FakeTensor._next_pointer
            FakeTensor._next_pointer += 64
        self._pointer = pointer
        self._storage = list(values or []) if storage is None else storage
        self.payload = list(payload or [])
        self.argmax_value = argmax_value

    def data_ptr(self) -> int:
        return self._pointer

    def item(self) -> int | float:
        if not self._storage:
            raise ValueError("empty fake tensor")
        return self._storage[0]

    def fill_(self, value: int | float) -> FakeTensor:
        if self._storage:
            self._storage[:] = [value for _ in self._storage]
        else:
            self._storage.append(value)
        self.argmax_value = int(value)
        return self

    def unsqueeze(self, dim: int) -> FakeTensor:
        normalized = dim if dim >= 0 else len(self.shape) + dim + 1
        shape = list(self.shape)
        shape.insert(normalized, 1)
        return FakeTensor(
            tuple(shape),
            dtype=self.dtype,
            device=self.device,
            pointer=self._pointer,
            storage=self._storage,
            payload=self.payload,
            argmax_value=self.argmax_value,
        )

    def copy_(self, other: FakeTensor) -> FakeTensor:
        self._storage[:] = other._storage
        self.payload = list(other.payload)
        self.argmax_value = other.argmax_value
        return self

    def __getitem__(self, key: Any) -> FakeTensor:
        if len(self.shape) == 3:
            shape = (self.shape[0], self.shape[-1])
        else:
            shape = self.shape
        return FakeTensor(
            shape,
            dtype=self.dtype,
            device=self.device,
            pointer=self._pointer,
            storage=self._storage,
            payload=self.payload,
            argmax_value=self.argmax_value,
        )


class FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


class FakeTorch:
    long = "long"
    cuda = FakeCuda()

    @staticmethod
    def inference_mode() -> Any:
        from contextlib import nullcontext

        return nullcontext()

    @staticmethod
    def tensor(data: Any, *, dtype: str | None = None, device: Any = None) -> FakeTensor:
        if isinstance(data, list) and data and isinstance(data[0], list):
            values = [value for row in data for value in row]
            shape = (len(data), len(data[0]))
        elif isinstance(data, list):
            values = list(data)
            shape = (len(data),)
        else:
            values = [data]
            shape = ()
        return FakeTensor(shape, values=values, dtype=dtype or "float32", device=str(device or "cpu"))

    @staticmethod
    def arange(length: int, *, dtype: str, device: Any) -> FakeTensor:
        return FakeTensor((length,), values=list(range(length)), dtype=dtype, device=str(device))

    @staticmethod
    def zeros(shape: tuple[int, ...], *, dtype: str, device: Any) -> FakeTensor:
        count = 1
        for size in shape:
            count *= size
        return FakeTensor(shape, values=[0] * count, dtype=dtype, device=str(device))

    @staticmethod
    def full(shape: tuple[int, ...], value: int, *, dtype: str, device: Any) -> FakeTensor:
        count = 1
        for size in shape:
            count *= size
        return FakeTensor(shape, values=[value] * count, dtype=dtype, device=str(device))

    @staticmethod
    def empty(shape: tuple[int, ...], *, dtype: str, device: Any) -> FakeTensor:
        return FakeTensor(shape, values=[0], dtype=dtype, device=str(device))

    @staticmethod
    def empty_like(tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(tensor.shape, values=[0], dtype=tensor.dtype, device=tensor.device)

    @staticmethod
    def argmax(tensor: FakeTensor, *, dim: int) -> FakeTensor:
        return FakeTensor((1,), values=[tensor.argmax_value], dtype="long", device=tensor.device)


FAKE_TORCH = FakeTorch()


class FakeCacheStorage:
    _next_pointer = 100_000

    def __init__(self, shape: tuple[int, ...], dtype: str, device: str) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.slots: dict[int, Any] = {}
        self._pointer = FakeCacheStorage._next_pointer
        FakeCacheStorage._next_pointer += 64

    def data_ptr(self) -> int:
        return self._pointer


class FakeStaticLayer:
    def __init__(self, max_cache_len: int) -> None:
        self.max_cache_len = max_cache_len
        self.is_initialized = False
        self.keys: FakeCacheStorage | None = None
        self.values: FakeCacheStorage | None = None


class FakeStaticCache:
    def __init__(self, *, config: Any, max_cache_len: int) -> None:
        self.layers = [FakeStaticLayer(max_cache_len) for _ in range(config.num_hidden_layers)]

    def update(
        self,
        keys: FakeTensor,
        values: FakeTensor,
        layer_index: int,
        cache_kwargs: dict[str, FakeTensor],
    ) -> tuple[FakeCacheStorage, FakeCacheStorage]:
        layer = self.layers[layer_index]
        if not layer.is_initialized:
            shape = (keys.shape[0], keys.shape[1], layer.max_cache_len, keys.shape[-1])
            layer.keys = FakeCacheStorage(shape, keys.dtype, keys.device)
            layer.values = FakeCacheStorage(shape, values.dtype, values.device)
            layer.is_initialized = True
        positions = [int(position) for position in cache_kwargs["cache_position"]._storage]
        key_payload = keys.payload or list(range(keys.shape[-2]))
        value_payload = values.payload or list(range(values.shape[-2]))
        for offset, position in enumerate(positions):
            layer.keys.slots[position] = key_payload[min(offset, len(key_payload) - 1)]
            layer.values.slots[position] = value_payload[min(offset, len(value_payload) - 1)]
        return layer.keys, layer.values

    def reset(self) -> None:
        for layer in self.layers:
            if layer.is_initialized:
                layer.keys.slots.clear()
                layer.values.slots.clear()


class FakeGraph:
    def __init__(self, forward: Callable[[], Any]) -> None:
        self.forward = forward


class FakeCudaGraphOps:
    def __init__(
        self,
        *,
        supported: bool = True,
        fail_capture: bool = False,
        replay_selected_override: int | None = None,
    ) -> None:
        self.is_supported = supported
        self.fail_capture = fail_capture
        self.replay_selected_override = replay_selected_override
        self.warmup_calls = 0
        self.capture_calls = 0
        self.replay_calls = 0
        self.synchronize_calls = 0

    def supported(self, device: Any) -> bool:
        return self.is_supported

    def synchronize(self, device: Any) -> None:
        self.synchronize_calls += 1

    def warmup(self, forward: Callable[[], Any], *, device: Any, iterations: int) -> Any:
        output = None
        for _ in range(iterations):
            output = forward()
            self.warmup_calls += 1
        return output

    def capture(self, forward: Callable[[], Any], *, device: Any) -> tuple[FakeGraph, Any]:
        self.capture_calls += 1
        if self.fail_capture:
            raise RuntimeError("synthetic capture failure")
        return FakeGraph(forward), forward()

    def replay(self, graph: FakeGraph) -> None:
        self.replay_calls += 1
        graph.forward()
        if self.replay_selected_override is not None:
            runner = getattr(graph.forward, "__self__", None)
            runner.selected_token.fill_(self.replay_selected_override)


def config(*, layers: int = 2, kv_heads: int = 2, head_dim: int = 4) -> Any:
    cfg = SimpleNamespace(
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=kv_heads,
        hidden_size=4 * head_dim,
    )
    cfg.get_text_config = lambda decoder=True: cfg
    return cfg


def boundary(model_config: Any, prompt_tokens: int, *, offset: int = 0) -> tuple[tuple[Any, Any], ...]:
    pairs = []
    head_dim = model_config.hidden_size // model_config.num_attention_heads
    for layer_index in range(model_config.num_hidden_layers):
        key_payload = [offset + layer_index * 1_000 + position for position in range(prompt_tokens)]
        value_payload = [value + 500 for value in key_payload]
        shape = (1, model_config.num_key_value_heads, prompt_tokens, head_dim)
        pairs.append(
            (
                FakeTensor(shape, device="cpu", payload=key_payload),
                FakeTensor(shape, device="cpu", payload=value_payload),
            )
        )
    return tuple(pairs)


class TinyDecodeModel:
    def __init__(self, model_config: Any, *, vocab_size: int = 11) -> None:
        self.config = model_config
        self.vocab_size = vocab_size
        self.positions: list[int] = []

    def __call__(
        self,
        *,
        input_ids: FakeTensor,
        past_key_values: FakeStaticCache,
        cache_position: FakeTensor,
        position_ids: FakeTensor,
        use_cache: bool,
        logits_to_keep: int,
    ) -> Any:
        assert use_cache is True
        assert logits_to_keep == 1
        assert position_ids.data_ptr() == cache_position.data_ptr()
        token = int(input_ids.item())
        position = int(cache_position.item())
        self.positions.append(position)
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        shape = (1, self.config.num_key_value_heads, 1, head_dim)
        for layer_index in range(self.config.num_hidden_layers):
            past_key_values.update(
                FakeTensor(shape, payload=[token + position + layer_index]),
                FakeTensor(shape, payload=[token + position + 100 + layer_index]),
                layer_index,
                {"cache_position": cache_position},
            )
        selected = (token + position + 1) % self.vocab_size
        logits = FakeTensor((1, 1, self.vocab_size), argmax_value=selected)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def cache_factory(*, config: Any, max_cache_len: int) -> FakeStaticCache:
    return FakeStaticCache(config=config, max_cache_len=max_cache_len)


def manager(model_config: Any, **kwargs: Any) -> DecodeGraphManager:
    return DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        capacities=(8, 16),
        ops=FakeCudaGraphOps(),
        static_cache_factory=cache_factory,
        **kwargs,
    )


def test_default_buckets_are_lazy_measured_safe_capacities() -> None:
    assert DEFAULT_BUCKET_CAPACITIES == (256, 512, 1024, 2048, 4096)
    assert select_capacity(127, 1) == 256
    assert select_capacity(128, 128) == 256
    assert select_capacity(129, 128) == 512
    assert select_capacity(3_969, 128) is None
    assert select_capacity(13_350, 128) is None


def test_seed_static_cache_preserves_exact_positions_capacity_and_pointers() -> None:
    model_config = config()
    mapped = boundary(model_config, 3)
    cache = seed_static_cache(
        boundary_cache=mapped,
        config=model_config,
        capacity=8,
        torch=FAKE_TORCH,
        static_cache_factory=cache_factory,
    )
    pointers = static_cache_pointers(cache)
    assert cache.layers[0].keys.shape == (1, 2, 8, 4)
    assert cache.layers[0].keys.slots == {0: 0, 1: 1, 2: 2}
    assert cache.layers[0].values.slots == {0: 500, 1: 501, 2: 502}

    replacement = boundary(model_config, 4, offset=10_000)
    reused = seed_static_cache(
        boundary_cache=replacement,
        config=model_config,
        capacity=8,
        torch=FAKE_TORCH,
        static_cache=cache,
    )
    assert reused is cache
    assert static_cache_pointers(cache) == pointers
    assert cache.layers[0].keys.slots == {0: 10_000, 1: 10_001, 2: 10_002, 3: 10_003}
    assert 4 not in cache.layers[0].keys.slots


def test_seed_static_cache_rejects_source_geometry_leakage() -> None:
    with pytest.raises(ValueError, match="expected target geometry 2"):
        seed_static_cache(
            boundary_cache=boundary(config(kv_heads=1), 3),
            config=config(kv_heads=2),
            capacity=8,
            torch=FAKE_TORCH,
            static_cache_factory=cache_factory,
        )


def test_fake_cuda_runner_reuses_one_capture_with_stable_buffers_and_positions() -> None:
    model_config = config()
    ops = FakeCudaGraphOps()
    graph_manager = DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        enabled=True,
        capacities=(8, 16),
        ops=ops,
        static_cache_factory=cache_factory,
    )

    first = graph_manager.begin_request(boundary(model_config, 3), prompt_tokens=3, max_tokens=3)
    assert first is not None
    runner = graph_manager.runners[8]
    addresses = runner._snapshot_addresses()
    assert runner.capture_count == 1
    assert ops.capture_calls == 1
    assert runner.cache.layers[0].keys.slots == {0: 0, 1: 1, 2: 2}

    selected = first.replay(token=5, position=3)
    assert selected.item() == 9
    assert runner.cache.layers[0].keys.slots[3] == 8
    assert runner._snapshot_addresses() == addresses

    second_boundary = boundary(model_config, 4, offset=20_000)
    second = graph_manager.begin_request(second_boundary, prompt_tokens=4, max_tokens=3)
    assert second is not None
    assert second.runner is runner
    assert runner.capture_count == 1
    assert ops.capture_calls == 1
    assert runner.cache.layers[0].keys.slots == {
        0: 20_000,
        1: 20_001,
        2: 20_002,
        3: 20_003,
    }
    assert second.replay(token=2, position=4).item() == 7
    assert runner.replay_count == 2
    assert runner._snapshot_addresses() == addresses


def test_manager_eager_fallbacks_are_pre_request_and_do_not_allocate() -> None:
    model_config = config()
    mapped = boundary(model_config, 3)

    disabled = manager(model_config, enabled=False)
    assert disabled.begin_request(mapped, prompt_tokens=3, max_tokens=2) is None
    assert disabled.health()["fallback_counts"] == {"disabled": 1}
    assert disabled.runners == {}

    unsupported = DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        enabled=True,
        capacities=(8,),
        ops=FakeCudaGraphOps(supported=False),
        static_cache_factory=cache_factory,
    )
    assert unsupported.begin_request(mapped, prompt_tokens=3, max_tokens=2) is None
    assert unsupported.health()["fallback_counts"] == {"unsupported_device": 1}
    assert unsupported.runners == {}

    profiling = manager(model_config, enabled=True)
    assert profiling.begin_request(mapped, prompt_tokens=3, max_tokens=2, profiling=True) is None
    assert profiling.health()["fallback_counts"] == {"instrumentation": 1}
    assert profiling.runners == {}

    overflow = DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        enabled=True,
        capacities=(8,),
        ops=FakeCudaGraphOps(),
        static_cache_factory=cache_factory,
    )
    assert overflow.begin_request(mapped, prompt_tokens=7, max_tokens=2) is None
    assert overflow.health()["fallback_counts"] == {"bucket_overflow": 1}
    assert overflow.runners == {}


def test_one_token_request_does_not_construct_or_prepare_a_runner() -> None:
    model_config = config()
    runner_calls = 0

    def forbidden_runner(**kwargs: Any) -> Any:
        nonlocal runner_calls
        runner_calls += 1
        raise AssertionError("runner must not be constructed without a decode forward")

    graph_manager = DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        enabled=True,
        capacities=(8,),
        ops=FakeCudaGraphOps(),
        static_cache_factory=cache_factory,
        runner_factory=forbidden_runner,
    )
    assert graph_manager.begin_request(
        boundary(model_config, 3), prompt_tokens=3, max_tokens=1
    ) is None
    assert runner_calls == 0
    assert graph_manager.health()["fallback_counts"] == {"no_decode_step": 1}


def test_capture_failure_disables_bucket_before_decode_and_does_not_retry() -> None:
    model_config = config()
    ops = FakeCudaGraphOps(fail_capture=True)
    graph_manager = DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        enabled=True,
        capacities=(8,),
        ops=ops,
        static_cache_factory=cache_factory,
    )
    mapped = boundary(model_config, 3)
    assert graph_manager.begin_request(mapped, prompt_tokens=3, max_tokens=2) is None
    health = graph_manager.health()
    assert health["capture_failures"] == 1
    assert health["fallback_counts"] == {"capture_or_prepare_failure": 1}
    assert "synthetic capture failure" in health["failed_buckets"][8]
    assert graph_manager.runners == {}

    assert graph_manager.begin_request(mapped, prompt_tokens=3, max_tokens=2) is None
    assert ops.capture_calls == 1
    assert graph_manager.health()["fallback_counts"]["bucket_disabled"] == 1


def test_validation_replay_mismatch_disables_bucket_before_first_real_forward() -> None:
    model_config = config()
    graph_manager = DecodeGraphManager(
        model=TinyDecodeModel(model_config),
        torch=FAKE_TORCH,
        device="cpu",
        enabled=True,
        capacities=(8,),
        ops=FakeCudaGraphOps(replay_selected_override=10),
        static_cache_factory=cache_factory,
    )
    assert graph_manager.begin_request(
        boundary(model_config, 3), prompt_tokens=3, max_tokens=2
    ) is None
    health = graph_manager.health()
    assert health["capture_failures"] == 1
    assert "validation selected token 10, expected 4" in health["failed_buckets"][8]
    assert graph_manager.runners == {}


def test_session_rejects_non_absolute_position_and_disables_runner() -> None:
    model_config = config()
    graph_manager = manager(model_config, enabled=True)
    session = graph_manager.begin_request(boundary(model_config, 3), prompt_tokens=3, max_tokens=3)
    assert session is not None
    with pytest.raises(DecodeGraphInvariantError, match="expected absolute position 3"):
        session.replay(token=1, position=4)
    assert 8 in graph_manager.failed_buckets
    assert 8 not in graph_manager.runners
    assert graph_manager.runtime_failures == 1


def test_real_transformers_static_cache_and_tiny_qwen_differential_in_subprocess() -> None:
    root = Path(__file__).resolve().parents[2]
    pinned = root / "research" / "kv-transfer" / ".venv" / "bin" / "python"
    interpreter = pinned if pinned.is_file() else Path(sys.executable)
    script = r'''
import sys
try:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
except Exception as exc:
    print(f"SKIP_IMPORT: {type(exc).__name__}: {exc}")
    raise SystemExit(77)
from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
from kvt.decode_graph import seed_static_cache, static_cache_pointers

torch.manual_seed(7)
config = Qwen3Config(
    vocab_size=32,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=64,
)
model = Qwen3ForCausalLM(config).eval()

def clone(cache):
    return tuple((key.clone(), value.clone()) for key, value in to_legacy_cache(cache))

def trace(initial_logits, legacy, prompt_len, budget, static):
    cache = seed_static_cache(
        boundary_cache=clone(legacy), config=config, capacity=prompt_len + budget + 2, torch=torch
    ) if static else create_dynamic_cache(clone(legacy))
    pointers = static_cache_pointers(cache) if static else None
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    with torch.inference_mode():
        for step in range(budget - 1):
            position = torch.tensor([prompt_len + step], dtype=torch.long)
            output = model(
                input_ids=torch.tensor([[token]], dtype=torch.long),
                past_key_values=cache,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            tokens.append(token)
    if static:
        assert static_cache_pointers(cache) == pointers
    return tokens

for prompt_len in (2, 5):
    prompt = torch.arange(1, prompt_len + 1, dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
        boundary = model(input_ids=prompt, use_cache=True)
    legacy = clone(boundary.past_key_values)
    seeded = seed_static_cache(
        boundary_cache=legacy, config=config, capacity=prompt_len + 5, torch=torch
    )
    before = static_cache_pointers(seeded)
    for layer_index, layer in enumerate(seeded.layers):
        assert torch.equal(layer.keys[:, :, :prompt_len, :], legacy[layer_index][0])
        assert torch.equal(layer.values[:, :, :prompt_len, :], legacy[layer_index][1])
    seeded = seed_static_cache(
        boundary_cache=legacy, config=config, capacity=prompt_len + 5, torch=torch, static_cache=seeded
    )
    assert static_cache_pointers(seeded) == before
    for budget in (1, 3):
        dynamic_tokens = trace(boundary.logits[:, -1, :], legacy, prompt_len, budget, False)
        static_tokens = trace(boundary.logits[:, -1, :], legacy, prompt_len, budget, True)
        assert static_tokens == dynamic_tokens, (prompt_len, budget, dynamic_tokens, static_tokens)
print("REAL_STATIC_CACHE_OK")
'''
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONPATH"] = str(root)
    completed = subprocess.run(
        [str(interpreter), "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode == 77:
        pytest.skip(completed.stdout.strip())
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "REAL_STATIC_CACHE_OK" in completed.stdout


class ServiceTokenizer:
    pieces = {2: "A", 3: "B", 9: ""}

    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return "".join(self.pieces[token] for token in ids)


class DeviceOnlyModel:
    def __init__(self) -> None:
        self.parameter = SimpleNamespace(device="cpu")

    def parameters(self) -> Any:
        yield self.parameter

    def __call__(self, **kwargs: Any) -> Any:
        raise AssertionError("captured graph service path must not call eager target forward")


class EagerTargetModel(DeviceOnlyModel):
    def __init__(self, selected_tokens: list[int]) -> None:
        super().__init__()
        self.selected_tokens = list(selected_tokens)
        self.calls: list[tuple[int, int]] = []

    def __call__(
        self,
        *,
        input_ids: FakeTensor,
        past_key_values: Any,
        cache_position: FakeTensor,
        position_ids: FakeTensor,
        use_cache: bool,
        logits_to_keep: int,
    ) -> Any:
        assert position_ids.data_ptr() == cache_position.data_ptr()
        self.calls.append((int(input_ids.item()), int(cache_position.item())))
        return SimpleNamespace(
            logits=FakeTensor((1, 1, 10), argmax_value=self.selected_tokens.pop(0)),
            past_key_values=past_key_values,
        )


class FakeServiceGraphSession:
    def __init__(self, selected_tokens: list[int]) -> None:
        self.preparation = SimpleNamespace(
            allocation_ms=1.0,
            warmup_ms=2.0,
            capture_ms=3.0,
            validation_ms=0.5,
        )
        self.selected_tokens = list(selected_tokens)
        self.replays: list[tuple[int, int]] = []
        self.synchronize_calls = 0

    def replay(self, token: int, position: int) -> FakeTensor:
        self.replays.append((token, position))
        return FakeTensor((1,), values=[self.selected_tokens.pop(0)], dtype="long")

    def synchronize(self) -> None:
        self.synchronize_calls += 1


class FakeServiceGraphManager:
    enabled = True

    def __init__(
        self,
        session: FakeServiceGraphSession,
        on_begin: Callable[[], Any] | None = None,
    ) -> None:
        self.session = session
        self.on_begin = on_begin
        self.begin_calls = 0

    def begin_request(
        self,
        boundary_cache: object,
        *,
        prompt_tokens: int,
        max_tokens: int,
        profiling: bool,
    ) -> FakeServiceGraphSession:
        self.begin_calls += 1
        if self.on_begin is not None:
            self.on_begin()
        return self.session


def service_runtime(
    session: FakeServiceGraphSession,
    *,
    on_begin: Callable[[], Any] | None = None,
) -> KVTChatRuntime:
    runtime = object.__new__(KVTChatRuntime)
    runtime.torch = FAKE_TORCH
    runtime.source = SimpleNamespace(model=DeviceOnlyModel())
    runtime.target = SimpleNamespace(model=DeviceOnlyModel(), tokenizer=ServiceTokenizer())
    runtime.artifact = object()
    runtime.source_rope = object()
    runtime.target_rope = object()
    runtime.stop_ids = {9}
    runtime.model_id = "test-model"
    runtime.lock = threading.Lock()
    runtime._stats_lock = threading.Lock()
    runtime._completed = 0
    runtime._cancelled = 0
    runtime._failed = 0
    runtime.decode_graphs = FakeServiceGraphManager(session, on_begin)
    return runtime


def patch_boundary(monkeypatch: Any, *, first_token: int = 2) -> None:
    import kvt.arm as arm

    monkeypatch.setattr(arm, "bridged_prefix_cache", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        arm,
        "run_on_prefix",
        lambda *args, **kwargs: SimpleNamespace(
            logits=FakeTensor((1, 10), argmax_value=first_token),
            cache=object(),
        ),
    )


def prepared_chat(max_tokens: int) -> PreparedChat:
    request = ChatRequest(
        model="test-model",
        messages=({"role": "user", "content": "x"},),
        max_tokens=max_tokens,
        stream=True,
        include_usage=False,
    )
    return PreparedChat(request=request, token_ids=(10, 11, 12), prepare_ms=0.1)


def test_service_graph_loop_preserves_stop_and_absolute_forward_positions(monkeypatch: Any) -> None:
    patch_boundary(monkeypatch)
    session = FakeServiceGraphSession([3, 9])
    deltas: list[str] = []
    begin_observations: list[tuple[str, ...]] = []
    runtime = service_runtime(
        session,
        on_begin=lambda: begin_observations.append(tuple(deltas)),
    )
    result = runtime.generate(prepared_chat(4), deltas.append, lambda: False)
    assert result.text == "AB"
    assert result.completion_tokens == 2
    assert result.finish_reason == "stop"
    assert deltas == ["A", "B"]
    assert begin_observations == [("A",)]
    assert runtime.decode_graphs.begin_calls == 1
    assert session.replays == [(2, 3), (3, 4)]
    assert session.synchronize_calls == 0
    assert runtime._completed == 1
    assert runtime._cancelled == 0
    assert runtime._failed == 0
    assert runtime.lock.locked() is False


def test_service_does_not_initialize_graph_for_one_token_or_immediate_stop(monkeypatch: Any) -> None:
    patch_boundary(monkeypatch)
    one_token_session = FakeServiceGraphSession([])
    one_token_runtime = service_runtime(one_token_session)
    result = one_token_runtime.generate(prepared_chat(1), lambda delta: None, lambda: False)
    assert result.completion_tokens == 1
    assert one_token_runtime.decode_graphs.begin_calls == 0

    patch_boundary(monkeypatch, first_token=9)
    stop_session = FakeServiceGraphSession([])
    stop_runtime = service_runtime(stop_session)
    result = stop_runtime.generate(prepared_chat(4), lambda delta: None, lambda: False)
    assert result.completion_tokens == 0
    assert result.finish_reason == "stop"
    assert stop_runtime.decode_graphs.begin_calls == 0


def test_default_off_service_preserves_eager_per_token_decode(monkeypatch: Any) -> None:
    patch_boundary(monkeypatch)
    import kvt.cache_adapter as cache_adapter

    dynamic = object()
    monkeypatch.setattr(cache_adapter, "create_dynamic_cache", lambda cache: dynamic)
    runtime = service_runtime(FakeServiceGraphSession([]))
    target_model = EagerTargetModel([3, 9])
    runtime.target = SimpleNamespace(model=target_model, tokenizer=ServiceTokenizer())
    runtime.decode_graphs = SimpleNamespace(enabled=False)
    deltas: list[str] = []

    result = runtime.generate(prepared_chat(4), deltas.append, lambda: False)

    assert result.text == "AB"
    assert result.completion_tokens == 2
    assert result.finish_reason == "stop"
    assert deltas == ["A", "B"]
    assert target_model.calls == [(2, 3), (3, 4)]
    assert runtime.lock.locked() is False


def test_service_graph_cancellation_after_replay_synchronizes_and_releases_lock(
    monkeypatch: Any,
) -> None:
    patch_boundary(monkeypatch)
    session = FakeServiceGraphSession([3])
    runtime = service_runtime(session)
    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 3

    with pytest.raises(ClientDisconnected):
        runtime.generate(prepared_chat(4), lambda delta: None, cancelled)
    assert session.replays == [(2, 3)]
    assert session.synchronize_calls == 1
    assert runtime._completed == 0
    assert runtime._cancelled == 1
    assert runtime._failed == 0
    assert runtime.lock.locked() is False
