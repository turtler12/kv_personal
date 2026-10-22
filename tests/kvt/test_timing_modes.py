import os

import pytest

from kvt import cli, timing


def test_timing_cli_exposes_opt_in_modes():
    args = cli.build_parser().parse_args([
        "timing", "--prefill", "A", "--decode", "B", "--benchmarks", "piqa",
        "--mapper-file", "mapper.safetensors", "--source-device", "cuda:0",
        "--target-device", "cuda:0", "--colocated", "--fused-map",
    ])
    assert args.colocated is True
    assert args.fused_map is True


def test_colocated_and_split_device_validation():
    with pytest.raises(ValueError, match="colocated timing requires"):
        timing.run_timing("A", "B", [], mapper_file="unused", colocated=True,
                          source_device="cuda:0", target_device="cuda:1")
    with pytest.raises(ValueError, match="split-GPU timing needs"):
        timing.run_timing("A", "B", [], mapper_file="unused",
                          source_device="cuda:0", target_device="cuda:0")


def test_fused_map_environment_is_temporary_even_on_error(monkeypatch):
    observed = []

    def offloaded(_name):
        observed.append(os.environ.get("KVT_MAP_FUSED"))
        return 1

    monkeypatch.setattr(timing, "gpu_budget_gb", offloaded)
    monkeypatch.setenv("KVT_MAP_FUSED", "original")
    with pytest.raises(ValueError, match="offload budget"):
        timing.run_timing("A", "B", [], mapper_file="unused", fused_map=True)
    assert observed == ["1"]
    assert os.environ["KVT_MAP_FUSED"] == "original"


def test_fused_map_environment_removes_previously_absent_value(monkeypatch):
    monkeypatch.delenv("KVT_MAP_FUSED", raising=False)
    monkeypatch.setattr(timing, "gpu_budget_gb", lambda _name: 1)
    with pytest.raises(ValueError, match="offload budget"):
        timing.run_timing("A", "B", [], mapper_file="unused", fused_map=True)
    assert "KVT_MAP_FUSED" not in os.environ


def test_unfused_mode_overrides_inherited_fused_environment_and_restores_it(monkeypatch):
    observed = []

    def offloaded(_name):
        observed.append(os.environ.get("KVT_MAP_FUSED"))
        return 1

    monkeypatch.setattr(timing, "gpu_budget_gb", offloaded)
    monkeypatch.setenv("KVT_MAP_FUSED", "1")
    with pytest.raises(ValueError, match="offload budget"):
        timing.run_timing("A", "B", [], mapper_file="unused", fused_map=False)
    assert observed == ["0"]
    assert os.environ["KVT_MAP_FUSED"] == "1"


def test_timing_cache_key_distinguishes_fused_map():
    phase = timing._Phases.__new__(timing._Phases)
    phase.dtype = "bfloat16"
    phase.gpu = "GPU"
    phase.protocol = timing._COLOCATED_PROTOCOL
    phase.devices = ("cuda:0",)
    phase.warmups = 10
    phase.repetitions = 30
    phase.map_env = dict(timing._MAP_ENV_DEFAULTS)
    phase.fused_map = False
    unfused_key, unfused_components = phase.key("item", "map", "pair")
    phase.fused_map = True
    fused_key, fused_components = phase.key("item", "map", "pair")
    assert unfused_components["fused_map"] is False
    assert fused_components["fused_map"] is True
    assert unfused_key != fused_key


def test_canonical_timing_uses_cache_only_source_paths():
    calls = []

    class Arm:
        @staticmethod
        def native_prefix_cache(model, prefix, **kwargs):
            calls.append(("prefill", model, prefix, kwargs))
            return "source-cache"

        @staticmethod
        def bridged_prefix_with_native_window(prefill, decode, artifact, tokens, **kwargs):
            calls.append(("e2e", prefill, decode, artifact, tokens, kwargs))
            return "mapped-cache"

    assert timing._source_prefix_cache(Arm, "A", "prefix") == "source-cache"
    assert timing._bridged_source_prefix(
        Arm, "A", "B", "map", "tokens", window=1024, source_rope="sr", target_rope="tr",
    ) == "mapped-cache"
    assert calls == [
        ("prefill", "A", "prefix", {"cache_only": True}),
        (
            "e2e", "A", "B", "map", "tokens",
            {
                "window": 1024,
                "bridge": "mapped",
                "source_rope": "sr",
                "target_rope": "tr",
                "cache_only_source": True,
            },
        ),
    ]


def test_timing_cache_key_records_cache_only_source_mode():
    phase = timing._Phases.__new__(timing._Phases)
    phase.dtype = "bfloat16"
    phase.gpu = "GPU"
    phase.protocol = timing._SPLIT_PROTOCOL
    phase.devices = ("cuda:0", "cuda:1")
    phase.warmups = 10
    phase.repetitions = 30
    phase.map_env = dict(timing._MAP_ENV_DEFAULTS)
    phase.fused_map = False
    _key, components = phase.key("item", "prefill_full", "qwen35-9B")
    assert components["source_prefill_mode"] == timing._SOURCE_PREFILL_MODE


def test_timing_cache_key_includes_effective_fused_chunk_size():
    phase = timing._Phases.__new__(timing._Phases)
    phase.dtype = "bfloat16"
    phase.gpu = "GPU"
    phase.protocol = timing._COLOCATED_PROTOCOL
    phase.devices = ("cuda:0",)
    phase.warmups = 10
    phase.repetitions = 30
    phase.fused_map = True
    phase.map_env = {**timing._MAP_ENV_DEFAULTS, "KVT_MAP_FUSED": "1", "KVT_MAP_FUSED_CHUNK_MB": "512"}
    first, _ = phase.key("item", "map", "pair")
    phase.map_env = {**phase.map_env, "KVT_MAP_FUSED_CHUNK_MB": "1024"}
    second, _ = phase.key("item", "map", "pair")
    assert first != second


def test_fused_map_environment_supports_positional_argument(monkeypatch):
    observed = []

    @timing._with_fused_map_environment
    def call(fused_map=False):
        observed.append(os.environ.get("KVT_MAP_FUSED"))

    monkeypatch.delenv("KVT_MAP_FUSED", raising=False)
    call(True)
    assert observed == ["1"]
    assert "KVT_MAP_FUSED" not in os.environ


def test_colocated_repetition_error_names_mode():
    with pytest.raises(ValueError, match="research colocated protocol"):
        timing.run_timing("A", "B", [], repetitions=29, colocated=True,
                          source_device="cuda:0", target_device="cuda:0")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"warmups": 101}, "warmups must be between"),
        ({"repetitions": 501}, "repetitions must be <="),
    ],
)
def test_timing_controls_are_bounded(kwargs, message):
    with pytest.raises(ValueError, match=message):
        timing.run_timing("A", "B", [], mapper_file="unused", **kwargs)


def test_cuda_aliases_are_treated_as_the_same_colocated_device(monkeypatch):
    monkeypatch.setattr(timing, "gpu_budget_gb", lambda _name: 1)
    with pytest.raises(ValueError, match="offload budget"):
        timing.run_timing("A", "B", [], mapper_file="unused", colocated=True,
                          source_device="cuda", target_device="cuda:0")


def test_colocated_pair_alternates_order_and_retains_raw_samples():
    class Store:
        values = {}

        def get(self, key):
            return self.values.get(key)

        def put(self, key, _components, value):
            self.values[key] = value

        def flush(self):
            pass

    phase = timing._Phases.__new__(timing._Phases)
    phase.dtype = "bfloat16"
    phase.gpu = "GPU"
    phase.protocol = timing._COLOCATED_PROTOCOL
    phase.devices = ("cuda:0",)
    phase.warmups = 0
    phase.repetitions = 2
    phase.fused_map = True
    phase.map_env = {**timing._MAP_ENV_DEFAULTS, "KVT_MAP_FUSED": "1"}
    phase.store = Store()
    phase.torch = type("Torch", (), {"OutOfMemoryError": RuntimeError})
    phase.sync = lambda: None
    order = []

    left, right = phase.run_pair(
        ("item", "native", "8B", lambda: order.append("native")),
        ("item", "e2e_full", "pair", lambda: order.append("mapped")),
    )

    assert order == ["native", "mapped", "mapped", "native"]
    assert len(left["samples_ms"]) == 2
    assert len(right["samples_ms"]) == 2
