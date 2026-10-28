"""Backend ``"fastest"``: a configs/vllm.toml server of the model that fits the role (mapped: a cache plugin;
source: a capturing plugin on TP 1, any TP for a replicated cache; natives: any), else hf; resolved at pair /
pipeline load from configs alone, key-neutral, ambiguous servers refused; plans list every generate-eval backend and
the hf ones "fastest" would move."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from cfg_tree import FILES, write

from kvt.config import keys as K
from kvt.config import load as L
from kvt.config import schema as s

PAIR = "tiny-a__tiny-b"


def server(name: str, model: str, devices: str = "[0]") -> str:
    return (f'["{name}"]\nmodel = "{model}"\nport = 8100\ndevices = {devices}\ngpu_memory_utilization = 0.8\n'
            "max_model_len = 4096\ninflight = 8\nshm_gb = 1\nbuild_chunk = 4096\nattempts = 4\n")


def _pair(root: Path, **backends: str) -> s.PairConfig:
    text = FILES[f"pairs/{PAIR}.toml"]
    for k, v in backends.items():
        if k in ("mapped", "source"):
            text = text.replace('answers = "hf"', f'answers = "hf"\n{k} = "{v}"')
        elif k == "natives":
            text = text.replace('"tiny-a" = "hf"', f'"tiny-a" = "{v}"')
        else:
            text = text.replace(f'{k} = "hf"', f'{k} = "{v}"')
    write(root, f"pairs/{PAIR}.toml", text)
    return L.load_pair(PAIR, root=root, maps=["sup1k"])


def test_roles_fit_their_servers(cfg_root: Path) -> None:
    a, b = L.load_model("tiny-a", root=cfg_root), L.load_model("tiny-b", root=cfg_root)
    srv = {"b": s.VllmServer(name="b", model="tiny-b", port=1, devices=(0, 1), gpu_memory_utilization=0.5,
                             max_model_len=8, inflight=1, shm_gb=1, build_chunk=8, attempts=1)}
    srv["a"] = replace(srv["b"], name="a", model="tiny-a", devices=(0,))
    assert L.fastest_backend("mapped", b, srv)[0] == "vllm:b"
    assert L.fastest_backend("native", b, srv)[0] == "vllm:b"
    assert L.fastest_backend("source", a, srv)[0] == "vllm:a"
    assert L.fastest_backend("source", b, srv) == ("hf", "no TP 1 vLLM server of tiny-b (source capture needs TP 1)")
    assert L.fastest_backend("mapped", a, {}) == ("hf", "no vLLM server of tiny-a in configs/vllm.toml")
    delta = replace(b, adapter="qwen3_5")
    assert L.fastest_backend("mapped", delta, srv) == ("hf", "no kvt_vllm.arch plugin writes adapter kind 'qwen3_5'")
    assert L.fastest_backend("native", delta, srv)[0] == "vllm:b"      # natives need no plugin
    with pytest.raises(s.ConfigError, match="ambiguous"):
        L.fastest_backend("mapped", b, {**srv, "b2": replace(srv["b"], name="b2")})
    with pytest.raises(s.ConfigError, match="answers take hf or openrouter"):
        L.fastest_backend("answers", b, srv)


def test_a_replicated_cache_captures_its_source_at_any_tp(cfg_root: Path) -> None:
    """DeepSeek-V4 (``dsv4``: every TP rank holds every row) captures on a TP 4 server; other plugins need TP 1."""
    b = L.load_model("tiny-b", root=cfg_root)
    v4 = replace(b, name="v4", adapter="dsv4")
    srv = {"v4": s.VllmServer(name="v4", model="v4", port=1, devices=(0, 1, 2, 3), gpu_memory_utilization=0.5,
                              max_model_len=8, inflight=1, shm_gb=1, build_chunk=8, attempts=1)}
    assert L.fastest_backend("source", v4, srv)[0] == "vllm:v4"
    tp4 = {"b": replace(srv["v4"], name="b", model="tiny-b")}
    assert L.fastest_backend("source", b, tp4)[0] == "hf"


def test_pair_fastest_resolves_at_load_and_is_key_neutral(cfg_root: Path) -> None:
    hf = _pair(cfg_root)
    p = _pair(cfg_root, mapped="fastest", source="fastest", natives="fastest")
    assert (p.backends.mapped, p.backends.source, p.backends.natives["tiny-a"]) == ("hf", "hf", "hf")   # no servers
    write(cfg_root, "vllm.toml", server("tb", "tiny-b", "[0, 1]") + server("ta", "tiny-a").replace("8100", "8101"))
    p = _pair(cfg_root, mapped="fastest", source="fastest", natives="fastest")
    assert (p.backends.mapped, p.backends.source, p.backends.natives["tiny-a"]) == ("vllm:tb", "vllm:ta", "vllm:ta")
    assert K.plain(p.backends.natives) != K.plain(hf.backends.natives)    # the spelling differs ...
    assert s.BackendId.parse(p.backends.natives["tiny-a"], {}, L.load_vllm_servers(root=cfg_root)).identity() \
        == s.BackendId(kind="hf").identity()                              # ... the keyed identity does not
    with pytest.raises(s.ConfigError, match="answers take hf or openrouter"):
        _pair(cfg_root, answers="fastest")
    write(cfg_root, "vllm.toml", server("tb", "tiny-b") + server("tb2", "tiny-b").replace("8100", "8102"))
    with pytest.raises(s.ConfigError, match="ambiguous: vLLM servers \\['tb', 'tb2'\\]"):
        _pair(cfg_root, mapped="fastest")


def test_job_fastest_resolves_in_the_pipeline(cfg_root: Path) -> None:
    write(cfg_root, "vllm.toml", server("tb", "tiny-b") + server("ta", "tiny-a").replace("8100", "8101"))
    text = FILES["pipelines/pod.toml"].replace('arms = ["native:source"',
                                               'mapped = "fastest"\nsource_backend = "fastest"\n'
                                               'arms = ["native:source"')
    write(cfg_root, "pipelines/pod.toml", text)
    job = L.load_pipeline(cfg_root / "pipelines/pod.toml").jobs[0]
    assert (job.mapped, job.source_backend) == ("vllm:tb", "vllm:ta")
