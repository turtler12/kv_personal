"""Backend ``vllm:<server>``: parses from ``configs/vllm.toml``, serves under the hf key (native and mapped arm
fields, result keys and plan outputs identical to hf), mapped arms pick it per pair / job, choice evals stay on hf,
answer sets and mapped arms refuse the wrong backends."""

from __future__ import annotations

from pathlib import Path

import pytest
from cfg_tree import FILES, write

from kvt.config import keys as K
from kvt.config import load as L
from kvt.config import schema as s
from kvt.evals.arms import ArtifactRef, resolve_arms
from kvt.evals.base import ArmId

SERVER = """
["tiny-b-srv"]
model = "tiny-b"
port = 8100
devices = [0, 1]
gpu_memory_utilization = 0.8
max_model_len = 4096
inflight = 8
shm_gb = 1
build_chunk = 4096
attempts = 4
"""
PAIR = "tiny-a__tiny-b"


@pytest.fixture
def root(cfg_root: Path) -> Path:
    write(cfg_root, "vllm.toml", SERVER)
    return cfg_root


def test_parse_and_identity(root: Path) -> None:
    servers = L.load_vllm_servers(root=root)
    srv = servers["tiny-b-srv"]
    assert (srv.tp, srv.url, srv.build_chunk) == (2, "http://127.0.0.1:8100", 4096)
    b = s.BackendId.parse("vllm:tiny-b-srv", {}, servers)
    assert b.kind == "vllm" and b.server == srv and b.spec_str() == "vllm:tiny-b-srv"
    assert b.identity() == s.BackendId(kind="hf").identity() == {"kind": "hf"}
    assert K.canonical_json(b.identity()) == K.canonical_json(s.BackendId(kind="hf").identity())
    with pytest.raises(s.ConfigError, match="unknown backend 'vllm:nope'"):
        s.BackendId.parse("vllm:nope", {}, servers)
    with pytest.raises(s.ConfigError):
        s.BackendId(kind="vllm")
    assert L.load_vllm_servers(root=root / "missing") == {}
    assert set(L.load_vllm_servers()) >= {"glm5.3-b300"}       # the repo's servers
    assert L.load_vllm_servers()["glm5.3-b300"].model == "glm5.3"


def test_keys_identical_for_hf_and_vllm(root: Path) -> None:
    g = L.load_globals(root=root)
    models = {m: L.load_model(m, root=root) for m in ("tiny-a", "tiny-b")}
    spec = L.load_evals(root=root).evals["quality@on"]
    hf = s.BackendId(kind="hf")
    vl = s.BackendId.parse("vllm:tiny-b-srv", {}, L.load_vllm_servers(root=root))
    arms = [ArmId(kind="native", label="native:receiver", model="tiny-b", backend=hf),
            ArmId(kind="mapped", label="map:sup1k", model="tiny-b", backend=hf, source="tiny-a", pair=PAIR,
                  map_digest="50ee6faa75361234", map_dtype="bf16", map_run_key="r" * 16)]
    for arm in arms:
        other = ArmId(**{**arm.__dict__, "backend": vl})
        assert K.arm_fields(arm, models) == K.arm_fields(other, models)
        keys = [K.result_key(rules=g, spec=spec, bench_version="v1", items="eval", arm=K.arm_fields(a, models),
                             sampling=models["tiny-b"].sampling) for a in (arm, other)]
        assert keys[0] == keys[1] and other.path_segment() == arm.path_segment()
    with pytest.raises(ValueError):    # controls decode on hf only
        ArmId(kind="control", label="control:x", model="tiny-a", backend=vl, pair=PAIR, ckpt_digest="c" * 16,
              control_key="k" * 16)
    # a new key-neutral field at its default never reaches a hash
    assert "mapped" not in K.plain(L.load_pair(PAIR, root=root).backends)


def _pair_with(root: Path, **backends: str) -> s.PairConfig:
    text = FILES[f"pairs/{PAIR}.toml"]
    for k, v in backends.items():
        if k in ("mapped", "source"):
            text = text.replace('answers = "hf"', f'answers = "hf"\n{k} = "{v}"')
        else:
            text = text.replace(f'{k} = "hf"', f'{k} = "{v}"')
    write(root, f"pairs/{PAIR}.toml", text)
    return L.load_pair(PAIR, root=root, maps=["sup1k"])


def test_pair_backend_rules(root: Path) -> None:
    pair = _pair_with(root, mapped="vllm:tiny-b-srv")
    assert pair.backends.mapped == "vllm:tiny-b-srv"
    write(root, "vllm.toml", SERVER + SERVER.replace("tiny-b-srv", "tiny-a-srv").replace('"tiny-b"', '"tiny-a"'))
    with pytest.raises(s.ConfigError, match="stands for 'tiny-a', not 'tiny-b'"):
        _pair_with(root, mapped="vllm:tiny-a-srv")
    with pytest.raises(s.ConfigError, match="cannot serve mapped"):
        _pair_with(root, mapped="openrouter:tiny-b-pinned")


def test_answers_refuse_vllm(root: Path) -> None:
    with pytest.raises(s.ConfigError, match="cannot serve answers"):
        _pair_with(root, answers="vllm:tiny-b-srv")


def test_mapped_and_native_arms_pick_vllm_but_choice_stays_hf(root: Path) -> None:
    servers = L.load_vllm_servers(root=root)
    evals = L.load_evals(root=root)
    text = (root / f"pairs/{PAIR}.toml").read_text()
    write(root, f"pairs/{PAIR}.toml", text.replace("openrouter:tiny-b-pinned", "vllm:tiny-b-srv"))
    pair = L.load_pair(PAIR, root=root, maps=["sup1k"])
    job = s.JobConfig(pair=PAIR, maps=("sup1k",), evals=("quality@on",), think=("on",),
                      arms=("map:sup1k", "native:receiver", "native:source"), mapped="vllm:tiny-b-srv")
    maps = {"sup1k": ArtifactRef(key="k" * 16, digest="d" * 16)}
    eps = L.load_endpoints(root=root)
    gen = {a.label: a for a in resolve_arms(pair, job, evals.evals["quality@on"], maps=maps, controls={},
                                             endpoints=eps, evals=evals, servers=servers)}
    assert gen["map:sup1k"].backend.spec_str() == "vllm:tiny-b-srv"
    assert gen["native:receiver"].backend.kind == "vllm" and gen["native:source"].backend.kind == "hf"
    choice = next((e for e in evals.evals.values() if e.mode == "choice"), None)
    if choice is not None:
        job2 = s.JobConfig(pair=PAIR, maps=("sup1k",), evals=(choice.id,), think=(choice.think,),
                           arms=("map:sup1k",), mapped="vllm:tiny-b-srv")
        arms = resolve_arms(pair, job2, choice, maps=maps, controls={}, endpoints=eps, evals=evals, servers=servers)
        assert {a.backend.kind for a in arms} <= {"hf"}
    plain = s.JobConfig(pair=PAIR, maps=("sup1k",), evals=("quality@on",), think=("on",), arms=("map:sup1k",))
    assert "mapped" not in K.plain(plain)        # key-neutral at its default
    arms = resolve_arms(pair, plain, evals.evals["quality@on"], maps=maps, controls={}, endpoints=eps, evals=evals,
                        servers=servers)
    assert arms[0].backend.kind == "hf"


def test_source_backend_selects_a_source_server_under_the_same_keys(root: Path) -> None:
    write(root, "vllm.toml", SERVER + SERVER.replace("tiny-b-srv", "tiny-a-srv").replace('"tiny-b"', '"tiny-a"'))
    servers = L.load_vllm_servers(root=root)
    evals = L.load_evals(root=root)
    pair = _pair_with(root, source="vllm:tiny-a-srv")
    assert pair.backends.source == "vllm:tiny-a-srv"
    with pytest.raises(s.ConfigError, match="stands for 'tiny-b', not 'tiny-a'"):
        _pair_with(root, source="vllm:tiny-b-srv")
    with pytest.raises(s.ConfigError, match="cannot serve source"):
        _pair_with(root, source="openrouter:tiny-b-pinned")
    pair = _pair_with(root)
    assert "source" not in K.plain(pair.backends)              # key-neutral at its default
    maps = {"sup1k": ArtifactRef(key="k" * 16, digest="d" * 16)}
    eps = L.load_endpoints(root=root)
    models = {m: L.load_model(m, root=root) for m in ("tiny-a", "tiny-b")}
    job = s.JobConfig(pair=PAIR, maps=("sup1k",), evals=("quality@on",), think=("on",), arms=("map:sup1k",),
                      source_backend="vllm:tiny-a-srv")
    plain = s.JobConfig(pair=PAIR, maps=("sup1k",), evals=("quality@on",), think=("on",), arms=("map:sup1k",))
    assert "source_backend" not in K.plain(plain)
    spec = evals.evals["quality@on"]
    got, ref = (resolve_arms(pair, j, spec, maps=maps, controls={}, endpoints=eps, evals=evals, servers=servers)[0]
                for j in (job, plain))
    assert got.source_backend is not None and got.source_backend.spec_str() == "vllm:tiny-a-srv"
    assert ref.source_backend is None and K.arm_fields(got, models) == K.arm_fields(ref, models)
    with pytest.raises(ValueError):    # only mapped arms take a source backend
        ArmId(kind="native", label="native:receiver", model="tiny-b", backend=s.BackendId(kind="hf"),
              source_backend=got.source_backend)


def test_job_natives_override_the_pairs(root: Path) -> None:
    servers = L.load_vllm_servers(root=root)
    evals = L.load_evals(root=root)
    pair = L.load_pair(PAIR, root=root, maps=["sup1k"])
    job = s.JobConfig(pair=PAIR, maps=("sup1k",), evals=("quality@on",), think=("on",),
                      arms=("native:receiver", "native:source"), natives={"tiny-b": "vllm:tiny-b-srv"})
    eps = L.load_endpoints(root=root)
    got = {a.label: a for a in resolve_arms(pair, job, evals.evals["quality@on"], maps={}, controls={}, endpoints=eps,
                                             evals=evals, servers=servers)}
    assert got["native:receiver"].backend.spec_str() == "vllm:tiny-b-srv"
    assert got["native:source"].backend.spec_str() == pair.backends.natives["tiny-a"]
