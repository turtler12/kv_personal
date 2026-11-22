"""The GPU layout rule (``kvt.models.placement.pair_layout``): derived from per-GPU memory, never a GPU-specific count.
Pairs x pods (4 x H200 141 GB, 2 x B300 288 GB, 8 x B200 180 GB) give the expected, fitting layouts; the Mistral and
GLM pipelines plan on a 4 x H200 and a 2 x B300 description; ``ModelSpec.weight_gb`` matches a meta build of each
pinned config (when its config.json is cached). With ``SpeedConfig.tensor_parallel = "auto"`` the Mistral, GLM, Qwen
ladder and smoke pipelines plan their tensor-parallel layouts on 4x141 / 8x141 / 4x288 / 8x180 / 2x288 descriptions
(the receivers' HF config numbers given here), and ``"off"`` plans exactly the layer split. CPU only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvt.config.load import load_globals, load_model, load_models, pipeline_path
from kvt.models import placement as P
from kvt.pipeline.dag import load_context, plan, plan_lines

H200, B300, B200 = P.Gpus.parse("4x141"), P.Gpus.parse("2x288"), P.Gpus.parse("8x180")
PAIRS = {"qwen": ("qwen3-1.7b", "qwen3-8b"), "mistral": ("ministral-3b", "mistral-128b"),
         "glm": ("glm4.7-flash", "glm5.3")}
TOKENS = 32768                                  # globals evals.context_cap = the stage-1 doc length of every recipe
# (pair, pod, train) -> (GPUs, receiver ids, first_share), or None = does not fit (LayoutError)
WANT = {
    ("qwen", "H200", True): (1, (0,), 1.0), ("qwen", "B300", True): (1, (0,), 1.0),
    ("qwen", "B200", True): (1, (0,), 1.0), ("qwen", "H200", False): (1, (0,), 1.0),
    ("mistral", "H200", True): (3, (0, 1, 2), 0.54), ("mistral", "B300", True): (2, (0, 1), 0.69),
    ("mistral", "B200", True): (3, (0, 1, 2), 0.54), ("mistral", "H200", False): (3, (0, 1, 2), 0.64),
    ("mistral", "B300", False): (2, (0, 1), 0.76), ("mistral", "B200", False): (3, (0, 1, 2), 0.64),
    ("glm", "H200", True): None, ("glm", "B300", True): None,
    ("glm", "B200", True): (7, tuple(range(7)), 0.39), ("glm", "B200", False): (7, tuple(range(7)), 0.42),
}
PODS = {"H200": H200, "B300": B300, "B200": B200}


@pytest.fixture(scope="module")
def models():  # noqa: ANN201
    return load_models()


@pytest.mark.parametrize(("pair", "pod", "train"), list(WANT))
def test_pair_layouts(models, pair: str, pod: str, train: bool) -> None:
    src, recv = (models[m] for m in PAIRS[pair])
    gpus, want = PODS[pod], WANT[(pair, pod, train)]
    if want is None:
        with pytest.raises(P.LayoutError, match=r"needs \d+ GPUs .* the pod has"):
            P.pair_layout(src, recv, gpus, TOKENS, train=train)
        return
    lay = P.pair_layout(src, recv, gpus, TOKENS, train=train)
    assert (lay.gpus, lay.receiver, lay.first_share) == want and lay.source == (0,)
    # it fits: every GPU's weights + the working set on GPU 0 stay within (1 - RESERVE) of its memory
    cap = (1 - P.RESERVE) * gpus.mem
    t = P.kv_bytes_per_token(recv)
    s = P.kv_bytes_per_token(src)
    work = TOKENS * (s + (max(s, 3 * t) if train else 2 * t))
    wr = recv.weight_gb * P.GB
    n, f = len(lay.receiver), lay.first_share
    on0 = wr * f / (f + n - 1) if lay.receiver[0] == 0 else 0.0
    rest = (wr - on0) / max(1, n - (lay.receiver[0] == 0))
    assert src.weight_gb * P.GB + work + on0 <= cap * 1.01 and rest <= cap * 1.01


def test_glm_on_8_h200_and_single_models(models) -> None:
    """GLM on its proven pod (8 x H200: 8 GPUs, source sharing GPU 0); one-model steps use the same rule."""
    lay = P.pair_layout(models["glm4.7-flash"], models["glm5.3"], P.Gpus.parse("8x141"), TOKENS, train=True)
    assert (lay.gpus, lay.receiver, lay.first_share) == (8, tuple(range(8)), 0.3)
    for name, pod, n in (("mistral-128b", H200, 3), ("mistral-128b", B300, 2), ("ministral-3b", H200, 1),
                         ("qwen3-32b", H200, 1)):
        lay = P.pair_layout(None, models[name], pod, TOKENS, train=False)
        assert lay.gpus == n and lay.source == () and lay.receiver == tuple(range(n))
        assert lay.first_share == 1.0 if n == 1 else 0 < lay.first_share < 1   # GPU 0 also holds the working set


def test_source_alone_fills_gpu0(models) -> None:
    """When the source + working set fill GPU 0's even share, the receiver moves to GPUs 1.. at equal shares."""
    lay = P.pair_layout(models["glm4.7-flash"], models["glm5.3"], P.Gpus.parse("16x96"), TOKENS, train=True)
    assert (lay.gpus, lay.source, lay.receiver, lay.first_share) == (12, (0,), tuple(range(1, 12)), 1.0)


def test_cpu_and_parse() -> None:
    cpu = P.Gpus(count=2, mem=None)
    models = load_models()
    lay = P.pair_layout(models["ministral-3b"], models["mistral-128b"], cpu, TOKENS, train=True)
    assert (lay.gpus, lay.source, lay.receiver) == (1, (0,), (0,)) and "CPU" in str(cpu)
    assert P.Gpus.parse("2x288") == P.Gpus(2, 288 * 10 ** 9) and P.Gpus.parse(" 8 x 180.5GB ").count == 8
    with pytest.raises(ValueError):
        P.Gpus.parse("two B300")
    assert P.stage_tokens(load_globals()) == TOKENS


def test_kv_bytes_per_token(models) -> None:
    assert P.kv_bytes_per_token(models["qwen3-8b"]) == 36 * 2 * 8 * 128 * 2
    assert P.kv_bytes_per_token(models["glm5.3"]) == 2 * (78 * (512 + 64) + 21 * 128)


@pytest.mark.parametrize("name", sorted(load_models()))
def test_weight_gb_matches_meta_build(name: str) -> None:
    """``weight_gb`` = the resident bytes ``module_bytes`` counts on a meta build of the pinned config (1%)."""
    from huggingface_hub import constants

    from kvt.models import registry

    spec = load_model(name)
    try:
        cfg = registry.hf_config(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"config.json of {name} not in the local HF cache")
    mb = P.module_bytes(P.meta_model(cfg, spec), spec.weights)
    total = sum(mb.layers) + sum(b for _, b in mb.first) + sum(b for _, b in mb.last)
    assert abs(total / P.GB - spec.weight_gb) <= 0.01 * spec.weight_gb




@pytest.mark.parametrize("pod", ["4x141", "2x288"])
def test_mistral_and_glm_pipelines_plan(pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """mistral.toml plans on both pods (fit / mapped evals / 128B natives on 3 H200 or 2 B300, the 3B on 1);
    glm.toml needs 8 x H200 / 4 x B300 and says so (a plan error naming the GPUs it needs). The layer split:
    ``tensor_parallel = "off"`` pinned (whatever the default)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    gpus = P.Gpus.parse(pod)
    need = 3 if gpus.mem < 200 * P.GB else 2

    def load_off(path: Path):  # noqa: ANN202
        ctx = load_context(path, gpus=gpus)
        ctx.pipeline = replace(ctx.pipeline, speed=replace(ctx.pipeline.speed, tensor_parallel="off"))
        return ctx

    dag = plan(load_off(pipeline_path("mistral")))
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    for n in dag.steps.values():
        if n.res.gpus:
            big = n.key.kind in ("fit", "stats", "answers", "eval") or n.spec.args.get("model") == "mistral-128b"
            assert n.res.gpus == (need if big else 1), (n.key, n.res.gpus)
    lines = plan_lines(dag)
    assert lines[0].endswith(f"on {gpus}") and any("ministral-3b -> mistral-128b train @ 32768" in x for x in lines)
    glm = plan(load_off(pipeline_path("glm")))
    want = "needs 8 GPUs of 141.0 GB" if need == 3 else "needs 4 GPUs of 288.0 GB"
    assert any(want in str(e) for e in glm.errors()), "\n".join(map(str, glm.errors()))
    assert not any("GPU" not in str(e) for e in glm.errors()), "\n".join(map(str, glm.errors()))


# ------------------------------------------------------------------------------------------------- tensor parallel
_GLM = dict(kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, n_shared_experts=1,
            vocab_size=154880, tie_word_embeddings=False)
CONFIGS = {   # what kvt.models.placement.tp_dims reads of the pinned config.json of the models TP is planned for
    "mistral-128b": SimpleNamespace(model_type="ministral3", num_attention_heads=96, num_key_value_heads=8, head_dim=128,
                                    hidden_size=12288, intermediate_size=28672, num_hidden_layers=88, vocab_size=131072,
                                    tie_word_embeddings=False),
    # the text_config of the pinned Ministral-3-3B config.json (b6d637be): read since the stats step is sized by the
    # stage-1 capture (kvt.models.placement.step_need), which lets the TP planner consider the source on 8x180
    "ministral-3b": SimpleNamespace(model_type="ministral3", num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                                    hidden_size=3072, intermediate_size=9216, num_hidden_layers=26, vocab_size=131072,
                                    tie_word_embeddings=True),
    "qwen3-1.7b": SimpleNamespace(model_type="qwen3", num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                                  hidden_size=2048, intermediate_size=6144, num_hidden_layers=28, vocab_size=151936,
                                  tie_word_embeddings=True),
    "qwen3-4b": SimpleNamespace(model_type="qwen3", num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                                hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, vocab_size=151936,
                                tie_word_embeddings=True),
    "qwen3-8b": SimpleNamespace(model_type="qwen3", num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                                hidden_size=4096, intermediate_size=12288, num_hidden_layers=36, vocab_size=151936,
                                tie_word_embeddings=False),
    "qwen3-14b": SimpleNamespace(model_type="qwen3", num_attention_heads=40, num_key_value_heads=8, head_dim=128,
                                 hidden_size=5120, intermediate_size=17408, num_hidden_layers=40, vocab_size=151936,
                                 tie_word_embeddings=False),
    "qwen3-32b": SimpleNamespace(model_type="qwen3", num_attention_heads=64, num_key_value_heads=8, head_dim=128,
                                 hidden_size=5120, intermediate_size=25600, num_hidden_layers=64, vocab_size=151936,
                                 tie_word_embeddings=False),
    "glm4.7-flash": SimpleNamespace(model_type="glm4_moe_lite", num_attention_heads=20, num_key_value_heads=20,
                                    hidden_size=2048, intermediate_size=10240, num_hidden_layers=47, q_lora_rank=768,
                                    n_routed_experts=64, moe_intermediate_size=1536, **_GLM),
    "glm5.3": SimpleNamespace(model_type="glm_moe_dsa", num_attention_heads=64, num_key_value_heads=64, hidden_size=6144,
                              intermediate_size=12288, num_hidden_layers=78, q_lora_rank=2048, n_routed_experts=256,
                              moe_intermediate_size=2048, index_n_heads=32, index_head_dim=128, **_GLM),
}


def _tp_plan(name: str, pod: str, degree: str, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    """The DAG of pipeline ``name`` on ``pod`` with ``speed.tensor_parallel = degree`` (configs from ``CONFIGS``)."""
    from kvt.pipeline import dag as D

    def cfg(spec):  # noqa: ANN001, ANN202
        if spec.name not in CONFIGS:
            raise AssertionError(f"read the HF config of {spec.name} (a 1-GPU non-fit step: no TP)")
        return CONFIGS[spec.name]

    monkeypatch.setattr(D, "_hf_config", cfg)
    ctx = load_context(pipeline_path(name), gpus=P.Gpus.parse(pod))
    ctx.pipeline = replace(ctx.pipeline, speed=replace(ctx.pipeline.speed, tensor_parallel=degree))
    return plan(ctx)


def _gpu_steps(dag) -> dict[str, tuple[int, int]]:  # noqa: ANN001
    """(gpus, tp) per GPU step kind + model of a DAG."""
    out: dict[str, tuple[int, int]] = {}
    for n in dag.steps.values():
        if n.res.gpus:
            who = str(n.spec.args.get("model") or n.spec.args.get("pair"))
            out.setdefault(f"{n.key.kind}:{who}", (n.res.gpus, n.res.tp))
    return out


# pipeline, pod -> {step kind:model or pair -> (gpus, tp)}; "auto" (the 128B: TP over 4 H200 / 2 B300 / 2 B200,
# not a 3-GPU layer split; its stats / fit at the widest degree, 8 on 8 B200; GLM: TP 4 for the 4 B300 evals with the source sharded; TP 8 on 8 B200 with the 60 GB
# source split expert-only (its 20 heads whole on every rank), on 8 H200 too (TP_RESERVE); TP 4 on 4 B300)
TP_AUTO = {
    ("mistral", "4x141"): {"stats:ministral-3b__mistral-128b": (4, 4), "fit:ministral-3b__mistral-128b": (4, 4),
                           "eval:ministral-3b__mistral-128b": (4, 4), "native:mistral-128b": (4, 4),
                           "native:ministral-3b": (1, 1)},
    ("mistral", "2x288"): {"fit:ministral-3b__mistral-128b": (2, 2), "native:mistral-128b": (2, 2)},
    ("mistral", "8x180"): {"fit:ministral-3b__mistral-128b": (8, 8), "eval:ministral-3b__mistral-128b": (4, 4)},
    ("glm", "8x180"): {"fit:glm4.7-flash__glm5.3": (8, 8), "eval:glm4.7-flash__glm5.3": (8, 8)},
    ("glm", "8x141"): {"fit:glm4.7-flash__glm5.3": (8, 8), "eval:glm4.7-flash__glm5.3": (8, 8)},
    ("glm", "4x288"): {"fit:glm4.7-flash__glm5.3": (4, 4), "eval:glm4.7-flash__glm5.3": (4, 4)},
}


@pytest.mark.parametrize(("name", "pod"), list(TP_AUTO))
def test_pipelines_plan_tensor_parallel(name: str, pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dag = _tp_plan(name, pod, "auto", monkeypatch)
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    got = _gpu_steps(dag)
    for what, want in TP_AUTO[(name, pod)].items():
        assert got.get(what) == want, (what, got)
    assert all(tp in (1, g) for g, tp in got.values())          # a TP step takes exactly its ranks' GPUs
    lines = plan_lines(dag)
    if any(tp > 1 for _, tp in got.values()):
        assert any("tensor parallel" in x for x in lines), "\n".join(lines)


def test_fit_tensor_parallel_overrides_layer_split_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit-only pin keeps reusable stats layer-split while the fit uses TP2."""
    from kvt.pipeline import dag as D

    def cfg(spec):  # noqa: ANN001, ANN202
        return CONFIGS[spec.name]

    monkeypatch.setattr(D, "_hf_config", cfg)
    ctx = load_context(pipeline_path("mistral"), gpus=P.Gpus.parse("2x288"))
    ctx.pipeline = replace(ctx.pipeline, speed=replace(ctx.pipeline.speed, tensor_parallel="off", fit_tensor_parallel=2))
    pair = ctx.pairs["ministral-3b__mistral-128b"]
    method = pair.maps["sup1k_nu16_tok"].method
    builder = D._Builder(ctx)
    stats = builder.pair_gpus(pair, method, train=True, step="stats")
    fit = builder.pair_gpus(pair, method, train=True, step="fit")
    assert (stats.gpus, stats.tp) == (2, 1)
    assert (fit.gpus, fit.tp) == (2, 2)


@pytest.mark.parametrize("pod", ["4x141", "8x141", "4x288", "8x180"])
@pytest.mark.parametrize("name", ["ladder-qwen1.7b", "smoke"])
def test_one_gpu_pipelines_mold_only_their_fits(name: str, pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Qwen ladder pair fits one GPU on every pod: "auto" plans today's DAG (no TP step) except the fits, planned
    at the widest degree their heads split into and moldable down to TP 1; the smoke pipeline's 128B job is the one
    other TP step."""
    off, auto = (_tp_plan(name, pod, d, monkeypatch) for d in ("off", "auto"))
    assert not auto.errors(), "\n".join(map(str, auto.errors()))
    a, o = _gpu_steps(auto), _gpu_steps(off)
    gpus = P.Gpus.parse(pod)
    for what, (g, tp) in a.items():
        if "mistral-128b" in what:
            assert tp > 1 and g == tp, (what, g, tp)
        elif what.split(":")[0] == "fit":
            dims = P.tp_dims(CONFIGS[what.split("__")[1]])
            assert g == tp == max(d for d in (1, 2, 4, 8) if d <= gpus.count and dims.mode(d) == "heads"), what
        else:
            assert (g, tp) == o[what] == (1, 1), what
    for n in auto.steps.values():
        if n.key.kind == "fit" and "mistral-128b" not in str(n.spec.args["pair"]):
            lays = [(x.gpus, x.tp) for x in n.res.layouts]
            assert lays[0] == (1, 1) and lays[-1] == (n.res.gpus, n.res.tp) and lays == sorted(lays), (n.key, lays)
    assert all(tp == 1 for _, tp in o.values())


@pytest.mark.parametrize("pod", ["4x141", "2x288"])
def test_off_is_the_layer_split(pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``tensor_parallel = "off"``: the 128B's steps are the layer split (3 H200 / 2 B300), no TP, no config read."""
    got = _gpu_steps(_tp_plan("mistral", pod, "off", monkeypatch))
    need = 3 if pod == "4x141" else 2
    assert got["fit:ministral-3b__mistral-128b"] == (need, 1) and all(tp == 1 for _, tp in got.values())


@pytest.mark.parametrize("pod", ["4x141", "8x180"])
def test_controls_are_planned_without_tensor_parallel(pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Controls (LoRA / SFT) train the SOURCE, which stays whole: under ``"auto"`` every control step and every
    control-arm eval is planned with the layer split (TP 1), while the pipeline's other steps may be tensor parallel."""
    dag = _tp_plan("smoke", pod, "auto", monkeypatch)
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    controls = [n for n in dag.steps.values() if n.key.kind == "control" or "control" in str(n.spec.args.get("arm"))]
    assert any(n.key.kind == "control" for n in controls)
    assert all(n.res.tp == 1 for n in controls), [(n.key, n.res.tp) for n in controls]
    assert any(n.res.tp > 1 for n in dag.steps.values())     # the 128B steps of the same pipeline are TP
