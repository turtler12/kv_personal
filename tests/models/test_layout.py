"""The GPU layout rule (``kvt.models.placement.pair_layout``): derived from per-GPU memory, never a GPU-specific count.
Pairs x pods (4 x H200 141 GB, 2 x B300 288 GB, 8 x B200 180 GB) give the expected, fitting layouts; the Mistral and
GLM pipelines plan on a 4 x H200 and a 2 x B300 description; ``ModelSpec.weight_gb`` matches a meta build of each
pinned config (when its config.json is cached). CPU only."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt.config.load import load_globals, load_models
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

    spec = registry.model_spec(name)
    try:
        cfg = registry.hf_config(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"config.json of {name} not in the local HF cache")
    mb = P.module_bytes(P.meta_model(cfg, spec), spec.weights)
    total = sum(mb.layers) + sum(b for _, b in mb.first) + sum(b for _, b in mb.last)
    assert abs(total / P.GB - spec.weight_gb) <= 0.01 * spec.weight_gb


PIPES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"


@pytest.mark.parametrize("pod", ["4x141", "2x288"])
def test_mistral_and_glm_pipelines_plan(pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """mistral.toml plans on both pods (fit / mapped evals / 128B natives on 3 H200 or 2 B300, the 3B on 1);
    glm.toml needs 8 x H200 / 4 x B300 and says so (a plan error naming the GPUs it needs)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    gpus = P.Gpus.parse(pod)
    need = 3 if gpus.mem < 200 * P.GB else 2
    dag = plan(load_context(PIPES / "mistral.toml", gpus=gpus))
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    for n in dag.steps.values():
        if n.res.gpus:
            big = n.key.kind in ("fit", "stats", "answers", "eval") or n.spec.args.get("model") == "mistral-128b"
            assert n.res.gpus == (need if big else 1), (n.key, n.res.gpus)
    lines = plan_lines(dag)
    assert lines[0].endswith(f"on {gpus}") and any("ministral-3b -> mistral-128b train @ 32768" in x for x in lines)
    glm = plan(load_context(PIPES / "glm.toml", gpus=gpus))
    want = "needs 8 GPUs of 141.0 GB" if need == 3 else "needs 4 GPUs of 288.0 GB"
    assert any(want in str(e) for e in glm.errors()), "\n".join(map(str, glm.errors()))
    assert not any("GPU" not in str(e) for e in glm.errors()), "\n".join(map(str, glm.errors()))
