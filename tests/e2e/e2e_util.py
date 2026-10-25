"""A self-contained kvt tree for the CPU end-to-end gate: tiny checkpoints (a GQA pair: Qwen3-like 3 -> 4 layers; an
MLA pair: GLM-4.7-Flash-like -> GLM-5.3-like with the DSA index slot), their model / pair / eval / prompt / pipeline
configs in a temp ``configs/`` tree, a tiny stage-1 pool pin, a tiny prompt set and an in-memory bench. The MLA pair's
answer set comes from a mocked OpenRouter endpoint; scores use the real ``letter`` scorer (offline, pure)."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, fields, replace
from pathlib import Path

import httpx
import torch

from kvt.config.schema import SpeedConfig
from kvt.evals.base import BenchItem
from kvt.pipeline.base import StepContext
from tests.data.g_data_util import POOL_PROV, write_pin, write_prompt_set
from tests.evals.h_evals_util import FakeBench
from tests.fixtures import tiny_models as tm

REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
GQA = ("qwen3", "qwen3_big")
MLA = ("glm4_moe_lite", "glm_moe_dsa")
PAIRS = {"gqa": "tiny-qwen3__tiny-qwen3_big", "mla": "tiny-glm4_moe_lite__tiny-glm_moe_dsa"}
SPEED = SpeedConfig(teacher_memo_gb=0.5, teacher_memo_gpu_gb=0.0,
                    heldout_src_cache_gb=0.0, recompute=False, moments_device="cpu", moments_checkpoint_docs=1,
                    capture_docs_per_forward=1, calib_host_gb=1.0, ckpt_every_s=0, option_batch=4,
                    ring_slots=4, cuda_graphs=False)


def _qwen3_big() -> torch.nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=tm.VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=tm.CONTEXT_MAX,
                      rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0}, tie_word_embeddings=False,
                      initializer_range=tm.INIT_RANGE, pad_token_id=0, bos_token_id=None, eos_token_id=2)
    return Qwen3ForCausalLM(cfg)


tm.RECIPES.setdefault("qwen3_big", replace(tm.RECIPES["qwen3"], name="qwen3_big", make=_qwen3_big, seed=11))


# ------------------------------------------------------------------------------------------------- TOML writer
def _toml_value(v: object) -> str:
    if v is None:
        return '"none"'
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict) or hasattr(v, "items"):
        return "{ " + ", ".join(f"{json.dumps(str(k))} = {_toml_value(x)}" for k, x in dict(v).items()) + " }"
    raise TypeError(f"no TOML for {v!r}")


def toml(table: dict[str, object]) -> str:
    """Flat keys first, then one ``[section]`` per dict value whose values are dicts (one level deep)."""
    out = [f"{json.dumps(k)} = {_toml_value(v)}" for k, v in table.items() if not isinstance(v, dict)]
    for k, v in table.items():
        if isinstance(v, dict):
            out.append(f"\n[{json.dumps(k)}]")
            out += [f"{json.dumps(kk)} = {_toml_value(vv)}" for kk, vv in v.items()]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------- data
def _ids(n: int, seed: int) -> str:
    g = torch.Generator().manual_seed(seed)
    return " ".join(f"t{int(i)}" for i in torch.randint(tm.N_SPECIAL, tm.VOCAB, (n,), generator=g))


def bench_items(n: int = 8) -> list[BenchItem]:
    return [BenchItem(id=f"it{i}", doc=f"doc:d{i // 2}", context=_ids(18, 100 + i // 2) + "\n\n",
                      question=_ids(4, 200 + i), options=("t50 t51", "t52 t53", "t54 t55"), gold="ABC"[i % 3])
            for i in range(n)]


TINY_BENCH = FakeBench(name="tinybench", eval_items=bench_items())

EVALS = {
    "tiny_choice": dict(bench="tinybench", label="TinyChoice", mode="choice", format="letters", split="ctx",
                        thinking=False, sampling="none", budget_first=None, budget_retry=None, order="bench", n=6,
                        scorer=None, score_after_think=False, chance=0.3333, task_splits=False,
                        data=[]),
    "tiny_gen": dict(bench="tinybench", label="TinyGen", mode="generate", format="chat", split="ctx", thinking=True,
                     sampling="think", budget_first=6, budget_retry=10, order="bench", n=6, scorer="letter",
                     score_after_think=True, chance=None, task_splits=False, data=[]),
}


def _evals_toml() -> str:
    """One dataset per EVALS entry, in its one thinking mode (``thinking``): eval ids ``<name>@off`` / ``<name>@on``."""
    lines = ['extends = "_defaults"']
    for name, body in EVALS.items():
        fields = {k: v for k, v in body.items() if k != "thinking"}
        lines.append(f"\n[{name}]")
        lines += [f'modes = ["{"on" if body["thinking"] else "off"}"]', 'input = "short"', 'output = "short"']
        lines += [f"{k} = {_toml_value(v)}" for k, v in fields.items()]
        lines += [f"[{name}.prompt]", 'question = "{question}"', 'answer_pattern = "Answer:\\\\s*([A-C])"']
    lines += ["\n[suites]", 'tiny = ["tiny_choice@off", "tiny_gen@on"]', 'tinythink = ["tiny_gen@on"]']
    return "\n".join(lines) + "\n"


MAP_OVERRIDE = {
    "stage1.docs.n_train": 2, "stage1.docs.n_select": 1,
    "stage1.docs.context_len": 40, "stage1.docs.stride": 2, "stage1.docs.scan_limit": 100, "stage1.nu": 2,
    "stage2.data.n_train": 4, "stage2.data.n_heldout": 2,
    "stage2.data.prompt_cap": 48, "stage2.data.context_len": 60, "stage2.data.answers_cap": 12,
    "stage2.cont.length": 12, "stage2.adapter.rank": 2, "stage2.optim.steps": 3, "stage2.optim.eff_batch": 2,
    "stage2.optim.warmup_steps": 1, "stage2.heldout.every": 1,
}


DATA = {"gqa": {"pool": "tiny-pool", "prompts": "tiny-prompts"},
        "mla": {"pool": "tiny-pool-mla", "prompts": "tiny-prompts-mla"}}
"""Each pair's own data pins ([data]; lily-merge decision 4): built for its receiver's tokenizer."""


def _pair(src: str, tgt: str, answers: str, data: dict[str, str]) -> str:
    return toml({"source": src, "receiver": tgt, "backends": {"answers": answers, "natives": {src: "hf", tgt: "hf"}},
                 "data": data})


RECIPES = f'[maps.kvl]\npreset = "kvlingo"\nevals = "selection"\noverride = {_toml_value(MAP_OVERRIDE)}\n'

PIPELINE = """gpus = 2
retries = 0
retry_backoff_s = []
allow_paid = true
screen_n = 3

[[jobs]]
pair = "{gqa}"
maps = ["kvl"]
controls = []
evals = ["tiny"]
think = ["off"]
arms = ["native:source", "map:*", "native:receiver"]

[[jobs]]
pair = "{mla}"
maps = ["kvl"]
controls = []
evals = ["tinythink"]
think = ["on"]
arms = ["native:source", "map:*", "native:receiver"]

[[plots]]
name = "tiny-gqa"
pairs = ["{gqa}"]

[[plots]]
name = "tiny-mla"
pairs = ["{mla}"]
"""

ENDPOINT = {"model": "tiny-glm_moe_dsa", "slug": "z-ai/glm-5.3", "provider": "z-ai", "quantization": "fp8",
            "reasoning": {}, "effort": "high", "thinking_modes": ["on"], "reasoning_returned": "full", "rpm": 60000,
            "workers": 2}


def build_tree(root: Path, tiny: Path) -> Path:
    """Write the configs tree, data pins (under ``$KVT_HOT``) and tiny checkpoints; returns the pipeline path."""
    from kvt import paths

    cfg = root / "configs"
    for sub in ("methods", "controls"):
        shutil.copytree(REPO_CONFIGS / sub, cfg / sub)
    shutil.copy(REPO_CONFIGS / "globals.toml", cfg / "globals.toml")
    (cfg / "evals").mkdir(parents=True)
    shutil.copy(REPO_CONFIGS / "evals" / "_defaults.toml", cfg / "evals" / "_defaults.toml")
    (cfg / "evals" / "tiny.toml").write_text(_evals_toml())
    (cfg / "models").mkdir()
    for name in (*GQA, *MLA):
        spec = tm.build(name, tiny).spec
        body = {f.name: getattr(spec, f.name) for f in fields(spec) if f.name != "name"}
        body["context_max"] = 32768           # the globals eval context cap; the tiny prompts stay < 256 tokens
        body["sampling"] = asdict(spec.sampling)   # every field written out (load_model requires it)
        (cfg / "models" / f"{spec.name}.toml").write_text(toml(body))
    (cfg / "openrouter.toml").write_text(toml({"tiny-glm5-ep": ENDPOINT}))
    (cfg / "pairs").mkdir()
    (cfg / "recipes.toml").write_text(RECIPES)
    (cfg / "pairs" / f"{PAIRS['gqa']}.toml").write_text(_pair("tiny-qwen3", "tiny-qwen3_big", "hf", DATA["gqa"]))
    (cfg / "pairs" / f"{PAIRS['mla']}.toml").write_text(
        _pair("tiny-glm4_moe_lite", "tiny-glm_moe_dsa", "openrouter:tiny-glm5-ep", DATA["mla"]))
    receivers = {"gqa": tm.build(GQA[1], tiny).spec, "mla": tm.build(MLA[1], tiny).spec}
    (cfg / "pools").mkdir()
    (cfg / "pools" / "tiny.toml").write_text("[builds]\n" + "".join(f'"{DATA[k]["pool"]}" = "{s.name}"\n'
                                                                    for k, s in receivers.items()))
    (cfg / "pipelines").mkdir()
    pipe = cfg / "pipelines" / "tiny.toml"
    pipe.write_text(PIPELINE.format(**PAIRS))
    hot = paths.hot_root()
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    rows = [{"id": f"q{i}", "family": "fam", "thinking": True, "context": _ids(14, 300 + i),
             "instruction": _ids(3, 400 + i)} for i in range(8)]
    for k, spec in receivers.items():
        write_pin(hot, DATA[k]["pool"], [{"id": f"p{i}", "family": "web", "text": _ids(60, i)} for i in range(6)],
                  provenance=POOL_PROV)
        fp = tokenizer_fingerprint(load_tokenizer(spec, local_files_only=True))
        write_prompt_set(hot, cfg, DATA[k]["prompts"], rows, count_tokenizer={"cut": "t@r", "fingerprint": fp})
    return pipe


# ------------------------------------------------------------------------------------------------- driver
def fake_openrouter(monkeypatch) -> None:  # noqa: ANN001
    """Every OpenRouterGenerator talks to a scripted endpoint (no network, no key)."""
    from kvt.gen import openrouter
    from tests.gen.test_gen_openrouter import FakeOpenRouter

    real = openrouter.OpenRouterGenerator
    fake = FakeOpenRouter()

    class Mocked(real):   # type: ignore[misc, valid-type]
        def __init__(self, spec, endpoint, **kw):  # noqa: ANN001, ANN003
            kw.update(client=httpx.Client(transport=httpx.MockTransport(fake)), api_key="test-key",
                      lock_dir=Path(kw.get("lock_dir") or "/tmp") / "kvt-e2e-rl", sleep=lambda s: None)
            super().__init__(spec, endpoint, **kw)

    monkeypatch.setattr(openrouter, "OpenRouterGenerator", Mocked)


def step_ctx(logs: list[str]) -> StepContext:
    from kvt import paths

    return StepContext(gpus=(0,), speed=SPEED, hot=paths.hot_root(), durable=paths.durable_root(), attempt=1,
                       log=logs.append)


def run_all(dag, logs: list[str], *, kinds: tuple[str, ...] | None = None) -> list[str]:  # noqa: ANN001
    """Run every node not done, in dependency order (as the runner would, serially); returns the keys run."""
    ran = []
    for k in dag.topo():
        node = dag.steps[k]
        if kinds is not None and k.kind not in kinds:
            continue
        node._body = None                     # fresh body: content keys re-resolved from disk, as a new process
        if node.done():
            continue
        node.run(step_ctx(logs))
        node._body = None
        assert node.done(), f"{k} not done after running"
        ran.append(str(k))
    return ran


def table(pipe: Path, plot: str, phase: str = "full") -> dict:
    from kvt import paths

    return json.loads(paths.hot(paths.run_plot_rel(pipe.stem, plot, phase, "json")).read_text())
