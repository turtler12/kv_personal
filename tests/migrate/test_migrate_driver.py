"""``kvt migrate plan | apply | verify`` end to end on the legacy tree written by the old code: a configs copy whose
1.7B->8B pair is cut to the fixture's size, a manifest pointing at the fixture tree, a resolver standing in for the
pod's data pins. The migrated results are then read back through the NEW plot reader (``analysis.results.values``) under
the arms ``resolve_arms`` derives from the migrated digests, as the plots and ``kvt migrate spot`` do."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.config.load import load_evals, load_models, load_pair
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec, PairConfig
from kvt.data.base import PromptSet
from kvt.evals.base import BenchItem
from kvt.migrate import driver
from kvt.migrate.spec import AnswerSource, ControlSource, Manifest, MapSource, Spot, Study, load_manifest
from kvt.models.base import CacheSpec, Slot
from tests.migrate.k_fixtures import LEGACY, expect, prompt_set

REPO = Path(__file__).resolve().parents[2]
PAIR = "qwen3-1.7b__qwen3-8b"
PAIR_TOML = """
source = "qwen3-1.7b"
receiver = "qwen3-8b"
arms = ["native:source", "map:sup1k", "control:*", "native:receiver"]
[backends]
answers = "hf"
natives = { "qwen3-1.7b" = "hf", "qwen3-8b" = "hf" }
[maps.sup1k]
preset = "kvlingo"
evals = "selection"
override = { "stage2.data.answers_cap" = 40, "stage2.cont.length" = 40, "stage2.data.context_len" = 8232 }
[controls."lora_r3_task_{task}"]
preset = "lora-r3"
tasks = ["quality"]
evals = "own_task"
[evals]
suite = "ernie3"
add = ["quality_think"]
n_all = 4
"""


class FakeResolver:
    """The fixture's data: its prompt rows, synthetic items with the fixture ids, tiny cache geometry."""

    def __init__(self) -> None:
        from huggingface_hub import constants

        from kvt.models import registry

        try:
            self.tok = registry.load_tokenizer(load_models()["qwen3-8b"], cache_dir=constants.HF_HUB_CACHE,
                                               local_files_only=True)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"Qwen3-8B tokenizer files not cached: {type(e).__name__}")

    def tokenizer(self, model: ModelSpec):  # noqa: ANN201
        return self.tok

    def prompt_set(self, name: str) -> PromptSet:
        return prompt_set()

    def items(self, spec: EvalSpec, which: str, rules: GlobalsConfig) -> Sequence[BenchItem]:
        n = 2 if which == "task_train" else 4
        return tuple(BenchItem(id=f"q{i}", doc=f"doc{i // 2}", context="c", question="q", options=("A", "B", "C", "D"),
                               gold="A" if (spec.id == "quality_off" and i == 2) else "B") for i in range(n))

    def bench(self, name: str) -> tuple[str, str | None]:
        return "vtest", {"quality_d50q10": "quality"}.get(name)

    def cache_spec(self, model: ModelSpec) -> CacheSpec:
        return CacheSpec(n_layers=4, slots=(Slot("k", 8, 2, None, (0, 1, 2, 3)), Slot("v", 8, 2, None, (0, 1, 2, 3))))

    def docs_sha(self, pair: PairConfig, map_name: str, models: Mapping[str, ModelSpec]) -> str:
        return "d" * 16


@pytest.fixture
def configs(tmp_path: Path) -> Path:
    root = tmp_path / "configs"
    shutil.copytree(REPO / "configs", root, ignore=shutil.ignore_patterns("pairs"))
    (root / "pairs").mkdir()
    (root / "pairs" / f"{PAIR}.toml").write_text(PAIR_TOML)
    return root


def manifest() -> Manifest:
    study = Study(pair=PAIR, reason=("reason",), cache=("cache",), choice_suffix="",
                  maps={"sup1k": MapSource(file=None, store=("mappers",), record=None, cfg_on="rc-8660e1807241",
                                           cfg_off="rc-8660e1807241", answers="qwen3-8b-sup1k", id="rc-8660e1807241",
                                           trained={}, notes=())},
                  controls={"lora_r3_task_quality": ControlSource(lora="reason_mappers/lora_r3_task_quality", sft=None,
                                                                   cfg="A@lora:lora_r3_task_quality", data_key=None,
                                                                   notes=())},
                  traces={})
    real = load_manifest()
    return Manifest(legacy_root=LEGACY, models=real.models, benches=real.benches, studies=(study,),
                    answers=(AnswerSource(name="qwen3-8b-sup1k", format="policy_store", path="policy_answers/8B/cap40",
                                          receiver="qwen3-8b", prompt_set="generic-selfstudy-v1", pair=PAIR,
                                          served={}),),
                    stats=(), scorer_locks=real.scorer_locks)


def _status(reports: Mapping[str, list[dict]], kind: str) -> dict[str, str]:
    return {e["name"]: e["status"] for e in reports.get(kind, [])}


def test_apply_verify_and_read_back(configs: Path, tmp_path: Path) -> None:
    res, man, out = FakeResolver(), manifest(), tmp_path / "hot"
    plan = driver.run("plan", None, manifest=man, resolver=res, out_root=out, mirror=False, configs=configs)
    assert _status(plan, "answers") == {"qwen3-8b-sup1k": "ok"}
    applied = driver.run("apply", None, manifest=man, resolver=res, out_root=out, mirror=tmp_path / "mirror",
                         configs=configs)
    errors = [e for es in applied.values() for e in es if e["status"] == "error"]
    assert not errors, errors
    assert _status(applied, "maps") == {f"{PAIR}/sup1k": "ok"}
    assert _status(applied, "controls") == {f"{PAIR}/lora_r3_task_quality": "ok"}
    tr = _status(applied, "traces")
    assert tr[f"{PAIR}/quality_traces/task_train"] == "ok" and tr[f"{PAIR}/quality_traces/task_val"] == "missing"
    rs = _status(applied, "results")
    for arm in ("native:receiver", "map:sup1k"):
        assert rs[f"{PAIR}/quality_think/{arm}"] == "ok"
    for arm in ("native:source", "native:receiver", "map:sup1k"):
        assert rs[f"{PAIR}/quality_off/{arm}"] == "ok"
    assert rs[f"{PAIR}/quality_think/native:source"] == "missing"
    sc = {e["name"]: e for e in applied["scores"]}
    assert sc[f"{PAIR}/quality_think/map:sup1k"]["rows"] == 3
    digests = json.loads((out / "migration" / "map_digests.json").read_text())
    m = digests["maps"][PAIR]["sup1k"]
    assert m["legacy_digest"] == expect()["digest.ridge"] and m["key"] == "rc-8660e1807241"
    legacy_dir = out / "maps" / "legacy" / PAIR / "rc-8660e1807241"
    assert (tmp_path / "mirror" / "mappers" / "1.7B-to-8B" / "manifest.json").exists()   # read through the mirror
    rec = json.loads((legacy_dir / "record.json").read_text())
    assert rec["answers_key"] == digests["answers"]["qwen3-8b-sup1k"]["answers_key"] and rec["digest"] == m["digest"]
    assert "over the cap" in (legacy_dir / "LEGACY.md").read_text()

    verified = driver.run("verify", None, manifest=man, resolver=res, out_root=out, mirror=False, configs=configs)
    assert not [e for es in verified.values() for e in es if e["status"] == "error"]

    # the spot-check (SPEC 10): the old plot's numbers (old analysis._rowvals means) from the migrated tree
    def spot(arm: str, mean: float) -> Spot:
        return Spot(pair=PAIR, eval="quality_off", arm=arm, mean=mean, n=4, source="fixture")

    old = {a: sum(expect()[f"rowvals.{k}"].values()) / 4 for a, k in (("native:receiver", "native"), ("map:sup1k", "map"))}
    spots = (spot("native:receiver", old["native:receiver"]), spot("map:sup1k", old["map:sup1k"]),
             spot("map:sup1k", old["map:sup1k"] + 0.25))
    spotted = driver.run("spot", None, manifest=replace(man, spots=spots, spot_tol=1e-9), resolver=res, out_root=out,
                         mirror=False, configs=configs)
    assert [e["status"] for e in spotted["spot"]] == ["ok", "ok", "error"]

    # the new plot reader finds the migrated rows under the arms resolve_arms derives from the digests
    from kvt.analysis.results import values

    evals = load_evals(root=configs)
    pair = load_pair(PAIR, root=configs)
    ctx = driver.Context(manifest=man, legacy=driver.LegacyFiles(LEGACY, None), out_root=out, resolver=res,
                         action="plan", configs=configs)
    ctx.load_digests()
    maps, ctrls = driver.artifacts(ctx, pair)
    models = load_models(root=configs)
    want = {("quality_think", "native:receiver"): 4, ("quality_think", "map:sup1k"): 3,   # the fixture's map rows
            ("quality_off", "native:source"): 4, ("quality_off", "native:receiver"): 4,
            ("quality_off", "map:sup1k"): 4}
    for eid in ("quality_think", "quality_off"):
        spec = evals.evals[eid]
        for arm in driver.pair_arms(ctx, pair, spec, maps, ctrls):
            if (eid, arm.label) not in want:
                continue
            v = values(spec, arm, wanted=[f"q{i}" for i in range(4)], models=models, rules=ctx.rules,
                       bench_version="vtest", root=out)
            assert len(v.values) == want[(eid, arm.label)], (eid, arm.label, v.pending)


def test_stats_through_the_driver(tmp_path: Path) -> None:
    from tests.migrate.test_migrate_stats import SRC, TGT

    class GlmResolver(FakeResolver):
        def __init__(self) -> None:
            pass

        def cache_spec(self, model: ModelSpec) -> CacheSpec:
            return SRC if model.name == "glm4.7-flash" else TGT

    from kvt.migrate.spec import StatsSource

    real = load_manifest()
    man = Manifest(legacy_root=LEGACY, models=real.models, benches=real.benches, studies=(), answers=(),
                   stats=(StatsSource(pair="glm4.7-flash__glm5.3", map="sup1k",
                                      state_dir="resume/glm4.7-flash-to-glm5.3/glm5_moments-*"),))
    out = tmp_path / "hot"
    applied = driver.run("apply", ["stats"], manifest=man, resolver=GlmResolver(), out_root=out, mirror=False)
    (entry,) = applied["stats"]
    assert entry["status"] == "ok", entry
    assert (out / "stats" / "glm4.7-flash__glm5.3" / entry["stats_key"] / "moments.safetensors").exists()
    verified = driver.run("verify", ["stats"], manifest=man, resolver=GlmResolver(), out_root=out, mirror=False)
    assert verified["stats"][0]["status"] == "ok"
