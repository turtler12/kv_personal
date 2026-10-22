"""Register map:sup1k of qwen3.5-0.8b__qwen3.5-4b (pair override: h-feature stage 1 at nu = 2 blocks, no stage 2) in
the map store (``maps/<pair>/<run_key>/`` under $KVT_HOT) through ``kvt.fit.fit``, which restores the stage-1 unit the
nu sweep wrote. Prints the run key and the map directory."""
from kvt import paths
from kvt.config.schema import SpeedConfig
from kvt.fit import config_context, fit, fit_inputs

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k"


class NoStop:
    def requested(self) -> str:
        return "none"


fi = fit_inputs(config_context((PAIR,)), PAIR, MAP)
assert fi.method.stage2 is None and fi.method.stage1.nu == 2, fi.method
rkey = fit(fi, speed=SpeedConfig().over(fi.pair.speed), stop=NoStop(), log=lambda s: print(s, flush=True))
print("RUN_KEY", rkey, "MAP_DIR", paths.hot(paths.map_rel(PAIR, rkey)))
