#!/bin/bash
# the nu16 (no-BOS, archived) and nu16+BOS run configs from the nu8 one (only kv_nu / base.bos change)
source /root/rs/rs_env.sh
CUDA_VISIBLE_DEVICES= /opt/kv-venv/bin/python - <<'PY'
import json, dataclasses
from kvt.runconfig import RunConfig
R = "/root/m18/runconfigs/"
rc8 = RunConfig.from_dict(json.load(open(R + "mistral_sup1k_L31500.json")))
rc16 = dataclasses.replace(rc8, kv_nu=16, store_tag=None)
rcb = dataclasses.replace(rc16, base=dataclasses.replace(rc16.base, bos=True))
for name, rc, want in (("mistral_sup1k_nu16_L31500.json", rc16, "534afba18e33"),
                       ("mistral_sup1k_nu16_bos_L31500.json", rcb, "fdbb2bdf6ef3")):
    assert rc.run_hash() == want, (name, rc.run_hash())
    json.dump(rc.to_dict(), open(R + name, "w"), indent=1)
    print(name, "rc-" + rc.run_hash(), rc.calib_key())
assert rc8.run_hash() == "f6d4a0544319"
PY
