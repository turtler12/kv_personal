"""CalibStage.draw_len (AttnCalibConfig.cal_draw_len): HeteroFold calibration docs drawn among docs reaching draw_len,
so configs differing only in calibration context_len use the SAME docs. Absent at its default: existing hashes unchanged."""

import json
from pathlib import Path

from kvt.runconfig import RunConfig
from kvt.sweeps import vary

ROOT = Path(__file__).resolve().parents[2]


def _generic_hf() -> RunConfig:
    return RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_heterofold.json").read_text()))


def test_default_keeps_existing_hash_and_slug():
    rc = _generic_hf()
    assert rc.run_hash() == "aba17df13c7f"
    assert "draw" not in rc.slug() and "draw_len" not in rc.to_dict()["learned"]
    assert rc.stage_configs()[0].cal_draw_len == 0


def test_draw_len_is_hashed_shown_and_passed_through():
    rc = vary(_generic_hf(), "learned.draw_len", 9216)
    assert rc.run_hash() != "aba17df13c7f" and rc.calib_key() != _generic_hf().calib_key()
    assert "L1024 draw9216 ep1" in rc.slug()
    assert rc.to_dict()["learned"]["draw_len"] == 9216
    assert RunConfig.from_dict(rc.to_dict()).run_hash() == rc.run_hash()
    assert rc.stage_configs()[0].cal_draw_len == 9216
    short = vary(vary(rc, "learned.context_len", 2048), "learned.tail_window", 1024)
    long_ = vary(short, "learned.context_len", 9216)
    a, b = short.to_dict()["learned"], long_.to_dict()["learned"]
    assert {k for k in a if a[k] != b[k]} == {"context_len"}
