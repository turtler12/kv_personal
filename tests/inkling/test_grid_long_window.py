from pathlib import Path

import pytest

from scripts.inkling_grid_long_window import GLOBAL_STOP, LENGTHS, native_args, replace_flag


def test_every_native_length_has_output_capacity_and_separate_full_warmup():
    for length in LENGTHS:
        args = native_args(Path("/fixture"), length)
        assert int(args[args.index("--max-model-len") + 1]) == length + 1 <= 1048576
        assert int(args[args.index("--warmup-tokens") + 1]) == length
        assert args[args.index("--native-chunk-tokens") + 1] == "8192"
        assert args[args.index("--inputs") + 1] == f"/fixture/native-inputs-{length}.json"
    with pytest.raises(ValueError):
        native_args(Path("/fixture"), 1048576)
    wide = native_args(Path("/fixture"), 262144, 16384)
    assert wide[wide.index("--native-chunk-tokens") + 1] == "16384"


def test_command_derivation_does_not_mutate_frozen_source():
    original = ["serve", "--max-model-len", "131073", "--port", "19740"]
    changed = replace_flag(original, "--max-model-len", 262145)
    assert original[2] == "131073" and changed[2] == "262145" and changed[3:] == original[3:]


def test_global_stop_is_original_nine_hour_cutoff():
    import datetime

    assert datetime.datetime.fromtimestamp(GLOBAL_STOP, datetime.UTC).isoformat() == "2026-12-10T17:44:00+00:00"
