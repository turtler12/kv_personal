import hashlib
import random

import pytest

from kvt.benchmarks import BENCHMARKS
from kvt.benchmarks.longhealth import patient_split

PATIENTS = [f"patient_{i:02d}" for i in range(1, 21)]
# the split written into BENCHMARKS.md (LongHealth row): sha256("longhealth-split-v1\0" + patient_id) order
TRAIN = ["patient_18", "patient_02", "patient_17", "patient_12", "patient_07", "patient_08", "patient_05", "patient_10"]
VAL = ["patient_06", "patient_14"]
TEST = ["patient_01", "patient_16", "patient_20", "patient_03", "patient_15", "patient_09", "patient_19", "patient_11",
        "patient_04", "patient_13"]


def test_split_is_the_documented_one():
    s = patient_split(PATIENTS)
    assert s == {"train": TRAIN, "val": VAL, "test": TEST}
    order = sorted(PATIENTS, key=lambda p: hashlib.sha256(("longhealth-split-v1\0" + p).encode()).hexdigest())
    assert order == TRAIN + VAL + TEST


def test_split_deterministic_and_disjoint():
    shuffled = PATIENTS * 3  # duplicates (one per question) and any order give the same split
    random.Random(7).shuffle(shuffled)
    s = patient_split(shuffled)
    assert s == patient_split(PATIENTS)
    assert set(s["train"]) | set(s["val"]) | set(s["test"]) == set(PATIENTS)
    assert len(set(s["train"]) & set(s["test"])) == 0 and len(set(s["val"]) & set(s["test"])) == 0
    assert len(set(s["train"]) & set(s["val"])) == 0
    with pytest.raises(ValueError):
        patient_split(PATIENTS[:19])


def test_registered_specs():
    t, base, q = BENCHMARKS["longhealth_test"], BENCHMARKS["longhealth"], BENCHMARKS["longhealth_test_qonly"]
    # same rows/ids/order machinery as longhealth (namespace, builders, grouping); only the records are filtered
    assert t.namespace == base.namespace and t.group_key == "patient_id" and t.build_tail is base.build_tail
    assert t.load_records is not base.load_records
    assert q.namespace == t.namespace and q.load_records is t.load_records
    assert q.build_context({"context_text": "record"}) == "(document omitted)\n\n"
