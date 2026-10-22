"""convert_traces.py (run once on the pod, next to the script): the old-file pick, the row reuse rule, and that a
placed partial file is resumed by the eval step exactly like its own (todo = wanted - present, stored rows kept).

    KVT_HOT=<any> python -m pytest scratchpads/cleanup/migrate_data/test_convert_traces.py -q
Needs the Qwen3-8B tokenizer files and the qmsum data pins (/root/kvt-ladder-stage/data on the dev pod)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_traces as C  # noqa: E402

from kvt import paths  # noqa: E402
from kvt.config.load import load_evals, load_globals, load_model  # noqa: E402
from kvt.evals.benches import bench as get_bench  # noqa: E402
from kvt.evals.generate import RowContext  # noqa: E402
from kvt.evals.protocol import build_prompt, eval_items  # noqa: E402
from kvt.evals.run import EvalWork, Loaded, _open  # noqa: E402
from kvt.evals.traces import receiver_arm  # noqa: E402
from kvt.models.chat import encode, for_spec, stop_ids  # noqa: E402
from kvt.store.rowlog import RowLog, read_with_shards  # noqa: E402

DATA = Path("/root/kvt-ladder-stage/data")
RULES = load_globals()
EVAL = "qmsum@traces"           # thinking off, budget 512, nothink sampling


@pytest.fixture(scope="module")
def tok():  # noqa: ANN201
    from kvt.models.registry import load_tokenizer

    try:
        return load_tokenizer(load_model(C.RECEIVER))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Qwen3-8B tokenizer not available: {type(e).__name__}")


@pytest.fixture()
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if not DATA.is_dir():
        pytest.skip("data pins not on this machine")
    root = tmp_path / "hot"
    (root / "data").mkdir(parents=True)
    for d in DATA.iterdir():
        (root / "data" / d.name).symlink_to(d)
    monkeypatch.setenv(paths.ENV_HOT, str(root))
    return root


def _items(which: str) -> list:
    spec = load_evals().evals[EVAL]
    return eval_items(spec, get_bench(spec.bench), which, None, rules=RULES)


def _legacy_row(item, tok, *, text: str = "The team agreed on the budget.<|im_end|>", **over) -> dict:  # noqa: ANN001
    spec = load_evals().evals[EVAL]
    p = build_prompt(spec, item, load_model(C.RECEIVER), tok, qonly=False)
    ids = encode(tok, text)
    row = {"id": item.id, "arm": "B", "pred": None, "gold": item.gold, "correct": False, "finished": True,
           "score": None, "looped": False, "gen_tokens": len(ids), "think_closed": False, "think_tokens": len(ids),
           "prompt_tokens": len(p.ids), "context_tokens": p.context_len, "text": text, "sampler": "continuous-v1",
           "outcome": "correct"}
    return {**row, **over}


def _write_legacy(root: Path, which: str, rows: list[dict], *, max_new: int = 512, seed: int = 0, name: str = "a") -> Path:
    d = root / "reason" / f"qmsum_task_{which.removeprefix('task_')}" / "native" / C.OLD_MODEL
    d.mkdir(parents=True, exist_ok=True)
    st = {"bench": d.parent.parent.name, "version": "v1", "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
          "seed": seed, "max_new": max_new, "thinking": False, "native": "full", "model": C.OLD_MODEL, "batch": 24}
    f = d / f"full-{name}.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [{"settings": st, "batch": 24, "sampler": "continuous-v1"}, *rows])
                 + "\n")
    return f


def test_trace_file_pick(tmp_path: Path) -> None:
    want = _write_legacy(tmp_path, "task_val", [], name="a")
    _write_legacy(tmp_path, "task_val", [], max_new=4096, name="b")
    _write_legacy(tmp_path, "task_val", [], seed=1, name="c")
    assert C.trace_file(tmp_path, "qmsum", "task_val", 512) == want
    _write_legacy(tmp_path, "task_val", [], name="d")
    with pytest.raises(FileNotFoundError):
        C.trace_file(tmp_path, "qmsum", "task_val", 512)


def test_row_reuse_rule(hot: Path, tok) -> None:  # noqa: ANN001
    spec = load_evals().evals[EVAL]
    recv = load_model(C.RECEIVER)
    fmt = for_spec(recv, tok)
    ctx = RowContext(spec=spec, arm=receiver_arm(recv), rules=RULES, fmt=fmt, keep_ids=True)
    stops = stop_ids(fmt, tok)
    served = {"revision": recv.revision, "gpu": "unknown", "tf": "unknown", "torch": "unknown"}
    item = _items("task_val")[0]
    good = _legacy_row(item, tok)
    row, why = C.convert_row(good, item, ctx, recv, tok, stops, served)
    assert why == "" and row is not None
    assert row.gen_ids == tuple(encode(tok, good["text"])) and row.finish == "stop" and row.max_new == 512
    assert row.pass_ == "first" and row.arm == "native:receiver" and row.sampler == RULES.sampling.sampler
    assert row.prompt_tokens == good["prompt_tokens"] and row.served == served
    old_sampler, why = C.convert_row({**good, "sampler": None}, item, ctx, recv, tok, stops, served)
    assert why == "" and old_sampler == row   # an untagged (static-batch) row is reused as the same fresh row
    for over, reason in (({"prompt_tokens": good["prompt_tokens"] + 1}, "prompt"),
                         ({"gen_tokens": good["gen_tokens"] + 1}, "ids"), ({"finished": False}, "ids"),
                         ({"gold": "something else"}, "item")):
        assert C.convert_row({**good, **over}, item, ctx, recv, tok, stops, served) == (None, reason)


def test_placed_partial_file_is_resumed(hot: Path, tok, tmp_path: Path) -> None:  # noqa: ANN001
    items = _items("task_val")[:5]
    legacy = tmp_path / "legacy"
    _write_legacy(legacy, "task_val", [_legacy_row(items[0], tok), _legacy_row(items[1], tok, sampler=None),
                                        _legacy_row(items[2], tok)])
    rep = C.convert(C.Target(EVAL, "task_val", 5), legacy, apply=True, planned=None, rules=RULES, tok=tok)
    assert (rep["legacy_rows"], rep["reused"], rep["rejected"], rep["to_generate"]) == (3, 3, {}, 2)
    assert rep["reused_old_sampler"] == 1
    base = paths.hot(rep["relpath"])
    before = base.read_bytes()
    # the eval step's own open: the stored rows are present, only the other wanted items are generated
    spec = load_evals().evals[EVAL]
    recv = load_model(C.RECEIVER)
    work = EvalWork(spec, "task_val", 5, None, 1, None)
    prompts, have, writer, got_base = _open(work, receiver_arm(recv), Loaded(model=recv, tok=tok),
                                            models={recv.name: recv}, rules=RULES, code_commit="unknown",
                                            root=paths.hot)
    assert got_base == base
    assert set(have) == {f"{items[i].id}|first" for i in range(3)}
    assert [it.id for it, _ in prompts] == [items[3].id, items[4].id]
    assert json.loads(base.read_text().splitlines()[2])["sampler"] == RULES.sampling.sampler
    with RowLog(base, writer.header):   # the step's header matches the placed file's key fields (no mismatch)
        pass
    assert base.read_bytes() == before   # stored rows kept bitwise
    _, stored = read_with_shards(base)
    assert len(stored) == 3
    # re-running the conversion is a no-op
    C.convert(C.Target(EVAL, "task_val", 5), legacy, apply=True, planned=None, rules=RULES, tok=tok)
    assert base.read_bytes() == before
