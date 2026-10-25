"""The DevEval eval file v2 (kvt/evals/benches/deveval_build.py; lily-merge 2026-10-23, decision 5).

* synthetic ``eval-raw`` files: the legacy selection (repositories in sha256("deveval-v1" + project_path) order, each
  its first <= 10 scorable items in sha256("deveval-v1" + namespace) order, until 500) without any length rule; a
  ``keep`` predicate filters before the choice; inputs are checked against the pin manifest; the written pin loads
  through ``DevEvalBench`` (loader v2) with the template round trip;
* real data (``KVT_TEST_REAL_HOT`` with the ``eval-raw`` pin, e.g. the pod's /root/kvt, and the Qwen3-1.7B tokenizer;
  skipped otherwise): re-enabling the legacy 28,000-token Qwen3 rule reproduces ``deveval-eval-v1.json`` item for item
  (ids, context, question, meta incl. its ``context_tokens``); v2 differs from v1 only where that rule dropped items.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from kvt.evals.benches import deveval_build as D
from kvt.evals.benches.sources import RAW_PIN

REAL = os.environ.get("KVT_TEST_REAL_HOT")


def _prompt(name: str, body: str) -> str:
    return (f"Please complete the {name} function based on the contexts above the function.\n\nThe contexts above the "
            f"function are:\n```Python\n{body}\n```\n\nThe code to be completed is:\n```Python\ndef {name}():\n```\n\n"
            "Completed code:")


def _raw(hot: Path, n_repos: int = 3, per: int = 12, unscorable: tuple[str, ...] = ()) -> list[str]:
    rows, prompts, ids = [], [], []
    for r in range(n_repos):
        for i in range(per):
            ns = f"repo{r}.mod.f{i}"
            rows.append({"namespace": ns, "project_path": f"Cat/repo{r}", "completion_path": f"Cat/repo{r}/m.py",
                         "type": "function"})
            prompts.append({"namespace": ns, "prompt": _prompt(f"f{i}", "import os\n" * (1 + 50 * (i == 0)))})
            ids.append(ns)
    files: dict[str, bytes] = {}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = "".join(json.dumps(x) + "\n" for x in rows).encode()
        info = tarfile.TarInfo("data.jsonl")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    files[D.DATA_TAR] = buf.getvalue()
    files[D.COMPLETION_FILE] = "".join(json.dumps(x) + "\n" for x in prompts).encode()
    files[D.SCORABLE] = json.dumps({"scorable": [i for i in ids if i not in unscorable]}).encode()
    root = hot / "data" / RAW_PIN
    for rel, b in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b)
    (root / "MANIFEST.json").write_text(json.dumps({"pin": RAW_PIN, "provenance": {}, "files": [
        {"path": rel, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for rel, b in files.items()]}))
    return ids


def test_selection_without_length_rule(roots: Path) -> None:
    ids = _raw(roots, unscorable=("repo1.mod.f3",))
    ev, rec = D.select()
    repos = sorted({f"Cat/repo{r}" for r in range(3)}, key=D.order_key)
    want = [i for repo in repos for i in sorted((x for x in ids if x.startswith(repo.split("/")[1] + ".")
                                                 and x != "repo1.mod.f3"), key=D.order_key)[:10]]
    assert [it["id"] for it in ev] == want and len(ev) == 30
    assert rec["n_scorable"] == 35 and rec["n_filtered_out"] == 0
    it = ev[0]
    assert it["context"].startswith("```Python\n") and it["context"].endswith("\n```")
    assert it["question"].startswith(f"Please complete the {it['meta']['name']} function based on the code above.")
    assert it["meta"]["document"] == it["meta"]["group"] and "context_tokens" not in it["meta"]
    long_ones = {i for i in ids if i.endswith(".f0")}
    ev2, rec2 = D.select(keep=lambda x: x["id"] not in long_ones)       # a length-rule-like filter, before the choice
    assert not long_ones & {x["id"] for x in ev2} and len(ev2) == 30 and rec2["n_filtered_out"] == 3


def test_pin_loads_through_the_bench(roots: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from h_evals_util import RULES

    from kvt.config.load import load_evals
    from kvt.evals.benches.generation import DevEvalBench

    _raw(roots)
    out = D.build("deveval-v2-fx")
    man = json.loads((roots / "data/deveval-v2-fx/MANIFEST.json").read_text())
    assert man["files"][0]["sha256"] == out["sha256"] and man["provenance"]["n"] == out["n"] == 30
    assert D.build("deveval-v2-fx")["sha256"] == out["sha256"]                     # deterministic
    with pytest.raises(SystemExit):
        D.main(["--out-pin", "deveval-v2-fx"])                                     # never overwrite a pin
    monkeypatch.setattr(D, "EVAL_PIN", "deveval-v2-fx")
    items = DevEvalBench(name="deveval", task="deveval", version="v2").items(
        "eval", prompt=load_evals().evals["deveval@off"].prompt, rules=RULES)
    assert len(items) == 30 and items[0].doc.startswith("document:Cat/repo")


def test_inputs_are_checked(roots: Path) -> None:
    _raw(roots)
    p = roots / "data" / RAW_PIN / D.SCORABLE
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="sha256"):
        D.select()


@pytest.mark.skipif(REAL is None, reason="KVT_TEST_REAL_HOT (a hot root with the real pins) not set")
def test_real_legacy_rule_reproduces_v1(roots: Path) -> None:
    from huggingface_hub import constants

    from kvt.config.load import load_model
    from kvt.models.registry import load_tokenizer

    real = Path(str(REAL)) / "data" / RAW_PIN
    if not (real / "deveval" / "deveval-eval-v1.json").is_file():
        pytest.skip("eval-raw with the DevEval files not under KVT_TEST_REAL_HOT")
    (roots / "data").mkdir(parents=True, exist_ok=True)
    (roots / "data" / RAW_PIN).symlink_to(real)
    try:
        tok = load_tokenizer(load_model("qwen3-1.7b"), cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except OSError:
        pytest.skip("qwen3-1.7b tokenizer files not in the local HF cache")

    def n(it: dict) -> int:      # legacy taskdata.prefill_text: the Qwen3 head + stripped context + a blank line
        return len(tok.encode("<|im_start|>user\n" + it["context"].strip() + "\n\n", add_special_tokens=False))

    v1 = json.loads((real / "deveval" / "deveval-eval-v1.json").read_text())
    old, rec = D.select(keep=lambda it: n(it) <= 28_000)
    old = [{**it, "meta": {**it["meta"], "context_tokens": n(it)}} for it in old]
    assert old == v1["items"] and rec["eval_repos"] == v1["eval_repos"]
    assert rec["scorable_sha256"] == v1["scorable_sha256"]
    new, _ = D.select()
    dropped = {it["id"] for it in new} - {it["id"] for it in old}
    assert dropped and all(n(it) > 28_000 for it in new if it["id"] in dropped)
    assert len(new) == len(old) == 500
