"""Build the DevEval eval file v2: ``python -m kvt.evals.benches.deveval_build --out-pin eval-deveval-v2``.

v2 is v1's selection (scorable items, repos and items in salted-sha256 order, <= 10 per repo, 500 total) with NO
length rule: over-long items are counted per pair by ``kvt.evals.lengths``, not filtered. Inputs are read from the
``eval-raw`` pin and checked against its manifest sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from kvt import paths
from kvt.evals.benches.sources import RAW_PIN, raw_file
from kvt.store.atomic import read_json, sha256_bytes, sha256_file, write_bytes_atomic, write_json_atomic

__all__ = ["EVAL_FILE", "EVAL_PIN", "all_items", "build", "choose_eval", "select", "split_prompt"]

EVAL_PIN = "eval-deveval-v2"
EVAL_FILE = "deveval-eval-v2.json"
GH_DIR = "deveval/gh-c1653455e0a1"
DATA_TAR = f"{GH_DIR}/data.tar.gz"
COMPLETION_FILE = f"{GH_DIR}/gpt-4-1106_prompt.jsonl"
SCORABLE = "deveval/deveval_scorable.json"
SALT = "deveval-v1"
EVAL_N, PER_REPO = 500, 10
CUT = "The code to be completed is:"
HEAD_RE = re.compile(r"^Please complete the (\S+) function based on the contexts above the function\.\n\n"
                     r"The contexts above the function are:\n")


def order_key(key: str) -> str:
    """sha256("deveval-v1" + key): the split's hash order."""
    return hashlib.sha256((SALT + key).encode()).hexdigest()


def _checked(rel: str) -> bytes:
    """The bytes of ``eval-raw/<rel>``, checked against the pin manifest's sha256."""
    man = read_json(paths.hot(paths.data_manifest_rel(RAW_PIN)))
    want = {str(f["path"]): str(f["sha256"]) for f in man["files"]}  # type: ignore[index]
    data = raw_file(rel).read_bytes()
    if rel not in want or sha256_bytes(data) != want[rel]:
        raise ValueError(f"data pin {RAW_PIN!r}: {rel} is missing from its manifest or its sha256 differs")
    return data


def split_prompt(prompt: str, name: str) -> tuple[str, str]:
    """(context, question) of an official local-completion prompt: the fenced file part, and a "Please complete the
    <f> function" lead + the prompt from CUT on."""
    m = HEAD_RE.match(prompt)
    if m is None or m.group(1) != name or prompt.count(CUT) != 1:
        raise ValueError(f"DevEval prompt of {name!r} does not have the official local-completion layout")
    pre, post = prompt[m.end():prompt.index(CUT)], prompt[prompt.index(CUT):]
    if not (pre.startswith("```Python\n") and pre.endswith("```\n\n")):
        raise ValueError(f"DevEval prompt of {name!r}: the context is not one fenced Python block")
    return pre[:-2], f"Please complete the {name} function based on the code above.\n\n{post}"


def all_items() -> list[dict[str, Any]]:
    """Every DevEval item (data.jsonl order) as ``{id, context, question, meta}``."""
    import io

    with tarfile.open(fileobj=io.BytesIO(_checked(DATA_TAR))) as tf:
        member = tf.extractfile("data.jsonl")
        assert member is not None
        rows = [json.loads(x) for x in member.read().decode().splitlines() if x.strip()]
    prompts = {}
    for line in _checked(COMPLETION_FILE).decode().splitlines():
        if line.strip():
            r = json.loads(line)
            prompts[r["namespace"]] = r["prompt"]
    out = []
    for r in rows:
        name = r["namespace"].split(".")[-1]
        context, question = split_prompt(prompts[r["namespace"]], name)
        out.append({"id": r["namespace"], "context": context, "question": question,
                    "meta": {"project_path": r["project_path"], "completion_path": r["completion_path"], "name": name,
                             "type": r["type"], "group": r["project_path"],
                             "doc_id": "deveval-" + hashlib.sha256(context.encode()).hexdigest()[:16]}})
    return out


def choose_eval(items_by_repo: Mapping[str, Sequence[dict[str, Any]]], n: int = EVAL_N, per_repo: int = PER_REPO
                ) -> list[dict[str, Any]]:
    """Repos in order_key(project_path) order, each its first ``per_repo`` items by order_key(id), until ``n``."""
    out: list[dict[str, Any]] = []
    for repo in sorted(items_by_repo, key=order_key):
        for it in sorted(items_by_repo[repo], key=lambda it: order_key(it["id"]))[:per_repo]:
            if len(out) >= n:
                return out
            out.append(it)
    return out


def select(keep: Callable[[dict[str, Any]], bool] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(eval items, record): scorable items (optionally filtered by ``keep``) chosen by :func:`choose_eval`;
    meta gains ``document`` = repository (bootstrap cluster)."""
    data = _checked(SCORABLE)
    scorable = frozenset(json.loads(data)["scorable"])
    items = [it for it in all_items() if it["id"] in scorable]
    kept = [it for it in items if keep is None or keep(it)]
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in kept:
        by_repo[it["meta"]["group"]].append(it)
    ev = [{**it, "meta": {**it["meta"], "document": it["meta"]["group"]}} for it in choose_eval(by_repo)]
    rec = {"scorable_sha256": sha256_bytes(data), "n_scorable": len(items), "n_filtered_out": len(items) - len(kept),
           "eval_repos": sorted({it["meta"]["group"] for it in ev})}
    return ev, rec


def build(pin: str = EVAL_PIN) -> dict[str, Any]:
    """Write ``data/<pin>/deveval-eval-v2.json`` + ``MANIFEST.json`` on hot disk; returns its stats."""
    ev, rec = select()
    payload = json.dumps({"bench": "deveval", "version": "v2", "salt": SALT, "length_rule": "none",
                          "per_repo": PER_REPO, "n": len(ev), "scorable_sha256": rec["scorable_sha256"],
                          "eval_repos": rec["eval_repos"], "items": ev}, ensure_ascii=False).encode("utf-8")
    base = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base / EVAL_FILE, payload)
    inputs = {rel: sha256_file(raw_file(rel)) for rel in (DATA_TAR, COMPLETION_FILE, SCORABLE)}
    write_json_atomic(base / "MANIFEST.json", {
        "pin": pin, "files": [{"path": EVAL_FILE, "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": f"python -m kvt.evals.benches.deveval_build --out-pin {pin}",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": {"inputs": {f"{RAW_PIN}/{k}": v for k, v in inputs.items()},
                       "rule": "legacy kvt.gen_deveval eval selection (scorable items; repositories in "
                               "sha256('deveval-v1' + project_path) order, each its first <= 10 items in "
                               "sha256('deveval-v1' + namespace) order, until 500) with NO length rule (v1: a "
                               "prefill-span cap of 28,000 tokens of one fixed tokenizer; lily-merge 2026-10-23 "
                               "decision 5)",
                       "n": len(ev), "repos": len(rec["eval_repos"]), "n_scorable": rec["n_scorable"]}})
    return {"pin": pin, "sha256": sha256_bytes(payload), "n": len(ev), "repos": len(rec["eval_repos"])}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.evals.benches.deveval_build", description=__doc__.split("\n")[0])
    ap.add_argument("--out-pin", required=True, help=f"the new data pin (canonical: {EVAL_PIN}; never overwrite one)")
    a = ap.parse_args(argv)
    man = paths.hot(paths.data_manifest_rel(a.out_pin))
    if man.exists():
        raise SystemExit(f"{man} exists: a data pin is never overwritten (new name)")
    print(json.dumps(build(a.out_pin), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
