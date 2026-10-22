"""One-time conversion: the old Qwen3-8B task traces -> the result RowLogs a fresh ``traces`` step writes.

The old store kept the receiver's native first passes on each bench's task splits as reason result files
``reason/<task>_task_<train|val>/native/8B/full-<hash>.jsonl`` (first line ``{"settings": ...}``, then one row per item,
a later row of an id replacing an earlier one). The current code generates the same rows in the ``traces`` step
(``kvt.evals.run`` on ``kvt.evals.traces.receiver_arm``) into ``results/<eval>/<arm>/<result_key>.jsonl``. This
script writes, for every planned ``<task>@traces`` x split, that file under ``$KVT_HOT`` exactly as a fresh step would
(same header fields, result key, row fields), holding only the legacy rows that the current code would have produced
from the same inputs; the pipeline's traces step then generates the rest (todo = wanted - present).

Which file: the unique old ``full-*`` file at seed 0 and ``max_new == budget_first`` (old ``task_stage2.trace_file``),
over the overlay of the old reason roots (a name present under several roots is read from the first).

A legacy row is reused only if all of these hold, else it is rejected and counted by reason:

* ``item``: its id is one of the node's wanted items and its gold equals the item's;
* ``prompt``: its prompt / context token counts equal the current prompt's (``build_prompt``: the old rows record
  counts, not ids);
* ``settings``: file seed == ``EvalSpec.seed``, max_new == ``budget_first``, sampling == the eval's profile, the
  thinking flag, the model revision (old registry pin == ``ModelSpec.revision``);
* ``ids``: the text re-encodes to exactly ``gen_tokens`` ids that decode back to the text (old rows kept no ids; a
  fresh row keeps the generated ids), ending in a stop id iff the row finished, and filling the budget when it ran
  out without looping;
* ``derived``: ``looped`` / ``think_closed`` recomputed by the current code equal the old row's.

The sampler / seed stream is NOT checked (user decision 2026-10-21): rows of the old static-batch sampler (no
``"sampler"`` tag, batch-offset seeds) are reused like the per-item stream rows. Each is one draw from the same
distribution (same prompt, sampling, budget, revision), from a different stream than a fresh row's
``item_seed(EvalSpec.seed, item id, salt)``. That is the same choice as for the re-seeded answer rows. The written row
is what a fresh row of that item looks like: the current sampler tag, and its seed is the item's fresh stream
(result rows do not store a seed). The report counts the untagged rows reused (``reused_old_sampler``).

Rows are built by ``kvt.evals.generate.make_row`` (the fresh row builder) from the re-encoded ids, so ``pred`` /
``correct`` / think stats / sampler tag are the current code's. ``served`` = the pinned revision; the old rows did not
record gpu / tf / torch ("unknown").

Run on the pod (python env of the repo, ``KVT_HOT`` = the staging hot root with the data pins):
    KVT_HOT=/root/kvt-traces-stage python scratchpads/cleanup/migrate_data/convert_traces.py \
        --legacy /root/kvt_data_ref/kvt [--apply]
Without ``--apply`` nothing is written (the report is printed). Re-running is a no-op (rows already present are kept).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.config.keys import arm_fields, plain, result_globals, result_key
from kvt.config.load import load_evals, load_globals, load_model
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec
from kvt.evals.base import RESULTS_FORMAT, BenchItem, ResultHeader, ResultRow
from kvt.evals.benches import bench as get_bench
from kvt.evals.generate import GenJob, RowContext, make_row, out_of_budget
from kvt.evals.protocol import build_prompt, eval_items
from kvt.evals.run import wanted_items
from kvt.evals.traces import receiver_arm
from kvt.gen.base import GenResult
from kvt.models.chat import encode, for_spec, stop_ids
from kvt.store.rowlog import RowLog, read_with_shards

RECEIVER = "qwen3-8b"
OLD_MODEL = "8B"
OLD_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"   # old kvt/registry.py PinnedCheckpoint("Qwen/Qwen3-8B", ...)
REASON_ROOTS = ("reason", "v2_sup1k/reason", "receiver1017/reason")
PIPELINE = "configs/pipelines/qwen8b-task.toml"
SPLITS = ("task_train", "task_val")


@dataclass(frozen=True)
class Target:
    """One planned traces result file: eval, split, item count (the largest n of its shard nodes, which all read
    and resume the base file plus its shards)."""

    eval_id: str
    items: str
    n: int


# ------------------------------------------------------------------------------------------------- planned nodes
def planned_targets() -> tuple[list[Target], dict[tuple[str, str], str], dict[tuple[str, str], list[Any]]]:
    """The traces files of the qwen8b-task pipeline, the result key each node's body resolves and the (shard) nodes
    per file; when the pipeline does not load, the same files from the task table (``<task>@traces``, items_train /
    items_heldout) with no keys or nodes."""
    try:
        from kvt.pipeline.dag import load_context, plan

        dag = plan(load_context(Path(PIPELINE)))
        ns: dict[tuple[str, str], int] = {}
        keys: dict[tuple[str, str], str] = {}
        nodes: dict[tuple[str, str], list[Any]] = {}
        for k, node in dag.steps.items():
            if k.kind != "traces":
                continue
            a = node.spec.args
            at = (str(a["eval"]), str(a["items"]))
            ns[at] = max(ns.get(at, 0), int(a["n"]))
            nodes.setdefault(at, []).append(node)
            key = str(node.result_key())
            if keys.setdefault(at, key) != key:
                raise ValueError(f"shard nodes of {at} resolve different result keys")
        return sorted((Target(e, i, n) for (e, i), n in ns.items()), key=lambda t: (t.eval_id, t.items)), keys, nodes
    except Exception as e:  # noqa: BLE001 - the tree may be mid-edit; the task table names the same nodes
        print(f"[plan] {PIPELINE} did not plan ({type(e).__name__}: {str(e)[:160]}); using configs/methods/_tasks.toml",
              file=sys.stderr)
    table = tomllib.loads((paths.configs_dir() / "methods" / "_tasks.toml").read_text())
    out = []
    for task, row in table.items():
        out += [Target(f"{task}@traces", "task_train", int(row["items_train"])),
                Target(f"{task}@traces", "task_val", int(row["items_heldout"]))]
    return sorted(out, key=lambda t: (t.eval_id, t.items)), {}, {}


# ------------------------------------------------------------------------------------------------- legacy files
def read_reason(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(header, rows by id) of an old reason result file (a later row of an id replaces an earlier one)."""
    header: dict[str, Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "settings" in obj and "id" not in obj:
            header = obj
        elif "id" in obj:
            rows[str(obj["id"])] = obj
    return header, rows


def trace_file(legacy: Path, task: str, items: str, budget: int) -> Path:
    """The unique old native ``full-*`` file of the 8B on ``<task>_task_<split>`` at seed 0 and ``max_new = budget``."""
    rel = f"{task}_task_{items.removeprefix('task_')}/native/{OLD_MODEL}"
    files: dict[str, Path] = {}
    for root in REASON_ROOTS:
        for p in sorted((legacy / root / rel).glob("full-*.jsonl")):
            if not p.name.endswith(".scores.jsonl"):
                files.setdefault(p.name, p)
    hits = []
    for p in files.values():
        with p.open() as f:
            st = json.loads(f.readline()).get("settings", {})
        if st.get("seed") == 0 and st.get("max_new") == budget and st.get("native") == "full":
            hits.append(p)
    if len(hits) != 1:
        raise FileNotFoundError(f"need exactly one {OLD_MODEL} trace file for {rel} (seed 0, max_new {budget}): {hits}")
    return hits[0]


def task_of(spec: EvalSpec) -> str:
    """The old bench-split stem of a traces eval (``kvt.evals.benches`` names the task split)."""
    task = get_bench(spec.bench).task
    if task is None:
        raise ValueError(f"{spec.id}: bench {spec.bench} has no task splits")
    return str(task)


# ------------------------------------------------------------------------------------------------- conversion
def settings_problems(spec: EvalSpec, st: Mapping[str, Any], rules: GlobalsConfig) -> list[str]:
    """Why an old file's settings differ from the eval's (empty = same seed, budget, sampling, thinking)."""
    want = plain(getattr(rules.sampling, str(spec.sampling)))
    bad = []
    if st.get("seed") != spec.seed:
        bad.append(f"seed {st.get('seed')} != {spec.seed}")
    if st.get("max_new") != spec.budget_first:
        bad.append(f"max_new {st.get('max_new')} != {spec.budget_first}")
    if {k: st.get("sampling", {}).get(k) for k in want} != want:
        bad.append(f"sampling {st.get('sampling')} != {want}")
    if (st.get("thinking") is not False) != bool(spec.thinking):
        bad.append(f"thinking {st.get('thinking')} != {spec.thinking}")
    return bad


def convert_row(r: Mapping[str, Any], item: BenchItem, ctx: RowContext, recv: ModelSpec, tok: Any,
                stops: frozenset[int], served: Mapping[str, str]) -> tuple[ResultRow | None, str]:
    """(the fresh row, "") of one old row, or (None, reason) when the current code would not have produced it."""
    spec = ctx.spec
    if r.get("gold") not in (None, "") and item.gold and str(r["gold"]) != str(item.gold):
        return None, "item"
    prompt = build_prompt(spec, item, recv, tok, qonly=False)
    if int(r["prompt_tokens"]) != len(prompt.ids) or int(r.get("context_tokens") or 0) != prompt.context_len:
        return None, "prompt"
    text, n, fin = str(r["text"]), int(r["gen_tokens"]), bool(r["finished"])
    ids = tuple(encode(tok, text))
    budget = int(spec.budget_first)   # type: ignore[arg-type]
    if (len(ids) != n or tok.decode(list(ids), skip_special_tokens=False) != text or n > budget
            or fin != (bool(ids) and ids[-1] in stops) or any(t in stops for t in ids[:-1])):
        return None, "ids"
    res = GenResult(row_id=f"{item.id}|first", ids=ids, text=text, finish="stop" if fin else "length",
                    prompt_tokens=len(prompt.ids), prompt_tokens_local=len(prompt.ids), gen_tokens=n, served=served)
    row = make_row(ctx, GenJob(item, prompt, None), res, "first", budget)
    if row.looped != bool(r.get("looped")) or row.think_closed != bool(r.get("think_closed")):
        return None, "derived"
    if out_of_budget(row) and n != budget:
        return None, "ids"
    return row, ""   # the sampler / seed stream is not checked (module doc)


def header(spec: EvalSpec, items: str, fields: Mapping[str, object], rkey: str, rules: GlobalsConfig) -> dict:
    """The result header a fresh traces step writes (``kvt.evals.run._open``; code_commit as the step passes it)."""
    import platform

    import torch
    import transformers

    env = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "tf": transformers.__version__, "torch": torch.__version__, "host": platform.node()}
    return plain(ResultHeader(format=RESULTS_FORMAT, result_key=rkey, eval_id=spec.id, bench=spec.bench,
                              bench_version=get_bench(spec.bench).version, items=items, protocol=spec.protocol(),
                              arm=fields, arm_label=receiver_arm(load_model(RECEIVER)).label, shard=None, n_shards=1,
                              code_commit="unknown", env=env, served_pin=None,
                              created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              globals=rules.part(*result_globals(spec))))   # type: ignore[arg-type]


def convert(t: Target, legacy: Path, *, apply: bool, planned: str | None, rules: GlobalsConfig, tok: Any) -> dict:
    """Convert one node; returns its report entry."""
    spec = load_evals().evals[t.eval_id]
    recv = load_model(RECEIVER)
    arm = receiver_arm(recv)
    fields = arm_fields(arm, {recv.name: recv})
    rkey = result_key(spec=spec, bench_version=get_bench(spec.bench).version, items=t.items, arm=fields, rules=rules)
    rel = paths.result_rel(spec.id, arm.path_segment(), rkey)
    rep: dict[str, Any] = {"eval": t.eval_id, "items": t.items, "n": t.n, "result_key": rkey, "relpath": rel,
                           "planned_key": planned, "key_match": planned is None or planned == rkey}
    path = trace_file(legacy, task_of(spec), t.items, int(spec.budget_first))   # type: ignore[arg-type]
    head, old = read_reason(path)
    rep["legacy_file"] = str(path)
    rep["legacy_rows"] = len(old)
    wanted = wanted_items(spec.id, eval_items(spec, get_bench(spec.bench), t.items, None, rules=rules), t.n,
                          shard=None, n_shards=1)
    by_id = {it.id: it for it in wanted}
    reasons: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    bad = settings_problems(spec, head.get("settings", {}), rules)
    if recv.revision != OLD_REVISION:
        bad.append(f"revision {OLD_REVISION} != {recv.revision}")
    rows: list[ResultRow] = []
    reasons_old_sampler = 0
    if bad:
        reasons["settings"] = len(old)
        rep["settings_problems"] = bad
    else:
        fmt = for_spec(recv, tok)
        ctx = RowContext(spec=spec, arm=arm, rules=rules, fmt=fmt, keep_ids=True)
        stops = stop_ids(fmt, tok)
        served = {"revision": recv.revision, "gpu": "unknown", "tf": "unknown", "torch": "unknown"}
        for rid, r in old.items():
            item = by_id.get(rid)
            if item is None:
                reasons["not_wanted"] += 1
                continue
            row, why = convert_row(r, item, ctx, recv, tok, stops, served)
            if row is None:
                reasons[why] += 1
                if len(examples.setdefault(why, [])) < 3:
                    examples[why].append(rid)
            else:
                rows.append(row)
                if r.get("sampler") != rules.sampling.sampler:
                    reasons_old_sampler += 1
    order = {it.id: i for i, it in enumerate(wanted)}
    rows.sort(key=lambda x: order[x.id])
    rep.update(reused=len(rows), rejected=dict(reasons), rejected_examples=examples, to_generate=len(wanted) - len(rows),
               reused_old_sampler=reasons_old_sampler)
    if apply and rows:
        base = paths.hot(rel)
        with RowLog(base, header(spec, t.items, fields, rkey, rules)) as log:
            have = log.rows()
            for row in rows:
                if row.rid not in have:
                    log.append(row.to_json())
        _, stored = read_with_shards(base)
        rep["stored_rows"] = len(stored)
        rep["missing_after"] = sum(f"{it.id}|first" not in stored for it in wanted)
    return rep


def node_state(node: Any) -> dict[str, object]:
    """What the pipeline's traces (shard) node sees on the hot tree: done(), and how many of its wanted items have
    no first-pass row (exactly what its run generates; ``kvt.evals.run._open``: todo = wanted - present)."""
    body = node.body()
    _, stored = read_with_shards(body.base())
    wanted = body.wanted()
    return {"node": str(node.key), "outputs": list(body.outputs()), "wanted": len(wanted), "done": body.done(),
            "to_generate": sum(f"{it.id}|first" not in stored for it in wanted)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--legacy", type=Path, required=True, help="the old kvt store root (read only)")
    ap.add_argument("--apply", action="store_true", help="write the result files under $KVT_HOT")
    ap.add_argument("--report", type=Path, help="write the JSON report here")
    a = ap.parse_args(argv)
    from kvt.models.registry import load_tokenizer

    rules = load_globals()
    tok = load_tokenizer(load_model(RECEIVER))
    targets, planned, nodes = planned_targets()
    report = []
    for t in targets:
        try:
            rep = convert(t, a.legacy, apply=a.apply, planned=planned.get((t.eval_id, t.items)), rules=rules, tok=tok)
        except FileNotFoundError as e:
            rep = {"eval": t.eval_id, "items": t.items, "n": t.n, "error": str(e)}
        if a.apply:
            rep["nodes"] = [node_state(n) for n in nodes.get((t.eval_id, t.items), [])]
        report.append(rep)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("legacy_file",)}))
    if a.report:
        a.report.write_text(json.dumps(report, indent=1))
    return 0 if all("error" not in r and r.get("key_match", True) for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
