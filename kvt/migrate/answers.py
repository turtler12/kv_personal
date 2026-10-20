"""Legacy policy answers -> answer sets ``policy/<receiver>/<answers_key>/`` (SCHEMAS.md section 4), keyed by the new
``answers_key`` (globals ``sampling`` + ``reask``, prompt CONTENT sha).

* **Local group stores** (Qwen / Mistral / ERNIE, ``policy_answers/<M>/cap<N>/``: one store JSON per thinking group +
  ``manifest.json``). Each store row is the receiver's turn for one prompt row in the old fit order (train = prompt
  rows ``n_heldout..``, then held-out = rows ``0..n_heldout-1``), sampled from ``item_seed(0, str(fit index))``.
  Migrated: ``index_rule = "legacy_fit_order(n_train=..,n_heldout=..)"`` with the fit index per row (critic #8),
  backend ``hf``, header = :func:`kvt.gen.answers.plan_header`. The prompt ids are re-built by the new code
  (:func:`kvt.gen.answers.prompt_ids`) and checked against the store's FILE NAME key, which hashes the exact old prompt
  ids, seeds, sampling, stop ids and turn cap (:func:`kvt.migrate.legacy.policy_store_key`): a migrated set is
  bit-identical training data or the conversion fails. The stored sampling must equal ``rules.sampling``.
* **The GLM contract** (``glm5.3_cap1024.json`` + ``.manifest.json``): turns keyed by prompt-set position, thinking on
  (GLM-5.3 is ``always``), requested with the provider seed rule, split over the endpoints of the manifest's
  ``row_provider``. Migrated: ``index_rule = "prompt_order"`` and the backend the pair declares in
  ``backends.legacy["answers"]`` (``BackendId.legacy_set``; rows keep their provider).

A store whose turns were cut from a longer cap (the 8B set: ``truncated_from``) is filed under the ORIGINAL cap with the
note ``answers truncated from cap <N>``; the cut turns end as ``finish = "length"``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.config import keys
from kvt.config.schema import BackendId, GlobalsConfig, ModelSpec, OpenRouterEndpoint
from kvt.data.base import PromptRow, PromptSet
from kvt.gen.answers import PROMPT_ORDER, ROWS_FORMAT, flag_key, plan_header, prompt_ids
from kvt.gen.base import AnswerRow, AnswerSetHeader
from kvt.migrate.legacy import LegacyFormatError, parse_store_name, policy_store_key, read_policy_store
from kvt.models.thinking import prompt_row_thinking
from kvt.store.atomic import read_json, write_json_atomic
from kvt.store.rowlog import RowLog


class AnswerMigrationError(ValueError):
    """A legacy answer store does not reproduce under the new prompt / header rules."""


def fit_index(position: int, *, n_train: int, n_heldout: int) -> int:
    """The old fit index of prompt-set position ``position`` (train rows first, then the held-out rows)."""
    if position >= n_heldout + n_train or position < 0:
        raise AnswerMigrationError(f"prompt position {position} outside the {n_heldout} + {n_train} fit rows")
    return position - n_heldout if position >= n_heldout else n_train + position


def make_header(receiver: ModelSpec, tok: Any, *, backend: BackendId, prompt_set: PromptSet, cap: int,
                index_rule: str, rules: GlobalsConfig, notes: Sequence[str]) -> AnswerSetHeader:
    """The header of a migrated set: :func:`plan_header`'s; a legacy multi-provider backend is planned with its first
    endpoint's seed rule, then filed under the legacy identity (re-keyed)."""
    gen = backend if backend.kind != "legacy" else BackendId(kind="openrouter", endpoint=backend.endpoints[0])
    h = plan_header(receiver, gen, prompt_set=prompt_set.name, prompt_sha=prompt_set.sha, cap=cap,
                    index_rule=index_rule, rules=rules, tok=tok)
    if backend.kind == "legacy":
        ident = backend.identity()
        key = keys.answers_key(receiver=receiver, prompt_sha=h.prompt_sha, cap=cap, thinking_rule=h.thinking_rule,
                               stop_ids=h.stop_ids, seed_rule=h.seed_rule, index_rule=index_rule, backend=ident,
                               rules=rules)
        h = replace(h, backend=ident, answers_key=key)
    return replace(h, notes=tuple(notes))


@dataclass(frozen=True)
class MigratedSet:
    """A converted answer set (not yet written): header, rows in prompt order, the index map, report counts."""

    header: AnswerSetHeader
    rows: tuple[AnswerRow, ...]
    seed_index: Mapping[str, int]
    report: Mapping[str, object]


def _row(header: AnswerSetHeader, prow: PromptRow, ids: Sequence[int], tok: Any, *, thinking: bool, seed_index: int,
         served: Mapping[str, str]) -> AnswerRow:
    """One AnswerRow; a turn ends ``stop`` iff its last id is a stop id (a turn cut at a cap never ends in one)."""
    prompt = prompt_ids(header, prow, tok, thinking=thinking)
    return AnswerRow(rid=prow.id, seed_index=seed_index, prompt_sha=keys.h16(list(prompt)), thinking=thinking,
                     ids=tuple(int(i) for i in ids), text=tok.decode(list(ids), skip_special_tokens=False),
                     finish="stop" if ids and ids[-1] in header.stop_ids else "length", prompt_tokens=len(prompt),
                     gen_tokens=len(ids), served=dict(served))


# ------------------------------------------------------------------------------------------------- local stores
def convert_group_stores(*, receiver: ModelSpec, tok: Any, prompt_set: PromptSet, store_dir: Path, cap: int,
                         rules: GlobalsConfig, served: Mapping[str, str]) -> MigratedSet:
    """A ``policy_answers/<M>/cap<N>/`` directory (module doc). ``cap`` = the set's generation cap (tail + turn; the
    original cap for a truncated store), ``served`` = the provenance recorded per row."""
    man = read_json(Path(store_dir) / "manifest.json")
    if not isinstance(man, dict) or "store_files" not in man:
        raise LegacyFormatError(f"{store_dir}/manifest.json: not a policy-answers manifest")
    n_tr, n_he = int(man["n_train_rows"]), int(man["n_heldout_rows"])
    if n_tr + n_he > len(prompt_set.rows):
        raise AnswerMigrationError(f"{store_dir}: {n_tr + n_he} fit rows, prompt set has {len(prompt_set.rows)}")
    hf = BackendId(kind="hf")
    header = make_header(receiver, tok, backend=hf, prompt_set=prompt_set, cap=cap, rules=rules,
                         index_rule=f"legacy_fit_order(n_train={n_tr},n_heldout={n_he})", notes=())
    cut: set[str] = set()
    rows: dict[str, AnswerRow] = {}
    index: dict[str, int] = {}
    checked: list[dict[str, object]] = []
    for f in man["store_files"]:
        path = Path(store_dir) / f["name"]
        rec = read_policy_store(path)
        corpus_idx = [int(c) for c in f["row_corpus_index"]]
        conts = rec["continuations"]
        if len(conts) != len(corpus_idx) or [str(r) for r in f["row_ids"]] != [prompt_set.rows[c].id for c in corpus_idx]:
            raise AnswerMigrationError(f"{path}: manifest row ids do not match the prompt set positions")
        flags = {prompt_row_thinking(prompt_set.rows[c].thinking, receiver, hf, None) for c in corpus_idx}
        if len(flags) != 1:
            raise AnswerMigrationError(f"{path}: rows of one store resolve to both thinking flags")
        flag = flags.pop()
        tail = header.tail_ids[flag_key(flag)]
        turn_cap = int(rec["cont_len"])
        if rec.get("truncated_from"):   # the source store file it was cut from: its name carries the cap
            name = Path(str(rec["truncated_from"])).name
            cut.add(parse_store_name(name)["cap"] if name.endswith(".json") else name)
        elif turn_cap + len(tail) != cap:
            raise AnswerMigrationError(f"{path}: turn cap {turn_cap} + tail {len(tail)} != set cap {cap}")
        if dict(rec["sampling"]) != keys.plain(header.sampling[flag_key(flag)]):
            raise AnswerMigrationError(f"{path}: sampling {rec['sampling']} != globals sampling "
                                       f"{keys.plain(header.sampling[flag_key(flag)])}")
        if sorted(int(t) for t in rec["stop"]) != sorted(header.stop_ids):
            raise AnswerMigrationError(f"{path}: stop ids {rec['stop']} != the chat format's {list(header.stop_ids)}")
        fit = [fit_index(c, n_train=n_tr, n_heldout=n_he) for c in corpus_idx]
        prompts = [prompt_ids(header, prompt_set.rows[c], tok, thinking=flag) for c in corpus_idx]
        key = policy_store_key(str(rec["decode"]), prompts, turn_cap, seed=int(rec["seed"]), sampling=rec["sampling"],
                               stop_ids=rec["stop"], item_keys=[str(i) for i in fit])
        if key != parse_store_name(f["name"])["key"]:
            raise AnswerMigrationError(f"{path}: the re-built prompts do not reproduce the store key ({key}): prompt "
                                       "ids, seeds or settings differ from the old fit")
        for c, i, turn in zip(corpus_idx, fit, conts, strict=True):
            prow = prompt_set.rows[c]
            rows[prow.id] = _row(header, prow, turn, tok, thinking=flag, seed_index=i, served=served)
            index[prow.id] = i
        checked.append({"file": f["name"], "rows": len(conts), "thinking": flag, "turn_cap": turn_cap,
                        "truncated_from": rec.get("truncated_from")})
    order = [r.id for r in prompt_set.rows[: n_tr + n_he]]
    missing = [i for i in order if i not in rows]
    if missing:
        raise AnswerMigrationError(f"{store_dir}: {len(missing)} fit rows without a turn (e.g. {missing[:3]})")
    header = replace(header, notes=tuple(f"answers truncated from cap {c}" for c in sorted(cut)))
    return MigratedSet(header=header, rows=tuple(rows[i] for i in order), seed_index=index,
                       report={"files": checked, "stopped": sum(r.finish == "stop" for r in rows.values())})


# ------------------------------------------------------------------------------------------------- GLM contract
def endpoint_of_tag(tag: str, endpoints: Mapping[str, OpenRouterEndpoint], model: str) -> OpenRouterEndpoint:
    """The named endpoint of an old provider tag (``"z-ai/fp8"`` = provider / quantization) for ``model``."""
    prov, _, quant = tag.strip().partition("/")
    hits = [e for e in endpoints.values() if e.model == model and e.provider == prov and e.quantization == quant]
    if len(hits) != 1:
        raise AnswerMigrationError(f"provider tag {tag!r}: {len(hits)} endpoints of {model} match (declare it in "
                                   "configs/openrouter.toml)")
    return hits[0]


def backend_of_endpoints(used: Sequence[OpenRouterEndpoint], declared: Sequence[str] | None,
                         endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
    """The backend of migrated rows served by ``used``: the pair's declared legacy set (``backends.legacy``; every file
    of it, whichever declared endpoints served it), else the one endpoint; undeclared mixes are refused."""
    names = sorted({e.name for e in used})
    if declared:
        extra = sorted(set(names) - set(declared))
        if extra:
            raise AnswerMigrationError(f"rows served by {extra}, outside the declared legacy set {list(declared)}")
        return BackendId.legacy_set(declared, endpoints)
    if len(names) == 1:
        return BackendId(kind="openrouter", endpoint=used[0])
    raise AnswerMigrationError(f"rows mix endpoints {names}; the pair must declare them in backends.legacy")


def convert_glm_contract(*, receiver: ModelSpec, tok: Any, prompt_set: PromptSet, contract: Path, cap: int,
                         rules: GlobalsConfig, endpoints: Mapping[str, OpenRouterEndpoint],
                         declared: Sequence[str] | None) -> MigratedSet:
    """The GLM-5.3 contract file + its ``.manifest.json`` (module doc)."""
    rec = read_json(Path(contract))
    man = read_json(Path(str(contract) + ".manifest.json"))
    if not isinstance(rec, dict) or not isinstance(man, dict) or "rows" not in rec:
        raise LegacyFormatError(f"{contract}: not a GLM policy contract (+ manifest)")
    if int(rec["cont_len"]) != cap:
        raise AnswerMigrationError(f"{contract}: cont_len {rec['cont_len']} != set cap {cap}")
    tags = {str(i): str(v).split(" (")[0] for i, v in man["row_provider"].items()}
    used = {t: endpoint_of_tag(t, endpoints, receiver.name) for t in sorted(set(tags.values()))}
    backend = backend_of_endpoints(list(used.values()), declared, endpoints)
    notes = ["legacy-multi-provider: " + " + ".join(f"{e.provider}/{e.quantization}" for e in backend.endpoints)
             ] if backend.kind == "legacy" else []
    header = make_header(receiver, tok, backend=backend, prompt_set=prompt_set, cap=cap, index_rule=PROMPT_ORDER,
                         rules=rules, notes=notes)
    if list(header.tail_ids["think"]) != [int(t) for t in man["tail_ids"]]:
        raise AnswerMigrationError(f"{contract}: tail ids {man['tail_ids']} != {list(header.tail_ids['think'])}")
    if sorted(int(t) for t in man["stop_ids"]) != sorted(header.stop_ids):
        raise AnswerMigrationError(f"{contract}: stop ids {man['stop_ids']} != {list(header.stop_ids)}")
    slugs = [str(s) for s in man.get("served_models") or []]
    turn_cap = cap - len(header.tail_ids["think"])
    rows, index = [], {}
    for pos in range(len(rec["rows"])):
        prow = prompt_set.rows[pos]
        if not prompt_row_thinking(prow.thinking, receiver, backend, None):
            raise AnswerMigrationError(f"{contract}: the contract is all thinking-on; row {prow.id} resolves to off")
        turn = [int(x) for x in rec["rows"][str(pos)]]
        if len(turn) > turn_cap:
            raise AnswerMigrationError(f"{contract}: row {pos} has {len(turn)} > {turn_cap} turn tokens")
        ep = used[tags[str(pos)]]
        served = {"slug": slugs[0] if len(slugs) == 1 else "unknown", "provider": ep.provider,
                  "quantization": ep.quantization}
        rows.append(_row(header, prow, turn, tok, thinking=True, seed_index=pos, served=served))
        index[prow.id] = pos
    return MigratedSet(header=header, rows=tuple(rows), seed_index=index,
                       report={"rows_per_endpoint": {used[t].name: list(tags.values()).count(t) for t in used},
                               "stopped": sum(r.finish == "stop" for r in rows)})


# ------------------------------------------------------------------------------------------------- write
def write_set(ms: MigratedSet, *, root: Path) -> Path:
    """header.json, index_map.json and rows.jsonl under ``root``; returns the set dir. An existing set must have the
    same key and rows (re-running a migration is a no-op)."""
    h = ms.header
    base = Path(root) / paths.policy_rel(h.receiver, h.answers_key)
    head_path = base / "header.json"
    if head_path.exists():
        stored = read_json(head_path)
        if not isinstance(stored, dict) or stored.get("answers_key") != h.answers_key:
            raise AnswerMigrationError(f"{head_path}: another set lives here")
    else:
        write_json_atomic(head_path, keys.plain(h))
    write_json_atomic(base / "index_map.json", {"rule": h.index_rule, "seed_index": dict(ms.seed_index)})
    with RowLog(base / "rows.jsonl", {"format": ROWS_FORMAT, "answers_key": h.answers_key}) as log:
        have = log.rows()
        for r in ms.rows:
            row = keys.plain(r)
            if r.rid not in have:
                log.append(row)
            elif have[r.rid] != row:
                raise AnswerMigrationError(f"{base}: stored row {r.rid} differs from the migrated one")
    return base
