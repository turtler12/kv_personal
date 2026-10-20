"""Legacy policy answers -> answer sets ``policy/<receiver>/<answers_key>/`` (SCHEMAS.md section 4).

* **Local group stores** (Qwen / Mistral / ERNIE, ``policy_answers/<M>/cap<N>/``: one store JSON per thinking group +
  ``manifest.json``, written by ``tools/policy_answers_manifest.py``). Each store row is the receiver's turn for one
  prompt row in the old fit order (train = prompt rows ``n_heldout..``, then held-out = rows ``0..n_heldout-1``),
  sampled from ``item_seed(0, str(fit index))``. Migrated: ``index_rule = "legacy_fit_order(n_train=..,n_heldout=..)"``
  with the fit index written per row (critic #8), the recipe's ``cap`` / ``sampling``, backend ``hf``. The prompt ids
  are re-built by the new code (``kvt.gen.answers.prompt_ids``: head + context + instruction, then the tail of the
  row's flag) and checked against the store's FILE NAME key, which hashes the exact old prompt ids, seeds, sampling,
  stop ids and turn cap (:func:`kvt.migrate.legacy.policy_store_key`): a migrated set is bit-identical training data
  or the conversion fails.
* **The GLM contract** (``KVT_GLM5_POLICY`` = ``glm5.3_cap1024.json`` + ``.manifest.json``, ``tools/or_native.py
  policy-package``): turns keyed by prompt-set position, all thinking on (GLM-5.3 is ``always``), requested with
  ``item_seed(0, str(position)) % (2**31 - 1)``, split over two pinned endpoints (manifest ``row_provider``). Migrated:
  ``index_rule = "prompt_order"``, the provider seed rule and the backend ``{"kind": "legacy-multi-provider",
  "endpoints": [identity, ...]}`` the pair declares in ``backends.legacy["answers"]`` (rows keep their provider).

A store whose turns were cut from a longer cap (the 8B set: ``truncated_from``) is filed under the ORIGINAL cap with the
note ``answers truncated from cap <N>`` (SCHEMAS.md: the recipe names it by ``answers_cap``); the cut turns end as
``finish = "length"``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.config import keys
from kvt.config.schema import BackendId, ModelSpec, OpenRouterEndpoint, Sampling
from kvt.data.base import PromptRow, PromptSet
from kvt.gen.answers import (
    PROMPT_ORDER,
    ROWS_FORMAT,
    flag_key,
    prompt_ids,
    seed_rule,
    thinking_of,
)
from kvt.gen.base import ANSWERS_FORMAT, AnswerRow, AnswerSetHeader
from kvt.migrate.legacy import (
    LegacyFormatError,
    parse_store_name,
    policy_store_key,
    read_policy_store,
)
from kvt.models import chat
from kvt.store.atomic import read_json, write_json_atomic
from kvt.store.rowlog import RowLog

LEGACY_BACKEND = "legacy-multi-provider"


class AnswerMigrationError(ValueError):
    """A legacy answer store does not reproduce under the new prompt / header rules."""


def legacy_fit_order_rule(n_train: int, n_heldout: int) -> str:
    return f"legacy_fit_order(n_train={n_train},n_heldout={n_heldout})"


def fit_index(position: int, *, n_train: int, n_heldout: int) -> int:
    """The old fit index of prompt-set position ``position`` (train rows first, then the held-out rows)."""
    if position >= n_heldout + n_train or position < 0:
        raise AnswerMigrationError(f"prompt position {position} outside the {n_heldout} + {n_train} fit rows")
    return position - n_heldout if position >= n_heldout else n_train + position


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def make_header(receiver: ModelSpec, tok: Any, *, backend: Mapping[str, object], seed: Mapping[str, object],
                prompt_set: PromptSet, cap: int, sampling: Mapping[str, Sampling], index_rule: str,
                notes: Sequence[str]) -> AnswerSetHeader:
    """The header of a migrated set; for an ``hf`` backend identical to ``kvt.gen.answers.plan_header`` (+ notes). A
    legacy multi-provider backend is a plain identity mapping (it is hashed into answers_key like a BackendId's)."""
    fmt = chat.for_spec(receiver)
    tails = {flag_key(t): tuple(chat.tail_ids(fmt, tok, t)) for t in (True, False)}
    stop = tuple(sorted(chat.stop_ids(fmt, tok)))
    key = keys.answers_key(receiver=receiver, prompt_set=prompt_set.name, prompt_sha=prompt_set.sha, cap=cap,
                           sampling=sampling, thinking_rule=receiver.thinking, stop_ids=stop, seed_rule=seed,
                           backend=backend)
    return AnswerSetHeader(format=ANSWERS_FORMAT, receiver=receiver.name, receiver_identity=receiver.identity(),
                           prompt_set=prompt_set.name, prompt_sha=prompt_set.sha, cap=cap, sampling=dict(sampling),
                           thinking_rule=receiver.thinking, chat=receiver.chat,
                           chat_options=dict(receiver.chat_options), tail_ids=tails, stop_ids=stop,
                           seed_rule=dict(seed), index_rule=index_rule, backend=dict(backend), answers_key=key,
                           notes=tuple(notes), created=_now())


@dataclass(frozen=True)
class MigratedSet:
    """A converted answer set (not yet written): header, rows in prompt order, the index map, report counts."""

    header: AnswerSetHeader
    rows: tuple[AnswerRow, ...]
    seed_index: Mapping[str, int]
    report: Mapping[str, object]


def _row(header: AnswerSetHeader, prow: PromptRow, ids: Sequence[int], tok: Any, *, seed_index: int,
         prompt: Sequence[int], served: Mapping[str, str]) -> AnswerRow:
    """One AnswerRow; a turn ends ``stop`` iff its last id is a stop id (a turn cut at a cap never ends in one)."""
    flag = thinking_of(header.thinking_rule, prow.thinking)
    stopped = bool(ids) and ids[-1] in header.stop_ids
    return AnswerRow(rid=prow.id, seed_index=seed_index, prompt_sha=keys.h16(list(prompt)), thinking=flag,
                     ids=tuple(int(i) for i in ids), text=tok.decode(list(ids), skip_special_tokens=False),
                     finish="stop" if stopped else "length", prompt_tokens=len(prompt), gen_tokens=len(ids),
                     served=dict(served))


def _sampling_dict(s: Sampling) -> dict[str, object]:
    return {"temperature": s.temperature, "top_p": s.top_p, "top_k": s.top_k}


# ------------------------------------------------------------------------------------------------- local stores
def convert_group_stores(*, receiver: ModelSpec, tok: Any, prompt_set: PromptSet, store_dir: Path, cap: int,
                         sampling: Mapping[str, Sampling], served: Mapping[str, str]) -> MigratedSet:
    """A ``policy_answers/<M>/cap<N>/`` directory (module doc). ``cap`` = the set's generation cap (tail + turn; the
    original cap for a truncated store), ``sampling`` = the recipe's answers sampling, ``served`` = the provenance
    recorded per row (legacy local rows: the receiver revision; GPU / versions as far as the manifest knows them)."""
    man = read_json(Path(store_dir) / "manifest.json")
    if not isinstance(man, dict) or "store_files" not in man:
        raise LegacyFormatError(f"{store_dir}/manifest.json: not a policy-answers manifest")
    n_tr, n_he = int(man["n_train_rows"]), int(man["n_heldout_rows"])
    if n_tr + n_he > len(prompt_set.rows):
        raise AnswerMigrationError(f"{store_dir}: {n_tr + n_he} fit rows, prompt set {prompt_set.name} has "
                                   f"{len(prompt_set.rows)}")
    truncated = sorted({str(f.get("truncated_from")) for f in man["store_files"] if f.get("truncated_from")}
                       | ({str(man["truncated_from"])} if man.get("truncated_from") else set()))
    notes = []
    for t in truncated:
        m = re.search(r"(\d+)", t)
        notes.append(f"answers truncated from cap {m.group(1) if m else t}")
    rule = legacy_fit_order_rule(n_tr, n_he)
    header = make_header(receiver, tok, backend=BackendId(kind="hf").identity(), seed=seed_rule(BackendId(kind="hf")),
                         prompt_set=prompt_set, cap=cap, sampling=sampling, index_rule=rule, notes=notes)
    rows: dict[str, AnswerRow] = {}
    index: dict[str, int] = {}
    checked: list[dict[str, object]] = []
    for f in man["store_files"]:
        path = Path(store_dir) / f["name"]
        rec = read_policy_store(path)
        name = parse_store_name(f["name"])
        flag_group = bool(f["thinking"])
        conts = rec["continuations"]
        corpus_idx = [int(c) for c in f["row_corpus_index"]]
        if len(conts) != len(corpus_idx) or [str(r) for r in f["row_ids"]] != [prompt_set.rows[c].id for c in corpus_idx]:
            raise AnswerMigrationError(f"{path}: manifest row ids do not match prompt set {prompt_set.name} positions")
        flags = {thinking_of(header.thinking_rule, prompt_set.rows[c].thinking) for c in corpus_idx}
        tail = header.tail_ids[flag_key(next(iter(flags)))] if len(flags) == 1 else None
        if tail is None:
            raise AnswerMigrationError(f"{path}: rows of one store resolve to both thinking flags")
        turn_cap = int(rec["cont_len"])
        if turn_cap + len(tail) != cap and not rec.get("truncated_from"):
            raise AnswerMigrationError(f"{path}: turn cap {turn_cap} + tail {len(tail)} != set cap {cap}")
        want = _sampling_dict(sampling[flag_key(next(iter(flags)))])
        if dict(rec["sampling"]) != want:
            raise AnswerMigrationError(f"{path}: sampling {rec['sampling']} != the recipe's {want}")
        if sorted(int(t) for t in rec["stop"]) != sorted(header.stop_ids):
            raise AnswerMigrationError(f"{path}: stop ids {rec['stop']} != the chat format's {list(header.stop_ids)}")
        fit = [fit_index(c, n_train=n_tr, n_heldout=n_he) for c in corpus_idx]
        prompts = [prompt_ids(header, prompt_set.rows[c], tok) for c in corpus_idx]
        key = policy_store_key(str(rec["decode"]), prompts, turn_cap, seed=int(rec["seed"]), sampling=rec["sampling"],
                               stop_ids=rec["stop"], item_keys=[str(i) for i in fit])
        if key != name["key"]:
            raise AnswerMigrationError(f"{path}: the re-built prompts do not reproduce the store key ({key} != "
                                       f"{name['key']}): prompt ids, seeds or settings differ from the old fit")
        for c, i, p, turn in zip(corpus_idx, fit, prompts, conts, strict=True):
            prow = prompt_set.rows[c]
            rows[prow.id] = _row(header, prow, turn, tok, seed_index=i, prompt=p, served=served)
            index[prow.id] = i
        checked.append({"file": f["name"], "rows": len(conts), "thinking": flag_group, "turn_cap": turn_cap,
                        "store_key": key, "truncated_from": rec.get("truncated_from")})
    missing = [prompt_set.rows[c].id for c in range(n_tr + n_he) if prompt_set.rows[c].id not in rows]
    if missing:
        raise AnswerMigrationError(f"{store_dir}: {len(missing)} fit rows without a turn (e.g. {missing[:3]})")
    order = [r.id for r in prompt_set.rows[: n_tr + n_he]]
    return MigratedSet(header=header, rows=tuple(rows[i] for i in order), seed_index=index,
                       report={"source": str(store_dir), "files": checked, "rows": len(rows),
                               "stopped": sum(r.finish == "stop" for r in rows.values())})


# ------------------------------------------------------------------------------------------------- GLM contract
def endpoint_of_tag(tag: str, endpoints: Mapping[str, OpenRouterEndpoint], model: str) -> OpenRouterEndpoint:
    """The named endpoint of an old provider tag (``"z-ai/fp8"`` = provider / quantization) for ``model``."""
    prov, _, quant = tag.strip().partition("/")
    hits = [e for e in endpoints.values() if e.model == model and e.provider == prov and e.quantization == quant]
    if len(hits) != 1:
        raise AnswerMigrationError(f"provider tag {tag!r}: {len(hits)} endpoints of {model} match (declare it in "
                                   f"configs/openrouter.toml)")
    return hits[0]


def legacy_backend(endpoint_names: Sequence[str], endpoints: Mapping[str, OpenRouterEndpoint]) -> dict[str, object]:
    """``{"kind": "legacy-multi-provider", "endpoints": [identity, ...]}`` in the declared order (SCHEMAS.md 4)."""
    return {"kind": LEGACY_BACKEND, "endpoints": [endpoints[n].identity() for n in endpoint_names]}


def backend_of_endpoints(used: Sequence[OpenRouterEndpoint], declared: Sequence[str] | None,
                         endpoints: Mapping[str, OpenRouterEndpoint]) -> dict[str, object]:
    """The backend identity of migrated rows served by ``used`` endpoints. An artifact the pair declares in
    ``backends.legacy`` IS that legacy multi-provider set (every file of it, whichever of the declared endpoints served
    it; the rows keep their own provider); otherwise one endpoint -> its BackendId identity, and rows mixing endpoints
    without a declaration are refused."""
    names = sorted({e.name for e in used})
    if declared:
        extra = sorted(set(names) - set(declared))
        if extra:
            raise AnswerMigrationError(f"rows served by {extra}, outside the declared legacy set {list(declared)}")
        return legacy_backend(declared, endpoints)
    if len(names) == 1:
        return BackendId(kind="openrouter", endpoint=used[0]).identity()
    raise AnswerMigrationError(f"rows mix endpoints {names}; the pair must declare them in backends.legacy")


def convert_glm_contract(*, receiver: ModelSpec, tok: Any, prompt_set: PromptSet, contract: Path, cap: int,
                         sampling: Mapping[str, Sampling], endpoints: Mapping[str, OpenRouterEndpoint],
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
    seed = {"fn": "provider", "request_seed": "item_seed(0, str(seed_index)) % (2**31 - 1)"}
    notes = [f"{LEGACY_BACKEND}: " + " + ".join(f"{endpoints[n].provider}/{endpoints[n].quantization}"
                                                for n in declared)] if declared else []
    header = make_header(receiver, tok, backend=backend, seed=seed, prompt_set=prompt_set, cap=cap,
                         sampling=sampling, index_rule=PROMPT_ORDER, notes=notes)
    if list(header.tail_ids["think"]) != [int(t) for t in man["tail_ids"]]:
        raise AnswerMigrationError(f"{contract}: tail ids {man['tail_ids']} != the chat format's "
                                   f"{list(header.tail_ids['think'])}")
    if sorted(int(t) for t in man["stop_ids"]) != sorted(header.stop_ids):
        raise AnswerMigrationError(f"{contract}: stop ids {man['stop_ids']} != {list(header.stop_ids)}")
    slugs = [str(s) for s in man.get("served_models") or []]
    turn_cap = cap - len(header.tail_ids["think"])
    rows, index = [], {}
    for pos in range(len(rec["rows"])):
        prow = prompt_set.rows[pos]
        if not thinking_of(header.thinking_rule, prow.thinking):
            raise AnswerMigrationError(f"{contract}: the GLM contract is all thinking-on; {receiver.name} resolves "
                                       f"row {prow.id} to off (thinking rule {header.thinking_rule})")
        turn = [int(x) for x in rec["rows"][str(pos)]]
        if len(turn) > turn_cap:
            raise AnswerMigrationError(f"{contract}: row {pos} has {len(turn)} > {turn_cap} turn tokens")
        ep = used[tags[str(pos)]]
        served = {"slug": slugs[0] if len(slugs) == 1 else "unknown", "provider": ep.provider,
                  "quantization": ep.quantization}
        p = prompt_ids(header, prow, tok)
        rows.append(_row(header, prow, turn, tok, seed_index=pos, prompt=p, served=served))
        index[prow.id] = pos
    return MigratedSet(header=header, rows=tuple(rows), seed_index=index,
                       report={"source": str(contract), "rows": len(rows), "endpoints": sorted(e.name for e in
                                                                                             used.values()),
                               "rows_per_endpoint": {used[t].name: list(tags.values()).count(t) for t in used},
                               "stopped": sum(r.finish == "stop" for r in rows)})


# ------------------------------------------------------------------------------------------------- write / verify
def write_set(ms: MigratedSet, *, root: Path | None = None) -> Path:
    """header.json, index_map.json and rows.jsonl under hot (``root`` overrides for tests); returns the set dir.
    An existing set must have the same key and rows (re-running a migration is a no-op)."""
    h = ms.header
    base = (Path(root) if root is not None else paths.hot_root()) / paths.policy_rel(h.receiver, h.answers_key)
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
            if r.rid in have:
                if have[r.rid] != row:
                    raise AnswerMigrationError(f"{base}: stored row {r.rid} differs from the migrated one")
                continue
            log.append(row)
    return base
