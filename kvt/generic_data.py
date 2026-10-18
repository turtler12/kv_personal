"""GENERIC (not eval-matched) training data from five source families: the G1 base pool ``domain:generic-mix`` and the
G2 self-study stage-2 corpus ``reasoning:generic-selfstudy`` (2026-10-16).

Families (= strata, in this pattern order) and their pinned sources (raw files on LOCAL disk, ``$KVT_GEN_RAW``,
default ``/root/gen_raw``; ``python -m kvt.generic_data fetch`` downloads / copies them once):

  code      codeparrot/github-code-clean @ c48d40f9 (apache-2.0 dataset; per-file repo_name / path / license), parquet
            shards 0 + 1 (of 880), language Python, permissive file licenses only (PERMISSIVE). The shards are
            FILE-shuffled (median 1 Python file per repo per shard), so a "repo" here is the files of that repo present
            in the two shards: files are grouped by repo (header ``# file: <repo>/<path>``), repos kept contiguous.
            Repos whose name equals a DevEval project basename (case-insensitive) are excluded.
  dialogue  lytang/MeetingBank-transcript @ f9666c25 (US city-council meetings, cc-by-nc-sa-4.0): the agenda-item
            segments of all three csv splits grouped by meeting (``meeting_id`` minus its item suffix), csv order. No
            AMI / ICSI / parliament material (QMSum's sources). nbroad/mediasum (4.3 GB) is not used.
  web       FineWeb-Edu long docs (``kvt.fineweb_long`` pool rows250k-2250k, sha256 a3eac51c), MINUS the first
            BASE_EXCLUDE (232) docs reaching 32,768 tokens in the canonical selection-key order: a superset of every
            pool doc a FineWeb 32k base with 232 docs (rc-3ba4e6d11ff0: 200 + 32, pool:rows250k-2250k) can have used.
  puzzle    open-thoughts/OpenThoughts-114k @ bd093c39 (apache-2.0) metadata shards 0 + 11, domains math / biology /
            physics / chemistry / puzzle (riddle_sense) -- problem + DeepSeek solution; K-and-K/knights-and-knaves
            @ 2f685479 (cc-by-nc-sa-4.0) train people3-8; hitachi-nlp/FLD.v2 @ 7ead9a04 (default config, train).
            Zebra / grid puzzles are excluded (GRID regex + the strict ZebraLogic rule); no LogiQA2 / GSM-Infinite /
            kvt.zebra_synth data. Sources rotate per doc / row (ot, kk, fld).
  chat      a-m-team/AM-Qwen3-Distilled (kvt.reasoning_corpus ``am-qwen3``, reasoning domain = math / code / science
            files), a seeded range-read stream with seed CHAT_SEED = 1 (rc-3ba4's stage 2 used seed 0), minus every row
            of the stored seed-0 corpora (am-qwen3-{reasoning,chat}-...-s0-dc2.jsonl); unit text = the rendered
            transcript (prompt + thinking response).

Every candidate unit (a code file, a meeting, a FineWeb doc, a puzzle row, an AM row) is DECONTAMINATED at unit level
against SEVERAL benchmarks (word 13-grams, ``kvt.domain.ngram_hashes``):
  * ZebraLogic (every puzzle + question of WildEval/ZebraLogic mc_mode test, all sizes): STRICT -- any shared 13-gram
    drops the unit;
  * DevEval (per file the longest item context + the file's item questions), QMSum (every meeting of all splits:
    transcript + queries + answers), the long-QA evals (reasoning_corpus.DECONTAM minus zebralogic: distinct contexts):
    the REFINED rule of kvt.domain (boilerplate = bench-df >= 3 or pool-df >= 10; drop at >= 3% of a bench doc's
    distinctive 13-grams, >= 100 of them, or >= 30% of its bench-rare 13-grams), pool-df over all candidate units.
The kept units are split into three DISJOINT sides by a hash of their group (repo / meeting / unit; side_of): ``pool``
(G1, 10%), ``selfstudy`` (G2, 10%) and ``stream`` (the 4k data-scaling stream, 80%), so no two consumers share a unit,
repo or meeting. (The deveval_repos list also holds DevEval's category directory names, e.g. "Internet": a repo of that
name is excluded too -- harmless.)

Scaling stream (:func:`build_stream`, ``python -m kvt.generic_data stream``): side ``stream``, per stratum same-source
text cut into 4,096-token docs, equal quotas (ceil(18M / 4096) docs per stratum, or the smallest stratum's count),
``$KVT_GEN_STREAM`` (default ``$KVT_GEN_RAW/generic_stream``)/<stratum>.jsonl + the round-robin interleaved
stream.jsonl (any prefix stratified) + stream.meta.json.

G1 pool (:func:`build_pool`, ``python -m kvt.domain build generic-mix``): per family DOCS_PER_FAMILY (48) docs, each a
concatenation (joined by a blank line) of consecutive same-source units until >= 32,768 Qwen3 tokens (exact count of
the joined text; a doc over MAX_CHARS chars is cut at a space when it still reaches 32,768). 5 x 48 = 240 docs; the
base shape (n_train 200 + n_select 32) takes the first 232 in selection-key order. STRATIFIED KEYS: doc ``i`` of the
file is family FAMILIES[i % 5], and its id carries a nonce (``<family>-<j>~<nonce>``) chosen so that its canonical
selection key (kvt.data.build_selection_key: namespace qwen3-kv-transfer-v1, dataset kvt-domain/generic-mix-v1, split,
row i, id, content hash) lies in the i-th of 240 equal key ranges -> key order == file order, so the 200 train docs are
exactly 40 per family and the 32 selection docs 7 / 7 / 6 / 6 / 6 (code, dialogue first); 8 docs spare. (Holds for the
canonical namespace only: a re-seeded base would draw a random stratum mix.)

G2 self-study (:func:`build_selfstudy`, ``python -m kvt.generic_data selfstudy``): rows = chat prompts
``<|im_start|>user\\n`` + context chunk (<= CONTEXT_TOKENS = 7,500 tokens) + blank line + a templated generic
instruction (TEMPLATES; the template of a row = sha256 of its id mod the family's count), NO response (the responses are
generated in-fit by the decode model: continuation_source="policy", natural mode). Per-row ``thinking``: ON for puzzle
and chat (B thinks), OFF for code / dialogue / web (the DevEval / QMSum evals are thinking-off: the policy turn starts
after Qwen3's empty think block, kvt.reason.NO_THINK). 1,380 rows = 276 per family, interleaved in the family pattern,
so the held-out block (the first 100 rows) is 20 per family and the 1,280 train rows 256 per family. Contexts: code =
one repo's files (whole files, up to the cap); dialogue = consecutive segments of one meeting; web = the head of one
FineWeb doc (cut at a line end); puzzle = the problem; chat = the AM prompt as-is.

Files: G1 = ``kvt.domain.pool_path("generic-mix")`` (+ sidecar: per-stratum docs / tokens / sources, decontamination
drops, licenses, key check); G2 = ``$KVT_SELFSTUDY_DIR/generic-selfstudy-v1.jsonl`` (+ ``.meta.json``; default dir
= kvt.reasoning_corpus.root()). Build locally, then copy both ONCE to the volume.

    python -m kvt.generic_data fetch                       # raw sources -> $KVT_GEN_RAW (network; HF_HOME read once)
    KVT_DOMAIN_DIR=/root/gen_raw/domain python -m kvt.domain build generic-mix --procs 32
    KVT_SELFSTUDY_DIR=/root/r4/data python -m kvt.generic_data selfstudy --procs 32
    python -m kvt.generic_data configs --base rc-3ba4e6d11ff0.json --out-dir /root/r4   # G1.json / G2.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

VERSION = "v1"
SALT = "generic-v1"
FAMILIES = ("code", "dialogue", "web", "puzzle", "chat")
THINKING = {"code": False, "dialogue": False, "web": False, "puzzle": True, "chat": True}
POOL_NAME = "generic-mix"
SELFSTUDY_NAME = "generic-selfstudy"
DOC_TOKENS = 32_768
DOCS_PER_FAMILY = 48
CONTEXT_TOKENS = 7_500          # self-study context cap; prompt (+ header + instruction) stays <= MAX_PROMPT
MAX_PROMPT = 8_192              # rc-3ba4's stage-2 prompt cap: context_len 12288 - continuation 4096
MIN_CONTEXT = {"code": 512, "dialogue": 1_024, "web": 1_024, "puzzle": 1, "chat": 1}
BASE_EXCLUDE = 232              # web: the first 232 FineWeb-long docs reaching 32,768 tokens (key order) are excluded
CHAT_SEED = 1
CHAT_ROWS = 6_000               # AM rows drawn (all three sides together)
PERMISSIVE = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0")
GRID = re.compile(r"zebra|einstein'?s (?:riddle|puzzle)|houses?,? numbered|logic grid|grid puzzle", re.I)
PUZZLE_SOURCES = ("openthoughts", "kk", "fld")
OT_DOMAINS = ("math", "biology", "physics", "chemistry", "puzzle")
STRICT = ("zebralogic",)
REFINED = ("deveval", "qmsum", "longqa")
# candidate units scanned per source (in the deterministic unit order; None = every unit of the pinned files)
CANDIDATES = {"web": 3_000, "code": None, "dialogue": None, "openthoughts": None, "kk": None, "fld": None,
              "chat": None}
STREAM_DOC_TOKENS = 4_096       # the scaling stream: same-source text cut into 4,096-token docs
STREAM_STRATUM_TOKENS = 18_000_000
STREAM_MARGIN = 64              # each window holds 4,096 + 64 tokens: decode -> re-encode does not round-trip exactly,
                                # the margin keeps every stored text >= 4,096 tokens (consumers take the first 4,096)


@dataclass(frozen=True)
class Pin:
    repo: str
    rev: str
    files: tuple[str, ...]
    license: str


PINS = {
    "code": Pin("codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0",
                tuple(f"data/train-0000{i}-of-00880.parquet" for i in range(4)),
                "dataset apache-2.0; per-file licenses, permissive kept"),
    "dialogue": Pin("lytang/MeetingBank-transcript", "f9666c2537e9235b36f7088640add39f6f4fc068",
                    ("train.csv", "val.csv", "test.csv"), "cc-by-nc-sa-4.0"),
    "openthoughts": Pin("open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6",
                        ("metadata/train-00000-of-00012.parquet", "metadata/train-00001-of-00012.parquet",
                         "metadata/train-00011-of-00012.parquet"),
                        "apache-2.0"),
    "kk": Pin("K-and-K/knights-and-knaves", "2f68547989981b1af37cb3dde5fdefa847aa8619",
              tuple(f"train/people{n}_num1000.jsonl" for n in range(3, 9)), "cc-by-nc-sa-4.0"),
    "fld": Pin("hitachi-nlp/FLD.v2", "7ead9a0429604efb473e96d4dc279bc3453ce995",
               ("data/train-00000-of-00001-81d338afabf39c32.parquet",), "not stated on the card"),
}
# Logic variant (generic-selfstudy-logic): EVERY Knights-and-Knaves file of the pinned revision (train + test, 2-8
# people); FLD.v2 as in PINS["fld"].
KK_ALL = Pin("K-and-K/knights-and-knaves", "2f68547989981b1af37cb3dde5fdefa847aa8619",
             tuple(f"train/people{n}_num{200 if n == 2 else 1000}.jsonl" for n in range(2, 9))
             + tuple(f"test/people{n}_num100.jsonl" for n in range(2, 9)), "cc-by-nc-sa-4.0")
LOGIC_NAME = "generic-selfstudy-logic"
LOGIC_PATTERN = ("logic", "code", "logic", "dialogue", "logic", "web", "logic", "chat")
TEXT_NAME = "generic-selfstudy-text"     # no-generation contrast: v1 contexts + their REAL following source text
TEXT_CONT_CAP = 4_096
TEXT_MIN_FOLLOW = 512                    # code / dialogue / web: less real following text -> split the context itself
LOGIC75_NAME = "generic-selfstudy-logic75"  # 75% logic: row i is logic unless i % 4 == 3 (then code/dialogue/web/chat)
# Round-4 Qwen2.5 port (results/round4-20261016/PLAN.md): v1's 1,380 prompts with PRE-GENERATED q25-72B responses
# (format "localtext": continuation_source "next"), ALL rows non-thinking -- Qwen2.5 has no thinking mode, so the
# puzzle/chat families' thinking-ON flag becomes plain non-thinking generation (PLAN decision 2; documented port
# semantics change). The supervised span carries NO think block (Qwen3's NO_THINK empty block is dropped, not
# emptied: Qwen2.5's template has no <think> tokens). Response cap Q25_CONT_CAP tokens at generation time.
Q25_NAME = "generic-selfstudy-q25"
Q25_CONT_CAP = 2_048
# Round-5 data scaling (results/round5-20261017/PLAN.md, W-DATA5): the XL self-study corpus = 4 x round 4 (5,520 rows,
# held-out 400 -- proportional to v1's 100/1,380), SAME five families / templates / decontam / caps, drawn from the
# SCALING-STREAM side of the group hash split (side_of == "stream"), so zero unit / repo / meeting overlap with the
# round-4 pool or selfstudy sides. The extended stage-1 pool generic-mix-600 (600 docs x 32k, 120 per family) is built
# from the SAME stream side FIRST; the XL self-study then excludes its units -> the two round-5 consumers are disjoint
# from each other by construction and from every round-4 artifact by the side split (both asserted at build).
XL_NAME = "generic-selfstudy-xl"            # prompts corpus (format "selfstudy"; the q25 responses are merged below)
Q25_XL_NAME = "generic-selfstudy-q25-xl"    # THE round-5 stage-2 corpus (format "localtext")
XL_N = 5_520
XL_HELDOUT = 400
XL_SEED_SALT = "selfstudy-q25-xl-v1"        # per-row generation seed salt (round 4 used "selfstudy-q25-v1")
# Round-5 long-doc variant (W-7B6, results/round5-20261017/ROUND5-7B-CTX24K.md): the ctx24k arm was vacuous because
# every XL prompt is <= 8,192 tokens. This corpus is the SAME recipe (families, TEMPLATES, decontam, stream side,
# interleave) with ONE declared knob: the stage-2 prompt-length distribution -- context cap 7,500 -> 21,000 and prompt
# cap 8,192 -> 22,528 (so docs actually exercise distill context 24,576 = prompt 22,528 + continuation 2,048). 1x
# round-4 row count (1,380 + 100 held-out: the 7B data-scaling null says volume is not the binding constraint).
# EXPECTED FAMILY SKEW (documented, not hidden): code/dialogue/web contexts grow toward 21k; puzzle problems and chat
# prompts (am-qwen3 drawn at pre8192) stay at their natural lengths -- the long tail is code/meetings/web.
LONG_NAME = "generic-selfstudy-long"          # prompts corpus (format "selfstudy")
Q25_LONG_NAME = "generic-selfstudy-q25-long"  # the W-7B6 stage-2 corpus (format "localtext")
LONG_N = 1_380
LONG_HELDOUT = 100
LONG_SEED_SALT = "selfstudy-q25-long-v1"      # per-row generation seed salt
LONG_CONTEXT_TOKENS = 21_000                  # context cap: prompt (+ header + instruction) stays <= LONG_MAX_PROMPT
LONG_MAX_PROMPT = 22_528                      # 24,576 (distill ctx) - 2,048 (continuation cap)
POOL600_NAME = "generic-mix-600"            # extended stage-1 pool: 600 docs x 32k from the stream side
DOCS_PER_FAMILY_600 = 120
WEB_POOL = "rows250k-2250k"
WEB_SHA = "a3eac51c51cb150cd0e5dbda98521d1fee5447017b9d369ff7f3fce965f608c3"
AM_S0 = ("am-qwen3-reasoning-r49844817-resp1024-pre8192-s0-dc2.jsonl", "am-qwen3-chat-r49844817-resp1024-pre8192-s0-dc2.jsonl")

# Self-study instruction templates per family: (name, text). {speaker} / {topic} are filled from the chunk.
TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "code": (
        ("implement", "Choose one function or class defined in the code above. Write its docstring in the style the "
                      "file uses, then implement it from scratch so that it satisfies that docstring."),
        ("complete", "The last file above is truncated. Complete the rest of that file."),
        ("explain", "Explain what the code above does: its purpose, its main classes and functions, and how they "
                    "fit together."),
        ("tests", "Write unit tests (pytest) for the main functions or classes of the code above."),
        ("refactor", "Refactor the code above for readability and add type hints to its functions. Return the "
                     "refactored code."),
    ),
    "dialogue": (
        ("summarize", "Summarize the meeting above."),
        ("speaker", "What did {speaker} argue or propose in the meeting above, and what was decided?"),
        ("actions", "List the action items, decisions and votes from the meeting above."),
        ("topic", "Answer the following question about the meeting above: what was discussed regarding {topic}?"),
    ),
    "web": (
        ("summarize", "Summarize the text above."),
        ("argument", "Explain the main argument of the text above and the evidence it gives for it."),
        ("question", "Answer this question about the text above: what is its central topic, and what are the most "
                     "important facts it states about it?"),
        ("continue", "The text above is cut off. Continue it for a few paragraphs in the same style."),
    ),
    "puzzle": (("solve", "Solve the problem step by step."),),
    "chat": (("as-is", ""),),
}


def raw_dir() -> Path:
    return Path(os.environ.get("KVT_GEN_RAW", "/root/gen_raw"))


def pin_dir(key: str) -> Path:
    p = PINS[key]
    return raw_dir() / p.repo.replace("/", "__") / p.rev[:12]


def selfstudy_dir() -> Path:
    from .reasoning_corpus import root

    return Path(os.environ.get("KVT_SELFSTUDY_DIR", str(root())))


def selfstudy_path(name: str = SELFSTUDY_NAME) -> Path:
    return selfstudy_dir() / f"{name}-{VERSION}.jsonl"


def _h(*parts: str) -> str:
    return hashlib.sha256("\0".join((SALT, *parts)).encode()).hexdigest()


def side_of(group: str) -> str:
    """'pool' (G1, 10%), 'selfstudy' (G2, 10%) or 'stream' (the 4k scaling stream, 80%): a fixed hash split of the
    unit's group (repo / meeting / unit id) -- the three consumers never share a unit, repo or meeting."""
    r = int(_h("side", group)[:8], 16) % 10
    return "pool" if r == 0 else "selfstudy" if r == 1 else "stream"


# ---------------------------------------------------------------------------------------------- fetch (network, once)
def fetch(log: Any = print) -> None:
    """Download the pinned files to $KVT_GEN_RAW, copy the FineWeb-long pool and the seed-0 AM corpora from the volume
    ONCE, draw the AM rows (seed CHAT_SEED) and cache the decontamination texts (reads the volume's HF_HOME once)."""
    from huggingface_hub import hf_hub_download

    from . import fineweb_long
    from .reasoning_corpus import root as rc_root

    for key, p in PINS.items():
        for f in p.files:
            if not (pin_dir(key) / f).exists():
                hf_hub_download(p.repo, f, repo_type="dataset", revision=p.rev, local_dir=str(pin_dir(key)))
                log(f"[generic] fetched {p.repo}/{f}")
    web = web_path()
    if not web.exists():
        web.parent.mkdir(parents=True, exist_ok=True)
        tmp = web.with_suffix(".part")
        shutil.copyfile(fineweb_long.pool_path(WEB_POOL), tmp)
        os.replace(tmp, web)
    if _sha_file(web) != WEB_SHA:
        raise RuntimeError(f"{web}: sha256 differs from WEB_SHA")
    for f in AM_S0:
        dst = raw_dir() / "am-qwen3-s0" / f
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rc_root() / f, dst.with_suffix(".part"))
            os.replace(dst.with_suffix(".part"), dst)
    am_rows(log=log)
    decontam_texts(log=log)
    web_excluded(log=log)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def web_path() -> Path:
    return raw_dir() / "fineweb-long" / f"{WEB_POOL}.jsonl"


# ---------------------------------------------------------------------------------------------- decontamination texts
def bench_docs(bench: str) -> list[tuple[str, str]]:
    """(doc id, text) of one generic decontamination benchmark (see module doc); cached by :func:`decontam_texts`."""
    return [tuple(x) for x in decontam_texts()[bench]]


@lru_cache(maxsize=1)
def decontam_texts(log: Any = print) -> dict[str, Any]:
    """{bench: [[id, text], ...], "deveval_repos": [...]} for STRICT + REFINED, cached at $KVT_GEN_RAW."""
    path = raw_dir() / f"decontam-texts-{VERSION}.json"
    if path.exists():
        return json.loads(path.read_text())
    from . import gen_deveval, gen_qmsum
    from . import reason as R
    from . import reason_benches as RB
    from .reasoning_corpus import DECONTAM

    out: dict[str, Any] = {}
    zeb = RB._parquet(*RB._ZEBRA)
    by_p: dict[str, list[str]] = defaultdict(list)
    for r in zeb:
        p = r["id"].split("#")[0]
        if not by_p[p]:
            by_p[p].append(r["puzzle"])
        by_p[p].append(f"{r['question']} " + " ".join(map(str, r["choices"])))
    out["zebralogic"] = [[p, "\n".join(t)] for p, t in sorted(by_p.items())]
    files: dict[str, dict] = {}
    for it in gen_deveval.all_items():
        k = f"{it.meta['project_path']}/{it.meta['completion_path']}"
        f = files.setdefault(k, {"ctx": "", "qs": []})
        if len(it.context) > len(f["ctx"]):
            f["ctx"] = it.context
        f["qs"].append(it.question)
    out["deveval"] = [[k, f["ctx"] + "\n" + "\n".join(f["qs"])] for k, f in sorted(files.items())]
    out["deveval_repos"] = sorted({k.split("/")[0] for k in files} | {Path(it.meta["project_path"]).name
                                                                     for it in gen_deveval.all_items()})
    qm = []
    for split in gen_qmsum.SPLITS:
        for name, rec in gen_qmsum.meetings(split):
            qa = [f"{q['query']}\n{q['answer']}" for kind in ("general", "specific") for q in rec[f"{kind}_query_list"]]
            qm.append([f"{split}/{name}", gen_qmsum.transcript(rec) + "\n" + "\n".join(qa)])
    out["qmsum"] = qm
    ctx: dict[str, list[str]] = {}
    for b in DECONTAM:
        if b == "zebralogic":
            continue
        for it in R.REASON_BENCHES[b].load():
            ctx.setdefault(it.context, []).append(it.question)
    out["longqa"] = [[hashlib.sha256(c.encode()).hexdigest()[:16], c + "\n" + "\n".join(dict.fromkeys(q))]
                     for c, q in sorted(ctx.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    log(f"[generic] decontam texts: " + ", ".join(f"{k} {len(v)}" for k, v in out.items()))
    return out


def deveval_basenames() -> set[str]:
    return {Path(r).name.lower() for r in decontam_texts()["deveval_repos"]}


# ---------------------------------------------------------------------------------------------- units
@dataclass
class Unit:
    uid: str                 # unique, "<source>:<native id>"
    family: str
    source: str
    group: str               # side-split group: repo / meeting / uid
    text: str
    meta: dict = field(default_factory=dict)


def _order(units: list[Unit]) -> list[Unit]:
    return sorted(units, key=lambda u: _h("order", u.uid))


def _cap(units: list[Unit], key: str) -> list[Unit]:
    n = CANDIDATES[key]
    return units if n is None else units[:n]


def web_excluded(log: Any = print) -> list[int]:
    """FineWeb rows of the first BASE_EXCLUDE pool docs reaching DOC_TOKENS tokens in the canonical selection-key
    order (cached): every pool doc a 32k FineWeb base of <= 232 docs can have drawn."""
    path = raw_dir() / f"web-excluded-{VERSION}.json"
    if path.exists():
        return json.loads(path.read_text())["rows"]
    from .calibration import NAMESPACE
    from .data import build_selection_key, content_sha256
    from .registry import FINEWEB, load_tokenizer

    tok = load_tokenizer("1.7B")
    name = f"{FINEWEB.dataset_id}/{FINEWEB.name}"
    ranked = []
    for line in web_path().open("rb"):
        r = json.loads(line)
        t = r["text"].strip()
        key = build_selection_key(namespace=NAMESPACE, dataset_name=name, split=FINEWEB.split, row_index=r["row"],
                                  example_id=str(r["id"] if r.get("id") is not None else r["row"]),
                                  content_hash=content_sha256(t))
        ranked.append((key, r["row"], t))
    ranked.sort()
    rows, scanned = [], 0
    for _key, row, t in ranked:
        scanned += 1
        if len(tok.encode(t, add_special_tokens=False)) >= DOC_TOKENS:
            rows.append(row)
            if len(rows) == BASE_EXCLUDE:
                break
    path.write_text(json.dumps({"rows": rows, "scanned_in_key_order": scanned}))
    log(f"[generic] web: excluded {len(rows)} docs (first {BASE_EXCLUDE} >= {DOC_TOKENS} tokens; {scanned} scanned)")
    return rows


def _web_units() -> list[Unit]:
    excl = set(web_excluded())
    out = []
    for line in web_path().open("rb"):
        r = json.loads(line)
        if r["row"] in excl:
            continue
        uid = f"fineweb:{r['row']}"
        out.append(Unit(uid, "web", "fineweb", uid, r["text"].strip(), {"row": r["row"]}))
    return _cap(_order(out), "web")


def _code_units() -> list[Unit]:
    import pyarrow.parquet as pq

    banned = deveval_basenames()
    out, stats = [], Counter()
    for f in PINS["code"].files:
        t = pq.read_table(pin_dir("code") / f, columns=["repo_name", "path", "language", "license", "code"])
        for repo, path, lang, lic, code in zip(*(t.column(c).to_pylist() for c in
                                                 ("repo_name", "path", "language", "license", "code"))):
            if lang != "Python":
                continue
            stats["python_files"] += 1
            if lic not in PERMISSIVE:
                stats["non_permissive"] += 1
                continue
            if repo.split("/")[-1].lower() in banned:
                stats["deveval_repo"] += 1
                continue
            if not code.strip():
                continue
            uid = f"code:{repo}/{path}"
            out.append(Unit(uid, "code", "github-code-clean", repo, f"# file: {repo}/{path}\n{code.rstrip()}\n",
                            {"license": lic, "repo": repo, "path": path}))
    # repos in hash order, files of a repo contiguous (path order)
    out.sort(key=lambda u: (_h("order", u.group), u.meta["path"]))
    _code_units.stats = dict(stats)  # type: ignore[attr-defined]
    return _cap(out, "code")


def _meeting_of(meeting_id: str) -> str:
    return meeting_id.rsplit("_", 1)[0] if meeting_id.count("_") >= 2 else meeting_id


def _dialogue_units() -> list[Unit]:
    import csv

    csv.field_size_limit(sys.maxsize)
    segs: dict[str, list[dict]] = defaultdict(list)
    for f in PINS["dialogue"].files:
        with (pin_dir("dialogue") / f).open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r.get("source") or "").strip():
                    segs[_meeting_of(r["meeting_id"])].append({"text": r["source"].strip(),
                                                               "reference": (r.get("reference") or "").strip()})
    out = [Unit(f"meetingbank:{m}", "dialogue", "meetingbank", f"meetingbank:{m}",
                "\n\n".join(s["text"] for s in ss), {"segments": ss}) for m, ss in segs.items()]
    return _cap(_order(out), "dialogue")


def _puzzle_units() -> dict[str, list[Unit]]:
    import pyarrow.parquet as pq

    ot = []
    for f in PINS["openthoughts"].files:
        t = pq.read_table(pin_dir("openthoughts") / f, columns=["problem", "deepseek_solution", "domain", "source"])
        for i, (prob, sol, dom, src) in enumerate(zip(*(t.column(c).to_pylist() for c in
                                                        ("problem", "deepseek_solution", "domain", "source")))):
            if dom not in OT_DOMAINS or not (prob or "").strip() or not (sol or "").strip():
                continue
            uid = f"openthoughts:{Path(f).stem}:{i}"
            ot.append(Unit(uid, "puzzle", "openthoughts", uid, f"Problem: {prob.strip()}\n\nSolution: {sol.strip()}",
                           {"problem": prob.strip(), "domain": dom}))
    kk = []
    for f in PINS["kk"].files:
        for i, line in enumerate((pin_dir("kk") / f).open(encoding="utf-8")):
            r = json.loads(line)
            steps = r["cot_repeat_steps"]
            steps = ast.literal_eval(steps) if isinstance(steps, str) else steps
            uid = f"kk:{Path(f).stem}:{i}"
            body = f"{r['cot_head']} {' '.join(steps)} {r['cot_foot']}".strip()
            kk.append(Unit(uid, "puzzle", "kk", uid, f"{r['quiz'].strip()}\n\nReasoning: {body}\n\nAnswer: "
                                                     f"{r['solution_text'].strip()}", {"problem": r["quiz"].strip()}))
    fld = []
    t = pq.read_table(pin_dir("fld") / PINS["fld"].files[0],
                      columns=["hypothesis", "context", "proofs", "proof_label"]).to_pylist()
    for i, r in enumerate(t):
        proofs = r["proofs"]
        proofs = ast.literal_eval(proofs) if isinstance(proofs, str) and proofs.startswith("[") else proofs
        proof = (proofs[0] if proofs else "").strip() if isinstance(proofs, list) else str(proofs or "")
        problem = ("Given the facts below, determine whether the hypothesis is proved, disproved, or neither "
                   f"(unknown).\n\nFacts: {r['context'].strip()}\n\nHypothesis: {r['hypothesis'].strip()}")
        uid = f"fld:{i}"
        fld.append(Unit(uid, "puzzle", "fld", uid, problem + (f"\n\nProof: {proof}" if proof else "")
                        + f"\n\nAnswer: {r['proof_label']}", {"problem": problem}))
    out = {}
    for key, us in (("openthoughts", ot), ("kk", kk), ("fld", fld)):
        us = [u for u in us if not GRID.search(u.text)]
        out[key] = _cap(_order(us), key)
    return out


def am_rows(log: Any = print) -> list[dict]:
    """CHAT_ROWS rendered AM-Qwen3 reasoning-domain rows of the seed-CHAT_SEED stream, minus the seed-0 corpora's rows
    (cached at $KVT_GEN_RAW: the stream is read once)."""
    path = raw_dir() / f"am-qwen3-reasoning-s{CHAT_SEED}-n{CHAT_ROWS}.jsonl"
    if path.exists():
        return [json.loads(x) for x in path.read_bytes().split(b"\n") if x.strip()]  # not splitlines(): U+2028
    from concurrent.futures import ThreadPoolExecutor

    from . import reasoning_corpus as RC

    excl = set()
    for f in AM_S0:
        for line in (raw_dir() / "am-qwen3-s0" / f).open(encoding="utf-8"):
            r = json.loads(line)
            excl.add((r["file"], r["start"]))
    cats = set(RC.DOMAINS["am-qwen3"]["reasoning"])
    out, seen, stats = [], set(), Counter()
    with ThreadPoolExecutor(16) as ex:
        batches = RC._stream_batches("am-qwen3", sorted(cats), CHAT_SEED, 16, ex)
        next(batches)
        for fetched in batches:
            for k, start, text in fetched:
                if len(out) >= CHAT_ROWS:
                    break
                if (k, start) in seen:
                    stats["dup"] += 1
                    continue
                seen.add((k, start))
                if (k, start) in excl:
                    stats["seed0_row"] += 1
                    continue
                try:
                    row = json.loads(text)
                    r = RC.render_row("am-qwen3", row)
                except Exception:
                    r = None
                if r is None or RC.row_category("am-qwen3", row, k) not in cats:
                    stats["malformed_or_off_domain"] += 1
                    continue
                out.append({"file": k, "start": start, "category": RC.row_category("am-qwen3", row, k),
                            "id": row.get("id"), "prefix": r[0], "response": r[1]})
            if len(out) >= CHAT_ROWS:
                break
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    os.replace(tmp, path)
    log(f"[generic] AM rows: {len(out)} ({dict(stats)})")
    return out


def _chat_units() -> list[Unit]:
    out = []
    for r in am_rows():
        uid = f"am:{r['file']}:{r['start']}"
        out.append(Unit(uid, "chat", "am-qwen3", uid, r["prefix"] + r["response"],
                        {"prefix": r["prefix"], "category": r["category"]}))
    return _cap(_order(out), "chat")


def all_units() -> dict[str, list[Unit]]:
    """Candidate units per SOURCE key (web, code, dialogue, openthoughts, kk, fld, chat), each in its fixed order."""
    out = {"web": _web_units(), "code": _code_units(), "dialogue": _dialogue_units()}
    out.update(_puzzle_units())
    out["chat"] = _chat_units()
    return out


# ---------------------------------------------------------------------------------------------- scan + decontaminate
_ZEB: set[int] = set()
_REF: set[int] = set()
_TOK: Any = None


def _tok_init() -> None:
    global _TOK
    from . import domain

    domain._tok_init()
    _TOK = domain._TOK


def _scan(args: tuple[str, str]) -> tuple[str, int, bool, list[int]]:
    from .domain import ngram_hashes

    uid, text = args
    g = ngram_hashes(text)
    return uid, len(_TOK.encode(text.strip(), add_special_tokens=False)), bool(g & _ZEB), sorted(g & _REF)


def refined_drops(cands: list[tuple[str, list[int]]], bench_grams: dict[str, set[int]]) -> dict[str, dict]:
    """kvt.domain.build's REFINED rule over candidate units: {uid: info} of the units to drop. ``cands`` = (uid, the
    unit's 13-gram hashes that occur in some benchmark doc); pool-df = number of candidate units holding the n-gram."""
    from .domain import BENCH_COMMON, COPY_FRAC, DROP_COUNT, DROP_FRAC, POOL_COMMON

    bench_df: Counter = Counter(h for g in bench_grams.values() for h in g)
    pool_df: Counter = Counter(h for _, hits in cands for h in hits)
    boiler = {h for h in pool_df if bench_df[h] >= BENCH_COMMON or pool_df[h] >= POOL_COMMON}
    boiler |= {h for h, c in bench_df.items() if c >= BENCH_COMMON}
    n_distinct = {b: len(g - boiler) for b, g in bench_grams.items()}
    n_rare = {b: sum(bench_df[h] < BENCH_COMMON for h in g) for b, g in bench_grams.items()}
    owners: dict[int, list[str]] = defaultdict(list)
    for b, g in bench_grams.items():
        for h in g & pool_df.keys():
            if bench_df[h] < BENCH_COMMON:
                owners[h].append(b)
    out = {}
    for uid, hits in cands:
        per_b = Counter(b for h in hits if h not in boiler for b in owners.get(h, ()))
        best = max(per_b, key=lambda b: (per_b[b] / max(n_distinct[b], 1), per_b[b]), default=None)
        n, frac = (per_b[best], per_b[best] / max(n_distinct[best], 1)) if best else (0, 0.0)
        per_rare = Counter(b for h in hits for b in owners.get(h, ()))
        copy_doc = max(per_rare, key=lambda b: per_rare[b] / max(n_rare[b], 1), default=None)
        copy = per_rare[copy_doc] / max(n_rare[copy_doc], 1) if copy_doc else 0.0
        if frac >= DROP_FRAC or n >= DROP_COUNT or copy >= COPY_FRAC:
            out[uid] = {"bench_doc": best, "shared": n, "frac": round(frac, 4), "copy_doc": copy_doc,
                        "copy_frac": round(copy, 4)}
    return out


def scan(procs: int = 32, log: Any = print) -> tuple[dict[str, list[Unit]], dict[str, dict]]:
    """(units per source, per-unit scan record {n_tokens, drop: None | reason, ...}); records cached at $KVT_GEN_RAW
    (the units themselves are re-read from the pinned files: deterministic)."""
    import multiprocessing as mp

    from .domain import NGRAM, ngram_hashes

    units = all_units()
    ids = [u.uid for us in units.values() for u in us]
    key = hashlib.sha256(json.dumps({"ids": ids, "strict": STRICT, "refined": REFINED, "ngram": NGRAM,
                                     "version": VERSION}).encode()).hexdigest()[:12]
    path = raw_dir() / f"scan-{VERSION}-{key}.json"
    if path.exists():
        return units, json.loads(path.read_text())
    t0 = time.time()
    texts = decontam_texts()
    _ZEB.clear()
    for _, t in texts["zebralogic"]:
        _ZEB.update(ngram_hashes(t))
    bench_grams = {f"{b}:{i}": ngram_hashes(t) for b in REFINED for i, t in texts[b]}
    _REF.clear()
    for g in bench_grams.values():
        _REF.update(g)
    log(f"[generic] decontam: zebralogic {len(_ZEB):,d} 13-grams (strict), refined {len(bench_grams)} docs "
        f"{len(_REF):,d} 13-grams ({time.time() - t0:.0f}s)")
    text_of = {u.uid: u.text for us in units.values() for u in us}
    rec: dict[str, dict] = {}
    with mp.get_context("fork").Pool(procs, initializer=_tok_init) as pool:
        for i, (uid, n, zeb, hits) in enumerate(pool.imap(_scan, text_of.items(), chunksize=8)):
            rec[uid] = {"n_tokens": n, "zebra": zeb, "hits": hits}
            if (i + 1) % 5000 == 0:
                log(f"  scanned {i + 1:,d}/{len(text_of):,d} units ({time.time() - t0:.0f}s)")
    drops = refined_drops([(uid, r["hits"]) for uid, r in rec.items() if not r["zebra"]], bench_grams)
    for uid, r in rec.items():
        r["drop"] = "zebralogic" if r["zebra"] else ("refined:" + drops[uid]["bench_doc" if drops[uid]["bench_doc"]
                                                                          else "copy_doc"] if uid in drops else None)
        if uid in drops:
            r["drop_info"] = drops[uid]
        r["hits"] = len(r["hits"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, path)
    log(f"[generic] scan done: {len(rec):,d} units, dropped {sum(r['drop'] is not None for r in rec.values()):,d} "
        f"({time.time() - t0:.0f}s) -> {path}")
    return units, rec


def kept(units: dict[str, list[Unit]], rec: dict[str, dict], side: str) -> dict[str, list[Unit]]:
    return {k: [u for u in us if rec[u.uid]["drop"] is None and side_of(u.group) == side] for k, us in units.items()}


def decontam_summary(units: dict[str, list[Unit]], rec: dict[str, dict]) -> dict[str, Any]:
    out = {}
    for k, us in units.items():
        c = Counter((rec[u.uid]["drop"] or "kept").split(":")[0] if rec[u.uid]["drop"] != "zebralogic" else "zebralogic"
                    for u in us)
        by = Counter(rec[u.uid]["drop"].split(":")[1] for u in us if (rec[u.uid]["drop"] or "").startswith("refined:"))
        out[k] = {"candidates": len(us), "kept": c["kept"], "dropped_zebralogic_strict": c["zebralogic"],
                  "dropped_refined": c["refined"], "dropped_refined_by_bench": dict(by),
                  "pool_side_kept": sum(rec[u.uid]["drop"] is None and side_of(u.group) == "pool" for u in us),
                  "selfstudy_side_kept": sum(rec[u.uid]["drop"] is None and side_of(u.group) == "selfstudy"
                                             for u in us)}
    if hasattr(_code_units, "stats"):
        out["code"]["file_filter"] = _code_units.stats
    return out


# ---------------------------------------------------------------------------------------------- G1: the pool
def pack(units: list[Unit], n_tokens: dict[str, int], n_docs: int, tok: Any, *, target: int = DOC_TOKENS,
         start: int = 0) -> tuple[list[dict], int]:
    """Up to ``n_docs`` docs, each = consecutive units (joined by a blank line) until the EXACT token count of the
    joined text reaches ``target``; a doc over MAX_CHARS chars is cut at a space when it still reaches ``target``.
    Returns (docs, index of the next unused unit)."""
    from .domain import MAX_CHARS, truncate

    docs, i = [], start
    while len(docs) < n_docs and i < len(units):
        parts, est = [], 0
        while i < len(units):
            parts.append(units[i])
            est += n_tokens[units[i].uid]
            i += 1
            if est >= target:
                text = "\n\n".join(u.text for u in parts).strip()
                n = len(tok.encode(text, add_special_tokens=False))
                if n >= target:
                    break
        else:
            text = "\n\n".join(u.text for u in parts).strip()
            n = len(tok.encode(text, add_special_tokens=False))
            if n < target:
                break
        if len(text) > MAX_CHARS:
            cut = truncate(text).strip()
            m = len(tok.encode(cut, add_special_tokens=False))
            if m >= target:
                text, n = cut, m
        docs.append({"text": text, "n_tokens": n, "parts": [u.uid for u in parts], "source": parts[0].source})
    return docs, i


def grind_id(base: str, slot: int, n_slots: int, text: str, dataset_name: str, split: str) -> str:
    """``base~<nonce>`` whose canonical selection key lies in the ``slot``-th of ``n_slots`` equal key ranges."""
    from .calibration import NAMESPACE
    from .data import build_selection_key, content_sha256

    digest = content_sha256(text.strip())
    lo, hi = slot * (1 << 256) // n_slots, (slot + 1) * (1 << 256) // n_slots
    for nonce in itertools.count():
        i = f"{base}~{nonce}"
        k = int(build_selection_key(namespace=NAMESPACE, dataset_name=dataset_name, split=split, row_index=slot,
                                    example_id=i, content_hash=digest), 16)
        if lo <= k < hi:
            return i
    raise AssertionError


def interleave(per_family: dict[str, list[Any]], n: int) -> list[Any]:
    """Item ``i`` = the next item of family FAMILIES[i % 5]."""
    pos = Counter()
    out = []
    for i in range(n):
        f = FAMILIES[i % len(FAMILIES)]
        out.append(per_family[f][pos[f]])
        pos[f] += 1
    return out


def pool_docs(units: dict[str, list[Unit]], rec: dict[str, dict], tok: Any,
              per_family: int = DOCS_PER_FAMILY, side_name: str = "pool") -> dict[str, list[dict]]:
    """The G1 docs per family (puzzle: sources rotate openthoughts, kk, fld)."""
    side = kept(units, rec, side_name)
    ntok = {uid: r["n_tokens"] for uid, r in rec.items()}
    out: dict[str, list[dict]] = {}
    for fam in FAMILIES:
        if fam == "puzzle":  # sources rotate; a source that runs dry is skipped (the sidecar records the mix)
            per_src = {s: pack(side[s], ntok, per_family, tok, target=DOC_TOKENS)[0] for s in PUZZLE_SOURCES}
            docs, j = [], 0
            while len(docs) < per_family and any(per_src.values()):
                s = PUZZLE_SOURCES[j % len(PUZZLE_SOURCES)]
                j += 1
                if per_src[s]:
                    docs.append(per_src[s].pop(0))
        else:
            docs = pack(side[fam], ntok, per_family, tok, target=DOC_TOKENS)[0]
        if len(docs) < per_family:
            raise RuntimeError(f"generic pool: only {len(docs)} {fam} docs reach {DOC_TOKENS} tokens")
        out[fam] = [d | {"family": fam} for d in docs]
    return out


def build_pool(name: str = POOL_NAME, *, procs: int = 32, log: Any = print) -> dict[str, Any]:
    """Build the G1 pool (see module doc) at kvt.domain.pool_path(name); idempotent. ``generic-mix-600`` (round 5)
    is the same recipe at 120 docs per family drawn from the SCALING-STREAM side (disjoint from every round-4
    consumer by the group hash split; the XL self-study then excludes its units -> disjoint within round 5 too)."""
    from . import domain
    from .calibration import NAMESPACE
    from .data import build_selection_key, content_sha256
    from .registry import load_tokenizer, resolve

    per_family = DOCS_PER_FAMILY_600 if name == POOL600_NAME else DOCS_PER_FAMILY
    side_name = "stream" if name == POOL600_NAME else "pool"
    out_path, meta_path = domain.pool_path(name), domain.meta_path(name)
    tok_pin = resolve("1.7B")
    params = {"pool": name, "version": domain.VERSION, "builder": f"kvt.generic_data {VERSION}", "families":
              list(FAMILIES), "docs_per_family": per_family, "doc_tokens": DOC_TOKENS, "side": side_name,
              "pins": {k: [p.repo, p.rev, list(p.files), p.license] for k, p in PINS.items()},
              "web": [WEB_POOL, WEB_SHA, BASE_EXCLUDE], "chat": ["am-qwen3 reasoning", CHAT_SEED, CHAT_ROWS],
              "candidates": CANDIDATES, "strict": list(STRICT), "refined": list(REFINED),
              "permissive": list(PERMISSIVE), "n_tokens_tokenizer": [tok_pin.model_id, tok_pin.revision]}
    if meta_path.exists() and out_path.exists():
        done = json.loads(meta_path.read_text())
        if done.get("params") == params:
            log(f"{out_path} already built ({done['docs']} docs)")
            return done
    t0 = time.time()
    units, rec = scan(procs, log=log)
    tok = load_tokenizer("1.7B")
    fam_docs = pool_docs(units, rec, tok, per_family, side_name)
    rows = interleave(fam_docs, per_family * len(FAMILIES))
    ds_name, n = domain.dataset_id(name), len(rows)
    for slot, d in enumerate(rows):
        j = sum(r["family"] == d["family"] for r in rows[:slot])
        d["row"], d["id"] = slot, grind_id(f"{d['family']}-{j:02d}", slot, n, d["text"], ds_name, domain.SPLIT)
    keys = [build_selection_key(namespace=NAMESPACE, dataset_name=ds_name, split=domain.SPLIT, row_index=d["row"],
                                example_id=d["id"], content_hash=content_sha256(d["text"].strip())) for d in rows]
    if keys != sorted(keys):
        raise AssertionError("generic pool: selection keys are not in file order")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps({"row": d["row"], "id": d["id"], "family": d["family"], "source": d["source"],
                                  "n_tokens": d["n_tokens"], "parts": d["parts"], "text": d["text"]},
                                 ensure_ascii=False) + "\n" for d in rows).encode("utf-8")
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, out_path)
    first = rows[:232]
    lic = Counter(units_by_id(units)[p].meta["license"] for d in fam_docs["code"] for p in d["parts"])
    strata = {f: {"docs": len(fam_docs[f]), "tokens": sum(d["n_tokens"] for d in fam_docs[f]),
                  "units": sum(len(d["parts"]) for d in fam_docs[f]),
                  "sources": dict(Counter(d["source"] for d in fam_docs[f])),
                  "tokens_min_max": [min(d["n_tokens"] for d in fam_docs[f]), max(d["n_tokens"] for d in fam_docs[f])]}
              for f in FAMILIES}
    if name == POOL_NAME:  # the round-4 base shape (200 train + 32 select); other shapes: any prefix is stratified
        for f in FAMILIES:
            strata[f]["in_first_200"] = sum(d["family"] == f for d in first[:200])
            strata[f]["in_200_232"] = sum(d["family"] == f for d in first[200:])
    done = {"params": params, "docs": len(rows), "sha256": hashlib.sha256(payload).hexdigest(),
            "strata": strata, "code_licenses": dict(lic), "decontam": decontam_summary(units, rec),
            "selection": "keys stratified: doc i = family FAMILIES[i % 5]; its id nonce puts its canonical key in "
                         "the i-th of n equal ranges (key order == file order, verified at build)",
            "qwen3_docs_reaching_tokens": {str(L): sum(d["n_tokens"] >= L for d in rows) for L in domain.LENGTHS},
            "qwen3_tokens_total": sum(d["n_tokens"] for d in rows), "built_seconds": round(time.time() - t0)}
    domain._write_json(meta_path, done)
    log(f"[generic] pool {name}: {len(rows)} docs, " + json.dumps(strata))
    return done


def units_by_id(units: dict[str, list[Unit]]) -> dict[str, Unit]:
    return {u.uid: u for us in units.values() for u in us}


# ---------------------------------------------------------------------------------------------- G2: self-study
def head_tokens(tok: Any, text: str, limit: int) -> str:
    """The longest prefix of ``text`` with <= ``limit`` tokens that ends at a line end (or a sentence end / the token
    cut when no line end lies in its second half)."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= limit:
        return text
    cut = tok.decode(ids[:limit])
    for sep in ("\n", ". "):
        j = cut.rfind(sep)
        if j >= len(cut) // 2:
            cut = cut[: j + len(sep)].rstrip()
            break
    while len(tok.encode(cut, add_special_tokens=False)) > limit:
        cut = cut[: int(len(cut) * 0.95)]
    return cut


def _pick(row_id: str, n: int) -> int:
    return int(_h("template", row_id), 16) % n


def _speaker(text: str) -> str | None:
    c = Counter(m.group(1) for m in re.finditer(r"^(Speaker \d+):", text, re.M))
    return c.most_common(1)[0][0] if c else None


def _topic(refs: list[str]) -> str | None:
    for r in refs:
        w = re.sub(r"\s+", " ", r).strip().rstrip(".;:,").split(" ")
        if len(w) >= 4:
            t = " ".join(w[:14]).rstrip(".;:,")
            return t[0].lower() + t[1:] if not t[:2].isupper() else t
    return None


def _prompt(context: str, instruction: str) -> str:
    from .reasoning_corpus import HEAD

    return HEAD + context.rstrip() + ("\n\n" + instruction if instruction else "")


def selfstudy_rows_for(fam: str, units: list[Unit], need: int, tok: Any, ntok: dict[str, int], *,
                       ctx_cap: int = CONTEXT_TOKENS, max_prompt: int = MAX_PROMPT) -> list[dict]:
    """``need`` self-study rows of one family from its (self-study side, kept) units, in unit order.

    ``ctx_cap`` / ``max_prompt`` (round-5 long-doc variant): context / prompt token caps; defaults = the v1 caps."""
    out: list[dict] = []
    tmpl = TEMPLATES[fam]

    def add(uid: str, source: str, parts: list[str], context: str, idx: int, **fill: str) -> bool:
        rid = f"{fam}:{uid}#{idx}"
        name, ins = tmpl[_pick(rid, len(tmpl))]
        if name in ("speaker", "topic") and not fill.get(name):
            name, ins = tmpl[0]
        if name == "complete":  # cut the context's last file at a line, 50-80% of the way (hash-determined)
            lines = context.split("\n")
            frac = 0.5 + 0.3 * (int(_h("cut", rid)[:8], 16) % 1000) / 1000
            context = "\n".join(lines[: max(1, int(len(lines) * frac))])
        n_ctx = len(tok.encode(context, add_special_tokens=False))
        if n_ctx < MIN_CONTEXT[fam]:
            return False
        prefix = _prompt(context, ins.format(**fill) if fill else ins) if fam != "chat" else context
        n_pre = len(tok.encode(prefix, add_special_tokens=False))
        if n_pre > max_prompt or (fam == "chat" and n_pre > ctx_cap):
            return False
        out.append({"id": rid, "family": fam, "category": fam, "source": source, "parts": parts, "template": name,
                    "thinking": THINKING[fam], "prefix": prefix, "response": "", "prefix_tokens": n_pre,
                    "context_tokens": n_ctx, "response_tokens": 0})
        return True

    if fam == "code":
        by_repo: dict[str, list[Unit]] = {}
        for u in units:
            by_repo.setdefault(u.group, []).append(u)
        for repo, us in by_repo.items():
            if len(out) >= need:
                break
            parts, text, n = [], "", 0
            for u in us:
                if n + ntok[u.uid] > ctx_cap and parts:
                    break
                parts.append(u.uid)
                text = (text + "\n\n" + u.text) if text else u.text
                n += ntok[u.uid]
            add(repo, "github-code-clean", parts, head_tokens(tok, text, ctx_cap), 0)
    elif fam == "dialogue":
        for chunk_round in range(8):  # first chunk of every meeting, then second chunks, ...
            for u in units:
                if len(out) >= need:
                    break
                segs, start, chunk = u.meta["segments"], 0, None
                for _ in range(chunk_round + 1):
                    if start >= len(segs):
                        chunk = None
                        break
                    chunk, refs, n = [], [], 0
                    while start < len(segs):
                        m = len(tok.encode(segs[start]["text"], add_special_tokens=False))
                        if chunk and n + m > ctx_cap:
                            break
                        chunk.append(segs[start]["text"])
                        refs.append(segs[start]["reference"])
                        n += m
                        start += 1
                if not chunk:
                    continue
                text = head_tokens(tok, "\n\n".join(chunk), ctx_cap)
                add(u.uid, "meetingbank", [u.uid], text, chunk_round, speaker=_speaker(text) or "",
                    topic=_topic(refs) or "")
            if len(out) >= need:
                break
    elif fam == "web":
        for u in units:
            if len(out) >= need:
                break
            add(u.uid, "fineweb", [u.uid], head_tokens(tok, u.text, ctx_cap), 0)
    elif fam == "puzzle":
        it = {s: iter(units_s) for s, units_s in units.items()}  # type: ignore[union-attr]
        j, dry = 0, set()
        while len(out) < need and len(dry) < len(PUZZLE_SOURCES):
            s = PUZZLE_SOURCES[j % len(PUZZLE_SOURCES)]
            j += 1
            for u in it[s]:
                if add(u.uid, s, [u.uid], u.meta["problem"], 0):
                    break
            else:
                dry.add(s)
    elif fam == "chat":
        for u in units:
            if len(out) >= need:
                break
            add(u.uid, "am-qwen3", [u.uid], u.meta["prefix"], 0)
    if len(out) < need:
        raise RuntimeError(f"self-study {fam}: only {len(out)} rows (need {need})")
    return out


def build_selfstudy(n: int = 1_380, n_heldout: int = 100, *, procs: int = 32, log: Any = print) -> dict[str, Any]:
    """Write the G2 self-study corpus (see module doc) to selfstudy_path(); returns its meta."""
    from .registry import load_tokenizer

    if n % len(FAMILIES) or n_heldout % len(FAMILIES):
        raise ValueError(f"n {n} and n_heldout {n_heldout} must be multiples of {len(FAMILIES)} (equal strata)")
    t0 = time.time()
    units, rec = scan(procs, log=log)
    side = kept(units, rec, "selfstudy")
    tok = load_tokenizer("8B")  # the decode model's tokenizer (same vocabulary as every Qwen3 size)
    ntok = {uid: r["n_tokens"] for uid, r in rec.items()}
    per = n // len(FAMILIES)
    fam_rows = {}
    for fam in FAMILIES:
        src = {s: side[s] for s in PUZZLE_SOURCES} if fam == "puzzle" else side[fam]
        fam_rows[fam] = selfstudy_rows_for(fam, src, per, tok, ntok)  # type: ignore[arg-type]
    rows = interleave(fam_rows, n)
    pool_parts = set()
    from . import domain

    if domain.pool_path(POOL_NAME).exists():  # disjointness check against the built G1 pool
        for line in domain.pool_path(POOL_NAME).read_bytes().split(b"\n"):
            if line.strip():
                pool_parts.update(json.loads(line)["parts"])
        clash = [r["id"] for r in rows if set(r["parts"]) & pool_parts]
        if clash:
            raise AssertionError(f"self-study rows share units with the G1 pool: {clash[:3]}")
    path = selfstudy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(len(xs) * f))]
    meta = {"name": SELFSTUDY_NAME, "version": VERSION, "n": n, "n_heldout": n_heldout, "families": list(FAMILIES),
            "thinking": THINKING, "context_tokens_cap": CONTEXT_TOKENS, "max_prompt": MAX_PROMPT,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "per_family": {f: {"rows": len(fam_rows[f]), "heldout": sum(r["family"] == f for r in rows[:n_heldout]),
                               "sources": dict(Counter(r["source"] for r in fam_rows[f])),
                               "templates": dict(Counter(r["template"] for r in fam_rows[f])),
                               "prefix_tokens_p10_p50_p90_max": [q([r["prefix_tokens"] for r in fam_rows[f]], x)
                                                                 for x in (.1, .5, .9, .999)]}
                           for f in FAMILIES},
            "decontam": decontam_summary(units, rec), "disjoint_from_pool_checked": bool(pool_parts),
            "pins": {k: [p.repo, p.rev] for k, p in PINS.items()}, "web": [WEB_POOL, WEB_SHA, BASE_EXCLUDE],
            "chat": ["am-qwen3 reasoning", CHAT_SEED, CHAT_ROWS], "built_seconds": round(time.time() - t0)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] self-study: {len(rows)} rows -> {path} (sha256 {meta['sha256']})\n"
        + json.dumps(meta["per_family"], indent=1))
    return meta


def build_selfstudy_xl(n: int = XL_N, n_heldout: int = XL_HELDOUT, *, procs: int = 32,
                       name: str = XL_NAME, ctx_cap: int = CONTEXT_TOKENS, max_prompt: int = MAX_PROMPT,
                       log: Any = print) -> dict[str, Any]:
    """Round-5 XL self-study prompts (``generic-selfstudy-xl``): build_selfstudy's exact recipe (same five families,
    TEMPLATES, caps, interleave, decontaminated scan) at 4x the rows, drawn from the SCALING-STREAM side of the group
    hash split -- zero unit / repo / meeting overlap with the round-4 pool ('pool' side) or self-study ('selfstudy'
    side). Units consumed by the built ``generic-mix-600`` pool (also stream-side) are EXCLUDED first, and overlap is
    ASSERTED against: the generic-mix + generic-mix-600 pool parts, and the round-4 generic-selfstudy v1 parts + ids
    (when the file is present). Held-out = the first ``n_heldout`` rows (80 per family), proportional to v1's 100.

    ``name=LONG_NAME`` + ``ctx_cap``/``max_prompt`` overrides (W-7B6 long-doc variant): same recipe and stream side
    with longer contexts; the built XL corpus's units are EXCLUDED first (like the mix-600 pool) and zero overlap is
    ASSERTED -- the long corpus shares no unit with the round-4 corpus, the XL corpus, or either pool."""
    from .registry import load_tokenizer

    if n % len(FAMILIES) or n_heldout % len(FAMILIES):
        raise ValueError(f"n {n} and n_heldout {n_heldout} must be multiples of {len(FAMILIES)} (equal strata)")
    t0 = time.time()
    units, rec = scan(procs, log=log)
    side = kept(units, rec, "stream")
    from . import domain

    used: dict[str, set[str]] = {}  # parts of the built pools: exclusion (mix-600) + assertion (both)
    for pool_name_ in (POOL_NAME, POOL600_NAME):
        parts: set[str] = set()
        if domain.pool_path(pool_name_).exists():
            for line in domain.pool_path(pool_name_).read_bytes().split(b"\n"):
                if line.strip():
                    parts.update(json.loads(line)["parts"])
        used[pool_name_] = parts
    if not used[POOL600_NAME]:
        raise FileNotFoundError(f"{domain.pool_path(POOL600_NAME)} missing: build generic-mix-600 FIRST (the XL "
                                "self-study excludes its units)")
    excl = used[POOL600_NAME]
    side = {k: [u for u in us if u.uid not in excl] for k, us in side.items()}
    xl_parts: set[str] = set()
    xl_reused: dict[str, int] = {}
    if name != XL_NAME:  # long-doc variant: the XL corpus's units are excluded (zero overlap asserted below) --
        # EXCEPT dialogue: MeetingBank's stream side holds 1,000 kept meetings and mix-600 + XL consumed all but ~29
        # (each below MIN_CONTEXT), so the dialogue family reuses XL meetings FRESH-FIRST (fresh meetings ordered
        # before XL-used ones; the 21k chunking differs from XL's 7.5k chunks). Reuse is counted in the meta --
        # benign here because the long corpus REPLACES the XL corpus in the fit rather than joining it.
        if not selfstudy_path(XL_NAME).exists():
            raise FileNotFoundError(f"{selfstudy_path(XL_NAME)} missing: the long-doc variant excludes the XL "
                                    "corpus's units (build/stage generic-selfstudy-xl first)")
        xl_rows = [json.loads(x) for x in selfstudy_path(XL_NAME).read_bytes().split(b"\n") if x.strip()]
        xl_parts = {p for r in xl_rows for p in r["parts"]}
        side = {k: ([u for u in us if u.uid not in xl_parts] + [u for u in us if u.uid in xl_parts]
                    if k == "dialogue" else [u for u in us if u.uid not in xl_parts])
                for k, us in side.items()}
    tok = load_tokenizer("8B")
    ntok = {uid: r["n_tokens"] for uid, r in rec.items()}
    per = n // len(FAMILIES)
    fam_rows = {}
    for fam in FAMILIES:
        src = {s: side[s] for s in PUZZLE_SOURCES} if fam == "puzzle" else side[fam]
        fam_rows[fam] = selfstudy_rows_for(fam, src, per, tok, ntok, ctx_cap=ctx_cap,  # type: ignore[arg-type]
                                           max_prompt=max_prompt)
    rows = interleave(fam_rows, n)
    # overlap assertions: pool parts (both pools) and the round-4 self-study corpus (parts + ids), when present
    for pool_name_, parts in used.items():
        clash = [r["id"] for r in rows if set(r["parts"]) & parts]
        if clash:
            raise AssertionError(f"XL self-study rows share units with {pool_name_}: {clash[:3]}")
    r4_path, r4_overlap = selfstudy_path(SELFSTUDY_NAME), "round-4 corpus not present on this host"
    if r4_path.exists():
        r4 = [json.loads(x) for x in r4_path.read_bytes().split(b"\n") if x.strip()]
        r4_parts = {p for r in r4 for p in r["parts"]}
        r4_ids = {r["id"] for r in r4}
        clash = [r["id"] for r in rows if r["id"] in r4_ids or set(r["parts"]) & r4_parts]
        if clash:
            raise AssertionError(f"XL self-study overlaps the round-4 corpus: {clash[:3]}")
        r4_overlap = f"checked against {r4_path.name}: 0 shared ids, 0 shared units ({len(r4)} round-4 rows)"
    xl_overlap = ""
    if name != XL_NAME:  # long-doc variant: zero XL overlap asserted for every family EXCEPT dialogue (reuse counted)
        clash = [r["id"] for r in rows if r["family"] != "dialogue" and set(r["parts"]) & xl_parts]
        if clash:
            raise AssertionError(f"long self-study rows share units with {XL_NAME}: {clash[:3]}")
        d = [r for r in rows if r["family"] == "dialogue"]
        xl_reused = {"dialogue_rows_reusing_xl_meetings": sum(1 for r in d if set(r["parts"]) & xl_parts),
                     "dialogue_rows": len(d),
                     "dialogue_ids_shared_with_xl": sum(1 for r in d if r["id"] in {x["id"] for x in xl_rows})}
        xl_overlap = (f"checked against {XL_NAME}: 0 shared units outside dialogue; dialogue reuses "
                      f"{xl_reused['dialogue_rows_reusing_xl_meetings']}/{len(d)} meetings (stream side exhausted; "
                      "fresh-first order, 21k chunking; the long corpus REPLACES the XL corpus in the fit)")
    path = selfstudy_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(len(xs) * f))]
    meta = {"name": name, "version": VERSION, "n": n, "n_heldout": n_heldout, "families": list(FAMILIES),
            "side": "stream", "excluded_pool600_units": len(excl), "round4_overlap": r4_overlap,
            **({"xl_overlap": xl_overlap, "xl_reuse": xl_reused} if xl_overlap else {}),
            "thinking": THINKING, "context_tokens_cap": ctx_cap, "max_prompt": max_prompt,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "per_family": {f: {"rows": len(fam_rows[f]), "heldout": sum(r["family"] == f for r in rows[:n_heldout]),
                               "sources": dict(Counter(r["source"] for r in fam_rows[f])),
                               "templates": dict(Counter(r["template"] for r in fam_rows[f])),
                               "prefix_tokens_p10_p50_p90_max": [q([r["prefix_tokens"] for r in fam_rows[f]], x)
                                                                 for x in (.1, .5, .9, .999)]}
                           for f in FAMILIES},
            "decontam": decontam_summary(units, rec), "disjoint_from_pools_checked": sorted(used),
            "pins": {k: [p.repo, p.rev] for k, p in PINS.items()}, "web": [WEB_POOL, WEB_SHA, BASE_EXCLUDE],
            "chat": ["am-qwen3 reasoning", CHAT_SEED, CHAT_ROWS], "built_seconds": round(time.time() - t0)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] {name}: {len(rows)} rows -> {path} (sha256 {meta['sha256']}; {r4_overlap})\n"
        + json.dumps(meta["per_family"], indent=1))
    return meta


# ---------------------------------------------------------------------------------------------- G4: logic variant
def _kk_units(files: tuple[str, ...]) -> list[Unit]:
    out = []
    for f in files:
        for i, line in enumerate((pin_dir("kk") / f).open(encoding="utf-8")):
            r = json.loads(line)
            uid = f"kk:{Path(f).stem}:{i}" if f.startswith("train/") else f"kk:test-{Path(f).stem}:{i}"
            out.append(Unit(uid, "logic", "kk", uid, r["quiz"].strip(), {"problem": r["quiz"].strip()}))
    return out


def _layout(name: str, n: int) -> list[str]:
    """Family of each row: LOGIC_NAME = LOGIC_PATTERN cycles then logic; LOGIC75_NAME = 3 logic rows, then the next
    generic family (code, dialogue, web, chat in turn)."""
    if name == LOGIC_NAME:
        n_cyc = n // len(LOGIC_PATTERN) * len(LOGIC_PATTERN)
        return [LOGIC_PATTERN[i % len(LOGIC_PATTERN)] if i < n_cyc else "logic" for i in range(n)]
    if name == LOGIC75_NAME:
        gen = ("code", "dialogue", "web", "chat")
        return ["logic" if i % 4 != 3 else gen[(i // 4) % 4] for i in range(n)]
    raise KeyError(name)


def build_selfstudy_logic(n: int = 1_380, n_heldout: int = 100, log: Any = print, *,
                          name: str = LOGIC_NAME) -> dict[str, Any]:
    """``generic-selfstudy-logic`` v1: the self-study corpus with HALF its rows constraint / state-tracking LOGIC
    (thinking ON): Knights-and-Knaves (every train + test file, 2-8 people) and FLD.v2 deduction, alternating; the
    other half = generic-selfstudy v1's code / dialogue / web / chat rows (the first rows of each family, v1 order).
    Logic units come from the 'selfstudy' side of the group hash split only (never a G1-pool or stream unit), minus
    GRID-regex matches and any unit sharing a word 13-gram with ZebraLogic (STRICT). Row order: the pattern
    LOGIC_PATTERN (logic, code, logic, dialogue, logic, web, logic, chat) for the first 8 * floor(n / 8) rows, then
    logic rows -> 1,380 rows = 692 logic + 172 per generic family; the 100 held-out rows (first) = 50 logic + 13
    code + 13 dialogue + 12 web + 12 chat."""
    from .domain import ngram_hashes
    from .reasoning_corpus import HEAD, selfstudy_rows
    from .registry import load_tokenizer

    t0 = time.time()
    v1 = selfstudy_rows(SELFSTUDY_NAME, 1_380, None)  # pinned sha256
    layout = _layout(name, n)
    need = Counter(layout)
    gen = {f: [r for r in v1 if r["family"] == f][: need[f]] for f in ("code", "dialogue", "web", "chat")}
    zeb: set[int] = set()
    for _, t in decontam_texts()["zebralogic"]:
        zeb.update(ngram_hashes(t))
    fld = [u for u in _puzzle_units()["fld"]]
    kk = _order(_kk_units(KK_ALL.files))
    stats = Counter()
    tok = load_tokenizer("8B")
    src_units = {}
    for src, us in (("kk", kk), ("fld", fld)):
        keep = []
        for u in us:
            if side_of(u.group) != "selfstudy":
                continue
            if GRID.search(u.text):
                stats[f"{src}_grid"] += 1
                continue
            if ngram_hashes(u.meta["problem"]) & zeb:
                stats[f"{src}_zebralogic"] += 1
                continue
            keep.append(u)
        src_units[src] = keep
    logic, it, j = [], {k: iter(v) for k, v in src_units.items()}, 0
    while len(logic) < need["logic"]:
        s_ = ("kk", "fld")[j % 2]
        j += 1
        u = next(it[s_])
        prefix = HEAD + u.meta["problem"] + "\n\nSolve the problem step by step."
        logic.append({"id": f"logic:{u.uid}#0", "family": "logic", "category": "logic", "source": s_,
                      "parts": [u.uid], "template": "solve", "thinking": True, "prefix": prefix, "response": "",
                      "prefix_tokens": len(tok.encode(prefix, add_special_tokens=False)),
                      "context_tokens": len(tok.encode(u.meta["problem"], add_special_tokens=False)),
                      "response_tokens": 0})
    per = {**gen, "logic": logic}
    pos, rows = Counter(), []
    for f in layout:
        rows.append(per[f][pos[f]])
        pos[f] += 1
    path = selfstudy_path(name)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    kk_sizes = Counter(re.search(r"people(\d+)", r["parts"][0]).group(1) for r in logic if r["source"] == "kk")
    meta = {"name": name, "version": VERSION, "n": n, "n_heldout": n_heldout,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "pattern": list(LOGIC_PATTERN) if name == LOGIC_NAME else "logic x3, then code/dialogue/web/chat in turn",
            "rows_per_family": dict(Counter(r["family"] for r in rows)),
            "heldout_per_family": dict(Counter(r["family"] for r in rows[:n_heldout])),
            "logic_sources": dict(Counter(r["source"] for r in logic)), "kk_people": dict(sorted(kk_sizes.items())),
            "kk_test_split_rows": sum(":test-" in r["parts"][0] for r in logic),
            "logic_prefix_tokens_max": max(r["prefix_tokens"] for r in logic),
            "logic_candidates_selfstudy_side": {k: len(v) for k, v in src_units.items()}, "dropped": dict(stats),
            "kk_pin": [KK_ALL.repo, KK_ALL.rev, list(KK_ALL.files)], "fld_pin": [PINS["fld"].repo, PINS["fld"].rev],
            "generic_rows_from": f"{SELFSTUDY_NAME} {VERSION}", "built_seconds": round(time.time() - t0)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] logic self-study -> {path}: " + json.dumps(meta))
    return meta


def build_selfstudy_text(log: Any = print, match_policy: tuple[str, str] | None = None) -> dict[str, Any]:
    """``generic-selfstudy-text`` v1 (the no-generation contrast): the rows / families / order / held-out split of
    generic-selfstudy v1 with NO instruction, each row's response = the REAL source text that follows its context
    (plain text in the user turn, the FineWeb continuation recipe), capped at TEXT_CONT_CAP tokens at a line end:
      code      the rest of the repo's concatenated files after the context (truncated file + next files of the repo);
      dialogue  the meeting's segments after the chunk;  web  the rest of the FineWeb doc;
      puzzle    the unit's own solution text after the problem (OpenThoughts "Solution: ...", K&K reasoning + answer,
                FLD proof + answer);  chat  the AM row's own rendered response (TAIL + thinking + answer).
    Code / dialogue / web rows with < TEXT_MIN_FOLLOW following tokens (whole small repo / last chunk / short doc)
    are SPLIT instead: the context's own tail becomes the response (context + following text split so the response
    is min(cap, half) of it; prefix = its start) -- counted in the meta (template "text-split").

    ``match_policy`` = (thinking-ON, thinking-OFF) policy-store files of the generic-selfstudy v1 fit (G2 / G2n8:
    kvt.distill.mixed_thinking_turns, rows in [*train, *held-out] order): each row's response is then capped at ITS OWN
    policy-supervised length (tail + sampled turn) instead of TEXT_CONT_CAP, and a split row's response targets that
    length -- per-row length-matched to the generation arm (shorter only where the source text runs out)."""
    from .reasoning_corpus import HEAD, selfstudy_rows
    from .registry import load_tokenizer

    t0 = time.time()
    v1 = selfstudy_rows(SELFSTUDY_NAME, 1_380, None)
    units, _rec = scan(log=log)
    by_id = units_by_id(units)
    repo_files: dict[str, list[Unit]] = defaultdict(list)
    for u in units["code"]:
        repo_files[u.group].append(u)
    tok = load_tokenizer("8B")
    ntok = lambda t: len(tok.encode(t, add_special_tokens=False))
    target: dict[str, int] = {}
    if match_policy is not None:
        order = v1[100:] + v1[:100]
        for fn, flag, tail in ((match_policy[0], True, 3), (match_policy[1], False, 5)):
            conts = json.loads(Path(fn).read_text())["continuations"]
            ids = [r["id"] for r in order if r["thinking"] == flag]
            if len(ids) != len(conts):
                raise ValueError(f"{fn}: {len(conts)} continuations for {len(ids)} thinking={flag} rows")
            target.update({i: min(TEXT_CONT_CAP, tail + len(c)) for i, c in zip(ids, conts)})
    rows, stats = [], Counter()
    for r in v1:
        fam = r["family"]
        cap = target.get(r["id"], TEXT_CONT_CAP)
        body = r["prefix"][len(HEAD):]
        if fam == "chat":
            u = by_id[r["parts"][0]]
            context, follow = u.meta["prefix"][len(HEAD):], u.text[len(u.meta["prefix"]):]
        else:
            context = body.rsplit("\n\n", 1)[0]  # drop the instruction (instructions hold no blank line)
            if fam == "puzzle":
                u = by_id[r["parts"][0]]
                i = u.text.find(context)
                follow = u.text[i + len(context):] if i >= 0 else ""
            elif fam == "code":
                full = "\n\n".join(f.text for f in repo_files[by_id[r["parts"][0]].group])
                follow = full[len(context):] if full.startswith(context) else ""
            elif fam == "dialogue":
                full = by_id[r["parts"][0]].text
                i = full.find(context)
                follow = full[i + len(context):] if i >= 0 else ""
            else:  # web
                full = by_id[r["parts"][0]].text
                follow = full[len(context):] if full.startswith(context) else ""
        template = "text"
        if fam in ("code", "dialogue", "web") and ntok(follow) < TEXT_MIN_FOLLOW:
            whole = context + follow
            n = ntok(whole)
            context = head_tokens(tok, whole, n - min(cap, n // 2))
            follow = whole[len(context):]
            template = "text-split"
        if not follow.strip():
            raise RuntimeError(f"{r['id']}: no continuation text")
        follow = head_tokens(tok, follow, cap)
        prefix = HEAD + context
        stats[f"{fam}:{template}"] += 1
        rows.append({"id": r["id"], "family": fam, "category": fam, "source": r["source"], "parts": r["parts"],
                     "template": template, "thinking": r["thinking"], "prefix": prefix, "response": follow,
                     "prefix_tokens": ntok(prefix), "response_tokens": ntok(follow)})
    path = selfstudy_path(TEXT_NAME)
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(len(xs) * f))]
    meta = {"name": TEXT_NAME, "version": VERSION, "n": len(rows), "sha256": hashlib.sha256(payload).hexdigest(),
            "from": f"{SELFSTUDY_NAME} {VERSION} (same rows, order, held-out split)", "cap": TEXT_CONT_CAP,
            "min_follow": TEXT_MIN_FOLLOW, "rows_by_family_template": dict(stats),
            "length_matched_to": [Path(f).name for f in match_policy] if match_policy else None,
            "response_tokens_p10_p50_p90_max": {f: [q([x["response_tokens"] for x in rows if x["family"] == f], v)
                                                    for v in (.1, .5, .9, .999)] for f in FAMILIES},
            "prefix_tokens_p10_p50_p90_max": {f: [q([x["prefix_tokens"] for x in rows if x["family"] == f], v)
                                                  for v in (.1, .5, .9, .999)] for f in FAMILIES},
            "built_seconds": round(time.time() - t0)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] text self-study -> {path}: " + json.dumps(meta))
    return meta


def with_stage2_data(rc: Any, data: str) -> Any:
    """``rc`` with ONLY learned.data changed (store tag reset as kvt.sweeps.vary)."""
    import dataclasses

    from .sweeps import diff

    out = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, data=data), store_tag=None, legacy_id="",
                              _preset="", _flags=())
    if set(diff(rc, out)) != {"learned.data"}:
        raise AssertionError(f"unexpected diff {sorted(diff(rc, out))}")
    return out


# ------------------------------------------------------------------------------- round 4: Qwen2.5 self-study port
def build_selfstudy_q25_prompts(src: str = SELFSTUDY_NAME, *, log: Any = print) -> dict[str, Any]:
    """``generic-selfstudy-q25`` generation prompts (round 4, PLAN decisions 2+3): v1's 1,380 rows re-flagged for
    Qwen2.5 -- the SAME prompt text (HEAD + context + instruction: the v1 user turn is already the exact Qwen2.5 chat
    template user turn, no system header, matching the eval prompts), ALL rows thinking=False (Qwen2.5 has no thinking
    mode; the puzzle/chat families' thinking-ON becomes plain non-thinking generation). Generation prompt per row =
    prefix + TAIL ('<|im_end|>\\n<|im_start|>assistant\\n'), NO think block. Written to
    ``selfstudy_path(Q25_NAME + '-prompts')`` as one JSON per line: {id, prompt, max_new_tokens, sampling, seed_salt}.
    The 72B generates ONCE; every source pair shares the responses (PLAN decision 3).

    TOKENIZER GATE (PLAN port decision 5): every v1 prefix is re-counted with the pinned q25-72B tokenizer and must
    equal the stored Qwen3-counted ``prefix_tokens`` (the Qwen2.5/Qwen3 BPE is byte-identical on plain text,
    tools/tok_gate.py precedent) -- a mismatch aborts the build.

    Round 5: ``src = XL_NAME`` emits the XL prompts (5,520 rows, seed salt XL_SEED_SALT) for ``Q25_XL_NAME`` --
    same template / sampling / cap, written to ``selfstudy_path(Q25_XL_NAME + '-prompts')``. ``src = LONG_NAME``
    (W-7B6): the long-doc prompts (1,380 rows, salt LONG_SEED_SALT) for ``Q25_LONG_NAME``."""
    from .reasoning_corpus import TAIL, selfstudy_rows
    from .registry import load_tokenizer

    t0 = time.time()
    out_name, salt = {XL_NAME: (Q25_XL_NAME, XL_SEED_SALT), LONG_NAME: (Q25_LONG_NAME, LONG_SEED_SALT)}.get(
        src, (Q25_NAME, "selfstudy-q25-v1"))
    n_rows = {XL_NAME: XL_N, LONG_NAME: LONG_N}.get(src, 1_380)
    v1 = selfstudy_rows(src, n_rows, None)
    tok = load_tokenizer("q25-72B")
    bad = []
    for r in v1:
        n = len(tok.encode(r["prefix"], add_special_tokens=False))
        if n != r["prefix_tokens"]:
            bad.append((r["id"], r["prefix_tokens"], n))
    if bad:
        raise AssertionError(f"q25 tokenizer gate FAILED on {len(bad)}/{len(v1)} prompts (Qwen3 count != q25 count): "
                             f"{bad[:5]}")
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen2.5-Instruct generation defaults
    rows = [{"id": r["id"], "prompt": r["prefix"] + TAIL, "max_new_tokens": Q25_CONT_CAP, "sampling": sampling,
             "seed_salt": salt} for r in v1]
    path = selfstudy_path(out_name + "-prompts")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    meta = {"name": out_name + "-prompts", "version": VERSION, "n": len(rows), "from": f"{src} {VERSION}",
            "sha256": hashlib.sha256(payload).hexdigest(), "cap": Q25_CONT_CAP, "sampling": sampling,
            "seed_salt": salt,
            "thinking": "ALL rows non-thinking (Qwen2.5 port, PLAN decision 2)",
            "tokenizer_gate": f"q25-72B == Qwen3 token counts on all {len(v1)} prompts",
            "built_seconds": round(time.time() - t0)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] q25 self-study prompts -> {path} (sha256 {meta['sha256']}; tokenizer gate PASS on {len(v1)})")
    return meta


def build_selfstudy_q25(responses_file: str, src: str = SELFSTUDY_NAME, *, allow_contaminated: bool = False,
                        log: Any = print) -> dict[str, Any]:
    """Merge the pre-generated q25-72B responses into the ``generic-selfstudy-q25`` corpus (format "localtext",
    continuation_source "next"): v1's rows / ids / ORDER / held-out split (first 100 = 20 per family), thinking=False
    everywhere, response = TAIL + the 72B text + '<|im_end|>' capped so response_tokens <= Q25_CONT_CAP (the fit's
    ``continuation`` cap: a longer supervised span would be truncated mid-text by natural mode).

    ``responses_file``: one JSON per line, {id, response} (raw generated text, no template markers), every v1 id
    exactly once. Each response is DECONTAMINATED against the eval 13-grams (the 72B could regurgitate eval text the
    prompts were already screened for): any hit aborts (regenerate those rows) unless ``allow_contaminated``.
    Prints the corpus sha256 -- PIN IT as CORPORA["generic-selfstudy-q25"]["rev"] in kvt/reasoning_corpus.py.

    Round 5: ``src = XL_NAME`` merges into ``Q25_XL_NAME`` (5,520 rows, n_heldout 400 -- same recipe);
    ``src = LONG_NAME`` (W-7B6) into ``Q25_LONG_NAME`` (1,380 rows, n_heldout 100)."""
    import numpy as np

    from .reasoning_corpus import TAIL, eval_gram_hashes, gram_hashes, selfstudy_rows
    from .registry import load_tokenizer

    t0 = time.time()
    out_name = {XL_NAME: Q25_XL_NAME, LONG_NAME: Q25_LONG_NAME}.get(src, Q25_NAME)
    n_rows, n_heldout = {XL_NAME: (XL_N, XL_HELDOUT), LONG_NAME: (LONG_N, LONG_HELDOUT)}.get(src, (1_380, 100))
    v1 = selfstudy_rows(src, n_rows, None)
    resp: dict[str, str] = {}
    for line in Path(responses_file).open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["id"] in resp:
                raise ValueError(f"duplicate response id {r['id']}")
            resp[r["id"]] = r["response"]
    missing = [r["id"] for r in v1 if r["id"] not in resp]
    if missing:
        raise ValueError(f"{len(missing)} rows without a response, e.g. {missing[:5]}")
    tok = load_tokenizer("q25-72B")
    tail_ids = tok.encode(TAIL, add_special_tokens=False)
    end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
    cap = Q25_CONT_CAP - len(tail_ids) - len(end_ids)
    grams = eval_gram_hashes()
    contaminated, rows, empty = [], [], []
    for r in v1:
        text = resp[r["id"]].strip()
        if not text:
            empty.append(r["id"])
            continue
        if np.intersect1d(gram_hashes(text), grams, assume_unique=True).size:
            contaminated.append(r["id"])
        text = head_tokens(tok, text, cap)
        response = TAIL + text + "<|im_end|>"
        rows.append({"id": r["id"], "family": r["family"], "category": r["category"], "source": r["source"],
                     "parts": r["parts"], "template": r["template"], "thinking": False, "prefix": r["prefix"],
                     "response": response, "prefix_tokens": r["prefix_tokens"],
                     "response_tokens": len(tok.encode(response, add_special_tokens=False))})
    if empty:
        raise ValueError(f"{len(empty)} empty responses, e.g. {empty[:5]} (regenerate)")
    if contaminated and not allow_contaminated:
        raise ValueError(f"{len(contaminated)} responses share an eval 13-gram (regenerate them): "
                         f"{contaminated[:10]}")
    path = selfstudy_path(out_name)
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(len(xs) * f))]
    meta = {"name": out_name, "version": VERSION, "n": len(rows), "n_heldout": n_heldout,
            "from": f"{src} {VERSION} (same rows, order, held-out split; q25-72B responses)",
            "sha256": hashlib.sha256(payload).hexdigest(), "cap": Q25_CONT_CAP,
            "thinking": "ALL rows non-thinking (Qwen2.5 port)", "contaminated_responses": contaminated,
            "response_tokens_p10_p50_p90_max": {f: [q([x["response_tokens"] for x in rows if x["family"] == f], v)
                                                    for v in (.1, .5, .9, .999)] for f in FAMILIES},
            "built_seconds": round(time.time() - t0)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] q25 self-study -> {path}\n  sha256 {meta['sha256']}  <- PIN as "
        f"CORPORA[{out_name!r}]['rev'] in kvt/reasoning_corpus.py\n  "
        + json.dumps(meta["response_tokens_p10_p50_p90_max"]))
    return meta


# ---------------------------------------------------------------------------------------------- the 4k scaling stream
def stream_dir() -> Path:
    return Path(os.environ.get("KVT_GEN_STREAM", str(raw_dir() / "generic_stream")))


def _encode(args: tuple[str, str]) -> tuple[str, Any]:
    import numpy as np

    uid, text = args
    return uid, np.asarray(_TOK.encode(text.strip(), add_special_tokens=False), dtype=np.uint32)


def _decode(ids: Any) -> tuple[str, int]:
    text = _TOK.decode([int(x) for x in ids])
    return text, len(_TOK.encode(text.strip(), add_special_tokens=False))


def _windows(units: list[Unit], pool: Any, sep: list[int], n_docs: int, size: int) -> list[tuple[Any, list[str]]]:
    """Up to ``n_docs`` windows of exactly ``size`` tokens over the units' token stream (units joined by ``sep``), in
    unit order: (ids, uids of the units the window overlaps)."""
    import numpy as np

    out, buf, owners = [], [], []
    have = 0
    for uid, ids in pool.imap(_encode, ((u.uid, u.text) for u in units), chunksize=4):
        piece = np.concatenate([ids, np.asarray(sep, dtype=np.uint32)]) if sep else ids
        buf.append(piece)
        owners.append((have, have + len(piece), uid))
        have += len(piece)
        while have >= size and len(out) < n_docs:
            cat = np.concatenate(buf)
            win, rest = cat[:size], cat[size:]
            out.append((win, [o[2] for o in owners if o[0] < size]))
            owners = [(max(0, a - size), b - size, u) for a, b, u in owners if b > size]
            buf, have = [rest], len(rest)
        if len(out) >= n_docs:
            break
    return out


def build_stream(stratum_tokens: int = STREAM_STRATUM_TOKENS, *, procs: int = 32, log: Any = print) -> dict[str, Any]:
    """The data-scaling stage-1 stream (side 'stream': disjoint from the G1 pool and the G2 self-study units, repos
    and meetings): per stratum, same-source text cut into STREAM_DOC_TOKENS-token docs (windows of 4,096 + 64 tokens,
    decoded; ``n_tokens`` = the stored text's exact count, always >= 4,096; consumers take the first 4,096) (consecutive units joined by a
    blank line, a window may span unit boundaries but never sources); equal quotas = ceil(stratum_tokens / 4096) docs
    per stratum (or the smallest stratum's count); puzzle sources rotate. Files: <stratum>.jsonl and the round-robin
    interleaved stream.jsonl (any prefix is stratified; prefix order = the canonical order) + stream.meta.json."""
    import multiprocessing as mp

    from .registry import load_tokenizer

    t0 = time.time()
    units, rec = scan(procs, log=log)
    side = kept(units, rec, "stream")
    tok = load_tokenizer("1.7B")
    sep = tok.encode("\n\n", add_special_tokens=False)
    q = -(-stratum_tokens // STREAM_DOC_TOKENS)
    docs: dict[str, list[dict]] = {}
    with mp.get_context("fork").Pool(procs, initializer=_tok_init) as pool:
        for fam in FAMILIES:
            srcs = PUZZLE_SOURCES if fam == "puzzle" else (fam,)
            per_src = {}
            for s_ in srcs:
                wins = _windows(side[s_], pool, sep, q, STREAM_DOC_TOKENS + STREAM_MARGIN)
                texts = pool.map(_decode, [w for w, _ in wins], chunksize=8)
                keep = [n >= STREAM_DOC_TOKENS for _, n in texts]
                wins = [w for w, k in zip(wins, keep) if k]
                texts = [t for t, k in zip(texts, keep) if k]
                src_name = {"web": "fineweb", "code": "github-code-clean", "dialogue": "meetingbank",
                            "chat": "am-qwen3"}.get(s_, s_)
                per_src[s_] = [{"stratum": fam, "source": src_name, "text": t, "n_tokens": n,
                                "parts": parts} for (w, parts), (t, n) in zip(wins, texts)]
                log(f"[generic] stream {fam}/{s_}: {len(per_src[s_])} docs ({time.time() - t0:.0f}s)")
            out, j = [], 0
            while len(out) < q and any(per_src.values()):
                s_ = srcs[j % len(srcs)]
                j += 1
                if per_src[s_]:
                    out.append(per_src[s_].pop(0))
            for k, d in enumerate(out):
                d["doc_id"] = f"{fam}-{k:06d}"
            docs[fam] = out
    n = min(len(v) for v in docs.values())
    d_ = stream_dir()
    d_.mkdir(parents=True, exist_ok=True)
    fields = ("stratum", "source", "doc_id", "text", "n_tokens", "parts")

    def write(path: Path, rows: list[dict]) -> str:
        payload = "".join(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n" for r in rows).encode()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, path)
        return hashlib.sha256(payload).hexdigest()

    shas = {fam: write(d_ / f"{fam}.jsonl", docs[fam][:n]) for fam in FAMILIES}
    shas["stream"] = write(d_ / "stream.jsonl", interleave({f: docs[f] for f in FAMILIES}, n * len(FAMILIES)))
    meta = {"version": VERSION, "doc_tokens": STREAM_DOC_TOKENS, "docs_per_stratum": n,
            "docs_total": n * len(FAMILIES), "tokens_per_stratum": n * STREAM_DOC_TOKENS,
            "tokens_total": n * len(FAMILIES) * STREAM_DOC_TOKENS, "quota_requested_docs": q,
            "available_docs": {f: len(v) for f, v in docs.items()},
            "sources": {f: dict(Counter(r["source"] for r in docs[f][:n])) for f in FAMILIES},
            "window_tokens": STREAM_DOC_TOKENS + STREAM_MARGIN,
            "n_tokens_min_max": {f: [min(r["n_tokens"] for r in docs[f][:n]), max(r["n_tokens"] for r in docs[f][:n])]
                                 for f in FAMILIES},
            "sha256": shas, "decontam": decontam_summary(units, rec),
            "disjoint": "side 'stream' of the group hash split (pool 10% / selfstudy 10% / stream 80%)",
            "built_seconds": round(time.time() - t0)}
    (d_ / "stream.meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[generic] stream -> {d_}: " + json.dumps({k: meta[k] for k in ("docs_per_stratum", "tokens_total",
                                                                        "available_docs", "sources")}))
    return meta


# ---------------------------------------------------------------------------------------------- G1 / G2 run configs
G1_COUPLED = {"base.corpus", "base.extra_pool"}
G2_COUPLED = {"learned.data", "learned.continuation_source", "learned.min_response"}


def selfstudy_stage2(rc: Any) -> Any:
    """``rc`` with ONLY its stage-2 data -> reasoning:generic-selfstudy (declared couplings: continuation_source
    'policy' -- responses generated in-fit by the decode model; min_response 0 -- the corpus has no responses)."""
    import dataclasses

    from .sweeps import diff

    # one replace (the couplings are required together: the stage validates the combination), store tag reset to the
    # collision-proof one exactly as kvt.sweeps.vary does
    out = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, data=f"reasoning:{SELFSTUDY_NAME}",
                                                              continuation_source="policy", min_response=0),
                              store_tag=None, legacy_id="", _preset="", _flags=())
    extra = set(diff(rc, out)) - G2_COUPLED
    if extra:
        raise AssertionError(f"more than the declared knobs changed: {sorted(extra)}")
    return out


def g_configs(base: Any) -> tuple[Any, Any]:
    """(G1, G2) from rc-3ba4e6d11ff0. G1 = only base.corpus -> domain:generic-mix (coupling: extra_pool cleared, a
    FineWeb-only pool); G2 = G1 with only the stage-2 data -> reasoning:generic-selfstudy (couplings: responses
    generated in-fit, continuation_source policy; min_response 0, the corpus has no reference responses)."""
    import dataclasses

    from .sweeps import diff, vary

    g1 = vary(base, "base.corpus", f"domain:{POOL_NAME}")
    g1 = dataclasses.replace(g1, base=dataclasses.replace(g1.base, extra_pool=""))
    extra = set(diff(base, g1)) - G1_COUPLED
    if extra:
        raise AssertionError(f"more than the declared knobs changed: {sorted(extra)}")
    return g1, selfstudy_stage2(g1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.generic_data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    s = sub.add_parser("scan")
    s.add_argument("--procs", type=int, default=32)
    p = sub.add_parser("pool")
    p.add_argument("--name", default=POOL_NAME, choices=(POOL_NAME, POOL600_NAME))
    p.add_argument("--procs", type=int, default=32)
    q = sub.add_parser("selfstudy")
    q.add_argument("--n", type=int, default=1_380)
    q.add_argument("--heldout", type=int, default=100)
    q.add_argument("--procs", type=int, default=32)
    xl = sub.add_parser("selfstudy-xl", help="round 5: the 4x corpus from the SCALING-STREAM side (builds after "
                                             "generic-mix-600; overlap vs round 4 asserted)")
    xl.add_argument("--n", type=int, default=XL_N)
    xl.add_argument("--heldout", type=int, default=XL_HELDOUT)
    xl.add_argument("--procs", type=int, default=32)
    lo = sub.add_parser("selfstudy-long", help="round 5 W-7B6: the long-doc variant (ctx cap 21,000 / prompt cap "
                                               "22,528, 1,380 rows) from the SCALING-STREAM side")
    lo.add_argument("--n", type=int, default=LONG_N)
    lo.add_argument("--heldout", type=int, default=LONG_HELDOUT)
    lo.add_argument("--procs", type=int, default=32)
    tx = sub.add_parser("selfstudy-text")
    tx.add_argument("--match-policy", nargs=2, default=None, metavar=("ON_FILE", "OFF_FILE"),
                    help="policy-store files of the generic-selfstudy fit: cap each response at its row's policy length")
    lg = sub.add_parser("selfstudy-logic")
    lg.add_argument("--n", type=int, default=1_380)
    lg.add_argument("--name", default=LOGIC_NAME, choices=(LOGIC_NAME, LOGIC75_NAME))
    sub.add_parser("selfstudy-q25-prompts",
                   help="round 4: v1 prompts re-rendered for Qwen2.5 (non-thinking) + tokenizer gate")\
       .add_argument("--src", default=SELFSTUDY_NAME, choices=(SELFSTUDY_NAME, XL_NAME, LONG_NAME))
    qp = sub.add_parser("selfstudy-q25", help="round 4: merge pre-generated q25-72B responses into the corpus")
    qp.add_argument("--responses", required=True, help="jsonl of {id, response} for every v1 row")
    qp.add_argument("--src", default=SELFSTUDY_NAME, choices=(SELFSTUDY_NAME, XL_NAME, LONG_NAME))
    qp.add_argument("--allow-contaminated", action="store_true")
    st = sub.add_parser("stream")
    st.add_argument("--stratum-tokens", type=int, default=STREAM_STRATUM_TOKENS)
    st.add_argument("--procs", type=int, default=32)
    c = sub.add_parser("configs")
    c.add_argument("--base", required=True, help="rc-3ba4e6d11ff0 record (json)")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--which", default="G2p,G1,G2", help="G2p = base with only the stage-2 data -> self-study; G1, G2 "
                                                        "need the built generic-mix pool (its sha256 enters calib_key)")
    c.add_argument("--control", default=None, help="a record to diff G2p against (e.g. rc-0e5719c23993)")
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)
    if a.cmd == "fetch":
        fetch(log=log)
    elif a.cmd == "scan":
        units, rec = scan(a.procs, log=log)
        print(json.dumps(decontam_summary(units, rec), indent=1))
    elif a.cmd == "pool":
        build_pool(a.name, procs=a.procs, log=log)
    elif a.cmd == "selfstudy":
        build_selfstudy(a.n, a.heldout, procs=a.procs, log=log)
    elif a.cmd == "selfstudy-xl":
        build_selfstudy_xl(a.n, a.heldout, procs=a.procs, log=log)
    elif a.cmd == "selfstudy-long":
        build_selfstudy_xl(a.n, a.heldout, procs=a.procs, name=LONG_NAME, ctx_cap=LONG_CONTEXT_TOKENS,
                           max_prompt=LONG_MAX_PROMPT, log=log)
    elif a.cmd == "selfstudy-text":
        build_selfstudy_text(log=log, match_policy=tuple(a.match_policy) if a.match_policy else None)
    elif a.cmd == "selfstudy-logic":
        build_selfstudy_logic(a.n, log=log, name=a.name)
    elif a.cmd == "selfstudy-q25-prompts":
        build_selfstudy_q25_prompts(a.src, log=log)
    elif a.cmd == "selfstudy-q25":
        build_selfstudy_q25(a.responses, a.src, allow_contaminated=a.allow_contaminated, log=log)
    elif a.cmd == "stream":
        build_stream(a.stratum_tokens, procs=a.procs, log=log)
    else:
        from .runconfig import RunConfig
        from .sweeps import diff, leaves

        base = RunConfig.from_dict(json.loads(Path(a.base).read_text()))
        which = a.which.split(",")
        todo = []
        if "G4" in which:  # --base = G2n8: only learned.data -> the logic variant
            todo.append(("G4", with_stage2_data(base, f"reasoning:{LOGIC_NAME}"), base))
        if "G2n8text" in which:  # --base = G2n8: stage-2 data -> real following text (coupling: dataset responses)
            import dataclasses as _dc

            from .sweeps import diff as _diff

            t = _dc.replace(base, learned=_dc.replace(base.learned, data=f"reasoning:{TEXT_NAME}",
                                                      continuation_source="next"),
                            store_tag=None, legacy_id="", _preset="", _flags=())
            if set(_diff(base, t)) != {"learned.data", "learned.continuation_source"}:
                raise AssertionError(sorted(_diff(base, t)))
            todo.append(("G2n8text", t, base))
        if "G5" in which:  # --base = G4: only learned.data -> the 75% logic variant
            todo.append(("G5", with_stage2_data(base, f"reasoning:{LOGIC75_NAME}"), base))
        if "G2p" in which:
            todo.append(("G2p", selfstudy_stage2(base), base))
        if "G1" in which or "G2" in which:
            g1, g2 = g_configs(base)
            todo += [x for x in (("G1", g1, base), ("G2", g2, g1)) if x[0] in which]
        if a.control and "G2p" in which:
            ctl = RunConfig.from_dict(json.loads(Path(a.control).read_text()))
            d = diff(ctl, todo[0][1])
            print(f"G2p vs control rc-{ctl.run_hash()} ({ctl.slug()}):\n  " +
                  "\n  ".join(f"{k}: {v[0]!r} -> {v[1]!r}" for k, v in d.items()))
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for tag, rc, ref in todo:
            (out / f"{tag}.json").write_text(json.dumps(rc.to_dict(), indent=1, sort_keys=True) + "\n")
            d = diff(ref, rc)
            print(f"{tag}: rc-{rc.run_hash()}  calib_key {rc.calib_key()}  store_tag {rc.tag()}\n  slug: {rc.slug()}")
            print(f"  changed vs {'rc-' + ref.run_hash()}: " + "; ".join(f"{k}: {v[0]!r} -> {v[1]!r}" for k, v in d.items()))
            print("  held fixed: " + ", ".join(f"{k}={v!r}" for k, v in leaves(rc).items() if k not in d))
    sys.stdout.flush()
    os._exit(0)  # HF download threads can hang interpreter exit


if __name__ == "__main__":
    raise SystemExit(main())
