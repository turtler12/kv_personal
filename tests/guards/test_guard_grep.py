"""Grep-style gates over the CODE of ``kvt/`` (string literals that are not docstrings, identifiers, imports).

* think markers only in ``kvt/models/chat.py``, and their ChatFormat fields read only in ``kvt/models/`` (SPEC 4);
* chat special tokens only in ``kvt/models/`` (critic2 #10/#11: e.g. ``"<|im_start|>user\\n"`` in an eval);
* ``KVT_*`` only in ``kvt/paths.py``, and no other environment reads except the allowed keys (AGENT_BRIEF, PLAN);
* no model names outside ``kvt/models/`` (AGENT_BRIEF: no model-name branches);
* no cache copying / cropping / HF cache classes outside ``kvt/models/`` (ext A1 #12);
* no imports of the old code (PLAN phase 3).

The marker, token and model-name lists are derived from ``kvt/models/chat.py`` and ``configs/models/``, so a new
model or format is covered without editing this file.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from functools import cache

import pytest

from tests.guards._scan import Source, code_strings, identifiers, report, sources

CHAT = "kvt/models/chat.py"
MODELS = "kvt/models/"
PATHS = "kvt/paths.py"
MIGRATE = "kvt/migrate/"   # reads legacy on-disk formats that were named after models (glm5_map, GLM contract)
CONFIG = "kvt/config/"     # copies plain TOML tables; load.py checks a format has reasoning markers

ENV_KEYS_ALLOWED = {
    "OPENROUTER_API_KEY": "credential (gen/openrouter.py; critic2 #11)",
    "HOME": "passed through to scorer subprocesses (scoring/deveval.py)",
    "CUDA_VISIBLE_DEVICES": "process plumbing: the runner narrows the pod's GPUs to a step's (pipeline/runner.py)",
}
THINK_PATTERN = re.compile(r"think>|\[/?THINK\]", re.IGNORECASE)   # the ext A1 #7 grep, plus the formats' markers
SPECIAL_TOKEN = re.compile(r"<\|[^|<>\s]+\|>|\[/?[A-Za-z_]+\]|</?[A-Za-z_]+>")
MARKER_FIELDS = frozenset({"think_open", "think_close", "reasoning_open", "reasoning_close", "think_ids"})
CACHE_CALLS = frozenset({"crop", "batch_repeat_interleave", "batch_select_indices", "reorder_cache"})
HF_CACHE_CLASS = re.compile(r"^(Dynamic|Static|Hybrid|Sliding\w*|Quantized\w*|Offloaded\w*|EncoderDecoder)Cache$")


def _fail(title: str, hits: Iterable[str], hint: str) -> None:
    hits = list(hits)
    if hits:
        pytest.fail(report(title, hits, hint), pytrace=False)


def _string_hits(srcs: Iterable[Source], pattern: re.Pattern[str]) -> list[str]:
    return [f"{s.rel}:{line}: {text[:80]!r}" for s in srcs for line, text in code_strings(s) if pattern.search(text)]


def _alternation(words: Iterable[str]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(w) for w in sorted(set(words), key=lambda w: (-len(w), w))), re.IGNORECASE)


# ------------------------------------------------------------------------------------------------- derived lists
@cache
def _formats() -> tuple[object, ...]:
    from kvt.models.chat import FORMATS

    return tuple(FORMATS.values())


@cache
def think_markers() -> tuple[str, ...]:
    """Every reasoning marker the chat formats declare (stripped, non-empty)."""
    out = set()
    for f in _formats():
        for name in ("think_open", "think_close", "think_on", "think_off", "reasoning_open", "reasoning_close"):
            v = getattr(f, name, None)
            if isinstance(v, str) and v.strip():
                out.add(v.strip())
    return tuple(sorted(out))


@cache
def chat_tokens() -> tuple[str, ...]:
    """Special-token spellings in the chat formats' start / head / tail / stop / think fields."""
    out: set[str] = set()
    for f in _formats():
        for v in vars(f).values():
            for text in (v if isinstance(v, tuple) else (v,)):
                if isinstance(text, str):
                    out.update(SPECIAL_TOKEN.findall(text))
    return tuple(sorted(out))


@cache
def model_words() -> tuple[str, ...]:
    """Lower-case family words of every configured model: the leading letters of each model name, HF org and repo
    name, tokenizer repo, chat format and adapter family table key (``qwen``, ``glm``, ``zai``, ``ernie``, ...)."""
    from kvt.config.load import load_models
    from kvt.models.gqa import FAMILIES
    from kvt.models.mla_dsa import VARIANTS

    names: list[str] = [*FAMILIES, *VARIANTS, *(getattr(f, "name", "") for f in _formats())]
    for m in load_models().values():
        names += [m.name, *m.hf_id.split("/"), *m.tokenizer_id.split("/")]
    words = {w for n in names if (w := re.match(r"[a-z]*", n.lower()).group()) and len(w) >= 3}
    return tuple(sorted(words))


# ------------------------------------------------------------------------------------------------- gates
def test_derived_lists_are_not_empty() -> None:
    """The gates below are only as good as these lists (a renamed field must not silently empty them)."""
    assert {"<think>", "</think>"} <= set(think_markers())
    assert {"<|im_start|>", "<|im_end|>", "[INST]"} <= set(chat_tokens())
    assert {"qwen", "glm", "ernie", "mistral"} <= set(model_words())


def test_think_markers_only_in_chat_format() -> None:
    pattern = re.compile(THINK_PATTERN.pattern + "|" + _alternation(think_markers()).pattern, re.IGNORECASE)
    _fail("reasoning markers outside kvt/models/chat.py", _string_hits(
        (s for s in sources() if not s.under(CHAT)), pattern),
        "Think/answer splitting lives only in ChatFormat (split_turn / strip_think / join_turn; DECISIONS #17).")


def test_think_marker_fields_only_in_models() -> None:
    """Reading a marker field (``fmt.think_close``) to search text by hand bypasses the literal gate above."""
    hits = [f"{s.rel}:{line}: {name}" for s in sources() if not s.under(MODELS, CONFIG)
            for line, name in identifiers(s) if name in MARKER_FIELDS]
    _fail("reasoning-marker fields read outside kvt/models/", hits,
          "Use ChatFormat.split_turn / strip_think / join_turn / think_stats instead of the raw markers.")


def test_chat_tokens_only_in_models() -> None:
    _fail("chat special tokens outside kvt/models/", _string_hits(
        (s for s in sources() if not s.under(MODELS)), _alternation(chat_tokens())),
        "Prompt layout comes from the model's ChatFormat (kvt/models/chat.py), never a literal at the call site.")


def _env_key(node: ast.AST, consts: dict[str, str | None]) -> str | None:
    """The read key: a literal, a module string constant, None for a pass-through variable, else ``<name>``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id, f"<{node.id}>")
    return "<dynamic>"


def _is_environ(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (isinstance(node, ast.Name)
                                                                            and node.id == "environ")


def env_reads(src: Source) -> list[tuple[int, str]]:
    """(line, key) of keyed environment reads: ``os.environ[k]``, ``os.environ.get(k)``, ``os.getenv(k)``,
    ``k in os.environ``. Copies passed to a subprocess are not reads of a knob: the whole environment
    (``dict(os.environ)``) or a filtered one keyed by a comprehension variable (``{k: os.environ[k] for k in PASS}``)."""
    consts: dict[str, str | None] = {t.id: s.value.value for s in src.tree.body if isinstance(s, ast.Assign)
              and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)
              for t in s.targets if isinstance(t, ast.Name)}
    passthrough = {n.id for c in ast.walk(src.tree) if isinstance(c, ast.comprehension)
                   for n in ast.walk(c.target) if isinstance(n, ast.Name)}
    consts.update({name: None for name in passthrough})
    out = []
    for node in ast.walk(src.tree):
        if isinstance(node, ast.Subscript) and _is_environ(node.value) and isinstance(node.ctx, ast.Load):
            out.append((node.lineno, _env_key(node.slice, consts)))
        elif isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute | ast.Name):
            fn = node.func
            if (isinstance(fn, ast.Attribute) and fn.attr == "get" and _is_environ(fn.value)) or \
                    getattr(fn, "attr", getattr(fn, "id", None)) == "getenv":
                out.append((node.lineno, _env_key(node.args[0], consts)))
        elif isinstance(node, ast.Compare) and any(_is_environ(c) for c in node.comparators):
            out.append((node.lineno, _env_key(node.left, consts)))
    return [(line, key) for line, key in out if key is not None]


def test_kvt_env_only_in_paths() -> None:
    _fail("KVT_* names outside kvt/paths.py", _string_hits(
        (s for s in sources() if not s.under(PATHS)), re.compile(r"\bKVT_")),
        "kvt/paths.py is the only reader of KVT_DURABLE / KVT_HOT / KVT_POD; speed knobs are SpeedConfig fields.")


def test_no_env_reads_outside_paths() -> None:
    hits = [f"{s.rel}:{line}: {key}" for s in sources() if not s.under(PATHS)
            for line, key in env_reads(s) if key not in ENV_KEYS_ALLOWED]
    _fail("environment reads outside kvt/paths.py", hits,
          f"No env-var knobs (AGENT_BRIEF). Allowed keys: {ENV_KEYS_ALLOWED}.")


def test_no_model_names_outside_models() -> None:
    pattern = _alternation(model_words())
    hits = []
    for s in sources():
        if s.under(MODELS, MIGRATE):
            continue
        hits += [f"{s.rel}:{line}: {text[:80]!r}" for line, text in code_strings(s) if pattern.search(text)]
        hits += [f"{s.rel}:{line}: identifier {name}" for line, name in identifiers(s) if pattern.search(name)]
    _fail("model names in code outside kvt/models/", hits,
          "No model-name branches or literals outside kvt/models/ (model facts live in configs/models/*.toml and the "
          "adapters; data namespaces and salts that happen to name a model belong in config or pin provenance).")


def test_no_cache_surgery_outside_models() -> None:
    hits = []
    for s in sources():
        if s.under(MODELS):
            continue
        for line, name in identifiers(s):
            if name in CACHE_CALLS or HF_CACHE_CLASS.match(name) or name.startswith("transformers.cache_utils"):
                hits.append(f"{s.rel}:{line}: {name}")
            elif name == "deepcopy" and not s.under(CONFIG):
                hits.append(f"{s.rel}:{line}: deepcopy")
    _fail("cache copying / cropping outside kvt/models/", hits,
          "Caches are adapter-private: use ModelAdapter.clone_cache / to_slots / kvt.maps.bridge (ext A1 #12).")


def test_no_old_code_imports() -> None:
    hits = []
    for s in sources():
        for node in ast.walk(s.tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            hits += [f"{s.rel}:{node.lineno}: import {m}" for m in mods if m.split(".")[0] == "kvt_ref"]
        if not s.under(MIGRATE):   # migrate runs the old code in a separate process with PYTHONPATH=<kvt_ref>
            hits += _string_hits([s], re.compile(r"kvt_ref"))
    _fail("references to the old code (~/kvt_ref)", hits, "The new kvt never imports or runs the old package.")


def test_env_read_detector_examples() -> None:
    text = '''
import os
K = "OPENROUTER_API_KEY"
a = os.environ["KVT_X"]
b = os.environ.get(K, "")
c = os.getenv("FOO")
d = "BAR" in os.environ
e = dict(os.environ)
f = {k: os.environ[k] for k in ("A", "B") if k in os.environ}
'''
    src = Source("kvt/x.py", text, ast.parse(text))
    assert [k for _, k in sorted(env_reads(src))] == ["KVT_X", "OPENROUTER_API_KEY", "FOO", "BAR"]
