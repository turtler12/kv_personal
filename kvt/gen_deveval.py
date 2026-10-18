"""DevEval: repository-level code generation, thinking OFF (instructions/1014_code_summ.md §1, §2, §4; BENCHMARKS.md
"Generation, reasoning off").

Data (pinned; ``python -m kvt.gen_deveval fetch`` downloads and writes ``manifest.json`` with every file's sha256):
  $HF_HOME/kvt-raw/deveval/gh-c1653455e0a1/   GitHub seketeam/DevEval @ c1653455e0a1: data.tar.gz (data.jsonl),
                                               gpt-4-1106_prompt.jsonl (Experiments/prompt/local_completion), the
                                               harness scripts (pass_k.py, check_source_code.py, utils.py, requirement.txt)
  $HF_HOME/kvt-raw/deveval/hf-16ff740d87f5/   HF LJ0815/DevEval @ 16ff740d87f5: Source_Code.tar.gz
  1,825 items, 115 repositories.

Item (``eval_items`` / ``task_items``): id = DevEval ``namespace``; the official local-completion prompt is cut at
"The code to be completed is:":
  context  = "```Python\\n<the target's file above the target function>\\n```"   (A prefills it; pure code)
  question = "Please complete the <f> function based on the code above.\\n\\nThe code to be completed is:\\n```Python\\n"
             "<signature + docstring>\\n```\\n\\nCompleted code:"                 (B, native)
Length rule (eval AND training): the prefill span (``kvt.taskdata.prefill_text``) <= 28,000 Qwen3 tokens; never cut.

Scorable set (computed ONCE, frozen): every item's reference body through its own tests in our harness
(``gold``: repositories in parallel (<= 16), items of one repository sequentially, TimeOut items re-run once at <= 8
repositories); scorable = reference ``Pass``. Frozen as ``$HF_HOME/kvt-raw/deveval/deveval_scorable.json``; its sha256
goes into the manifest. Gold logs are copied to ``$KVT_DEVEVAL_ROOT`` (default /workspace/lambda_OT/kvt/reason/deveval).

Splits (``splits``; needs the frozen set + the tokenizer), by REPOSITORY (``project_path``):
  1. repositories in sha256("deveval-v1" + project_path) order;
  2. eval = per repository its first <= 10 scorable, length-fitting items in sha256("deveval-v1" + namespace) order,
     in repository order, until 500 items -> ``deveval-eval-v1.json`` (bench ``deveval``);
  3. training pool = every scorable, length-fitting item of the repositories NOT used by the eval;
  4. val = 10% (4-100) chosen by repository (``kvt.taskdata.choose_val_docs`` over repositories); train = seeded
     order -> the task file ``$HF_HOME/kvt-raw/taskdata/deveval-v1.json`` (``kvt.taskdata`` format + ``group`` and
     ``stage1_docs``).
  meta: ``doc_id`` = per-context id (each item's context is its own file prefix), ``group`` = project_path; eval items
  also carry ``document`` = project_path (bootstrap clusters = repositories).
  Stage-1 corpus (``stage1_docs``; ``kvt.taskdata.task_documents``): per FILE its LONGEST training-item context (train
  repositories); k-selection docs = the longest val-item context per val-repository file.

Scoring (``score``; spec §4): one ``<result>.scores.jsonl`` per result file, rows keyed by item id + sha256(text) +
arm key (native files: the model, not a pair-relative arm name) + scorer version. Extraction: the longest fenced block
(```python / ```py / ```python3 / bare), else the whole reply; if it defines the target function, its body without the
docstring, else the block as the body. Kinds: ``ok`` / ``no_block`` (no fence: the whole reply is tested, counted) /
``unparseable`` / ``empty_body`` (DevEval scores ``pass`` as Error) / ``looped`` / ``out_of_budget``; only tested
completions can pass. Repositories in parallel (<= 16), items of one repository sequentially, TimeOut re-run once at
<= 8 repositories; ``check_source_code.py`` before every harness job; one harness job per Source_Code copy at a time
(an fcntl lock on the harness directory). Analyzer API: :func:`arm_scores` (first pass + retry merged with
``kvt.reason.merge_retry``). Bench ``deveval_think`` (same items, thinking on; header settings.bench): the same
extraction on ONLY the text after </think>; thinking never closed -> ``unparseable`` (not run). Plug-in alias
``kvt.gen_deveval_think``; its score files sit next to its own result files (reason/deveval_think/...).

CLI (on the pod; the harness is built by ``bash tools/deveval_harness.sh``):
  python -m kvt.gen_deveval fetch                          # pinned raw files + manifest (network)
  python -m kvt.gen_deveval constraints                    # dependency time pin (see DEP_CUTOFF), then rebuild venv
  python -m kvt.gen_deveval gold [--workers 16 --retry-workers 8]   # -> deveval_scorable.json (frozen) + manifest sha
  python -m kvt.gen_deveval splits                         # eval file + task file (tokenizer)
  python -m kvt.gen_deveval stats                          # counts + length percentiles
  python -m kvt.gen_deveval score <result.jsonl ...>       # .scores.jsonl per result file + per-arm table
  python -m kvt.gen_deveval report <first.jsonl> [<retry.jsonl>]    # merged per-arm counts (no harness)
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import textwrap
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

GH_REPO, GH_COMMIT = "seketeam/DevEval", "c1653455e0a18480a29aa07ba51636070f113316"
HF_REPO, HF_REV = "LJ0815/DevEval", "16ff740d87f5fa97567d6dffd4bcbf299231211c"
GH_FILES = ("data.tar.gz", "Experiments/prompt/local_completion/gpt-4-1106_prompt.jsonl", "pass_k.py",
            "check_source_code.py", "utils.py", "requirement.txt", "environment.txt", "README.md", "run_pass_k.sh")
HF_FILES = ("Source_Code.tar.gz",)
N_ITEMS, N_REPOS = 1825, 115
SALT = "deveval-v1"
VERSION = "v1"
MAX_PREFILL_TOKENS = 28_000
EVAL_N, PER_REPO = 500, 10
MAX_NEW = 1024  # first-pass budget (generation: --retry-oob-from 1024 --max-new 4096)
# Score rows are keyed by this version. $KVT_DEVEVAL_SCORER_VERSION (opt-in) keys a separate, consistent re-scoring
# (1015: every 1015 result re-scored on one pod at controlled CPU load; old rows stay, unread under the other key).
SCORER_VERSION = os.environ.get("KVT_DEVEVAL_SCORER_VERSION", "deveval-score-v1")
CUT = "The code to be completed is:"
HEAD_RE = re.compile(r"^Please complete the (\S+) function based on the contexts above the function\.\n\n"
                     r"The contexts above the function are:\n")
DEVEVAL_RESULTS = ("Pass", "Error", "OOM", "TimeOut")


# ------------------------------------------------------------------------------------------------ paths
def raw_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "deveval"


def gh_dir() -> Path:
    return raw_dir() / f"gh-{GH_COMMIT[:12]}"


def hf_dir() -> Path:
    return raw_dir() / f"hf-{HF_REV[:12]}"


def manifest_path() -> Path:
    return raw_dir() / "manifest.json"


def scorable_path() -> Path:
    return raw_dir() / "deveval_scorable.json"


def eval_path() -> Path:
    return raw_dir() / f"deveval-eval-{VERSION}.json"


def out_root() -> Path:
    """Gold / score logs (copies; the harness itself runs on local disk)."""
    return Path(os.environ.get("KVT_DEVEVAL_ROOT", "/workspace/lambda_OT/kvt/reason/deveval"))


def harness_dir() -> Path:
    return Path(os.environ.get("KVT_DEVEVAL_HARNESS", "/root/deveval"))


def harness_venv() -> Path:
    return Path(os.environ.get("KVT_DEVEVAL_VENV", "/root/deveval-venv"))


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def order_key(key: str) -> str:
    """The split's hash order: sha256("deveval-v1" + key) (key = project_path for repositories, namespace for items)."""
    return _sha(SALT + key)


# ------------------------------------------------------------------------------------------------ fetch + manifest
def fetch() -> Path:
    import urllib.request

    def get(url: str, out: Path) -> None:
        if out.exists() and out.stat().st_size > 0:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path("/root" if Path("/root").is_dir() and os.access("/root", os.W_OK) else "/tmp") / f".dl-{out.name}"
        with urllib.request.urlopen(url, timeout=1200) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        shutil.copyfile(tmp, out)  # geesefs: copy, not rename across filesystems
        tmp.unlink()

    for f in GH_FILES:
        get(f"https://raw.githubusercontent.com/{GH_REPO}/{GH_COMMIT}/{f}", gh_dir() / Path(f).name)
    for f in HF_FILES:
        get(f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REV}/{f}", hf_dir() / f)
    man = _read_manifest()
    man.update({"github": {"repo": GH_REPO, "commit": GH_COMMIT}, "hf": {"repo": HF_REPO, "revision": HF_REV},
                "files": {}})
    for d, names in ((gh_dir(), [Path(f).name for f in GH_FILES]), (hf_dir(), list(HF_FILES))):
        for n in names:
            p = d / n
            man["files"][str(p.relative_to(raw_dir()))] = {"sha256": _sha_file(p), "bytes": p.stat().st_size}
    rows = _data_rows()
    man["n_items"], man["n_repos"] = len(rows), len({r["project_path"] for r in rows})
    if (man["n_items"], man["n_repos"]) != (N_ITEMS, N_REPOS):
        raise RuntimeError(f"DevEval: {man['n_items']} items / {man['n_repos']} repos, expected {N_ITEMS} / {N_REPOS}")
    _write_manifest(man)
    print(f"[deveval] fetched + manifest {manifest_path()} ({man['n_items']} items, {man['n_repos']} repos)", flush=True)
    return manifest_path()


def _read_manifest() -> dict:
    p = manifest_path()
    return json.loads(p.read_text()) if p.exists() else {}


def _write_manifest(man: dict) -> None:
    p = manifest_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=1, sort_keys=True))


# ------------------------------------------------------------------------------------------------ items
@lru_cache(maxsize=1)
def _data_rows_cached() -> tuple[dict, ...]:
    with tarfile.open(gh_dir() / "data.tar.gz") as tf:
        member = tf.extractfile("data.jsonl")
        assert member is not None
        return tuple(json.loads(l) for l in member.read().decode().splitlines() if l.strip())


def _data_rows() -> list[dict]:
    return list(_data_rows_cached())


@lru_cache(maxsize=1)
def _prompts() -> dict[str, str]:
    out = {}
    with open(gh_dir() / "gpt-4-1106_prompt.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["namespace"]] = r["prompt"]
    return out


def split_prompt(prompt: str, name: str) -> tuple[str, str]:
    """(context, question) of an official local-completion prompt (spec §1): context = the fenced file part,
    question = "Please complete the <f> function based on the code above.\\n\\n" + the prompt from CUT on."""
    m = HEAD_RE.match(prompt)
    if m is None or m.group(1) != name or prompt.count(CUT) != 1:
        raise ValueError(f"DevEval prompt of {name!r} does not have the official local-completion layout")
    pre, post = prompt[m.end():prompt.index(CUT)], prompt[prompt.index(CUT):]
    if not (pre.startswith("```Python\n") and pre.endswith("```\n\n")):
        raise ValueError(f"DevEval prompt of {name!r}: the context is not one fenced Python block")
    context = pre[:-2]  # "```Python\n<file above>\n```"
    question = f"Please complete the {name} function based on the code above.\n\n{post}"
    return context, question


def item_meta(r: dict) -> dict:
    return {"project_path": r["project_path"], "completion_path": r["completion_path"], "name": r["namespace"].split(".")[-1],
            "type": r["type"], "group": r["project_path"]}


def all_items() -> list[Any]:
    """Every DevEval item (no filter) as ReasonItems (meta: project_path, completion_path, name, type, group,
    doc_id = per-context id)."""
    from .reason import ReasonItem

    prompts = _prompts()
    out = []
    for r in _data_rows():
        name = r["namespace"].split(".")[-1]
        context, question = split_prompt(prompts[r["namespace"]], name)
        out.append(ReasonItem(id=r["namespace"], context=context, question=question, answer=None,
                              meta={**item_meta(r), "doc_id": doc_id_of(context)}))
    return out


def doc_id_of(context: str) -> str:
    return "deveval-" + _sha(context)[:16]


def file_doc_id(completion_path: str) -> str:
    return "deveval-file-" + _sha(completion_path)[:16]


# ------------------------------------------------------------------------------------------------ dependency time pin
# DevEval pins only its direct requirements; every repository's ``setup.py pytest`` fetches its install_requires as eggs
# on the first run, and pip resolves unpinned packages to TODAY's releases. 2025-26 releases break the 2024 harness
# (setuptools 68 cannot convert their wheels to eggs: "File exists ... dist-info -> EGG-INFO"; API drift: pymongo,
# capstone, huggingface_hub, ...). Every unpinned package is therefore bounded ABOVE (``pkg<=v``; exact pins override a
# repository's own range, e.g. paramiko<3) by its newest release uploaded before the Source_Code upload (HF
# LJ0815/DevEval c1ac014901aa, 2024-06-20): ``PIP_CONSTRAINT`` for the harness venv and every egg fetch, except the
# repositories in UNPINNED_EGG_REPOS. Generated once, recorded (sha256) in the manifest, copied to the harness dir.
DEP_CUTOFF = "2024-06-20T00:00:00"


def constraints_path() -> Path:
    return raw_dir() / f"constraints-{DEP_CUTOFF[:10]}.txt"


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pinned() -> dict[str, str]:
    """The harness's exact pins (tools/deveval_harness.sh + DevEval requirement.txt): constraints never override them."""
    pins = {"pip": "23.3", "setuptools": "68.0.0", "wheel": "0.41.2", "pytest": "7.4.0", "pytest-runner": "6.0.0",
            "func-timeout": "4.3.5", "tqdm": "4.65.0", "pluggy": "1.0.0", "iniconfig": "1.1.1", "packaging": "23.1",
            "exceptiongroup": "1.0.4", "tomli": "2.0.1"}
    for line in (gh_dir() / "requirement.txt").read_text().splitlines():
        if "==" in line:
            n, v = line.strip().split("==", 1)
            pins[_norm(n)] = v.strip()
    return pins


def newest_before(name: str, cutoff: str = DEP_CUTOFF) -> str | None:
    """Newest final, non-yanked release of ``name`` on PyPI whose first upload is before ``cutoff`` and whose
    requires_python admits 3.9 (None if there is none)."""
    import urllib.error
    import urllib.request

    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version

    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=60) as r:
                data = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"PyPI lookup of {name} failed")
    best = None
    for ver, files in data.get("releases", {}).items():
        files = [f for f in files if not f.get("yanked")]
        if not files:
            continue
        try:
            v = Version(ver)
        except InvalidVersion:
            continue
        if v.is_prerelease or v.is_devrelease:
            continue
        if min(f["upload_time_iso_8601"][:19] for f in files) >= cutoff:
            continue
        rp = next((f.get("requires_python") for f in files if f.get("requires_python")), None)
        if rp:
            try:
                if not SpecifierSet(rp).contains("3.9.18"):
                    continue
            except InvalidSpecifier:
                pass
        if best is None or v > best:
            best = v
    return None if best is None else str(best)


def build_constraints(names: list[str]) -> Path:
    """Write/extend the constraints file: the exact pins + newest-before-cutoff for every other name."""
    pins = _pinned()
    p = constraints_path()
    have = {}
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"^([A-Za-z0-9_.-]+)(==|<=)(\S+)$", line.strip())
            if m and m.group(2) == "<=":
                have[_norm(m.group(1))] = m.group(3)
    want = sorted({_norm(n) for n in names} - set(have) - set(pins))
    with ThreadPoolExecutor(8) as ex:
        for n, v in zip(want, ex.map(newest_before, want)):
            if v is None:
                print(f"[deveval] constraints: no release of {n} before {DEP_CUTOFF} (left unconstrained)", flush=True)
            else:
                have[n] = v
    lines = {n: f"{n}<={v}" for n, v in have.items()}  # an UPPER bound: a repository's own range still resolves
    lines.update({n: f"{n}=={v}" for n, v in pins.items()})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# DevEval harness: every unpinned package at most its newest release before {DEP_CUTOFF} "
                 "(kvt.gen_deveval build_constraints); exact harness pins kept\n"
                 + "".join(lines[n] + "\n" for n in sorted(lines)))
    have = lines
    man = _read_manifest()
    man["constraints"] = {"file": p.name, "sha256": _sha_file(p), "cutoff": DEP_CUTOFF, "n": len(have)}
    _write_manifest(man)
    print(f"[deveval] constraints: {len(have)} packages -> {p}", flush=True)
    return p


def harness_package_names(h: Path, venv: Path) -> list[str]:
    """Every distribution in the harness venv + every egg the repositories fetched (names only)."""
    out = subprocess.run([str(venv / "bin" / "python"), "-m", "pip", "freeze", "--all"], capture_output=True,
                         text=True, check=True).stdout.splitlines()
    names = [l.split("==")[0] for l in out if "==" in l]
    for topic in sorted((h / "Source_Code").iterdir()):
        if not topic.is_dir():
            continue
        for repo in sorted(topic.iterdir()):
            eggs = repo / ".eggs"
            if eggs.is_dir():
                names += [e.name.split("-")[0] for e in eggs.iterdir() if e.name.endswith(".egg")]
    return names


# ------------------------------------------------------------------------------------------------ harness
class HarnessLock:
    """One harness job (gold or scoring) per Source_Code copy at a time: an fcntl lock in the harness dir (local
    disk). Blocks (with a message) while another job holds it."""

    def __init__(self, h: Path):
        self.path = h / ".kvt_harness.lock"
        self.f = None

    def __enter__(self) -> "HarnessLock":
        self.f = open(self.path, "a+")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[deveval] waiting for the harness lock {self.path} (another gold/score job)", flush=True)
            fcntl.flock(self.f, fcntl.LOCK_EX)
        self.f.seek(0)
        self.f.truncate()
        self.f.write(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.f.flush()
        return self

    def __exit__(self, *exc: Any) -> None:
        assert self.f is not None
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


# Repositories whose eggs are fetched WITHOUT the time pin (chosen once on the 2026-10-15 gold check: with the pin their
# own requirement ranges resolve to versions without py3.9 wheels / with conflicts; unpinned, their references pass).
UNPINNED_EGG_REPOS = frozenset({
    "Communications/zulip-term", "Database/arctic-latest", "Scientific-Engineering/bentoml",
    "Scientific-Engineering/datasets", "Software-Development/pandas-profiling", "Software-Development/ydata-profiling",
    "Utilities/sacred", "Text-Processing/pycorrector", "Security/threatingestor"})


def _env(h: Path, venv: Path, repo: str | None = None) -> dict[str, str]:
    """Environment of a harness subprocess. The constraints are read from the harness's LOCAL copy
    (``<harness>/constraints.txt``, tools/deveval_harness.sh), never from the network volume."""
    local = h / "constraints.txt"
    pin = local.exists() and repo not in UNPINNED_EGG_REPOS
    tmp = harness_tmpdir(h, repo)
    return {"PATH": f"{venv / 'bin'}:/usr/local/bin:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/root"),
            "NLTK_DATA": str(h / "nltk_data"), "LANG": "C.UTF-8", "PIP_NO_INPUT": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1", **({"PIP_CONSTRAINT": str(local)} if pin else {}),
            **({"TMPDIR": str(tmp)} if tmp else {})}


def harness_tmpdir(h: Path, repo: str | None) -> Path | None:
    """Opt-in ($KVT_DEVEVAL_TMPDIR): the temp dir of a harness subprocess = <that>/<harness name>/<repository hash>
    (repositories of one harness run in parallel), emptied after each repository job (a generated completion once filled
    / with 5.5 GB of recursively nested temp dirs). Unset = the default /tmp."""
    root = os.environ.get("KVT_DEVEVAL_TMPDIR")
    if not root:
        return None
    d = Path(root) / h.name / (_sha(repo)[:12] if repo else "_norepo")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _clear_tmp(h: Path, repo: str | None) -> None:
    tmp = harness_tmpdir(h, repo)
    if tmp is None:
        return
    for p in tmp.iterdir():
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() and not p.is_symlink() else p.unlink(missing_ok=True)


def restore_source(h: Path, venv: Path) -> int:
    """DevEval's check_source_code.py: moves back every tmp_* file a crashed run left swapped. Returns the number of
    restored files."""
    p = subprocess.run([str(venv / "bin" / "python"), "check_source_code.py", str(h / "Source_Code")], cwd=h,
                       env=_env(h, venv), capture_output=True, text=True, check=True)
    n = p.stdout.count("---------------------")
    print(f"[deveval] check_source_code.py: {n} swapped files restored", flush=True)
    return n


def _check_harness(h: Path, venv: Path) -> None:
    for p in (h / "pass_k.py", h / "check_source_code.py", h / "data.jsonl", h / "Source_Code", venv / "bin" / "python"):
        if not p.exists():
            raise SystemExit(f"DevEval harness incomplete: {p} missing (bash tools/deveval_harness.sh)")
    want = _sha("".join(json.dumps(r) for r in _data_rows()))
    have = _sha("".join(json.dumps(json.loads(l)) for l in (h / "data.jsonl").read_text().splitlines() if l.strip()))
    if want != have:
        raise SystemExit(f"{h / 'data.jsonl'} differs from the pinned data.tar.gz")


def run_pass_k(h: Path, venv: Path, work: Path, tag: str, comps: list[dict], repo: str | None = None
               ) -> dict[str, str]:
    """DevEval's own pass_k.py on ``comps`` ([{namespace, completion}], ONE repository; items run sequentially, the
    file swapped in place and restored). Resumes from an existing log of the same tag (pass_k skips logged rows).
    Returns namespace -> Pass / Error / OOM / TimeOut."""
    if not comps:
        return {}
    work.mkdir(parents=True, exist_ok=True)
    out, log = work / f"completion_{tag}.jsonl", work / f"test_output_{tag}.jsonl"
    out.write_text("".join(json.dumps({"namespace": c["namespace"], "completion": c["completion"]}) + "\n"
                           for c in comps))
    cmd = [str(venv / "bin" / "python"), "pass_k.py", "--output_file", str(out), "--log_file", str(log),
           "--source_code_root", str(h / "Source_Code"), "--data_file", str(h / "data.jsonl"), "--n", "1", "--k", "1"]
    budget = 600 + 180 * len(comps)  # DevEval's own limit is 60 s per item; this only guards a hung harness
    try:
        p = subprocess.run(cmd, cwd=h, env=_env(h, venv, repo), check=False, capture_output=True, text=True, timeout=budget)
        if p.returncode != 0:
            (work / f"stderr_{tag}.txt").write_text(p.stderr[-20000:])
    except subprocess.TimeoutExpired:
        (work / f"stderr_{tag}.txt").write_text(f"pass_k.py exceeded {budget} s")
    _clear_tmp(h, repo)
    res: dict[str, str] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                res[r["namespace"]] = r.get("Result") or r.get("result") or "Error"
    return res


def run_repos(h: Path, venv: Path, work: Path, jobs: dict[str, list[tuple[str, list[dict]]]], workers: int,
              label: str) -> dict[str, dict[str, str]]:
    """``jobs``: repository -> [(tag, completions)]. Repositories in parallel (``workers``), every job of one
    repository sequentially (never two runs in one repository). Returns tag -> {namespace: result}."""
    out: dict[str, dict[str, str]] = {}
    n_items = sum(len(c) for js in jobs.values() for _t, c in js)
    t0 = time.time()

    def one(repo: str) -> dict[str, dict[str, str]]:
        return {tag: run_pass_k(h, venv, work, tag, comps, repo) for tag, comps in jobs[repo]}

    done_items = 0
    # biggest repositories first (the tail is short)
    order = sorted(jobs, key=lambda r: -sum(len(c) for _t, c in jobs[r]))
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for i, r in enumerate(ex.map(one, order)):
            out.update(r)
            done_items += sum(len(v) for v in r.values())
            n_pass = sum(v == "Pass" for d in out.values() for v in d.values())
            print(f"[deveval] {label}: repos {i + 1}/{len(order)}, items {done_items}/{n_items}, pass {n_pass}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    return out


def _repo_tag(prefix: str, repo: str, comps: list[dict]) -> str:
    """pass_k work-dir tag (run_pass_k RESUMES from an existing log of the same tag): the scorer version is part of the
    key, so a resume never crosses scorer versions (2026-10-16 incident: a restored work dir handed old-pod results to
    the v1-pod2 re-scoring)."""
    return f"{prefix}_{_sha(SCORER_VERSION + '|' + repo)[:12]}_{_sha(json.dumps(comps, sort_keys=True))[:10]}"


def _copy_logs(work: Path, dest: Path, tags: list[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for t in tags:
        for p in (work / f"completion_{t}.jsonl", work / f"test_output_{t}.jsonl", work / f"stderr_{t}.txt"):
            if p.exists():
                shutil.copyfile(p, dest / p.name)


def gold_body(h: Path, r: dict) -> str:
    lines = (h / "Source_Code" / r["completion_path"]).read_text().splitlines(keepends=True)
    s, e = r["body_position"]
    return "".join(lines[s - 1:e])


def cmd_gold(workers: int = 16, retry_workers: int = 8) -> Path:
    """Gold check of EVERY item (spec §2) -> frozen ``deveval_scorable.json`` + its sha256 in the manifest."""
    if scorable_path().exists():
        raise SystemExit(f"{scorable_path()} exists (frozen; computed once). Move it away explicitly to recompute.")
    h, venv = harness_dir(), harness_venv()
    work = h.parent / "deveval_work" / "gold"
    _check_harness(h, venv)
    rows = _data_rows()
    with HarnessLock(h):
        restore_source(h, venv)
        by_repo: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_repo[r["project_path"]].append({"namespace": r["namespace"], "completion": gold_body(h, r)})
        jobs = {repo: [(_repo_tag("gold", repo, c), c)] for repo, c in by_repo.items()}
        res = run_repos(h, venv, work, jobs, workers, "gold")
        first = {ns: v for d in res.values() for ns, v in d.items()}
        _copy_logs(work, out_root() / "gold", [t for js in jobs.values() for t, _c in js])
        retry = {repo: [c for c in comps if first.get(c["namespace"]) == "TimeOut"] for repo, comps in by_repo.items()}
        retry = {r: c for r, c in retry.items() if c}
        final = dict(first)
        if retry:
            print(f"[deveval] gold: re-running {sum(map(len, retry.values()))} TimeOut items ({len(retry)} repos, "
                  f"{retry_workers} at a time)", flush=True)
            rjobs = {repo: [(_repo_tag("goldretry", repo, c), c)] for repo, c in retry.items()}
            rres = run_repos(h, venv, work, rjobs, retry_workers, "gold retry")
            for d in rres.values():
                final.update({k: (v if v == "Pass" else f"{v} (retry)") for k, v in d.items()})
            _copy_logs(work, out_root() / "gold", [t for js in rjobs.values() for t, _c in js])
        restore_source(h, venv)
    missing = [r["namespace"] for r in rows if r["namespace"] not in final]
    if missing:
        raise SystemExit(f"gold: {len(missing)} items have no result (harness crash?), e.g. {missing[:3]}; "
                         f"re-run the same command (it resumes from the logs in {work})")
    scorable = sorted(k for k, v in final.items() if v == "Pass")
    kinds = Counter(v.replace(" (retry)", "") for v in final.values())
    rec = {"n_items": len(rows), "n_scorable": len(scorable), "failure_kinds": dict(kinds),
           "first_pass_kinds": dict(Counter(first.values())), "n_timeout_retried": sum(map(len, retry.values())),
           "workers": workers, "retry_workers": retry_workers, "harness": str(h),
           "constraints_sha256": _sha_file(h / "constraints.txt") if (h / "constraints.txt").exists() else None,
           "unpinned_egg_repos": sorted(UNPINNED_EGG_REPOS),
           "pip_freeze_sha256": _sha_file(h / "pip_freeze.txt") if (h / "pip_freeze.txt").exists() else None,
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "results": dict(sorted(final.items())), "scorable": scorable}
    p = scorable_path()
    p.write_text(json.dumps(rec, indent=1))
    shutil.copyfile(p, out_root() / p.name)
    man = _read_manifest()
    man["scorable"] = {"file": p.name, "sha256": _sha_file(p), "n_scorable": len(scorable), "n_items": len(rows),
                       "failure_kinds": dict(kinds)}
    _write_manifest(man)
    print(f"[deveval] gold: {len(scorable)}/{len(rows)} scorable; kinds {dict(kinds)}; frozen {p} "
          f"(sha256 {man['scorable']['sha256'][:16]})", flush=True)
    return p


@lru_cache(maxsize=1)
def scorable_ids() -> frozenset[str]:
    p = scorable_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m kvt.gen_deveval gold` (the frozen scorable set)")
    want = _read_manifest().get("scorable", {}).get("sha256")
    if want and want != _sha_file(p):
        raise RuntimeError(f"{p} does not match its manifest sha256 (the scorable set is frozen)")
    return frozenset(json.loads(p.read_text())["scorable"])


# ------------------------------------------------------------------------------------------------ splits (pure)
def choose_eval(items_by_repo: dict[str, list[Any]], n: int = EVAL_N, per_repo: int = PER_REPO) -> list[Any]:
    """Eval items: repositories in order_key(project_path) order, each its first ``per_repo`` items in
    order_key(namespace) order, until ``n`` items (``items_by_repo`` holds only scorable, length-fitting items)."""
    out: list[Any] = []
    for repo in sorted(items_by_repo, key=order_key):
        for it in sorted(items_by_repo[repo], key=lambda it: order_key(it.id))[:per_repo]:
            if len(out) >= n:
                return out
            out.append(it)
    return out


def split_pool(items: list[Any], eval_repos: set[str]) -> tuple[list[Any], list[Any], list[str]]:
    """(train in seeded order, val in seeded order, val repositories): the pool = items of repositories NOT in the
    eval; val = 10% (4-100) chosen BY REPOSITORY with ``kvt.taskdata.choose_val_docs``."""
    from .taskdata import choose_val_docs, seeded_order

    pool = [it for it in items if it.meta["group"] not in eval_repos]
    n_by_repo = Counter(it.meta["group"] for it in pool)
    val_repos = choose_val_docs(dict(n_by_repo))
    vset = set(val_repos)
    return (seeded_order([it for it in pool if it.meta["group"] not in vset]),
            seeded_order([it for it in pool if it.meta["group"] in vset]), val_repos)


def stage1_docs(items: list[Any]) -> list[dict]:
    """Per file (completion_path), the LONGEST context among ``items`` (ties: the larger namespace hash loses)."""
    best: dict[str, Any] = {}
    for it in sorted(items, key=lambda it: order_key(it.id)):
        f = it.meta["completion_path"]
        if f not in best or len(it.context) > len(best[f].context):
            best[f] = it
    return [{"doc_id": file_doc_id(f), "file": f, "group": it.meta["group"], "context": it.context,
             "from_item": it.id} for f, it in sorted(best.items(), key=lambda kv: file_doc_id(kv[0]))]


def build_splits(force: bool = False) -> tuple[Path, Path]:
    """Eval file + task file (both from the frozen scorable set). Idempotent unless ``force``."""
    from .taskdata import TRAIN_CAP, SEED, prefill_text, task_file, _tokenizer_count

    tf, ef = task_file("deveval"), eval_path()
    if tf.exists() and ef.exists() and not force:
        return ef, tf
    ok = scorable_ids()
    count = _tokenizer_count()
    items = [it for it in all_items() if it.id in ok]
    tokens = {it.id: count(prefill_text(it.context)) for it in items}
    fits = [it for it in items if tokens[it.id] <= MAX_PREFILL_TOKENS]
    too_long = sorted(it.id for it in items if tokens[it.id] > MAX_PREFILL_TOKENS)
    by_repo: dict[str, list[Any]] = defaultdict(list)
    for it in fits:
        by_repo[it.meta["group"]].append(it)
    ev = choose_eval(by_repo)
    eval_repos = {it.meta["group"] for it in ev}
    train, val, val_repos = split_pool(fits, eval_repos)
    sha = _read_manifest().get("scorable", {}).get("sha256") or _sha_file(scorable_path())
    erec = {"bench": "deveval", "version": VERSION, "salt": SALT, "max_prefill_tokens": MAX_PREFILL_TOKENS,
            "per_repo": PER_REPO, "n": len(ev), "scorable_sha256": sha, "eval_repos": sorted(eval_repos),
            "items": [{"id": it.id, "context": it.context, "question": it.question,
                       "meta": {**it.meta, "document": it.meta["group"], "context_tokens": tokens[it.id]}}
                      for it in ev]}
    s1_train = stage1_docs(train)
    s1_val = stage1_docs(val)
    for d in s1_train + s1_val:
        d["tokens"] = tokens[d["from_item"]]
    for d in s1_train:
        d["split"] = "train"
    for d in s1_val:
        d["split"] = "val"
    used = train + val
    vset = set(val_repos)
    docs: dict[str, dict] = {}
    for it in used:
        docs.setdefault(it.meta["doc_id"], {"doc_id": it.meta["doc_id"], "context": it.context,
                                            "tokens": tokens[it.id], "group": it.meta["group"],
                                            "split": "val" if it.meta["group"] in vset else "train"})
    row = lambda it: {"id": it.id, "doc_id": it.meta["doc_id"], "question": it.question, "answer": None,  # noqa: E731
                      "group": it.meta["group"]}
    trec = {"bench": "deveval", "version": "v1", "seed": SEED, "train_cap": TRAIN_CAP,
            "max_doc_tokens": MAX_PREFILL_TOKENS, "eval_bench": "deveval", "split_rule": "by repository (group)",
            "scorable_sha256": sha, "eval_repos": sorted(eval_repos), "val_repos": val_repos,
            "dropped_eval_overlap_docs": [], "dropped_too_long_docs": too_long,
            "dropped_eval_repo_items": sum(len(v) for r, v in by_repo.items() if r in eval_repos) - len(ev),
            "n_candidate_items": len(items), "docs": [docs[k] for k in sorted(docs)],
            "train": [row(it) for it in train], "val": [row(it) for it in val],
            "stage1_docs": s1_train + s1_val}
    for path, rec in ((ef, erec), (tf, trec)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    man = _read_manifest()
    man["splits"] = {"eval": {"file": ef.name, "sha256": _sha_file(ef), "n": len(ev), "repos": len(eval_repos)},
                     "task": {"file": str(tf), "sha256": _sha_file(tf), "train": len(train), "val": len(val),
                              "train_repos": len({it.meta['group'] for it in train}), "val_repos": len(val_repos)}}
    _write_manifest(man)
    print(f"[deveval] splits: eval {len(ev)} items / {len(eval_repos)} repos; train {len(train)} / val {len(val)} "
          f"items ({len(val_repos)} val repos); stage-1 files train {len(s1_train)} / val {len(s1_val)}; too long "
          f"{len(too_long)}", flush=True)
    try:
        from . import taskdata

        taskdata._load.cache_clear()
    except Exception:
        pass
    eval_items.cache_clear()
    return ef, tf


@lru_cache(maxsize=1)
def _eval_items_cached() -> tuple[Any, ...]:
    from .reason import ReasonItem

    p = eval_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m kvt.gen_deveval splits` (after the gold check)")
    rec = json.loads(p.read_text())
    return tuple(ReasonItem(id=r["id"], context=r["context"], question=r["question"], answer=None, meta=r["meta"])
                 for r in rec["items"])


def eval_items() -> list[Any]:
    """The ``deveval`` eval items (frozen file), repository-major in the split's hash order."""
    return list(_eval_items_cached())


eval_items.cache_clear = _eval_items_cached.cache_clear  # type: ignore[attr-defined]


# ------------------------------------------------------------------------------------------------ extraction
FENCE_RE = re.compile(r"```[ \t]*(?:python3|python|py)?[ \t]*\n(.*?)```", flags=re.S | re.I)
_EMPTY_STMT = (ast.Pass,)


def _is_doc(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
        and isinstance(node.value.value, str)


def _trivial(stmts: list[ast.stmt]) -> bool:
    """Only pass / ... / docstrings: an empty body."""
    return all(isinstance(s, _EMPTY_STMT) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                              and (s.value.value is Ellipsis or isinstance(s.value.value, str)))
               for s in stmts)


def _parse_body(body: str) -> list[ast.stmt] | None:
    """Statements of a function body (any indentation), or None when it does not parse inside a def."""
    try:
        tree = ast.parse("def _kvt_body_():\n" + textwrap.indent(textwrap.dedent(body), "    "))
    except SyntaxError:
        return None
    return tree.body[0].body  # type: ignore[attr-defined]


def extract_body(text: str, name: str) -> tuple[str, str]:
    """(kind, body) of a model reply (spec §4): code = the LONGEST fenced block (```python / ```py / ```python3 /
    bare), else the whole reply (kind ``no_block``); if the code defines ``name``, its body without the docstring,
    else the code is taken to be the body. kind: ``ok`` / ``no_block`` (whole reply used; still tested) /
    ``unparseable`` / ``empty_body`` (no statement beyond pass / ... / a docstring)."""
    blocks = FENCE_RE.findall(text)
    code = max(blocks, key=len) if blocks else text.strip("\n")
    kind = "ok" if blocks else "no_block"
    if not code.strip():
        return "empty_body", "    pass\n"
    src = textwrap.dedent(code)
    body = src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None
    if tree is not None:
        lines = src.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                stmts = list(node.body)
                if len(stmts) > 1 and _is_doc(stmts[0]):
                    stmts = stmts[1:]
                if _trivial(stmts):
                    return "empty_body", "    pass\n"
                first = stmts[0]
                if first.lineno == node.lineno:  # one-line def: `def f(x): return x`
                    seg = lines[first.lineno - 1][first.col_offset:]
                    body = "    " + seg + "".join(lines[first.lineno:node.end_lineno])
                else:
                    start = first.lineno - 1
                    # keep comment lines between the docstring and the first statement? no: start at the statement
                    body = "".join(lines[start:node.end_lineno])
                break
    stmts_b = _parse_body(body)
    if stmts_b is None:
        return ("no_block" if kind == "no_block" else "unparseable"), body
    if _trivial(stmts_b):
        return "empty_body", "    pass\n"
    return kind, body


# ------------------------------------------------------------------------------------------------ scoring
def _header(path: Path) -> dict:
    with open(path) as f:
        first = f.readline()
    h = json.loads(first) if first.strip() else {}
    return h if "id" not in h else {}


def arm_key(path: Path) -> str:
    """Model / arm of a kvt.reason result file: native files are keyed by MODEL (shared across pairs), pair files by
    ``<A>-to-<B>:<arm>``."""
    s = _header(path).get("settings", {})
    if "native" in s:
        return f"native:{s['model']}:{s['native']}"
    pair = path.parent.name
    return f"{pair}:{s.get('arm', path.stem)}"


def is_think(path: Path) -> bool:
    """A thinking-on result file (bench ``deveval_think``): only the text after </think> is scored."""
    return str(_header(path).get("settings", {}).get("bench", "")).endswith("_think")


def scores_path(result: Path) -> Path:
    return result.with_name(result.stem + ".scores.jsonl")


def _row_key(r: dict, akey: str) -> tuple[str, str, str]:
    return (r["id"], _sha(r["text"]), akey)


def read_scores(result: Path) -> dict[tuple[str, str, str], dict]:
    p = scores_path(result)
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                if s.get("scorer") == SCORER_VERSION:
                    out[(s["id"], s["text_sha256"], s["arm_key"])] = s
    return out


def _gen_kind(r: dict) -> str | None:
    if r.get("looped"):
        return "looped"
    if not r.get("finished"):
        return "out_of_budget"
    return None


def score_files(paths: list[Path], workers: int = 16, retry_workers: int = 8) -> dict[str, dict]:
    """Score every row of every result file not yet scored (by id + text sha + arm key + scorer version); append to
    ``<result>.scores.jsonl``. Returns {result path: per-file summary}. Thinking-on files (``deveval_think``): the code
    is extracted from the text after </think> only; never closed -> kind ``unparseable`` (``think_closed`` False)."""
    from .reason import chat_of_settings, final_part, think_answer

    meta = {r["namespace"]: r for r in _data_rows()}
    h, venv = harness_dir(), harness_venv()
    todo: dict[Path, list[dict]] = {}
    new_rows: dict[Path, list[dict]] = defaultdict(list)
    for p in paths:
        akey = arm_key(p)
        think = is_think(p)
        chat = chat_of_settings(_header(p).get("settings"))  # the generating family's stop strings (Qwen3 if unset)
        have = read_scores(p)
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if "id" in r]
        for r in rows:
            k = _row_key(r, akey)
            if k in have:
                continue
            if r["id"] not in meta:
                raise SystemExit(f"{p}: item {r['id']!r} is not a DevEval namespace")
            base = {"id": r["id"], "text_sha256": k[1], "arm_key": akey, "scorer": SCORER_VERSION,
                    "repo": meta[r["id"]]["project_path"]}
            gk = _gen_kind(r)
            if gk is not None:
                new_rows[p].append({**base, "kind": gk, "result": None, "pass": False})
                continue
            reply = think_answer(r["text"], chat) if think else final_part(r["text"], chat)
            if reply is None:  # thinking never closed: no answer
                new_rows[p].append({**base, "kind": "unparseable", "result": None, "pass": False, "think_closed": False})
                continue
            kind, body = extract_body(reply, meta[r["id"]]["namespace"].split(".")[-1])
            if kind in ("unparseable", "empty_body"):
                new_rows[p].append({**base, "kind": kind, "result": None, "pass": False})
                continue
            todo.setdefault(p, []).append({**base, "kind": kind, "completion": body})
    n_run = sum(map(len, todo.values()))
    if n_run:
        _check_harness(h, venv)
        work = h.parent / "deveval_work" / "score"
        with HarnessLock(h):
            restore_source(h, venv)
            jobs: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
            tag_rows: dict[str, tuple[Path, list[dict]]] = {}
            for p, rs in todo.items():
                by_repo: dict[str, list[dict]] = defaultdict(list)
                for x in rs:
                    by_repo[x["repo"]].append(x)
                for repo, xs in by_repo.items():
                    comps = [{"namespace": x["id"], "completion": x["completion"]} for x in xs]
                    tag = _repo_tag("score", f"{p}|{repo}", comps)
                    jobs[repo].append((tag, comps))
                    tag_rows[tag] = (p, xs)
            res = run_repos(h, venv, work, jobs, workers, f"score ({n_run} completions)")
            retry_jobs: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
            retry_of: dict[str, str] = {}  # first-pass tag -> its TimeOut re-run tag
            for repo, js in jobs.items():
                for tag, comps in js:
                    again = [c for c in comps if res.get(tag, {}).get(c["namespace"]) == "TimeOut"]
                    if again:
                        rt = _repo_tag("scoreretry", tag, again)
                        retry_jobs[repo].append((rt, again))
                        retry_of[tag] = rt
            rres: dict[str, dict[str, str]] = {}
            if retry_jobs:
                print(f"[deveval] score: re-running {sum(len(c) for js in retry_jobs.values() for _t, c in js)} "
                      f"TimeOut completions ({len(retry_jobs)} repos, {retry_workers} at a time)", flush=True)
                rres = run_repos(h, venv, work, dict(retry_jobs), retry_workers, "score retry")
            restore_source(h, venv)
        for tag, (p, xs) in tag_rows.items():
            first, again = res.get(tag, {}), rres.get(retry_of.get(tag, ""), {})
            for x in xs:
                result = first.get(x["id"])
                timeout_retried = result == "TimeOut"
                if timeout_retried:
                    result = again.get(x["id"], result)
                if result is None:
                    raise SystemExit(f"score: no harness result for {x['id']} ({tag}); see {work}/stderr_{tag}.txt")
                new_rows[p].append({**{k: v for k, v in x.items() if k != "completion"},
                                    "result": result, "pass": result == "Pass", "timeout_retried": timeout_retried})
        _copy_logs(work, out_root() / "score_logs", list(tag_rows) + list(retry_of.values()))
    summary = {}
    for p in paths:
        if new_rows.get(p):
            with open(scores_path(p), "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in new_rows[p])
        sc = read_scores(p)
        kinds = Counter(s["kind"] for s in sc.values())
        summary[str(p)] = {"arm_key": arm_key(p), "rows": len(sc), "pass": sum(s["pass"] for s in sc.values()),
                           "kinds": dict(kinds), "results": dict(Counter(s["result"] for s in sc.values()))}
        print(f"[deveval] scored {p}: {summary[str(p)]}", flush=True)
    return summary


def arm_scores(first: Path, retry: Path | None = None, ids: list[str] | None = None) -> dict[str, dict]:
    """Analyzer API: per item of an arm, first pass + budget retry merged with ``kvt.reason.merge_retry``; each row
    gets ``pass`` (bool), ``kind`` (ok / no_block / unparseable / empty_body / looped / out_of_budget) and ``result``
    (the DevEval result or None). Items without a score raise (score the files first). ``ids`` restricts the items."""
    from .reason import merge_retry, read_results

    a = read_results(first)
    b = read_results(retry) if retry is not None and retry.exists() else {}
    merged = merge_retry(a, b)
    scores = {}
    for p in [first] + ([retry] if retry is not None and retry.exists() else []):
        scores.update(read_scores(p))
    akeys = {arm_key(first)} | ({arm_key(retry)} if retry is not None and retry.exists() else set())
    out = {}
    for i, r in merged.items():
        if ids is not None and i not in ids:
            continue
        s = next((scores[k] for k in ((i, _sha(r["text"]), ak) for ak in akeys) if k in scores), None)
        if s is None:
            raise KeyError(f"{first}: item {i} is not scored (python -m kvt.gen_deveval score ...)")
        out[i] = {**r, "pass": bool(s["pass"]), "kind": s["kind"], "result": s["result"]}
    if ids is not None:
        missing = [i for i in ids if i not in out]
        if missing:
            raise KeyError(f"{first}: {len(missing)} requested items have no row, e.g. {missing[:3]}")
    return out


def arm_counts(rows: dict[str, dict]) -> dict[str, Any]:
    """Per-arm table (spec §4): n, pass@1, and the failure kinds after the retry."""
    n = len(rows)
    kinds = Counter(r["kind"] for r in rows.values())
    return {"n": n, "pass@1": sum(r["pass"] for r in rows.values()) / max(n, 1),
            **{k: kinds.get(k, 0) for k in ("no_block", "unparseable", "empty_body", "looped", "out_of_budget")},
            "tested": sum(r["result"] is not None for r in rows.values()),
            "results": dict(Counter(r["result"] for r in rows.values() if r["result"] is not None))}


# ------------------------------------------------------------------------------------------------ stats
def stats() -> dict[str, Any]:
    import statistics

    from .taskdata import _load

    ev = eval_items()
    rec = _load("deveval")
    toks = sorted(it.meta["context_tokens"] for it in ev)

    def pct(xs: list[int], q: float) -> int:
        return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]

    tr_tok = sorted(d["tokens"] for d in rec["docs"])
    s1 = [d for d in rec["stage1_docs"] if d["split"] == "train"]
    out = {"eval_items": len(ev), "eval_repos": len({it.meta["group"] for it in ev}),
           "eval_context_tokens": {q: pct(toks, v) for q, v in (("min", 0), ("p25", .25), ("median", .5),
                                                                 ("p75", .75), ("p90", .9), ("max", 1))},
           "eval_mean_tokens": round(statistics.mean(toks)),
           "train_items": len(rec["train"]), "val_items": len(rec["val"]),
           "train_repos": len({r["group"] for r in rec["train"]}), "val_repos": len(rec["val_repos"]),
           "train_val_context_tokens": {"min": tr_tok[0], "median": pct(tr_tok, .5), "max": tr_tok[-1]},
           "stage1_train_files": len(s1), "stage1_train_tokens": sum(d["tokens"] for d in s1),
           "stage1_val_files": sum(d["split"] == "val" for d in rec["stage1_docs"]),
           "too_long_scorable": len(rec["dropped_too_long_docs"]), "scorable": len(scorable_ids()),
           "dropped_eval_repo_items": rec["dropped_eval_repo_items"]}
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m kvt.gen_deveval")
    ap.add_argument("cmd", choices=["fetch", "constraints", "gold", "splits", "stats", "score", "report"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--retry-workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.workers > 16 or a.retry_workers > 8:
        raise SystemExit("spec §2/§4: at most 16 repositories in parallel, TimeOut re-runs at most 8")
    if a.cmd == "fetch":
        fetch()
    elif a.cmd == "constraints":  # names: the venv + fetched eggs (+ extra names given as paths)
        build_constraints(harness_package_names(harness_dir(), harness_venv()) + list(a.paths))
    elif a.cmd == "gold":
        cmd_gold(a.workers, a.retry_workers)
    elif a.cmd == "splits":
        build_splits(force=a.force)
    elif a.cmd == "stats":
        print(json.dumps(stats(), indent=1))
    elif a.cmd == "score":
        score_files([Path(p) for p in a.paths], a.workers, a.retry_workers)
    elif a.cmd == "report":
        first = Path(a.paths[0])
        retry = Path(a.paths[1]) if len(a.paths) > 1 else None
        print(json.dumps({"arm_key": arm_key(first), **arm_counts(arm_scores(first, retry))}, indent=1))
    return 0


if __name__ == "__main__":
    import importlib

    rc = importlib.import_module("kvt.gen_deveval").main()
    sys.stdout.flush()
    os._exit(rc)
