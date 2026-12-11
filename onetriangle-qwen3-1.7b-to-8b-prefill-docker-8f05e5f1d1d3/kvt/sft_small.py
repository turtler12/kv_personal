"""1015: the STRONGEST reasonable fine-tuned 1.7B (instructions/1015_finetune_vs_transfer.md §4 + §11): standard
completion-only SFT of the small model, full fine-tuning or LoRA, on the generation task benches (thinking OFF).

Targets (one TARGET FILE per (bench, split, kind), the kvt.reason result-file format -- header + rows {id, text,
finished, looped, pred, correct} -- so the KVLingo task stage 2 reads the SAME files for T-gold / T-filt via
``kvt.task_stage2.trace_file(..., target=kind)``):

  gold     DevEval: the reference function -- a fenced ```python block holding the signature + docstring exactly as the
           question shows them, then the reference body (DevEval Source_Code at ``body_position``) -- + <|im_end|>
           (:func:`deveval_gold_text`; checked with the scorer's own extractor on every item: ``check-gold``).
           QMSum: the release's reference answer + <|im_end|>.
  8b_filt  DevEval: the 8B's thinking-off responses at the eval protocol (first pass 1,024, out-of-budget retry 4,096),
           k = 4 samples per item (kvt.reason seeds 1-4 on ``deveval_task_{train,val}``), keep the SHORTEST one that
           PASSES its tests; none passes -> the shortest finished one; none finished -> seed 1's (rejection sampling).
  8b_think thinking-ON benches (1015 phase 4): the 8B's FULL thinking-on responses at the eval protocol (seed 0, first
           pass 4,096 + out-of-budget retry 8,192, merged), generated with KVT_REASON_SAVE_IDS=1 so the rows carry the
           generated token ids (``gen_ids``: trained on as generated, never re-tokenised); ``build-think``.
  8b_s0    the KVLingo task map's own targets: the 8B's seed-0 responses at the first-pass budget (the trace file of
           ``kvt.task_stage2.trace_file``; out-of-budget = truncated, kept, no stop token). F-KD trains on these (the
           same items / text as the map T).

Training (``train``): prompt = the eval's thinking-off prompt (``kvt.reason.build_ids(thinking=False)``), target =
the target text's tokens (stop token stripped) + <|im_end|> when the response finished. Loss = token-level mean
cross-entropy over the ANSWER tokens of the effective batch (prompt masked; logits computed only on the answer rows,
``logits_to_keep``); ``--kd`` adds the forward KL(8B native || student) over the same rows (token-level mean, weight 1;
teacher logits memoised in host RAM). Full fine-tuning: fp32 master weights, bf16 autocast, AdamW (wd 0.01), grad clip
1.0; LoRA: rank 64, alpha 128, dropout 0.05 on q/k/v/o/gate/up/down (fp32 adapters on frozen bf16 weights), AdamW
wd 0. Cosine schedule with 5% linear warmup over ``epochs`` epochs; data order = a seeded permutation per epoch;
micro-batch 1 (one unpadded sequence, flash SDPA, per-layer gradient checkpointing sized per item), effective batch
``--eff-batch`` (8 below 500 items, else 16). A checkpoint per epoch: the (merged) bf16 weights in
``$KVT_SFT_ROOT/<out>-ep<e>/model.safetensors`` + ``sft.json`` (record; its ``digest`` keys the eval results), evaluated
by ``kvt.reason`` arm ``A@sft:<out>-ep<e>`` (the base model generating alone).

Selection (§11.4): DevEval -- repo-grouped 4-fold CV over the train + val pool (``--fold i``: train on the other folds;
held-out fold = kvt.reason bench ``deveval_cv<i>``); then refit on train with the chosen (lr, epoch).

    python -m kvt.sft_small targets deveval gold            # target files (train + val)
    python -m kvt.sft_small check-gold deveval              # extractor check (+ a harness result file to score)
    python -m kvt.sft_small train --bench deveval --target gold --mode full --lr 1e-5 --out dv_f1_lr1e-5_f0 --fold 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

TARGET_KINDS = ("gold", "8b_filt", "8b_s0", "8b_think")
THINK_FIRST, THINK_RETRY = 4096, 8192  # thinking-on eval protocol: first pass + out-of-budget retry (kvt.reason)
CV_FOLDS = 4
SAMPLE_SEEDS = (1, 2, 3, 4)  # 8B rejection-sampling seeds (kvt.reason --seed) = the k = 4 eval sample seeds
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def sft_root() -> Path:
    return Path(os.environ.get("KVT_SFT_ROOT", "/dev/shm/ft1015"))


def sft_dir(name: str) -> Path:
    return sft_root() / name


def read_record(name: str) -> dict:
    p = sft_dir(name) / "sft.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (fine-tuned checkpoint {name!r}; KVT_SFT_ROOT={sft_root()})")
    return json.loads(p.read_text())


# ------------------------------------------------------------------------------------------------ items / folds
def pool_items(bench: str) -> list[Any]:
    """train + val items of the task file (seeded orders), the CV pool."""
    from .taskdata import task_items

    return task_items(bench, "train") + task_items(bench, "val")


def group_of(it: Any) -> str:
    return it.meta.get("group") or it.meta["doc_id"]


@lru_cache(maxsize=None)
def cv_assignment(bench: str, k: int = CV_FOLDS) -> dict[str, int]:
    """group (repository) -> fold: groups in decreasing size (ties: sha256 order), each to the fold with the fewest
    items so far (ties: lowest fold) -- deterministic, balanced, never splits a group."""
    sizes: dict[str, int] = {}
    for it in pool_items(bench):
        sizes[group_of(it)] = sizes.get(group_of(it), 0) + 1
    order = sorted(sizes, key=lambda g: (-sizes[g], hashlib.sha256(f"cv1015|{g}".encode()).hexdigest()))
    load = [0] * k
    out = {}
    for g in order:
        f = min(range(k), key=lambda i: (load[i], i))
        out[g] = f
        load[f] += sizes[g]
    return out


def cv_items(bench: str, fold: int, held_out: bool = True) -> list[Any]:
    """Pool items of fold ``fold`` (held_out) or of every other fold (training items of that fold), pool order."""
    asg = cv_assignment(bench)
    return [it for it in pool_items(bench) if (asg[group_of(it)] == fold) == held_out]


# ------------------------------------------------------------------------------------------------ gold targets
def _question_block(question: str) -> str:
    """The signature + docstring the DevEval question shows (its last ```Python fenced block), verbatim."""
    i = question.rfind("```Python\n")
    j = question.find("\n```", i + len("```Python\n"))
    if i < 0 or j < 0:
        raise ValueError("DevEval question without a ```Python block")
    return question[i + len("```Python\n"):j]


@lru_cache(maxsize=1)
def _deveval_rows() -> dict[str, dict]:
    from .gen_deveval import _data_rows

    return {r["namespace"]: r for r in _data_rows()}


def deveval_gold_text(item: Any, body: str) -> str:
    """```python + signature/docstring (from the question) + the reference body + ``` (no stop token). A bare ``` line
    inside the question's docstring (2 of 520 items) is dropped: it would close the fence for the scorer's extractor."""
    head = "\n".join(ln for ln in _question_block(item.question).rstrip("\n").split("\n") if ln.strip() != "```")
    return f"```python\n{head}\n{body.rstrip(chr(10))}\n```"


def deveval_gold_bodies(ids: list[str]) -> dict[str, str]:
    """Reference bodies from the harness's Source_Code, read under the harness lock (a scorer swaps files in place)."""
    from .gen_deveval import HarnessLock, gold_body, harness_dir

    rows = _deveval_rows()
    h = harness_dir()
    with HarnessLock(h):
        return {i: gold_body(h, rows[i]) for i in ids}


def target_path(bench: str, split: str, kind: str) -> Path:
    from .reason import _reason_root

    return _reason_root() / f"{bench}_task_{split}" / "targets" / f"{kind}.jsonl"


def _write_targets(path: Path, header: dict, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("/root" if os.access("/root", os.W_OK) else "/tmp") / f".{path.name}.{os.getpid()}.part"
    tmp.write_text("\n".join([json.dumps(header)] + [json.dumps(r, ensure_ascii=False) for r in rows]) + "\n")
    import shutil

    shutil.copyfile(tmp, path)  # geesefs: copy, not rename across filesystems
    tmp.unlink()


def _row(it_id: str, text: str, finished: bool, **extra: Any) -> dict:
    return {"id": it_id, "text": text, "finished": finished, "looped": False, "pred": text.strip() or None,
            "correct": bool(finished), **extra}


def build_gold(bench: str, split: str) -> Path:
    from .taskdata import task_digest, task_items

    items = task_items(bench, split)
    if bench == "deveval":
        bodies = deveval_gold_bodies([it.id for it in items])
        rows = [_row(it.id, deveval_gold_text(it, bodies[it.id]) + "<|im_end|>", True) for it in items]
    elif bench in ("qmsum", "math500", "bcb"):  # the release's reference answer (math500 / bcb: builder 2's it.answer)
        rows = [_row(it.id, str(it.answer).strip() + "<|im_end|>", True) for it in items]
    else:
        raise SystemExit(f"gold targets: deveval / qmsum / math500 / bcb only, not {bench}")
    p = target_path(bench, split, "gold")
    _write_targets(p, {"settings": {"targets": "gold", "bench": f"{bench}_task_{split}"}, "task_digest":
                       task_digest(bench), "built": time.strftime("%Y-%m-%d %H:%M:%S")}, rows)
    print(f"[sft_small] {p}: {len(rows)} gold targets", flush=True)
    return p


def sample_files(bench: str, split: str, seed: int, model: str = "8B") -> tuple[Path, Path | None]:
    """(first pass, retry) result files of ``model`` on ``<bench>_task_<split>`` at ``seed`` (eval protocol)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import reason_ci as RC  # noqa: E402

    from .taskdata import nothink_budget

    found = RC.discover(f"{bench}_task_{split}", f"1.7B-{model}", first_max_new=nothink_budget(bench), seed=seed)
    f = found.get("B")
    if f is None or f.first is None:
        raise FileNotFoundError(f"no {model} seed-{seed} samples on {bench}_task_{split}")
    return f.first, f.retry


def build_8b_filt(bench: str, split: str, seeds: tuple[int, ...] = SAMPLE_SEEDS) -> Path:
    """Rejection sampling over the k seeds (module doc). DevEval only (QMSum has no checker)."""
    from .gen_deveval import arm_scores
    from .taskdata import task_digest, task_items

    if bench != "deveval":
        raise SystemExit("8b_filt: DevEval only")
    items = task_items(bench, split)
    per_seed = {}
    files = {}
    for s in seeds:
        first, retry = sample_files(bench, split, s)
        files[s] = [str(first), str(retry) if retry else None]
        per_seed[s] = arm_scores(first, retry, ids=[it.id for it in items])
    rows, stats = [], {"pass": 0, "finished_fallback": 0, "unfinished_fallback": 0}
    for it in items:
        cands = [(per_seed[s][it.id], s) for s in seeds]
        ok = [c for c in cands if c[0]["pass"]]
        fin = [c for c in cands if c[0]["finished"]]
        if ok:
            r, s = min(ok, key=lambda c: (c[0]["gen_tokens"], c[1]))
            stats["pass"] += 1
        elif fin:
            r, s = min(fin, key=lambda c: (c[0]["gen_tokens"], c[1]))
            stats["finished_fallback"] += 1
        else:
            r, s = cands[0]
            stats["unfinished_fallback"] += 1
        rows.append(_row(it.id, r["text"], bool(r["finished"]), seed=s, passed=bool(r["pass"]),
                         gen_tokens=r["gen_tokens"], n_pass_of_k=len(ok)))
    p = target_path(bench, split, "8b_filt")
    _write_targets(p, {"settings": {"targets": "8b_filt", "bench": f"{bench}_task_{split}", "seeds": list(seeds),
                                    "rule": "shortest passing of k; else shortest finished; else first seed"},
                       "files": files, "stats": stats, "task_digest": task_digest(bench),
                       "built": time.strftime("%Y-%m-%d %H:%M:%S")}, rows)
    print(f"[sft_small] {p}: {len(rows)} targets, {stats}", flush=True)
    return p


def build_8b_think(bench: str, split: str, root: str | None = None, partial: bool = False) -> Path:
    """Target file of the 8B's full thinking-on responses (module doc) from the seed-0 result files of
    ``<bench>_task_<split>`` under ``root`` (a LOCAL kvt.reason root, KVT_REASON_ROOT of the generation job; default the
    current one). Every row keeps its ``gen_ids``; the header counts finished / out-of-budget / looped."""
    import sys

    from .reason import merge_retry, read_results
    from .taskdata import task_digest, task_items

    if root:
        os.environ["KVT_REASON_ROOT"] = root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import reason_ci as RC  # noqa: E402

    rb = f"{bench}_task_{split}"
    f = RC.discover(rb, "1.7B-8B", first_max_new=THINK_FIRST, seed=0).get("B")
    if f is None or f.first is None:
        raise FileNotFoundError(f"no 8B seed-0 {THINK_FIRST}-token samples on {rb} under {os.environ.get('KVT_REASON_ROOT')}")
    first = read_results(f.first)
    retry = read_results(f.retry) if f.retry is not None else {}
    merged = merge_retry(first, retry)
    items = task_items(bench, split)
    if partial:  # smoke only: the items generated so far (header marks it)
        items = [it for it in items if it.id in merged]
    miss = [it.id for it in items if it.id not in merged]
    if miss:
        raise SystemExit(f"{rb}: {len(miss)} items without a response, e.g. {miss[:3]}")
    pend = [it.id for it in items if merged[it.id]["outcome"] == "out_of_budget" and not merged[it.id]["retried"]]
    if pend:
        raise SystemExit(f"{rb}: {len(pend)} out-of-budget items not retried yet, e.g. {pend[:3]}")
    rows, stats = [], {"finished": 0, "out_of_budget": 0, "looped": 0, "retried": 0, "no_ids": 0}
    for it in items:
        r = merged[it.id]
        if "gen_ids" not in r:
            stats["no_ids"] += 1
        stats["finished"] += bool(r["finished"])
        stats["looped"] += bool(r.get("looped"))
        stats["out_of_budget"] += (not r["finished"]) and not r.get("looped")
        stats["retried"] += bool(r["retried"])
        rows.append({k: r[k] for k in ("id", "text", "finished", "looped", "pred", "correct", "outcome", "gen_tokens",
                                       "think_closed", "retried") if k in r} | ({"gen_ids": r["gen_ids"]}
                                                                               if "gen_ids" in r else {}))
    p = target_path(bench, split, "8b_think")
    hdr = {"settings": {"targets": "8b_think", "bench": rb, "seed": 0, "first_max_new": THINK_FIRST,
                        "retry_max_new": THINK_RETRY, "thinking": True, "partial": partial},
           "files": [str(f.first), str(f.retry) if f.retry else None], "stats": stats, "task_digest": task_digest(bench),
           "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_targets(p, hdr, rows)
    print(f"[sft_small] {p}: {len(rows)} targets, {stats}", flush=True)
    return p


def is_thinking(bench: str) -> bool:
    """A thinking-ON task bench (no first-pass response budget registered for thinking off)."""
    from .taskdata import nothink_budget

    return nothink_budget(bench) is None


def _seed0_retry(bench: str, split: str, first: Path, budget: int | None) -> Path | None:
    """The 8B's seed-0 out-of-budget retry file matching the 8b_s0 first-pass file ``first`` (None when there is none:
    DevEval / QMSum targets are first pass only)."""
    import sys

    if budget is None:
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import reason_ci as RC  # noqa: E402

    f = RC.discover(f"{bench}_task_{split}", "1.7B-8B", first_max_new=budget, seed=0).get("B")
    if f is None or f.retry is None or Path(f.first) != Path(first):
        return None
    return Path(f.retry)


def target_rows(bench: str, split: str, kind: str) -> dict[str, dict]:
    """{item id: target row} of a target kind (8b_s0 = the task map's own trace file)."""
    from .reason import read_results

    if kind == "8b_s0":
        from .task_stage2 import trace_file
        from .taskdata import nothink_budget

        budget = nothink_budget(bench)
        p = trace_file(bench, split, "8B", budget)
        retry = _seed0_retry(bench, split, p, budget)
        if retry is not None:  # out-of-budget responses re-generated at the retry budget (math500 / bcb): merged rows
            from .reason import merge_retry

            return merge_retry(read_results(p), read_results(retry))
    else:
        p = target_path(bench, split, kind)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: python -m kvt.sft_small targets {bench} {kind}")
    return read_results(p)


# ------------------------------------------------------------------------------------------------ examples
def build_example(tok: Any, item: Any, row: dict, thinking: bool = False) -> tuple[list[int], int]:
    """(ids, n_answer): the eval prompt (thinking off, or on for a thinking-on bench) + the target tokens: the row's
    generated ids as generated (``gen_ids``, stop token included when finished) or else the text's tokens (stop token
    stripped) + <|im_end|> when the response finished."""
    from .reason import build_ids
    from .task_stage2 import response_text

    prompt, _split = build_ids(tok, item, thinking=thinking)
    if row.get("gen_ids"):
        ans = [int(t) for t in row["gen_ids"]]
    else:
        ans = tok.encode(response_text(row["text"]), add_special_tokens=False)
        if row.get("finished", True):
            ans = ans + [tok.convert_tokens_to_ids("<|im_end|>")]
    if not ans:
        raise ValueError(f"{item.id}: empty target")
    return prompt + ans, len(ans)


def examples(tok: Any, bench: str, kind: str, items: list[Any], extra_rows: dict | None = None,
             finished_only: bool = False, dropped: list | None = None) -> list[tuple[str, list[int], int]]:
    """(id, ids, n_answer) per item; looped targets are always skipped; ``finished_only`` also skips targets whose
    response did not finish (out of budget; 1015 rule from 2026-10-16: F-KD trains on the 8B's FINISHED responses).
    Skipped ids are appended to ``dropped``."""
    rows = dict(extra_rows or {})
    for split in ("train", "val"):
        try:
            rows.update(target_rows(bench, split, kind))
        except FileNotFoundError:
            if split == "train":
                raise
    missing = [it.id for it in items if it.id not in rows]
    if missing:
        raise SystemExit(f"{bench} {kind}: no target for {len(missing)} items, e.g. {missing[:3]}")
    out = []
    think = is_thinking(bench)
    for it in items:
        if rows[it.id].get("looped") or (finished_only and not rows[it.id].get("finished", True)):
            if dropped is not None:
                dropped.append(it.id)
            continue
        ids, n = build_example(tok, it, rows[it.id], thinking=think)
        out.append((it.id, ids, n))
    return out


# ------------------------------------------------------------------------------------------------ LoRA
def add_lora(model: Any, rank: int, alpha: float, dropout: float, device: Any, gen: Any) -> list[tuple[str, Any, Any]]:
    """y = W x + (alpha / rank) * B(A(dropout(x))) on every target Linear; A ~ kaiming-uniform (PEFT's default),
    B = 0 (starts at the base model). fp32 adapters on frozen bf16 weights. Returns [(name, A [in, r], B [r, out])]."""
    import torch

    scale = alpha / rank
    out = []
    for name, lin in [(n, m) for n, m in model.named_modules() if n.split(".")[-1] in LORA_TARGETS]:
        bound = 1.0 / math.sqrt(lin.in_features)
        a = ((torch.rand(lin.in_features, rank, generator=gen) * 2 - 1) * bound).to(device).requires_grad_(True)
        b = torch.zeros(rank, lin.out_features, device=device).requires_grad_(True)
        orig = lin.forward

        def fwd(x: Any, _orig: Any = orig, _a: Any = a, _b: Any = b, _lin: Any = lin) -> Any:
            h = torch.nn.functional.dropout(x.float(), dropout, _lin.training)
            return _orig(x) + (scale * ((h @ _a) @ _b)).to(x.dtype)

        lin.forward = fwd
        out.append((name, a, b))
    return out


# ------------------------------------------------------------------------------------------------ training
def cosine_lr(step: int, total: int, warmup: int, lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(f"sft1015|{seed}|{epoch}").shuffle(order)
    return order


def save_checkpoint(model: Any, name: str, rec: dict, lora: list | None, scale: float) -> Path:
    """bf16 weights (LoRA merged in) -> $KVT_SFT_ROOT/<name>/model.safetensors + sft.json (with a digest)."""
    import torch
    from safetensors.torch import save_file

    d = sft_dir(name)
    if d.exists():
        raise SystemExit(f"REFUSED: {d} exists (fine-tuned checkpoints are never overwritten; A@sft results are keyed by "
                         "its digest)")
    d.mkdir(parents=True)
    with torch.no_grad():
        sd = {}
        merged = {}
        if lora:
            for lname, a, b in lora:
                merged[lname + ".weight"] = (scale * (a @ b)).T
        tied = getattr(model.config, "tie_word_embeddings", False)
        for k, v in model.state_dict().items():
            if tied and k == "lm_head.weight":
                continue
            w = v.float() + merged[k].to(v.device) if k in merged else v
            sd[k] = w.to(torch.bfloat16).contiguous().cpu()
    save_file(sd, str(d / "model.safetensors"))
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].view(torch.int16).numpy().tobytes()[:: max(1, sd[k].numel() // 4096)])  # strided sample
    rec = {**rec, "name": name, "digest": h.hexdigest()[:16], "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
           "tied_embeddings": bool(tied)}
    (d / "sft.json").write_text(json.dumps(rec, indent=1))
    print(f"[sft_small] saved {d} (digest {rec['digest']})", flush=True)
    return d


def load_into(model: Any, name: str) -> dict:
    """Load a saved checkpoint's weights into ``model`` (the same base architecture) in place."""
    import torch
    from safetensors.torch import load_file

    rec = read_record(name)
    sd = load_file(str(sft_dir(name) / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = {"lm_head.weight"} if rec.get("tied_embeddings") else set()
    if set(missing) - allowed or unexpected:
        raise RuntimeError(f"{name}: missing {sorted(set(missing) - allowed)[:5]}, unexpected {unexpected[:5]}")
    if rec.get("tied_embeddings"):
        model.tie_weights()
    del sd
    torch.cuda.empty_cache()
    return rec


def train(a: argparse.Namespace) -> int:
    import torch

    from .cli import _git_commit
    from .reason_sft import ckpt_layers, use_causal_sdpa
    from .registry import load_model
    from .taskdata import task_digest, task_items

    names = [f"{a.out}-ep{e}" for e in range(1, a.epochs + 1)]
    for n in names:
        if sft_dir(n).exists():
            raise SystemExit(f"REFUSED: {sft_dir(n)} exists")
    t0 = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    st = load_model(a.base, device=a.device, dtype="bfloat16")
    tok, model = st.tokenizer, st.model
    if a.fold is not None:
        items = cv_items(a.bench, a.fold, held_out=False)
        held = [it.id for it in cv_items(a.bench, a.fold, held_out=True)]
    else:
        items = task_items(a.bench, "train")
        held = []
    aug_rows: dict = {}
    if a.aug:  # 1015 F1-aug: synthetic train-repo items (kvt/deveval_aug.py), appended; gold targets only
        from .deveval_aug import load_aug

        if a.target != "gold" or a.fold is not None:
            raise SystemExit("--aug: target gold, no --fold")
        aug_items, aug_rows = load_aug(a.aug)
        items = items + aug_items
    if a.smoke_longest:  # dev smoke: the N items with the longest contexts (memory check)
        items = sorted(items, key=lambda it: -len(it.context))[:a.smoke_items or 1]
    elif a.smoke_ids:  # dev smoke: explicit items (e.g. the longest answers)
        want = set(a.smoke_ids.split(","))
        items = [it for it in items if it.id in want]
    elif a.smoke_items:
        items = items[:a.smoke_items] if not a.aug else items[:a.smoke_items // 2] + items[-(a.smoke_items // 2):]
    dropped: list[str] = []
    data = examples(tok, a.bench, a.target, items, aug_rows, finished_only=a.finished_only, dropped=dropped)
    n = len(data)
    eff = a.eff_batch or (8 if n < 500 else 16)
    steps_per_epoch = math.ceil(n / eff)
    total = steps_per_epoch * a.epochs
    warmup = max(1, round(0.05 * total))
    teacher = None
    if a.kd:
        teacher = load_model(a.teacher, device=a.device, dtype="bfloat16").model.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        use_causal_sdpa(teacher)
    use_causal_sdpa(model)
    model.config.use_cache = False
    gen = torch.Generator().manual_seed(a.seed)
    lora = None
    scale = 0.0
    if a.mode == "full":
        model.float()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.999), fused=True)
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        lora = add_lora(model, a.rank, a.alpha, a.dropout, dev, gen)
        scale = a.alpha / a.rank
        params = [t for _n, x, y in lora for t in (x, y)]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_params = sum(p.numel() for p in params)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = list(model.model.layers)
    budget_gb = float(os.environ.get("KVT_SFT_ACT_GB", "50"))

    def set_ckpt(n_tokens: int) -> None:
        free = ckpt_layers(n_tokens, len(layers), budget_gb)
        for i, m in enumerate(layers):
            m.gradient_checkpointing = i >= free

    # teacher memo: the teacher's final (normed) hidden states on the answer rows, bf16, in host RAM up to the budget
    # (beyond it: recomputed); logits = teacher.lm_head(hidden) -- the op of the teacher's own logits_to_keep forward
    # (full vocab, exact). Hidden states are d_model wide (4,096 for the 8B) instead of 151,936: ~37x less RAM.
    memo: dict[int, Any] = {}
    memo_budget = float(os.environ.get("KVT_SFT_TEACHER_MEMO_GB", "40")) * 2**30
    memo_bytes = [0]
    memo_stats = {"hits": 0, "computed": 0, "stored": 0}
    chunk = int(os.environ.get("KVT_SFT_CHUNK_ROWS", "4096"))

    def teacher_hidden(di: int, x: Any, n_ans: int) -> Any:
        if di in memo:
            memo_stats["hits"] += 1
            return memo[di].to(dev)
        with torch.inference_mode():
            h = teacher.model(input_ids=x, use_cache=False).last_hidden_state[:, -(n_ans + 1):]  # logits_to_keep rows
        memo_stats["computed"] += 1
        nb = h.numel() * h.element_size()
        if memo_bytes[0] + nb <= memo_budget:
            memo[di] = h.to("cpu", copy=True)
            memo_bytes[0] += nb
            memo_stats["stored"] += 1
        return h.clone()

    def teacher_logits(th: Any, lo: int | None = None, hi: int | None = None) -> Any:
        """Rows [lo, hi) of the teacher's answer-row logits; no bounds = all rows, computed exactly as the teacher's
        own ``logits_to_keep=n_ans + 1`` forward (lm_head on the n_ans + 1 kept rows, last row dropped). no_grad, not
        inference_mode: the result enters the autograd graph of the KL (saved for backward)."""
        with torch.no_grad():
            if lo is None:
                return teacher.lm_head(th).to(torch.bfloat16)[0, :-1]
            return teacher.lm_head(th[:, lo:hi]).to(torch.bfloat16)[0]

    def row_loss(lf: Any, tgt: Any, tl: Any) -> tuple[Any, Any]:
        ce = torch.nn.functional.cross_entropy(lf, tgt, reduction="sum")
        if tl is None:
            return ce, None
        tp = torch.log_softmax(tl.float(), -1)
        return ce, (tp.exp() * (tp - torch.log_softmax(lf, -1))).sum()

    print(f"[sft_small] {a.out}: {a.bench} target {a.target}{' + KD(' + a.teacher + ')' if a.kd else ''}, {a.mode} "
          f"{'' if a.mode == 'full' else f'r{a.rank} a{a.alpha} '}lr {a.lr}, {n} items (fold {a.fold}), eff batch {eff},"
          f" {steps_per_epoch} steps/epoch x {a.epochs}, warmup {warmup}, {n_params / 1e6:.1f}M trainable params",
          flush=True)
    log: list[dict] = []
    model.train()
    step = 0
    t_train = time.time()
    for epoch in range(1, a.epochs + 1):
        order = epoch_order(n, a.seed, epoch)
        for s in range(steps_per_epoch):
            batch = order[s * eff:(s + 1) * eff]
            if not batch:
                break
            lr = cosine_lr(step, total, warmup, a.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            n_tok = sum(data[di][2] for di in batch)
            ce_sum = kl_sum = 0.0
            for di in batch:
                _id, ids, n_ans = data[di]
                x = torch.tensor([ids], device=dev, dtype=torch.long)
                set_ckpt(len(ids))
                tgt = x[0, -n_ans:]
                th = teacher_hidden(di, x, n_ans) if teacher is not None else None
                if n_ans <= chunk:  # one block of rows (every DevEval / QMSum item)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(input_ids=x, use_cache=False, logits_to_keep=n_ans + 1).logits[0, :-1]
                    ce, kl = row_loss(logits.float(), tgt, teacher_logits(th) if th is not None else None)
                    del logits
                else:  # long answers: lm_head + CE (+ KL) per block of rows, recomputed in backward (checkpoint)
                    from torch.utils.checkpoint import checkpoint

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hid = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -(n_ans + 1):-1]
                    ce = kl = 0.0

                    def block(hc: Any, tc: Any, tlc: Any) -> tuple[Any, Any]:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lfc = model.lm_head(hc)[0].float()
                        c, k = row_loss(lfc, tc, tlc)
                        return c, (k if k is not None else torch.zeros((), device=c.device))

                    for lo in range(0, n_ans, chunk):
                        hi = min(n_ans, lo + chunk)
                        tlc = teacher_logits(th, lo, hi) if th is not None else None
                        c, k = checkpoint(block, hid[:, lo:hi], tgt[lo:hi], tlc, use_reentrant=False)
                        ce, kl = ce + c, kl + k
                    del hid
                    if th is None:
                        kl = None
                loss = ce if kl is None else ce + a.kd_weight * kl
                if kl is not None:
                    kl_sum += float(kl.detach())
                (loss / n_tok).backward()
                ce_sum += float(ce.detach())
                del loss, th
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            log.append({"step": step, "epoch": epoch, "lr": lr, "ce": ce_sum / n_tok, "kl": kl_sum / n_tok if teacher
                        is not None else None, "grad_norm": float(gn), "tokens": n_tok})
            if step % 10 == 0 or step == total:
                print(f"[sft_small] step {step}/{total} ep {epoch} lr {lr:.2e} ce {ce_sum / n_tok:.4f}"
                      + (f" kl {kl_sum / n_tok:.4f}" if teacher is not None else "")
                      + f" gn {float(gn):.2f} {time.time() - t_train:.0f}s", flush=True)
        rec = {"kind": "sft1015", "base": a.base, "bench": a.bench, "target": a.target, "mode": a.mode, "lr": a.lr,
               "epoch": epoch, "epochs": a.epochs, "seed": a.seed, "fold": a.fold, "kd": bool(a.kd),
               "kd_weight": a.kd_weight if a.kd else None, "teacher": a.teacher if a.kd else None,
               "rank": a.rank if a.mode == "lora" else None, "alpha": a.alpha if a.mode == "lora" else None,
               "dropout": a.dropout if a.mode == "lora" else None,
               "weight_decay": 0.01 if a.mode == "full" else 0.0, "grad_clip": 1.0, "schedule": "cosine",
               "warmup_steps": warmup, "eff_batch": eff, "steps_per_epoch": steps_per_epoch, "steps_done": step,
               "n_items": n, "train_ids": [d[0] for d in data], "held_out_ids": held,
               "finished_only": bool(a.finished_only), "dropped_ids": dropped,
               "aug": a.aug, "aug_sha256": (hashlib.sha256(Path(a.aug).read_bytes()).hexdigest() if a.aug else None),
               "n_answer_tokens": sum(d[2] for d in data), "n_params_trained": n_params,
               "task_digest": task_digest(a.bench), "git_commit": _git_commit(),
               "gpu": torch.cuda.get_device_name(dev), "train_s": time.time() - t_train,
               "peak_gpu_gb": torch.cuda.max_memory_allocated(dev) / 1e9, "smoke_items": a.smoke_items,
               "smoke_longest": bool(a.smoke_longest), "max_item_tokens": max(len(d[1]) for d in data),
               "max_answer_tokens": max(d[2] for d in data), "thinking": is_thinking(a.bench),
               "chunk_rows": chunk, "teacher_memo": dict(memo_stats, gb=round(memo_bytes[0] / 2**30, 2)),
               "log": log}
        model.eval()
        save_checkpoint(model, f"{a.out}-ep{epoch}", rec, lora, scale)
        model.train()
    print(f"[sft_small] {a.out}: done in {(time.time() - t0) / 60:.1f} min, peak "
          f"{torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ held-out loss (D1)
def eval_loss(a: argparse.Namespace) -> int:
    """1015 D1: held-out losses of the base model / fine-tuned checkpoints on the task's VAL items (never seen by the
    refits): per item the mean over its answer rows, then the mean over items, of (i) the exact full-vocab forward
    KL(8B native || student) on the 8B's val traces (kvt.task_stage2.load_trace_items: the rows and the quantity of the
    task map's val trace KL), (ii) the student's CE on those trace tokens, (iii) the CE on the gold answer tokens (+ stop
    token). Teacher logits computed once. ``--check``: item 0's CE through logits_to_keep vs a full-logits forward."""
    import torch

    from .distill import full_forward_kl
    from .registry import load_model
    from .task_stage2 import load_trace_items, teacher_rows
    from .taskdata import nothink_budget, task_items

    dev = torch.device(a.device)
    te = load_model(a.teacher, device=a.device, dtype="bfloat16")
    tok = te.tokenizer
    tt = a.trace_tokens or nothink_budget(a.bench)
    if tt is None:
        raise SystemExit("eval-loss on a thinking-on bench: --trace-tokens (the map's DistillStage.trace_tokens)")
    traces, _info = load_trace_items(a.bench, a.split, tok, a.teacher, tt, expect=len(task_items(a.bench, a.split)))
    teach = [teacher_rows(te.model, it) for it in traces]
    del te
    torch.cuda.empty_cache()
    items = task_items(a.bench, a.split)
    try:
        gold = target_rows(a.bench, a.split, "gold")
        gex = [build_example(tok, it, gold[it.id]) for it in items]
    except FileNotFoundError:  # thinking-on benches: no gold answer text (letters only)
        gex = []
    out = {}
    for name in a.names:
        st = load_model(a.base, device=a.device, dtype="bfloat16")
        m = st.model.eval()
        if name != "base":
            load_into(m, name)
        kl, ce_t, ce_g = [], [], []
        with torch.inference_mode():
            for it, t in zip(traces, teach):
                x = torch.tensor([list(it.ids)], device=dev)
                lg = m(input_ids=x, use_cache=False, logits_to_keep=it.t_len + 1).logits[0, :-1].float()
                kl.append(float(full_forward_kl(t.to(dev), lg)))
                tgt = x[0, -it.t_len:]
                ce_t.append(float(torch.nn.functional.cross_entropy(lg, tgt)))
            for ids, n_ans in gex:
                x = torch.tensor([ids], device=dev)
                lg = m(input_ids=x, use_cache=False, logits_to_keep=n_ans + 1).logits[0, :-1].float()
                ce_g.append(float(torch.nn.functional.cross_entropy(lg, x[0, -n_ans:])))
            if a.check and name == "base" and gex:
                ids, n_ans = gex[0]
                x = torch.tensor([ids], device=dev)
                full = m(input_ids=x, use_cache=False).logits[0].float()
                ref = float(torch.nn.functional.cross_entropy(full[-n_ans - 1:-1], x[0, -n_ans:]))
                print(f"[sft_small] eval-loss check: item 0 gold CE {ce_g[0]:.6f} (logits_to_keep) vs {ref:.6f} (full "
                      f"forward)", flush=True)
                if abs(ref - ce_g[0]) > 1e-2:
                    raise SystemExit("eval-loss check FAILED")
        out[name] = {"kl_8b_traces": sum(kl) / len(kl), "ce_8b_traces": sum(ce_t) / len(ce_t),
                     "ce_gold": sum(ce_g) / len(ce_g) if ce_g else None, "n_trace_items": len(kl),
                     "n_gold_items": len(ce_g), "trace_tokens": tt}
        print(f"[sft_small] eval-loss {a.bench}/{a.split} {name}: {json.dumps(out[name])}", flush=True)
        del st, m
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ gold check
def check_gold(bench: str, out: str | None) -> int:
    """Every gold target through the scorer's extractor: kind 'ok' and the extracted body == the reference body (same
    AST, docstring excluded). ``out``: also write a kvt.reason-format result file of the gold texts (score it with
    ``python -m kvt.gen_deveval score <out>``: every item must pass)."""
    import ast
    import textwrap

    from .gen_deveval import _parse_body, extract_body
    from .reason import final_part
    from .taskdata import task_items

    if bench != "deveval":
        raise SystemExit("check-gold: deveval")
    bad = []
    rows = []
    for split in ("train", "val"):
        tr = target_rows(bench, split, "gold")
        bodies = deveval_gold_bodies([it.id for it in task_items(bench, split)])
        for it in task_items(bench, split):
            text = tr[it.id]["text"]
            kind, body = extract_body(final_part(text), it.id.split(".")[-1])
            want = _parse_body(bodies[it.id])
            got = _parse_body(body)
            strip = lambda s: [x for x in s if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)  # noqa: E731
                                                    and isinstance(x.value.value, str))] if s else s
            same = got is not None and want is not None and [ast.dump(x) for x in strip(got)] == [
                ast.dump(x) for x in strip(want)]
            if kind != "ok" or not same:
                bad.append((split, it.id, kind, same))
            rows.append({"id": it.id, "arm": "gold", "text": text, "finished": True, "looped": False, "pred": "x",
                         "correct": True, "gen_tokens": 0})
    print(f"[sft_small] check-gold: {len(rows)} items, {len(bad)} mismatches" + (f": {bad[:10]}" if bad else ""))
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join([json.dumps({"settings": {"arm": "gold", "bench": "deveval_task_pool"}})]
                               + [json.dumps(r) for r in rows]) + "\n")
        print(f"[sft_small] wrote {p} (score: python -m kvt.gen_deveval score {p})")
    _ = textwrap
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.sft_small")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets")
    t.add_argument("bench")
    t.add_argument("kind", choices=("gold", "8b_filt", "8b_think"))
    t.add_argument("--root", default=None, help="8b_think: the kvt.reason root holding the 8B samples (local)")
    t.add_argument("--partial", action="store_true", help="8b_think smoke: only the items generated so far")
    t.add_argument("--splits", nargs="+", default=["train", "val"])
    g = sub.add_parser("check-gold")
    g.add_argument("bench")
    g.add_argument("--out", default=None)
    el = sub.add_parser("eval-loss")
    el.add_argument("--bench", default="deveval")
    el.add_argument("--split", default="val")
    el.add_argument("--names", nargs="+", required=True, help="'base' and/or checkpoint names")
    el.add_argument("--base", default="1.7B")
    el.add_argument("--teacher", default="8B")
    el.add_argument("--device", default="cuda:0")
    el.add_argument("--check", action="store_true")
    el.add_argument("--trace-tokens", type=int, default=None, help="thinking-on: the map's trace_tokens (1,024)")
    el.add_argument("--out", default=None)
    f = sub.add_parser("folds")
    f.add_argument("bench")
    r = sub.add_parser("train")
    r.add_argument("--bench", required=True)
    r.add_argument("--target", required=True, choices=TARGET_KINDS)
    r.add_argument("--mode", required=True, choices=("full", "lora"))
    r.add_argument("--lr", type=float, required=True)
    r.add_argument("--epochs", type=int, default=3)
    r.add_argument("--eff-batch", type=int, default=None)
    r.add_argument("--rank", type=int, default=64)
    r.add_argument("--alpha", type=float, default=128.0)
    r.add_argument("--dropout", type=float, default=0.05)
    r.add_argument("--kd", action="store_true", help="CE + forward KL(teacher || student) on the answer rows")
    r.add_argument("--kd-weight", type=float, default=1.0)
    r.add_argument("--teacher", default="8B")
    r.add_argument("--base", default="1.7B")
    r.add_argument("--fold", type=int, default=None, help="CV: train on the pool minus this fold")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--smoke-items", type=int, default=None)
    r.add_argument("--smoke-longest", action="store_true", help="smoke on the --smoke-items longest items")
    r.add_argument("--smoke-ids", default=None, help="smoke on these comma-separated item ids")
    r.add_argument("--finished-only", action="store_true",
                   help="train only on targets whose response finished (drop out-of-budget + looped)")
    r.add_argument("--aug", default=None, help="synthetic items jsonl (kvt/deveval_aug.py build), appended to train")
    a = ap.parse_args(argv)
    if a.cmd == "targets":
        for s in a.splits:
            if a.kind == "8b_think":
                build_8b_think(a.bench, s, a.root, a.partial)
            else:
                (build_gold if a.kind == "gold" else build_8b_filt)(a.bench, s)
        return 0
    if a.cmd == "eval-loss":
        return eval_loss(a)
    if a.cmd == "check-gold":
        return check_gold(a.bench, a.out)
    if a.cmd == "folds":
        asg = cv_assignment(a.bench)
        for k in range(CV_FOLDS):
            its = cv_items(a.bench, k)
            print(f"fold {k}: {len(its)} items, {sum(v == k for v in asg.values())} groups")
        return 0
    return train(a)


if __name__ == "__main__":
    import importlib

    raise SystemExit(importlib.import_module("kvt.sft_small").main())
