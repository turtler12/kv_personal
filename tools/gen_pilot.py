"""Native headroom pilot for GENERATION benchmarks (code: DevEval; summarization: QMSum) -- no transfer, natives only.

Item selection: first restrict to SCORABLE items (DevEval: ``gold`` runs every item's reference body through its own
tests in our harness, once, in parallel across repos -> ``deveval_scorable.json``; every later eval/train split draws only
from that list). Then (the ONLY other criterion) a fixed hash order (sha256("gen-pilot-v1" + id)), keep those whose full
prompt fits ``--max-prompt`` Qwen3 tokens, take the first ``--n``. Not a model filter.

Prompts (one user turn, Qwen3 chat template; ``--thinking off`` = enable_thinking=False). The context / question split
is recorded per item for later transfer runs (context = what the small model would prefill):
  DevEval (local-file completion, the official instruction prompt of Experiments/prompt/local_completion):
    context  = "Please complete the <f> function based on the contexts above the function.\\n\\nThe contexts above the
               function are:\\n```Python\\n<file above the target>\\n```\\n\\n"
    question = "The code to be completed is:\\n```Python\\n<signature + docstring>\\n```\\n\\nCompleted code:"
    noctx arm = "Please complete the <f> function.\\n\\n" + question
  QMSum (SCROLLS validation; input = query + "\\n\\n" + transcript):
    context  = "<transcript>\\n\\n"
    question = "Answer the following query about the meeting above in about 80 words.\\nQuery: <query>"
    noctx arm = question with "about the meeting above" -> "about a meeting"

    python tools/gen_pilot.py gold --bench deveval --root /root/pilot --workers 32
    python tools/gen_pilot.py select --bench deveval --root /root/pilot --n 20
    python tools/gen_pilot.py gen --bench deveval --root /root/pilot --model 8B --arm native --device cuda:0
    python tools/gen_pilot.py score --bench deveval --root /root/pilot
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SALT = "gen-pilot-v1"


def _order(key: str) -> str:
    return hashlib.sha256(f"{SALT}{key}".encode()).hexdigest()


def _tok():
    from kvt.registry import load_tokenizer
    return load_tokenizer("8B")


# ------------------------------------------------------------------------------------------------ DevEval
def deveval_items(root: Path) -> list[dict]:
    d = root / "deveval"
    prompts = {}
    for line in open(d / "gpt4_local_completion_prompt.jsonl"):
        r = json.loads(line)
        prompts[r["namespace"]] = r["prompt"]
    out = []
    for line in open(d / "data.jsonl"):
        r = json.loads(line)
        p = prompts.get(r["namespace"])
        if p is None:
            continue
        cut = p.index("The code to be completed is:")
        name = r["namespace"].split(".")[-1]
        q = p[cut:]
        out.append({"id": r["namespace"], "context": p[:cut], "question": q,
                    "noctx": f"Please complete the {name} function.\n\n" + q, "meta": r})
    return out


def gold_body(root: Path, r: dict) -> str:
    lines = (root / "deveval" / "Source_Code" / r["completion_path"]).read_text().splitlines(keepends=True)
    s, e = r["body_position"]
    return "".join(lines[s - 1:e])


def run_pass_k(root: Path, completions: list[dict], tag: str, timeout: int | None = None) -> dict[str, str]:
    """DevEval's own pass_k.py (sequential; restores files). Returns namespace -> Pass / Error / OOM / Timeout."""
    d = root / "deveval"
    out, log = d / f"completion_{tag}.jsonl", d / f"test_output_{tag}.jsonl"
    out.write_text("".join(json.dumps({"namespace": c["namespace"], "completion": c["completion"]}) + "\n"
                           for c in completions))
    if log.exists():
        log.unlink()
    py = root / "deveval-venv" / "bin" / "python"
    env = {"PATH": f"{root / 'deveval-venv' / 'bin'}:/usr/bin:/bin", "HOME": "/root"}
    try:
        subprocess.run([str(py), "pass_k.py", "--output_file", str(out), "--log_file", str(log), "--source_code_root",
                        str(d / "Source_Code"), "--data_file", str(d / "data.jsonl"), "--n", "1", "--k", "1"],
                       cwd=d, env=env, check=False, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    res = {}
    if log.exists():
        for line in open(log):
            r = json.loads(line)
            res[r["namespace"]] = r.get("Result") or r.get("result") or str(r)
    return res


def extract_body(text: str, name: str) -> str:
    """Function body from a model reply: the fenced code (or the whole reply), the def of ``name`` if present
    (docstring dropped), else the code as-is (taken to be the body)."""
    blocks = re.findall(r"```(?:[Pp]ython|py)?\n(.*?)```", text, flags=re.S)
    code = max(blocks, key=len) if blocks else text
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return code if code.strip() else "    pass\n"
    src = textwrap.dedent(code).splitlines(keepends=True)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str) and len(body) > 1:
                body = body[1:]
            return "".join(src[body[0].lineno - 1:node.end_lineno])
    return textwrap.dedent(code)


# ------------------------------------------------------------------------------------------------ QMSum
def qmsum_items(root: Path) -> list[dict]:
    z = root / "qmsum" / "qmsum.zip"
    if not z.exists():
        from huggingface_hub import hf_hub_download
        z.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download("tau/scrolls", "qmsum.zip", repo_type="dataset", local_dir=str(z.parent))
        z = Path(p)
    out = []
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith("validation.jsonl"))
        for line in zf.read(name).decode().splitlines():
            r = json.loads(line)
            query, _, transcript = r["input"].partition("\n\n")
            q = f"Answer the following query about the meeting above in about 80 words.\nQuery: {query.strip()}"
            out.append({"id": r["id"], "context": transcript.strip() + "\n\n", "question": q,
                        "noctx": q.replace("about the meeting above", "about a meeting"),
                        "meta": {"pid": r.get("pid"), "reference": r["output"], "query": query.strip()}})
    return out


# ------------------------------------------------------------------------------------------------ commands
def cmd_gold(a) -> None:
    """Every DevEval item's reference body through its tests, once; repos in parallel (items of one repo run
    sequentially -- DevEval forbids concurrent runs in the same repo). -> deveval_scorable.json"""
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    root = Path(a.root)
    (root / "deveval" / "gold_runs").mkdir(exist_ok=True)
    by_repo = defaultdict(list)
    for it in deveval_items(root):
        by_repo[it["meta"]["project_path"]].append(it)

    def one(repo: str) -> dict[str, str]:
        its = by_repo[repo]
        tag = "gold_" + hashlib.sha256(repo.encode()).hexdigest()[:12]
        return run_pass_k(root, [{"namespace": it["id"], "completion": gold_body(root, it["meta"])} for it in its], tag)

    res: dict[str, str] = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one, sorted(by_repo, key=lambda k: -len(by_repo[k])))):
            res.update(r)
            print(f"[gold] repos {i + 1}/{len(by_repo)}: {sum(v == 'Pass' for v in res.values())}/{len(res)} pass",
                  flush=True)
    n_all = sum(len(v) for v in by_repo.values())
    # TimeOut under heavy parallel load is not "unscorable": re-run those once, few repos at a time
    retry = defaultdict(list)
    for repo, its in by_repo.items():
        retry[repo] = [it for it in its if res.get(it["id"]) == "TimeOut"]
    retry = {r: v for r, v in retry.items() if v}
    if retry:
        print(f"[gold] re-running {sum(map(len, retry.values()))} TimeOut items ({len(retry)} repos, "
              f"{a.retry_workers} at a time)", flush=True)

        def again(repo: str) -> dict[str, str]:
            tag = "goldretry_" + hashlib.sha256(repo.encode()).hexdigest()[:12]
            return run_pass_k(root, [{"namespace": it["id"], "completion": gold_body(root, it["meta"])}
                                     for it in retry[repo]], tag)

        with ThreadPoolExecutor(a.retry_workers) as ex:
            for r in ex.map(again, sorted(retry)):
                res.update({k: (v if v == "Pass" else f"{v} (retry)") for k, v in r.items()})
    scorable = sorted(k for k, v in res.items() if v == "Pass")
    (root / "deveval_scorable.json").write_text(json.dumps({"n_items": n_all, "n_scorable": len(scorable),
                                                            "results": res, "scorable": scorable}, indent=1))
    print(f"[gold] {len(scorable)}/{n_all} items scorable (gold passes); written deveval_scorable.json", flush=True)


def cmd_select(a) -> None:
    root = Path(a.root)
    tok = _tok()
    items = deveval_items(root) if a.bench == "deveval" else qmsum_items(root)
    if a.bench == "deveval":  # scorable items only (gold passes in our harness)
        ok = set(json.loads((root / "deveval_scorable.json").read_text())["scorable"])
        print(f"[select] deveval: {len(ok)}/{len(items)} scorable", flush=True)
        items = [it for it in items if it["id"] in ok]
    items.sort(key=lambda it: _order(it["id"]))
    fits = [it for it in items if len(tok.encode(it["context"] + it["question"], add_special_tokens=False)) <= a.max_prompt]
    print(f"[select] {a.bench}: {len(items)} items, {len(fits)} fit <= {a.max_prompt} tokens", flush=True)
    chosen, skipped = fits[:a.n], []
    for it in chosen:
        it["context_tokens"] = len(tok.encode(it["context"], add_special_tokens=False))
    (root / f"{a.bench}_items.json").write_text(json.dumps({"salt": SALT, "max_prompt": a.max_prompt, "items": chosen,
                                                             "unscorable": skipped}, indent=1))
    ctx = sorted(it["context_tokens"] for it in chosen)
    print(f"[select] {a.bench}: {len(chosen)} items; context tokens min/median/max {ctx[0]}/{ctx[len(ctx)//2]}/{ctx[-1]}; "
          f"unscorable skipped {len(skipped)}", flush=True)


def cmd_gen(a) -> None:
    import torch
    from kvt.registry import load_model

    root = Path(a.root)
    data = json.loads((root / f"{a.bench}_items.json").read_text())
    bundle = load_model(a.model, device=a.device, dtype="bfloat16")
    model, tok = bundle.model.eval(), bundle.tokenizer
    tok.padding_side = "left"
    out_path = root / "gen" / f"{a.bench}_{a.model}_{a.arm}_think{a.thinking}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out_path)} if out_path.exists() else set()
    todo = [it for it in data["items"] if it["id"] not in done]
    texts = []
    for it in todo:
        user = it["context"] + it["question"] if a.arm == "native" else it["noctx"]
        texts.append(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=a.thinking == "on"))
    order = sorted(range(len(todo)), key=lambda i: -len(texts[i]))
    with open(out_path, "a") as f:
        for b0 in range(0, len(order), a.batch):
            idx = order[b0:b0 + a.batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None,
                                     top_k=None, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                new = gen[j, enc["input_ids"].shape[1]:]
                text = tok.decode(new, skip_special_tokens=True)
                f.write(json.dumps({"id": todo[i]["id"], "text": text, "new_tokens": int((new != tok.pad_token_id).sum()),
                                    "prompt_tokens": int(enc["attention_mask"][j].sum())}) + "\n")
            f.flush()
            print(f"[gen] {out_path.name}: {min(b0 + a.batch, len(order))}/{len(order)}", flush=True)


def cmd_score(a) -> None:
    root = Path(a.root)
    data = json.loads((root / f"{a.bench}_items.json").read_text())
    items = {it["id"]: it for it in data["items"]}
    rows = {}
    for f in sorted((root / "gen").glob(f"{a.bench}_*.jsonl")):
        arm = f.stem[len(a.bench) + 1:]
        gens = {json.loads(l)["id"]: json.loads(l) for l in open(f)}
        if a.bench == "deveval":
            comps = [{"namespace": k, "completion": extract_body(g["text"], k.split(".")[-1])} for k, g in gens.items()]
            res = run_pass_k(root, comps, arm)
            rows[arm] = {k: {"pass": res.get(k) == "Pass", "result": res.get(k), "new_tokens": g["new_tokens"]}
                         for k, g in gens.items()}
        else:
            from rouge_score import rouge_scorer
            sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            rows[arm] = {k: {"rougeL": sc.score(items[k]["meta"]["reference"], g["text"])["rougeL"].fmeasure,
                             "words": len(g["text"].split()), "new_tokens": g["new_tokens"]} for k, g in gens.items()}
    (root / f"{a.bench}_scores.json").write_text(json.dumps(rows, indent=1))
    for arm, r in rows.items():
        n = len(r)
        if a.bench == "deveval":
            print(f"[score] {arm:28s} n={n} pass@1={sum(v['pass'] for v in r.values()) / n:.3f}", flush=True)
        else:
            print(f"[score] {arm:28s} n={n} ROUGE-L={sum(v['rougeL'] for v in r.values()) / n:.3f} "
                  f"mean words={sum(v['words'] for v in r.values()) / n:.0f}", flush=True)


JUDGE_FACTS = ("Below is a reference answer to a query about a meeting. List its key facts as short, self-contained "
               "statements (one fact each, no pronouns without referents), one per line, each line starting with '- '. "
               "List between 2 and 8 facts; only facts actually stated in the reference.\n\nQuery: {query}\n\n"
               "Reference answer:\n{ref}")
JUDGE_SUPPORT = ("Summary:\n{summary}\n\nFact: {fact}\n\nIs this fact stated in, or clearly implied by, the summary "
                 "above? Answer with Yes or No only.")


def cmd_judge(a) -> None:
    """QMSum key-fact recall with a NEUTRAL judge (--judge, default Qwen3-32B, thinking off, greedy): (1) key facts
    extracted once from each reference and frozen (qmsum_keyfacts.json); (2) per output x fact, Yes/No by comparing the
    judge's next-token logits for "Yes" vs "No". Writes qmsum_judge.json; prints recall per arm."""
    import torch
    from kvt.registry import load_model

    root = Path(a.root)
    items = {it["id"]: it for it in json.loads((root / "qmsum_items.json").read_text())["items"]}
    bundle = load_model(a.judge, device=a.device, dtype="bfloat16")
    model, tok = bundle.model.eval(), bundle.tokenizer
    tok.padding_side = "left"

    def chat(u: str) -> str:
        return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    kf_path = root / "qmsum_keyfacts.json"
    if kf_path.exists():
        facts = json.loads(kf_path.read_text())
    else:
        facts, ids = {}, list(items)
        for b0 in range(0, len(ids), 8):
            batch = ids[b0:b0 + 8]
            enc = tok([chat(JUDGE_FACTS.format(query=items[i]["meta"]["query"], ref=items[i]["meta"]["reference"]))
                       for i in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=400, do_sample=False, temperature=None, top_p=None,
                                     top_k=None, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(batch):
                text = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                facts[i] = [l[2:].strip() for l in text.splitlines() if l.strip().startswith("- ")]
        kf_path.write_text(json.dumps(facts, indent=1))
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    out = {}
    for f in sorted((root / "gen").glob("qmsum_*.jsonl")):
        arm = f.stem[len("qmsum_"):]
        gens = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(f)}
        pairs = [(k, fi, chat(JUDGE_SUPPORT.format(summary=g.strip() or "(empty)", fact=fact)))
                 for k, g in gens.items() for fi, fact in enumerate(facts.get(k, []))]
        sup = {}
        for b0 in range(0, len(pairs), 16):
            batch = pairs[b0:b0 + 16]
            enc = tok([p[2] for p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
            with torch.inference_mode():
                lg = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            for (k, fi, _), y, n in zip(batch, lg[:, yes].tolist(), lg[:, no].tolist()):
                sup.setdefault(k, {})[fi] = y > n
        out[arm] = {k: sum(v.values()) / len(v) for k, v in sup.items()}
        print(f"[judge] {arm:28s} n={len(out[arm])} key-fact recall={sum(out[arm].values()) / len(out[arm]):.3f}",
              flush=True)
    (root / "qmsum_judge.json").write_text(json.dumps({"judge": a.judge, "recall": out}, indent=1))


def _openrouter(model: str, prompt: str, key: str, max_tokens: int = 800) -> str:
    import time
    import urllib.request

    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception as e:  # rate limits / transient errors: back off
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    return ""


JUDGE_API_SUPPORT = ("Below are numbered facts and a summary. For each fact, decide whether it is stated in, or clearly "
                     "implied by, the summary. Reply with JSON only: a list of the numbers of the supported facts, e.g. "
                     "[1, 3]. Reply [] if none.\n\nFacts:\n{facts}\n\nSummary:\n{summary}")


def cmd_judge_api(a) -> None:
    """QMSum key-fact recall with an API judge (OpenRouter, --judge-model; key from $OPENROUTER_API_KEY or
    ~/.openrouter_key): key facts extracted once per reference and frozen (qmsum_keyfacts_<judge>.json), then one call per
    output listing the supported facts. Runs wherever the files are (copy items + gen/ from the pod)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    root = Path(a.root)
    key = os.environ.get("OPENROUTER_API_KEY") or Path("~/.openrouter_key").expanduser().read_text().strip()
    tag = a.judge_model.replace("/", "_")
    items = {it["id"]: it for it in json.loads((root / "qmsum_items.json").read_text())["items"]}
    kf_path = root / f"qmsum_keyfacts_{tag}.json"
    if kf_path.exists():
        facts = json.loads(kf_path.read_text())
    else:
        def extract(i: str) -> tuple[str, list[str]]:
            text = _openrouter(a.judge_model, JUDGE_FACTS.format(query=items[i]["meta"]["query"],
                                                                 ref=items[i]["meta"]["reference"]), key)
            return i, [l.strip()[2:].strip() for l in text.splitlines() if l.strip().startswith("- ")]
        with ThreadPoolExecutor(8) as ex:
            facts = dict(ex.map(extract, list(items)))
        kf_path.write_text(json.dumps(facts, indent=1))
    out, detail = {}, {}
    for f in sorted((root / "gen").glob("qmsum_*.jsonl")):
        arm = f.stem[len("qmsum_"):]
        gens = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(f)}

        def judge(k: str) -> tuple[str, list[int]]:
            fs = facts.get(k, [])
            if not fs:
                return k, []
            text = _openrouter(a.judge_model, JUDGE_API_SUPPORT.format(
                facts="\n".join(f"{n + 1}. {x}" for n, x in enumerate(fs)), summary=gens[k].strip() or "(empty)"), key, 200)
            m = re.search(r"\[[\d,\s]*\]", text)
            return k, sorted({int(x) for x in json.loads(m.group(0))} & set(range(1, len(fs) + 1))) if m else []
        with ThreadPoolExecutor(8) as ex:
            sup = dict(ex.map(judge, [k for k in gens if facts.get(k)]))
        out[arm] = {k: len(v) / len(facts[k]) for k, v in sup.items()}
        detail[arm] = sup
        print(f"[judge-api] {arm:28s} n={len(out[arm])} key-fact recall={sum(out[arm].values()) / len(out[arm]):.3f}",
              flush=True)
    (root / f"qmsum_judge_{tag}.json").write_text(json.dumps({"judge": a.judge_model, "recall": out, "supported": detail},
                                                             indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/gen_pilot.py")
    ap.add_argument("cmd", choices=["gold", "select", "gen", "score", "judge", "judge-api"])
    ap.add_argument("--bench", choices=["deveval", "qmsum"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-prompt", type=int, default=28_000)
    ap.add_argument("--model", default="8B")
    ap.add_argument("--arm", choices=["native", "noctx"], default="native")
    ap.add_argument("--thinking", choices=["off", "on"], default="off")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--retry-workers", type=int, default=8)
    ap.add_argument("--judge", default="32B")
    ap.add_argument("--judge-model", default="google/gemini-2.5-flash")
    a = ap.parse_args(argv)
    {"gold": cmd_gold, "select": cmd_select, "gen": cmd_gen, "score": cmd_score, "judge": cmd_judge,
     "judge-api": cmd_judge_api}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
