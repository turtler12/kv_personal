"""Freeze the reference-chart benchmark pools using their canonical repo loaders."""

import argparse
import copy
import hashlib
import json
import os
import urllib.request
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

from kvt.config.load import load_evals, load_globals, to_dict
from kvt.evals.benches import sources
from kvt.evals.benches.options import BAMBOO_REV, CONTRACTNLI_URL, option_benches
from kvt.evals.benches.reasoning import ZebraBench
from scripts.inkling_quality import digest, freeze_manifest

TASKS = [
    "arc_chat@off",
    "hellaswag@off",
    "piqa@off",
    "zebralogic@off",
    "quality_chat@off",
    "contractnli@off",
    "bamboo@off",
    "longbench2_chat@off",
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def provision(root):
    root.mkdir(parents=True, exist_ok=True)
    urls = {
        "hellaswag.parquet": "https://huggingface.co/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet",
        "piqa.parquet": "https://huggingface.co/datasets/nthngdy/piqa/resolve/467437b6dc793b01c07946dd3e800b9bd3199993/data/validation-00000-of-00001.parquet",
        "contractnli.parquet": CONTRACTNLI_URL,
        "bamboo.jsonl": f"https://raw.githubusercontent.com/RUCAIBox/BAMBOO/{BAMBOO_REV}/datasets/paperqa_16k.jsonl",
    }
    for name, url in urls.items():
        p = root / name
        if not p.exists():
            temp = p.with_suffix(p.suffix + ".partial")
            urllib.request.urlretrieve(url, temp)
            temp.rename(p)
    save(
        root / "provenance.json",
        {n: dict(url=u, path=str((root / n).resolve()), sha256=sha(root / n)) for n, u in urls.items()},
    )


def load_pools(source, output):
    evals, rules = load_evals().evals, load_globals()
    raw = output / "sources"
    provision(raw)
    records = {
        "Rowan/hellaswag": pq.read_table(raw / "hellaswag.parquet").to_pylist(),
        "nthngdy/piqa": pq.read_table(raw / "piqa.parquet").to_pylist(),
        "allenai/ai2_arc": pq.read_table(source / "sources/arc-challenge.parquet").to_pylist(),
    }
    quality = []
    for article in map(json.loads, (source / "sources/quality.dev.jsonl").read_text().splitlines()):
        for q in article["questions"]:
            quality.append(dict(q, article=article["article"], article_id=article["article_id"]))
    records["tasksource/QuALITY"] = quality
    contract = pq.read_table(raw / "contractnli.parquet").to_pylist()

    def raw_text(rel, pin=None):
        if rel.startswith("bamboo/"):
            return (raw / "bamboo.jsonl").read_text()
        if rel.startswith("longbench2/"):
            return (source / "sources/longbench2.json").read_text()
        raise ValueError(rel)

    benches = {b.name: b for b in option_benches()}
    benches["zebralogic_cot"] = ZebraBench(name="zebralogic_cot", version="v2")
    from scripts.inkling_extra_items import FILES

    hot = output / "hot"
    zebra = hot / "data/eval-raw" / FILES["zebralogic.parquet"][0]
    zebra.parent.mkdir(parents=True, exist_ok=True)
    if not zebra.exists():
        zebra.symlink_to((source / "sources/zebralogic.parquet").resolve())
    pools = {}
    with (
        patch.dict(os.environ, KVT_HOT=str(hot)),
        patch.object(sources, "hf_dataset", side_effect=lambda dataset, **kw: records[dataset]),
        patch.object(sources, "parquet_url", return_value=contract),
        patch.object(sources, "raw_text", side_effect=raw_text),
    ):
        for name in TASKS:
            spec = evals[name]
            pools[name] = [asdict(r) for r in benches[spec.bench].items("eval", prompt=spec.prompt, rules=rules)]
    prior = json.loads((source / "merged_pools.json").read_text())["provenance"]
    provenance = dict(globals=to_dict(rules), evals={})
    downloads = json.loads((raw / "provenance.json").read_text())
    files = {
        "hellaswag@off": "hellaswag.parquet",
        "piqa@off": "piqa.parquet",
        "contractnli@off": "contractnli.parquet",
        "bamboo@off": "bamboo.jsonl",
    }
    for name in TASKS:
        if name in files:
            evidence = [downloads[files[name]]]
        else:
            evidence = prior["evals"][name]["sources"]
        provenance["evals"][name] = dict(
            spec=to_dict(evals[name]),
            sources=evidence,
            selection="Seeded hash of item ID; original canonical loader pool",
        )
    return dict(pools=pools, provenance=provenance)


def build(a):
    a.source, a.output = a.source.resolve(), a.output.resolve()
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_pilot import prepare_quality
    from scripts.inkling_quality_tokens import build as ledger_build
    from scripts.inkling_quality_tokens import validate_ledger

    cache = a.output / "full-pools.json"
    bundle = json.loads(cache.read_text()) if cache.exists() else load_pools(a.source, a.output)
    if not cache.exists():
        save(cache, bundle)
    selected_tasks = a.tasks or TASKS
    if "bamboo4k@off" in selected_tasks:
        from kvt.evals.benches.options import bamboo_records

        root = a.output / "sources"
        path = root / "bamboo4k.jsonl"
        url = f"https://raw.githubusercontent.com/RUCAIBox/BAMBOO/{BAMBOO_REV}/datasets/paperqa_4k.jsonl"
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        bench = next(b for b in option_benches() if b.name == "bamboo_paperqa_16k")
        bench.split = "paperqa_4k"
        bench.records = lambda lim: bamboo_records(path.read_text())
        evals = load_evals().evals
        items = [asdict(r) for r in bench.items("eval", prompt=evals["bamboo@off"].prompt, rules=load_globals())]
        old = json.loads((a.output / "bamboo@off/pools.json").read_text())["pools"]["bamboo@off"]
        questions = {r["question"] for r in old}
        bundle["pools"]["bamboo4k@off"] = [r for r in items if r["question"] not in questions]
        spec = to_dict(evals["bamboo@off"])
        spec.update(dataset="bamboo4k", id="bamboo4k@off", label="BAMBOO PaperQA supplementary 4K", n=16)
        bundle["provenance"]["evals"]["bamboo4k@off"] = dict(
            spec=spec,
            sources=[dict(path=str(path.resolve()), url=url, sha256=sha(path))],
            selection="Seeded 16 from same-release 4K, distinct questions from canonical84",
        )
    extras = [n for n in selected_tasks if n not in bundle["pools"]]
    if extras:
        from scripts.inkling_chart100_extra import load_extra

        extra = dict(pools={}, provenance={"evals": {}})
        for filename in ["chart100-extra-pools.json", "chart100-extra-long-pools.json"]:
            cached = a.source / filename
            if cached.exists():
                loaded = json.loads(cached.read_text())
                for name in extras:
                    if name in loaded["pools"]:
                        extra["pools"][name] = loaded["pools"][name]
                        extra["provenance"]["evals"][name] = loaded["provenance"]["evals"][name]
        missing = set(extras) - set(extra["pools"])
        if missing:
            loaded = load_extra(a.source, missing)
            extra["pools"].update(loaded["pools"])
            extra["provenance"]["evals"].update(loaded["provenance"]["evals"])
        bundle["pools"].update(extra["pools"])
        bundle["provenance"]["evals"].update(extra["provenance"]["evals"])
    tokenizer = Tokenizer.from_file(str(a.source / "tokenizers/mini/tokenizer.json"))
    template = (a.source / "tokenizers/mini/chat_template.jinja").read_text()
    config = json.loads((a.source / "fresh-panels-20261208/quality-config.json").read_text())
    prior_paths = [
        a.source / "quality-pilot64.json",
        a.source / "fresh-panels-20261208/development.json",
        a.source / "fresh-panels-20261208/confirmation.json",
    ]
    prior_paths += list(a.source.glob("prospective-*/native-plan.json"))
    prior_fingerprints = set()
    prior_docs = set()
    prior_full = set()
    for path in prior_paths:
        if not path.exists():
            continue
        prior = json.loads(path.read_text())
        prior = prior.get("quality", {}).get("manifest", prior)
        for r in prior.get("items", []):
            if "question" in r:
                prior_fingerprints.add(digest([r["question"], r.get("options", [])]))
                prior_full.add(
                    digest([r.get("context", "").strip(), r.get("history", []), r["question"], r.get("options", [])])
                )
                if r.get("context") or r.get("history"):
                    prior_docs.add(digest([r.get("context", ""), r.get("history", [])]))
    previous_index = a.output / "index.json"
    index = json.loads(previous_index.read_text())["tasks"] if previous_index.exists() else {}
    from kvt.config.load import build as from_dict
    from kvt.config.schema import EvalSpec

    for name in selected_tasks:
        rows = bundle["pools"][name]
        spec = from_dict(EvalSpec, bundle["provenance"]["evals"][name]["spec"])
        eligible = []
        excluded_previous = 0
        lengths = {}
        examined = 0
        for row in sorted(rows, key=lambda r: digest([a.seed, name, r["id"]])):
            examined += 1
            old = (
                digest([row["context"].strip(), row["history"], row["question"], row["options"]]) in prior_full
                if name in extras
                else digest([row["question"], row["options"]]) in prior_fingerprints
            )
            if old:
                excluded_previous += 1
                continue
            if spec.mode == "generate":
                from kvt.evals.protocol import api_messages
                from scripts.inkling_quality import _item
                from scripts.inkling_quality_tokens import render

                messages = list(api_messages(spec, _item(row), qonly=False))
                length = len(tokenizer.encode(render(messages, template), add_special_tokens=False).ids)
                if length > a.max_tokens:
                    continue
            else:
                from kvt.evals.protocol import option_list

                tail = (
                    row["question"]
                    + (option_list(spec.prompt, row["options"]) if spec.format == "letters" else "")
                    + spec.prompt.answer_cue
                )
                length = len(tokenizer.encode(row["context"], add_special_tokens=False).ids) + len(
                    tokenizer.encode(tail, add_special_tokens=False).ids
                )
                context_length = len(tokenizer.encode(row["context"], add_special_tokens=False).ids)
                mapped = length - 2 if spec.split == "full" else context_length - 1
                if length > a.max_tokens or mapped < 2:
                    continue
            lengths[row["id"]] = length
            eligible.append(row)
            if len(eligible) == a.n and not (name == "longbench2_chat@off" and a.max_tokens > 32768):
                break
        if name == "longbench2_chat@off" and a.max_tokens > 32768:
            short = [r for r in eligible if lengths[r["id"]] <= 32768]
            long = [r for r in eligible if lengths[r["id"]] > 32768]
            selected = short[: a.n] + long[: max(0, a.n - len(short))]
        else:
            selected = sorted(eligible, key=lambda r: digest([a.seed, name, r["id"]]))[: a.n]
        if len(selected) < a.n and name != "bamboo@off":
            raise ValueError(f"{name}: only {len(selected)} eligible")
        prov = copy.deepcopy(bundle["provenance"])
        prov["evals"] = {name: prov["evals"][name]}
        pool = dict(pools={name: selected}, provenance=prov)
        out = a.output / name
        save(out / "pools.json", pool)
        if spec.mode == "generate":
            manifest = freeze_manifest(pool["pools"], len(selected), a.seed, prov)
            ledger = ledger_build(manifest, a.source / "tokenizers")
            validate_ledger(ledger, manifest)
            save(out / "manifest.json", manifest)
            save(out / "tokens.json", ledger)
            save(out / "plan.json", prepare_quality(manifest, ledger, config))
        index[name] = dict(
            n=len(selected),
            pool_count=len(rows),
            eligible_count=len(eligible),
            examined_count=examined,
            eligibility_scope="complete pool"
            if examined == len(rows)
            else "hash-ordered prefix until target count; pool total not fully tokenized",
            mode=spec.mode,
            excluded_previous_questions=excluded_previous,
            selected_document_count=len({r["doc"] for r in selected}),
            previous_context_overlap=sum(digest([r["context"], r["history"]]) in prior_docs for r in selected),
            path=str(out.resolve()),
            pools_sha256=sha(out / "pools.json"),
            max_prompt_tokens=a.max_tokens,
            selected_lengths={r["id"]: lengths[r["id"]] for r in selected},
            selected_over32k=sum(lengths[r["id"]] > 32768 for r in selected),
            caveat="Canonical BAMBOO16K contains 84 valid examples" if len(selected) < a.n else "",
        )
        save(out / "selection.json", index[name])
        save(a.output / "index.json", dict(seed=a.seed, requested_per_task=a.n, tasks=index))
        print(name, index[name], flush=True)
    refreshed = json.loads((a.output / "index.json").read_text())["tasks"]
    refreshed.update(index)
    save(
        a.output / "index.json",
        dict(seed=a.seed, requested_per_task=a.n, tasks=refreshed, source_sha256=sha(Path(__file__))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--max-tokens", type=int, default=32768)
    build(p.parse_args())
