"""Nine fresh canonical synthetic RULER questions for paired length diagnostics.

The runtime plan never contains references. Generation, cell/seed selection and
routing are fixed before any model answers; no source padding, truncation or
quality-based replacements. These are generated diagnostic fixtures, not an
attempt to reproduce a vendor's published benchmark score.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.inkling_lexical_route import POLICY as ROUTE_POLICY
from scripts.inkling_lexical_route import route
from scripts.inkling_quality import digest
from scripts.inkling_quality_tokens import content_span, render, sha, token_window

RULER_COMMIT = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
TASKS = ("niah_single_1", "vt", "fwe")
WINDOWS = (65536, 131072, 262144)
MODEL_PINS = dict(mini="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", small="885d78bfca61a7e9a498e33cfa7ad35850533b8c")
CHECKPOINT = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def specification():
    body = dict(
        format="inkling-question-bearing-long9-spec-v1",
        source="fresh generated canonical NVIDIA/RULER fixtures",
        official_website_comparison=False,
        upstream_repository="https://github.com/NVIDIA/RULER",
        upstream_commit=RULER_COMMIT,
        cells=[
            dict(window=n, task=t, seed=20261208 + n.bit_length() - 1, index=0, num_samples=1, max_seq_length=n - 192)
            for n in WINDOWS
            for t in TASKS
        ],
        cell_selection="first and only generated row per task and length; preserve its upstream index",
        tasks_same_at_all_lengths=list(TASKS),
        no_padding_or_truncation=True,
        sealed_access=False,
        generation=dict(temperature=0, seed=42, max_tokens=128, reasoning_effort="none"),
        upstream_task_output_budgets=dict(niah_single_1=128, vt=30, fwe=50),
        answer_budget_scope="uniform128 for all arms; canonical task budgets retained as provenance",
        model_pins=MODEL_PINS,
        route_policy=ROUTE_POLICY,
        checkpoint_index_sha256=CHECKPOINT,
        arms=["native_mini", "native_small", "routed"],
        forced_bounded_diagnostic="only additional for routed-native IDs; reuse routed-transferred answers otherwise",
        timings="same original IDs Small/routed paired; standalone Small separately identified",
        maximum_unique_prompt_ids=9,
        no_512k_or_larger=True,
    )
    return dict(body, specification_sha256=digest(body))


def token_boundary(uid, text, task, tokenizer, template):
    from kvt.evals.benches.longctx import split_ruler_input

    context, question = split_ruler_input(task, text)
    if context + question != text or not context.strip() or not question.strip():
        raise ValueError("invalid canonical question")
    messages = [dict(role="user", content=text)]
    rendered = render(messages, template)
    start, finish = content_span(messages, 0, template, rendered)
    if rendered[start:finish] != text:
        raise ValueError("template changed canonical question-bearing input")
    encoded = tokenizer.encode(rendered, add_special_tokens=False)
    if tokenizer.decode(encoded.ids, skip_special_tokens=False) != rendered:
        raise ValueError("nonroundtripping input")
    begin, end, crossing = token_window(encoded.offsets, start, start + len(context))
    if begin != 12:
        raise ValueError("native Inkling opening differs")
    b = dict(
        uid=uid,
        eval_id="ruler_generated_long",
        split="ctx",
        partition_policy="canonical RULER context/question boundary",
        prompt_sha256=digest(messages),
        rendered_prompt_sha256=sha(rendered.encode()),
        input_ids_sha256=digest(encoded.ids),
        input_ids=encoded.ids,
        prompt_tokens=len(encoded.ids),
        native_head_tokens=begin,
        mapped_context_tokens=end - begin,
        native_suffix_tokens=len(encoded.ids) - end,
        mapped_token_slice=[begin, end],
        logical_mapped_char_slice=[start, start + len(context)],
        crossing_tokens_kept_native=[
            dict(index=i, token_id=encoded.ids[i], char_slice=list(encoded.offsets[i])) for i in crossing
        ],
        reasoning_effort="none",
        canonical_input_sha256=sha(text.encode()),
    )
    return b, messages


def build(raw_root, tokenizers, output, generator):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_pilot import _job, freeze_plan
    from kvt_vllm.inkling_selective_donor import POLICY as DONOR_POLICY
    from kvt_vllm.inkling_selective_donor import lexical_evidence, selected_job

    raw_root, tokenizers, output = map(Path, (raw_root, tokenizers, output))
    spec = specification()
    jobs = []
    refs = []
    index = []
    routes = {}
    tokdata = {}
    for role in ("Mini", "Small"):
        folder = tokenizers / role
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        tokdata[role] = (tok, (folder / "chat_template.jinja").read_text())
    if sha((tokenizers / "Mini/tokenizer.json").read_bytes()) != sha(
        (tokenizers / "Small/tokenizer.json").read_bytes()
    ):
        raise ValueError("Mini and Small pinned tokenizers differ")
    for cell in spec["cells"]:
        path = raw_root / str(cell["window"]) / cell["task"] / "validation.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        if len(rows) != 1 or type(rows[0]["index"]) is not int or rows[0]["index"] < 0 or not rows[0]["outputs"]:
            raise ValueError("canonical generated cell incomplete")
        row = rows[0]
        uid = f"ruler-generated-{RULER_COMMIT[:12]}-{cell['window']}-{cell['task']}-seed{cell['seed']}-{row['index']}"
        b, messages = token_boundary(uid, row["input"], cell["task"], *tokdata["Mini"])
        other, _ = token_boundary(uid, row["input"], cell["task"], *tokdata["Small"])
        if b != other:
            raise ValueError("Mini/Small actual token boundaries differ")
        if not 0.9 * cell["window"] <= len(b["input_ids"]) or len(b["input_ids"]) + 128 > cell["window"]:
            raise ValueError(
                f"canonical generated length outside frozen bin: {uid}: {len(b['input_ids'])}; do not pad or reroll"
            )
        job = _job(
            uid,
            b,
            dict(temperature=0, seed=42, max_tokens=128),
            item_id=uid,
            messages=messages,
            source_task=cell["task"],
            declared_window=cell["window"],
        )
        jobs.append(job)
        h, end = b["native_head_tokens"], job["prefix_length"]
        selection = lexical_evidence(b["input_ids"], h, end, tokdata["Mini"][0])
        decision = route(selection["ranking"], selection["ranges"], h, end)
        selected = selected_job(job, tokdata["Mini"][0], selection)
        routes[uid] = dict(
            **decision,
            original_input_ids_sha256=b["input_ids_sha256"],
            bounded_donor_ids_sha256=selected["selective"]["donor_input_ids_sha256"],
            bounded_donor_tokens=len(selected["selective"]["donor_input_ids"]),
            forced_receiver_ids_sha256=selected["boundary"]["input_ids_sha256"],
            forced_native_evidence_spans=selected["memory"]["native_evidence_spans"],
            forced_transfer_extra_call=decision["route"] == "native",
        )
        refs.append(
            dict(
                uid=uid,
                task=cell["task"],
                references=row["outputs"],
                canonical_answer_prefix=row["answer_prefix"],
                generator_index=row["index"],
                source_row_sha256=digest(row),
                original_input_ids_sha256=b["input_ids_sha256"],
            )
        )
        index.append(
            dict(
                uid=uid,
                **cell,
                generator_index=row["index"],
                actual_prompt_tokens=len(b["input_ids"]),
                native_head_tokens=h,
                original_context_tokens=end - h,
                original_question_suffix_tokens=len(b["input_ids"]) - end,
                canonical_generator_length=row.get("length"),
                source_file_sha256=sha(path.read_bytes()),
                original_input_ids_sha256=b["input_ids_sha256"],
                canonical_input_sha256=sha(row["input"].encode()),
                route=decision,
                canonical_ruler_synthetic=True,
            )
        )
    if len({j["boundary"]["input_ids_sha256"] for j in jobs}) != 9:
        raise ValueError("duplicate original prompts")
    plan = freeze_plan(
        dict(
            kind="latency",
            items=jobs,
            scope="nine generated question-bearing RULER length diagnostics",
            specification_sha256=spec["specification_sha256"],
            reference_data_excluded=True,
        )
    )
    routefreeze = dict(
        original_plan_sha256=plan["plan_sha256"],
        routing_policy=ROUTE_POLICY,
        donor_policy=DONOR_POLICY,
        checkpoint_sha256=CHECKPOINT,
        routes=routes,
        source_attention_used=False,
        source_selection_forward_tokens=0,
    )
    routefreeze["route_freeze_sha256"] = digest(routefreeze)
    public = dict(
        specification=spec,
        plan_sha256=plan["plan_sha256"],
        route_freeze_sha256=routefreeze["route_freeze_sha256"],
        items=index,
        generator=generator,
        tokenizer_sha256=sha((tokenizers / "Mini/tokenizer.json").read_bytes()),
        template_sha256={k: sha(v[1].encode()) for k, v in tokdata.items()},
        task_mix_identical_at_every_length=True,
        unique_prompt_ids=9,
        excluded_main_dev64_by_length=True,
        main_dev64_maximum_prompt_tokens=30067,
        no_quality_conditional_selection=True,
        benchmark_claim="generated diagnostic only; not official website score",
    )
    for name, value in [
        ("specification.json", spec),
        ("runtime-plan.json", plan),
        ("references.json", refs),
        ("routes.json", routefreeze),
        ("index.json", public),
    ]:
        save(output / name, value)
    save(
        output / "manifest.json",
        dict(
            files={p.name: sha(p.read_bytes()) for p in sorted(output.glob("*.json"))},
            plan_sha256=plan["plan_sha256"],
            reference_sidecar_never_mounted_in_runtime=True,
        ),
    )
    return public


def generate(repo, tokenizers, output):
    repo, tokenizers, output = map(lambda p: Path(p).resolve(), (repo, tokenizers, output))
    got = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if (
        got != RULER_COMMIT
        or subprocess.check_output(["git", "-C", str(repo), "diff", "--name-only"], text=True).strip()
    ):
        raise ValueError("require exact clean pinned canonical generator")
    save(output / "generation-specification.json", specification())
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONHASHSEED="0",
        TOKENIZERS_PARALLELISM="false",
        RAYON_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    commands = []
    for cell in specification()["cells"]:
        command = [
            sys.executable,
            str(repo / "scripts/data/prepare.py"),
            "--save_dir",
            str(output / "raw" / str(cell["window"])),
            "--benchmark",
            "synthetic",
            "--task",
            cell["task"],
            "--tokenizer_path",
            str(tokenizers / "Mini"),
            "--tokenizer_type",
            "hf",
            "--max_seq_length",
            str(cell["max_seq_length"]),
            "--model_template_type",
            "base",
            "--num_samples",
            "1",
            "--random_seed",
            str(cell["seed"]),
        ]
        log = output / f"{cell['window']}-{cell['task']}.log"
        with log.open("x") as f:
            subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        commands.append(dict(cell=cell, command=command, log_sha256=sha(log.read_bytes())))
    versions = {
        name: importlib.metadata.version(name)
        for name in ["transformers", "tokenizers", "numpy", "scipy", "wonderwords", "nltk", "tenacity", "PyYAML"]
    }
    generator = dict(
        upstream_commit=got,
        python=sys.version,
        versions=versions,
        commands=commands,
        implementation_sha256=sha(Path(__file__).read_bytes()),
        upstream_files={
            str(p.relative_to(repo)): sha(p.read_bytes())
            for p in sorted((repo / "scripts").rglob("*"))
            if p.is_file() and p.suffix in {".py", ".yaml"}
        },
    )
    save(output / "generator-manifest.json", generator)
    build(output / "raw", tokenizers, output / "frozen", generator)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["spec", "generate"])
    p.add_argument("--repository", type=Path)
    p.add_argument("--tokenizers", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.command == "spec":
        save(a.output, specification())
    else:
        generate(a.repository, a.tokenizers, a.output)


if __name__ == "__main__":
    main()
