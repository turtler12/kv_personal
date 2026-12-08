"""CPU-only blind freeze of unmodified natural LongBench v2 long questions."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from scripts.inkling_quality import digest

SOURCE_SHA = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
WINDOWS = (65536, 131072, 262144)
NAME = "longbench2_chat@off"


def band(length):
    return next((n for n in WINDOWS if 0.75 * n <= length <= n - 128), None)


def select_blind(rows, measure, *, excluded_documents=()):
    """The callback sees no answer; only IDs, source documents and exact length matter."""
    selected = {n: [] for n in WINDOWS}
    seen = set(excluded_documents)
    audit = []
    for row in sorted(rows, key=lambda r: r["_id"]):
        public = {k: v for k, v in row.items() if k != "answer"}
        doc = hashlib.sha256(public["context"].encode()).hexdigest()
        if doc in seen:
            continue
        length, payload = measure(public)
        window = band(length)
        chosen = window is not None and len(selected[window]) < 2
        audit.append(dict(id=public["_id"], doc_sha256=doc, prompt_tokens=length, band=window, chosen=chosen))
        if chosen:
            selected[window].append((public, payload))
            seen.add(doc)
        if all(len(v) == 2 for v in selected.values()):
            break
    return selected, audit


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")


def freeze(source, development, output, *, excluded_documents=()):
    from tokenizers import Tokenizer

    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    from kvt.evals.benches.core import BenchBase, Record
    from kvt.evals.protocol import api_messages
    from kvt_vllm.inkling_pilot import _job, freeze_plan
    from kvt_vllm.inkling_selective_donor import lexical_evidence, selected_job
    from scripts.inkling_lexical_route import POLICY, route
    from scripts.inkling_long_quality_inputs import CHECKPOINT
    from scripts.inkling_quality import _item
    from scripts.inkling_quality_tokens import partition

    output.mkdir(parents=True, exist_ok=False)
    raw = source / "sources/longbench2.json"
    h = hashlib.sha256()
    with raw.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != SOURCE_SHA:
        raise ValueError("unpinned natural source")
    previous = json.loads(development.read_text())
    spec = previous["provenance"]["evals"][NAME]["spec"]
    resolved = build(EvalSpec, spec)
    provenance = previous["provenance"]["evals"][NAME]["sources"]
    assert provenance[0]["sha256"] == SOURCE_SHA and provenance[0]["revision"] == REVISION
    tokenizer_manifest = json.loads((source / "tokenizers/manifest.json").read_text())
    for role in ("mini", "small"):
        for name, info in tokenizer_manifest["models"][role]["files"].items():
            if hashlib.sha256((source / "tokenizers" / role / name).read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError("unpinned native tokenizer artifact")
    template = (source / "tokenizers/mini/chat_template.jinja").read_text()
    tokenizer = Tokenizer.from_file(str(source / "tokenizers/mini/tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    other = Tokenizer.from_file(str(source / "tokenizers/small/tokenizer.json"))
    other.no_padding()
    other.no_truncation()
    other_template = (source / "tokenizers/small/chat_template.jinja").read_text()
    renderer = BenchBase("canonical-longbench2")
    declaration = dict(
        format="inkling-natural-longbench6-freeze-v1",
        source_sha256=SOURCE_SHA,
        source_revision=REVISION,
        selection="ascending original ID; first two distinct original document hashes per exact token band",
        windows=list(WINDOWS),
        lower_fraction=0.75,
        upper_bound="window minus128 answer capacity",
        no_padding=True,
        no_truncation=True,
        no_answer_based_selection=True,
        no_sealed_reads=True,
        reasoning_effort="none",
        generation=dict(temperature=0, seed=42, max_tokens=128),
        original_task_budget=spec["budget_first"],
        diagnostic_budget_scope="uniform128 MCQ diagnostic, same across all arms",
        canonical_prompt_spec=spec["prompt"],
        official_scorer=spec["scorer"],
        source_selection_model_tokens=0,
        native_model_and_tokenizer_pins=tokenizer_manifest["models"],
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if excluded_documents:
        declaration["excluded_original_document_sha256"] = sorted(set(excluded_documents))
        declaration["prospective_disjoint_document_selection"] = True
    save(output / "predeclaration.json", declaration)
    rows = json.loads(raw.read_text())

    def measure(public):
        record = Record(
            id=public["_id"],
            doc="longbench2:" + hashlib.sha256(public["context"].encode()).hexdigest(),
            fields=dict(document=public["context"], question=public["question"]),
            options=tuple(public["choice_" + c] for c in "ABCD"),
            gold="",
            meta=dict(domain=public["domain"], difficulty=public["difficulty"]),
        )
        item = asdict(renderer._render(resolved.prompt, record))
        item.update(uid=NAME + ":" + record.id, eval_id=NAME)
        boundary = partition(item, spec, tokenizer, template)
        return boundary["prompt_tokens"], (item, boundary)

    selected, audit = select_blind(rows, measure, excluded_documents=excluded_documents)
    save(
        output / "selection-audit.json",
        dict(
            rows=audit,
            total_source_rows=len(rows),
            stopped_when_all_quotas_met=True,
            eligible_selected={str(k): len(v) for k, v in selected.items()},
            used_model_outputs=False,
        ),
    )
    if any(len(v) != 2 for v in selected.values()):
        save(
            output / "scarcity.json",
            dict(available={str(k): len(v) for k, v in selected.items()}, no_replacements=True),
        )
        return
    originals = {r["_id"]: r for r in rows}
    jobs = []
    refs = []
    index = []
    routes = {}
    for window, items in selected.items():
        for public, (item, boundary) in items:
            assert boundary == partition(item, spec, other, other_template)
            messages = list(api_messages(resolved, _item(item), qonly=False))
            job = _job(
                item["uid"],
                boundary,
                declaration["generation"],
                item_id=item["id"],
                messages=messages,
                source_task="longbench2",
                declared_window=window,
                original_doc_sha256=item["doc"].split(":")[-1],
            )
            jobs.append(job)
            h, end = boundary["native_head_tokens"], job["prefix_length"]
            evidence = lexical_evidence(boundary["input_ids"], h, end, tokenizer)
            decision = route(evidence["ranking"], evidence["ranges"], h, end)
            mapped = selected_job(job, tokenizer, evidence)
            routes[job["uid"]] = dict(
                **decision,
                original_input_ids_sha256=boundary["input_ids_sha256"],
                bounded_donor_ids_sha256=mapped["selective"]["donor_input_ids_sha256"],
                bounded_donor_tokens=len(mapped["selective"]["donor_input_ids"]),
                forced_receiver_ids_sha256=mapped["boundary"]["input_ids_sha256"],
                forced_native_evidence_spans=mapped["memory"]["native_evidence_spans"],
            )
            # Gold is accessed only after blind ID/length/document selection has finished.
            refs.append(
                dict(
                    uid=job["uid"],
                    id=item["id"],
                    gold=originals[item["id"]]["answer"],
                    scorer=spec["scorer"],
                    spec=spec,
                    question=public["question"],
                    options=list(record for record in item["options"]),
                    original_input_ids_sha256=boundary["input_ids_sha256"],
                )
            )
            index.append(
                dict(
                    uid=job["uid"],
                    id=item["id"],
                    doc=item["doc"],
                    window=window,
                    prompt_tokens=boundary["prompt_tokens"],
                    original_input_ids_sha256=boundary["input_ids_sha256"],
                    route=decision,
                    domain=public["domain"],
                    difficulty=public["difficulty"],
                )
            )
    plan = freeze_plan(
        dict(
            kind="latency",
            items=jobs,
            scope="six original natural LongBench questions",
            reference_data_excluded=True,
            specification_sha256=digest(declaration),
        )
    )
    routefreeze = dict(
        original_plan_sha256=plan["plan_sha256"], routing_policy=POLICY, checkpoint_sha256=CHECKPOINT, routes=routes
    )
    routefreeze["route_freeze_sha256"] = digest(routefreeze)
    save(output / "runtime-plan.json", plan)
    save(output / "references.json", refs)
    save(output / "routes.json", routefreeze)
    save(
        output / "index.json",
        dict(
            items=index,
            plan_sha256=plan["plan_sha256"],
            route_freeze_sha256=routefreeze["route_freeze_sha256"],
            source_sha256=SOURCE_SHA,
            source_revision=REVISION,
            predeclaration_sha256=digest(declaration),
            distinct_original_documents=len({j["original_doc_sha256"] for j in jobs}),
            sealed_reads=0,
            new_model_requests=0,
        ),
    )
    save(
        output / "manifest.json",
        dict(files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("*.json"))}),
    )
    print(json.dumps(json.loads((output / "index.json").read_text()), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    freeze(a.source, a.development, a.output)
