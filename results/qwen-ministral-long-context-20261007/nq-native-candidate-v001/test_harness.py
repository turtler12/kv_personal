"""CPU-only synthetic fixtures; no NQ corpus selection or model weights."""

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

import contracts as bound
import harness

SCORING = Path(__file__).parent.parent / "nq-scoring-adapter-v001"
sys.path.insert(0, str(SCORING))
projection = __import__("projection")
scoring = __import__("fixed_decision")


class Protocol:
    front = (90,)
    back = (91,)

    def prefix(self, ids):
        return list(self.front) + ids

    def suffix(self, ids):
        return ids + list(self.back)


class Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        if ids and ids[0] == 10:
            return '{"kind":"spans","spans":[{"quote":"one","occurrence":0}]}'
        return '{"kind":"abstain"}'


def runtime():
    return dict(
        prompt=(SCORING / "prompt.txt").read_text(),
        source_tokenizer=Tokenizer(),
        target_tokenizer=Tokenizer(),
        source_protocol=Protocol(),
        target_protocol=Protocol(),
        eos=[2],
        encode=lambda tokenizer, text: (
            [1] * len(text),
            [(i, i + 1) for i in range(len(text))],
        ),
        projection=projection,
        scoring=scoring,
    )


def case(budget=16384, index=0):
    prefix = "one " + "x" * (14700 if budget == 16384 else 29800)
    short = dict(
        start_token=[0], end_token=[1], start_byte=[0], end_byte=[3], text=["one"]
    )
    raw = [
        dict(
            id=str(i),
            short_answers=copy.deepcopy(short),
            yes_no_answer=-1,
            long_answer=dict(
                start_token=0, end_token=2, start_byte=0, end_byte=len(prefix)
            ),
        )
        for i in (1, 2)
    ]
    value = dict(
        id=f"fixture:{budget}:{index}",
        example_id=str(index),
        budget=budget,
        cluster_id=f"cluster:{index}",
        split="dev",
        prefix=prefix,
        question="What?",
        retained_token_to_character=[[0, 3], [4, len(prefix)]],
        raw_original_annotations=raw,
        raw_annotation_representation="original per-annotation HF values after audit outer-list expansion",
        all_original_annotations=bound.canonical_annotations(raw),
        original_document_sha256="a" * 64,
        original_row_sha256="b" * 64,
    )
    value.update(
        raw_original_annotations_sha256=bound.digest(raw),
        original_annotations_sha256=bound.digest(value["all_original_annotations"]),
        sidecar_sha256=bound.digest(value["retained_token_to_character"]),
        prefix_sha256=bound.sha(prefix.encode()),
    )
    total = (
        len(prefix) + len(runtime()["prompt"].replace("{question}", "What?")) + 2 + 256
    )
    value["audited_lengths"] = dict(
        source_total_with_reserve=total, target_total_with_reserve=total
    )
    value["audited_query_sha256"] = bound.sha(
        runtime()["prompt"].replace("{question}", value["question"]).encode()
    )
    value["original_annotation_count"] = len(raw)
    value["raw_annotation_sha256"] = [bound.digest(a) for a in raw]
    value["audited_prefix_metadata"] = dict(
        budget=budget,
        cutoff_char=len(prefix),
        prefix_sha256=value["prefix_sha256"],
        query_sha256=value["audited_query_sha256"],
        cutoff_uses_gold=False,
        length_eligible=True,
        length_exclusions=[],
        shared_exclusions=[],
        cohort_eligible=dict(strict_support=True),
        retention=dict(cohorts=dict(strict_support=True)),
        retained_visible_tokens=2,
        original_visible_tokens=2,
        original_visible_characters=len(prefix),
        lengths={
            name: dict(
                document_tokens=len(prefix),
                query_tokens=total - len(prefix) - 258,
                framed_input_tokens=total - 256,
                total_with_reserve=total,
            )
            for name in ("source", "target")
        },
    )
    return value


class Cache:
    def __init__(self, length=0):
        self.length = length

    def get_seq_length(self):
        return self.length


class Rotary(torch.nn.Module):
    def forward(self, hidden, position_ids):
        return hidden


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rotary_emb = Rotary()

    def forward(
        self,
        *,
        input_ids,
        use_cache,
        past_key_values=None,
        cache_position=None,
        position_ids=None,
    ):
        length = input_ids.shape[-1]
        offset = past_key_values.get_seq_length() if past_key_values else 0
        if position_ids is None:
            position_ids = torch.arange(offset, offset + length)[None]
        self.rotary_emb(torch.zeros(1), position_ids)
        cache = past_key_values or Cache()
        cache.length += length
        return SimpleNamespace(past_key_values=cache if use_cache else None)


class FakeLM:
    def __init__(
        self,
        bad_positions=False,
        split_delta=0.0,
        error_no_context=False,
        length_stop=False,
    ):
        self.wrapper = (
            torch.nn.Linear(1, 1, dtype=torch.bfloat16).eval().requires_grad_(False)
        )
        self.decoder = Decoder()
        self.device = torch.device("cpu")
        self.forward_lengths = []
        self.bad_positions = bad_positions
        self.split_delta = split_delta
        self.error_no_context = error_no_context
        self.length_stop = length_stop

    def capture(self, ids):
        self.forward_lengths.append(len(ids))
        self.decoder(input_ids=torch.tensor(ids)[None], use_cache=False)
        return dict(length=len(ids))

    def forward(self, ids, cache):
        offset = cache.get_seq_length() if cache else 0
        self.forward_lengths.append(len(ids))
        pos = torch.arange(offset, offset + len(ids)) + (1 if self.bad_positions else 0)
        return self.decoder(
            input_ids=torch.tensor(ids)[None],
            past_key_values=cache,
            use_cache=True,
            cache_position=pos,
            position_ids=pos[None],
        ).past_key_values

    def decode(self, raw, ids, *, eos_ids, max_new_tokens):
        assert max_new_tokens == 256 and eos_ids == [2]
        no_context = raw is None and len(ids) < 1000
        if no_context and self.error_no_context:
            raise RuntimeError("synthetic model failure")
        if raw:
            self.decoder.rotary_emb(torch.zeros(1), torch.arange(raw["length"])[None])
        cache = Cache(raw["length"]) if raw else None
        cache = self.forward(ids, cache)
        first = torch.tensor([2.0, 1.0 + (self.split_delta if raw else 0.0)])
        generated = [11 if no_context else 10, 2]
        cache = self.forward([generated[0]], cache)
        if self.length_stop:
            # Same immutable decoder convention: an extra last-token forward on length termination.
            generated = [11 if no_context else 10, 10]
            self.forward([10], cache)
        return generated, not self.length_stop, first


def test_native_split_no_context_integration_uses_exact_frozen_prompt_and_eos():
    selected = case()
    untouched = copy.deepcopy(selected)
    row, vectors = harness.evaluate_case(selected, runtime(), FakeLM())
    assert selected == untouched
    assert row["reconstruction_gate"]["passed"] is True
    assert row["all_position_gates_passed"] is True
    assert set(row["arms"]) == set(harness.ARMS)
    assert row["arms"]["native"]["score"]["is_correct"] is True
    assert row["arms"]["no-context"]["score"]["projection_status"] == "abstained"
    assert (
        row["arms"]["native"]["token_ids"]
        == row["arms"]["split-native"]["token_ids"]
        == [10, 2]
    )
    assert row["arms"]["native"]["forward_lengths"][0] > 14700
    assert row["arms"]["no-context"]["forward_lengths"][0] < 1000
    split = row["arms"]["split-native"]
    assert split["forward_lengths"][0] == len(selected["prefix"]) + 1
    assert split["actual_forward_trace"][0]["use_cache"] is False
    assert vectors["native"].dtype == torch.float32
    evidence = [a["score"]["projection_evidence"] for a in row["arms"].values()]
    assert len({e["display_prefix_sha256"] for e in evidence}) == 1
    assert len({e["sidecar_sha256"] for e in evidence}) == 1
    for output in row["arms"].values():
        t = output["timing"]
        assert (
            t["standalone_end_to_end_ms"]
            >= t["audited_arm_wall_ms"]
            >= t["document_assisted_projection_ms"]
            >= 0
        )
        assert t["sidecar_handling_ms"] >= 0 and t["includes_projection"]
        assert output["raw_text"]


def test_real_position_mismatch_fails_despite_identical_ids_and_logits():
    row, _ = harness.evaluate_case(case(), runtime(), FakeLM(bad_positions=True))
    assert row["reconstruction_gate"]["passed"] is True
    assert row["all_position_gates_passed"] is False
    assert (
        "actual_cache_or_rotary_position_mismatch"
        in row["arms"]["native"]["position_gate"]["failures"]
    )


def test_reconstruction_numerical_gates_cannot_be_hidden_by_correct_answers():
    row, _ = harness.evaluate_case(case(), runtime(), FakeLM(split_delta=0.75))
    assert (
        row["arms"]["native"]["score"]["is_correct"]
        == row["arms"]["split-native"]["score"]["is_correct"]
    )
    assert row["reconstruction_gate"]["passed"] is False
    assert "first_logit_max_abs_above_0.5" in row["reconstruction_gate"]["failures"]


def test_failure_and_length_outputs_are_preserved_and_scored_as_null():
    outputs = []
    row, _ = harness.evaluate_case(
        case(),
        runtime(),
        FakeLM(error_no_context=True),
        arm_sink=lambda a, r, v: outputs.append((a, r)),
    )
    failure = row["arms"]["no-context"]
    assert failure["score"]["projection_status"] == "failed"
    assert "synthetic model failure" in failure["generation_error"]
    assert failure["finish_reason"] == "error" and failure["token_ids"] == []
    assert len(outputs) == 3
    row, _ = harness.evaluate_case(case(), runtime(), FakeLM(length_stop=True))
    assert all(
        a["finish_reason"] == "length" and a["score"]["projection_status"] == "failed"
        for a in row["arms"].values()
    )
    assert row["all_position_gates_passed"] is True


def test_gold_provenance_and_actual_token_budget_mismatches_refused():
    selected = case()
    selected["audited_lengths"]["target_total_with_reserve"] += 1
    with pytest.raises(bound.AdmissionError, match="framing/token length"):
        harness.evaluate_case(selected, runtime(), FakeLM())
    selected = case()
    selected["original_annotations_sha256"] = "wrong"
    with pytest.raises(
        bound.AdmissionError, match="complete immutable original annotations"
    ):
        harness.evaluate_case(selected, runtime(), FakeLM())


def test_unfrozen_target_or_final_input_is_refused():
    lm = FakeLM()
    lm.wrapper.train()
    with pytest.raises(RuntimeError, match="frozen BF16"):
        harness.evaluate_case(case(), runtime(), lm)
    selected = case()
    selected["split"] = "final"
    with pytest.raises(bound.AdmissionError):
        harness.evaluate_case(selected, runtime(), FakeLM())


def test_raw_annotation_columns_expanded_losslessly_and_hashes_checked():
    selected = case()
    entry = {k: selected[k] for k in ("id", "example_id", "budget", "cluster_id")}
    original = copy.deepcopy(selected["raw_original_annotations"])
    bound.validate_case(selected, entry)
    assert selected["raw_original_annotations"] == original
    selected["all_original_annotations"][0]["short_answers"] = []
    with pytest.raises(bound.AdmissionError, match="omits or changes"):
        bound.validate_case(selected, entry)
    selected = case()
    selected["raw_original_annotations"][0]["short_answers"]["text"] = []
    with pytest.raises(bound.AdmissionError, match="column lengths"):
        bound.validate_case(selected, entry)


def bundle(tmp_path, damage=None):
    def save(name, value):
        p = tmp_path / name
        p.write_text(json.dumps(value))
        return dict(path=name, sha256=bound.sha(p.read_bytes()))

    dev = [f"cluster:{i}" for i in range(24)]
    finals = [f"final:{i}" for i in range(64)]
    inventory = dict(
        database=dict(path="/fixture/database.sqlite", sha256="d" * 64), sidecars=[]
    )
    inventory_ref = save("inventory.json", inventory)
    protocol = dict(
        input_bindings_sha256=inventory_ref["sha256"], input_database_sha256="d" * 64
    )
    protocol_ref = save("grouping-protocol.json", protocol)
    allocation = dict(
        feasible_under_observed_grouping=True,
        development_panels={str(b): dev for b in bound.BUDGETS},
        untouched_final_panels={str(b): finals for b in bound.BUDGETS},
        additional_development_clusters=[],
    )
    clusters = [
        dict(
            cluster_id=c,
            example_ids=[str(i)],
            pilot_reserved=c in dev,
            quarantine_reasons=[],
            eligible_case_ids_by_budget={str(b): [str(i)] for b in bound.BUDGETS},
        )
        for i, c in enumerate(dev + finals)
    ]
    result = dict(
        status="complete",
        protocol_sha256=protocol_ref["sha256"],
        bindings_sha256=inventory_ref["sha256"],
        input_fingerprint=dict(
            files={inventory["database"]["path"]: dict(sha256="d" * 64)}
        ),
        clusters=clusters,
        strict_support=dict(allocation=allocation),
    )
    result_ref = save("grouping-result.json", result)
    bindings = dict(
        grouping_result_sha256=result_ref["sha256"],
        grouping_protocol_sha256=protocol_ref["sha256"],
        input_database_sha256="d" * 64,
        input_bindings_sha256=inventory_ref["sha256"],
    )
    group = dict(
        approved_for_native_dev=True,
        **bindings,
        dev_final_disjoint=True,
        near_duplicate_review_complete=True,
        dev_cluster_ids=dev[:],
        final_cluster_ids=finals[:],
    )
    if damage == "overlap":
        group["final_cluster_ids"].append("cluster:0")
    if damage == "unreviewed":
        group["near_duplicate_review_complete"] = False
    manifest = dict(
        schema="nq-native-dev-manifest-v001",
        split="dev",
        cohort="strict_support",
        scoring_protocol_sha256=bound.SCORING_PROTOCOL_SHA,
        prompt_sha256=bound.PROMPT_SHA,
        cohort_review=save(
            "cohort.json",
            dict(approved_for_native_dev=True, cohort="strict_support", **bindings),
        ),
        grouping_review=save("group.json", group),
        source_database_sha256="d" * 64,
        grouping_result=result_ref,
        grouping_protocol=protocol_ref,
        input_inventory=inventory_ref,
        partition_metadata=save(
            "partitions.json",
            dict(
                schema="nq-native-partition-metadata-v001",
                dev_cluster_ids=sorted(dev),
                final_cluster_ids=sorted(finals),
                development_panels=allocation["development_panels"],
                final_panels=allocation["untouched_final_panels"],
                development_final_overlap=0,
                pilot_final_overlap=0,
                components=[
                    dict(
                        c,
                        partition="dev-reserved"
                        if c["cluster_id"] in dev
                        else "final-reserved",
                    )
                    for c in clusters
                ],
                model_outcomes_seen=False,
            ),
        ),
        final_reservations=save(
            "finals.json",
            dict(
                schema="nq-final-reservation-metadata-only-v001",
                model_cases_emitted=False,
                final_cluster_ids=sorted(finals),
                panels=allocation["untouched_final_panels"],
                members={
                    c["cluster_id"]: c["example_ids"]
                    for c in clusters
                    if c["cluster_id"] in finals
                },
            ),
        ),
        prompt=dict(path="prompt.txt", sha256=bound.PROMPT_SHA),
        audit_policy=save(
            "policy.json",
            dict(
                reserve=256,
                source_limit=40960,
                total_band_inclusive=[0.9, 1.0],
                fixed_provisional_prompt_sha256=bound.PROMPT_SHA,
            ),
        ),
        cases=[],
    )
    (tmp_path / "prompt.txt").write_text(runtime()["prompt"])
    for budget in bound.BUDGETS:
        for index in range(24):
            selected = case(budget, index)
            item = save(f"{budget}-{index}.json", selected)
            item.update(
                {k: selected[k] for k in ("id", "example_id", "budget", "cluster_id")}
            )
            manifest["cases"].append(item)
    if damage == "final":
        manifest["split"] = "final"
    if damage == "cohort":
        manifest["cohort"] = "strict_short"
    if damage == "missingcase":
        manifest["cases"].pop()
    if damage == "duplicate":
        manifest["cases"][-1] = manifest["cases"][0]
    if damage == "prompt":
        manifest["prompt_sha256"] = "changed"
    if damage == "hash":
        manifest["cases"][0]["sha256"] = "changed"
    if damage == "traversal":
        manifest["cases"][0]["path"] = "../outside.json"
    result = save("manifest.json", manifest)
    return tmp_path / "manifest.json", result["sha256"]


def test_manifest_accepts_only_complete_externally_reviewed_dev_bundle(tmp_path):
    path, sha = bundle(tmp_path)
    manifest, values = bound.load_manifest(path, sha)
    assert len(values) == 48 and manifest["cohort"] == "strict_support"
    assert (
        len({v["cluster_id"] for v in values}) == 24
    )  # Sharing only within DEV across budgets.


@pytest.mark.parametrize(
    "damage",
    [
        "overlap",
        "unreviewed",
        "final",
        "cohort",
        "missingcase",
        "duplicate",
        "prompt",
        "hash",
        "traversal",
    ],
)
def test_manifest_fail_closed_admission(tmp_path, damage):
    path, sha = bundle(tmp_path, damage)
    with pytest.raises(bound.AdmissionError):
        bound.load_manifest(path, sha)


def test_source_length_can_exceed_target_budget_but_not_source_cap():
    selected = case()
    entry = {k: selected[k] for k in ("id", "example_id", "budget", "cluster_id")}
    selected["audited_lengths"]["source_total_with_reserve"] = 16407
    bound.validate_case(selected, entry)
    selected["audited_lengths"]["source_total_with_reserve"] = 40961
    with pytest.raises(bound.AdmissionError):
        bound.validate_case(selected, entry)


def scored_rows(gap_count):
    values = []
    annotations = case()["all_original_annotations"]
    for budget in bound.BUDGETS:
        for i in range(24):
            correct = projection.ProjectedAnswer(
                status="answered", token_spans=((0, 1),)
            )
            null = projection.ProjectedAnswer(status="abstained")
            values.append(
                dict(
                    id=f"{budget}:{i}",
                    example_id=str(i),
                    budget=budget,
                    cluster_id=str(i),
                    arms={
                        arm: dict(
                            score=scoring.score_case(
                                str(i),
                                correct
                                if arm != "no-context" or i >= gap_count
                                else null,
                                annotations,
                            )
                        )
                        for arm in harness.ARMS
                    },
                    reconstruction_gate=dict(passed=True),
                    all_position_gates_passed=True,
                )
            )
    return values


def test_paired_confidence_interval_and_unchanged_fifteen_point_headroom_gate():
    report = harness.summarize(scored_rows(4), scoring)
    assert report["all_native_dev_gates_passed"] is True
    for result in report["budgets"].values():
        interval = result["native_minus_no_context"]
        assert interval["difference"] == pytest.approx(4 / 24)
        assert interval["draws"] == 10000 and len(interval["ci95"]) == 2
        assert interval["confidence_interval_is_additional_gate"] is False
    assert (
        harness.summarize(scored_rows(3), scoring)["all_native_dev_gates_passed"]
        is False
    )
    rows = scored_rows(4)
    rows[0]["reconstruction_gate"]["passed"] = False
    assert harness.summarize(rows, scoring)["all_native_dev_gates_passed"] is False
    assert (
        report["transfer_success"]
        is report["final_evaluated"]
        is report["mapped_arm_evaluated"]
        is False
    )
    assert harness.paired_interval([1] * 24, [1] * 24, seed=1)["ci95"] == [0.0, 0.0]


def test_original_failure_survives_failed_terminal_receipt(tmp_path, monkeypatch):
    def invalid_manifest(*args):
        raise ValueError("original admission failure")

    def unavailable_output(*args):
        raise OSError("receipt disk failure")

    monkeypatch.setattr(bound, "load_manifest", invalid_manifest)
    monkeypatch.setattr(harness, "write_json", unavailable_output)
    with pytest.raises(ValueError, match="original admission failure"):
        harness.run_manifest("unused", "unused", {}, None, tmp_path / "attempt")


def test_actual_pinned_frozen_lm_cpu_trace_and_reconstruction():
    # Tiny random parameters only: no pretrained weights, NQ inputs, downloads or GPUs.
    import importlib.util
    from transformers import Qwen3Config, Qwen3ForCausalLM

    path = (
        Path(__file__).parent.parent / "fact-supervision-candidate-v007" / "modeling.py"
    )
    assert bound.sha(path.read_bytes()) == bound.SOURCE_FILES["modeling.py"]
    spec = importlib.util.spec_from_file_location("nq_fixture_pinned_modeling", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(17)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
        )
    ).to(torch.bfloat16)
    lm = module.FrozenLM(model)
    trace = harness.ForwardTrace(lm)
    values = {}
    try:
        for arm in harness.ARMS:
            trace.reset()
            raw = lm.capture([1, 2, 3, 4]) if arm == "split-native" else None
            ids = (
                [1, 2, 3, 4, 5, 6]
                if arm == "native"
                else [5, 6]
                if arm == "split-native"
                else [1, 5, 6]
            )
            tokens, ended, first = lm.decode(
                raw, ids, eos_ids=list(range(32)), max_new_tokens=256
            )
            assert harness.verify_trace(arm, trace.events, 4, 2, 1, len(tokens), ended)[
                "passed"
            ]
            values[arm] = (dict(token_ids=tokens, ended=ended, error=None), first)
        assert harness.frozen_evidence(lm)["trainable_parameters"] == 0
        assert harness.reconstruction(
            values["native"][0],
            values["split-native"][0],
            values["native"][1],
            values["split-native"][1],
        )["passed"]
    finally:
        trace.close()


def rewrite_bound(tmp_path, manifest, name, mutation):
    ref = manifest[name]
    path = tmp_path / ref["path"]
    value = json.loads(path.read_text())
    mutation(value)
    path.write_text(json.dumps(value))
    ref["sha256"] = bound.sha(path.read_bytes())
    return value


def write_manifest(tmp_path, manifest):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, bound.sha(path.read_bytes())


@pytest.mark.parametrize(
    "damage",
    [
        "review_hash",
        "review_not_approved",
        "unreserved_pilot",
        "incomplete_result",
        "quarantined_cluster",
        "altered_representative",
        "altered_inventory",
        "final_payload",
        "partition_outcomes",
        "prefix_gold",
        "query",
        "component_lengths",
        "raw_count",
    ],
)
def test_review_provenance_full_reservation_and_prefix_metadata_fail_closed(
    tmp_path, damage
):
    path, _ = bundle(tmp_path)
    manifest = json.loads(path.read_text())
    if damage == "review_hash":
        rewrite_bound(
            tmp_path,
            manifest,
            "cohort_review",
            lambda v: v.update(grouping_result_sha256="wrong"),
        )
    elif damage == "review_not_approved":
        rewrite_bound(
            tmp_path,
            manifest,
            "grouping_review",
            lambda v: v.update(approved_for_native_dev=False),
        )
    elif damage in (
        "unreserved_pilot",
        "incomplete_result",
        "quarantined_cluster",
        "altered_representative",
    ):

        def mutate(v):
            if damage == "unreserved_pilot":
                v["clusters"].append(
                    dict(
                        cluster_id="unused-pilot",
                        example_ids=["9999"],
                        pilot_reserved=True,
                        quarantine_reasons=[],
                        eligible_case_ids_by_budget={"16384": [], "32768": []},
                    )
                )
            elif damage == "incomplete_result":
                v["status"] = "partial"
            elif damage == "quarantined_cluster":
                v["clusters"][0]["quarantine_reasons"] = ["input_failure"]
            else:
                v["clusters"][0]["eligible_case_ids_by_budget"]["16384"] = ["-1", "0"]

        rewrite_bound(tmp_path, manifest, "grouping_result", mutate)
        for key in ("cohort_review", "grouping_review"):
            rewrite_bound(
                tmp_path,
                manifest,
                key,
                lambda v: v.update(
                    grouping_result_sha256=manifest["grouping_result"]["sha256"]
                ),
            )
    elif damage == "altered_inventory":
        rewrite_bound(
            tmp_path,
            manifest,
            "input_inventory",
            lambda v: v["database"].update(sha256="changed"),
        )
    elif damage == "final_payload":
        rewrite_bound(
            tmp_path,
            manifest,
            "final_reservations",
            lambda v: v.update(model_cases_emitted=True),
        )
    elif damage == "partition_outcomes":
        rewrite_bound(
            tmp_path,
            manifest,
            "partition_metadata",
            lambda v: v.update(model_outcomes_seen=True),
        )
    else:
        entry = manifest["cases"][0]
        p = tmp_path / entry["path"]
        selected = json.loads(p.read_text())
        if damage == "prefix_gold":
            selected["audited_prefix_metadata"]["cutoff_uses_gold"] = True
        elif damage == "query":
            selected["audited_query_sha256"] = "wrong"
        elif damage == "component_lengths":
            selected["audited_prefix_metadata"]["lengths"]["target"][
                "framed_input_tokens"
            ] += 1
        else:
            selected["original_annotation_count"] += 1
        p.write_text(json.dumps(selected))
        entry["sha256"] = bound.sha(p.read_bytes())
    path, digest = write_manifest(tmp_path, manifest)
    with pytest.raises(bound.AdmissionError):
        bound.load_manifest(path, digest)


def test_runtime_refuses_component_counts_even_when_total_matches():
    selected = case()
    selected["audited_prefix_metadata"]["lengths"]["target"]["document_tokens"] -= 1
    selected["audited_prefix_metadata"]["lengths"]["target"]["query_tokens"] += 1
    with pytest.raises(bound.AdmissionError, match="component token lengths"):
        harness.prepare_tokens(selected, runtime())


def test_identical_unterminated_sequences_fail_reconstruction_without_dropping_cases():
    row, _ = harness.evaluate_case(case(), runtime(), FakeLM(length_stop=True))
    gate = row["reconstruction_gate"]
    assert row["all_position_gates_passed"] is True
    assert gate["greedy_ids_equal"] is gate["eos_equal"] is True
    assert gate["first_logit_cosine"] >= 0.999
    assert gate["first_logit_max_abs"] <= 0.5
    assert gate["passed"] is False
    assert "native_or_split_did_not_reach_eos" in gate["failures"]
    assert gate["both_eos_terminated"] is False
    rows = scored_rows(8)
    row["cluster_id"] = rows[0]["cluster_id"]
    rows[0] = row
    report = harness.summarize(rows, scoring)
    panel = report["budgets"]["16384"]
    assert panel["native_headroom_passed"] is True
    assert panel["reconstruction_passed"] is False
    assert report["all_native_dev_gates_passed"] is False
    for arm in harness.ARMS:
        assert panel["arms"][arm]["cases"] == 24
        assert panel["arms"][arm]["failed_predictions"] == 1
        assert panel["arms"][arm]["gold_answerable_cases"] == 24


@pytest.mark.parametrize("native_ended,split_ended", [(True, False), (False, True)])
def test_reconstruction_requires_eos_in_each_arm(native_ended, split_ended):
    first = torch.tensor([1.0, 2.0])
    gate = harness.reconstruction(
        dict(token_ids=[1, 2], ended=native_ended),
        dict(token_ids=[1, 2], ended=split_ended),
        first,
        first,
    )
    assert gate["passed"] is False
    assert "native_or_split_did_not_reach_eos" in gate["failures"]
    assert "eos_termination_differs" in gate["failures"]
