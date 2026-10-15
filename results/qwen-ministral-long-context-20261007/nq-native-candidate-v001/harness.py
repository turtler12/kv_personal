"""Operator-free NQ native DEV harness using an externally loaded frozen target.

No model loader, GPU admission, cohort selection, final arm or mapped checkpoint.
The caller must use the campaign's existing lock/placement admission separately.
"""

import gc
import importlib
import inspect
import json
from pathlib import Path
import random
import sys
import time
import traceback

import contracts as bound

ARMS = ("native", "split-native", "no-context")


def components(source_directory, scoring_directory):
    """Load only the exact existing source/scoring implementations, never weights."""
    roots = [
        (Path(source_directory), bound.SOURCE_FILES),
        (Path(scoring_directory), bound.SCORING_FILES),
    ]
    loaded = {}
    for root, files in roots:
        for name, expected in files.items():
            bound.regular(root / name, expected)
        sys.path.insert(0, str(root))
        for name in files:
            if not name.endswith(".py"):
                continue
            module = importlib.import_module(Path(name).stem)
            if Path(inspect.getfile(module)).resolve() != (root / name).resolve():
                raise bound.AdmissionError("conflicting imported module: " + name)
            loaded[Path(name).stem] = module
    loaded["prompt"] = (Path(scoring_directory) / "prompt.txt").read_text()
    return loaded


def bind_loaded_runtime(
    source_directory,
    scoring_directory,
    source_tokenizer,
    target_tokenizer,
    target_wrapper,
):
    """Wrap the caller's externally admitted target; source weights are never loaded."""
    modules = components(source_directory, scoring_directory)
    source_revision = "b968826d9c46dd6066d109eabc6255188de91218"
    target_revision = "62fe147ff09274aafff903249ac86f3e6c827a85"
    for tokenizer, revision in (
        (source_tokenizer, source_revision),
        (target_tokenizer, target_revision),
    ):
        if Path(tokenizer.name_or_path).name != revision:
            raise bound.AdmissionError(
                "tokenizer must come from the pinned local snapshot"
            )
    if Path(target_wrapper.config._name_or_path).name != target_revision:
        raise bound.AdmissionError(
            "target model must come from the pinned local snapshot"
        )
    lm = modules["modeling"].FrozenLM(target_wrapper)
    eos = target_wrapper.generation_config.eos_token_id
    eos = [eos] if type(eos) is int else list(eos)
    runtime = dict(
        source_directory=str(source_directory),
        scoring_directory=str(scoring_directory),
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        source_protocol=modules["chat_protocol"].ChatProtocol.build(source_tokenizer),
        target_protocol=modules["chat_protocol"].ChatProtocol.build(target_tokenizer),
        encode=modules["tokenization"].encode_with_offsets,
        prompt=modules["prompt"],
        projection=modules["projection"],
        scoring=modules["fixed_decision"],
        eos=eos,
        target_config_sha256=bound.digest(target_wrapper.config.to_dict()),
        source_revision=source_revision,
        target_revision=target_revision,
    )
    return runtime, lm


def position_record(tensor):
    values = tensor.detach().cpu().reshape(-1).tolist()
    return dict(
        count=len(values),
        first=values[0] if values else None,
        last=values[-1] if values else None,
        contiguous=bool(
            values and values == list(range(values[0], values[0] + len(values)))
        ),
        sha256=bound.digest(values),
    )


class ForwardTrace:
    """Observe actual decoder kwargs/output cache lengths and actual RoPE positions."""

    def __init__(self, lm):
        self.events = []
        self.active = []
        self.handles = [
            lm.decoder.register_forward_pre_hook(self.before, with_kwargs=True),
            lm.decoder.register_forward_hook(
                self.after, with_kwargs=True, always_call=True
            ),
            lm.decoder.rotary_emb.register_forward_pre_hook(
                self.rotary, with_kwargs=True
            ),
        ]

    def before(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        cache = kwargs.get("past_key_values")
        event = dict(
            kind="decoder",
            input_length=int(ids.shape[-1]),
            cache_before=0 if cache is None else int(cache.get_seq_length()),
            use_cache=kwargs.get("use_cache"),
            rotary_positions=[],
        )
        for field in ("cache_position", "position_ids"):
            event[field] = (
                position_record(kwargs[field])
                if kwargs.get(field) is not None
                else None
            )
        self.events.append(event)
        self.active.append(event)

    def after(self, module, args, kwargs, output):
        event = self.active.pop()
        cache = getattr(output, "past_key_values", None)
        event["cache_after"] = None if cache is None else int(cache.get_seq_length())
        event["returned"] = output is not None

    def rotary(self, module, args, kwargs):
        positions = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
        if positions is None:
            raise RuntimeError("actual rotary position tensor not exposed")
        record = position_record(positions)
        if self.active:
            self.active[-1]["rotary_positions"].append(record)
        else:
            self.events.append(dict(kind="cache_rope", positions=record))

    def reset(self):
        if self.active:
            raise RuntimeError("unfinished decoder call in audit trace")
        self.events.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


def _position_ok(row, start, length):
    return bool(
        row
        and row["contiguous"]
        and row["count"] == length
        and row["first"] == start
        and row["last"] == start + length - 1
    )


def verify_trace(
    arm, events, prefix_length, suffix_length, front_length, token_count, ended
):
    failures = []
    decoder = [e for e in events if e["kind"] == "decoder"]
    capture = decoder[:1] if arm == "split-native" else []
    decoded = decoder[1:] if capture else decoder
    if capture:
        row = capture[0]
        if not (
            row["input_length"] == prefix_length
            and row["cache_before"] == 0
            and row["use_cache"] is False
            and row["rotary_positions"]
            and all(_position_ok(p, 0, prefix_length) for p in row["rotary_positions"])
        ):
            failures.append("capture_prefix_positions_or_length")
    initial = (
        prefix_length + suffix_length
        if arm == "native"
        else suffix_length
        if arm == "split-native"
        else front_length + suffix_length
    )
    expected_lengths = [initial] + [1] * (token_count - int(ended))
    if [e["input_length"] for e in decoded] != expected_lengths:
        failures.append("decode_forward_lengths")
    offset = prefix_length if arm == "split-native" else 0
    for row in decoded:
        n = row["input_length"]
        if not (
            row["returned"]
            and row["use_cache"] is True
            and row["cache_before"] == offset
            and row["cache_after"] == offset + n
            and _position_ok(row["cache_position"], offset, n)
            and _position_ok(row["position_ids"], offset, n)
            and row["rotary_positions"]
            and all(_position_ok(p, offset, n) for p in row["rotary_positions"])
        ):
            failures.append("actual_cache_or_rotary_position_mismatch")
        offset += n
    cache_rope = [e for e in events if e["kind"] == "cache_rope"]
    if arm == "split-native":
        if len(cache_rope) != 1 or not _position_ok(
            cache_rope[0]["positions"], 0, prefix_length
        ):
            failures.append("reconstructed_cache_rotary_positions")
    elif cache_rope:
        failures.append("unexpected_reconstructed_cache")
    return dict(
        passed=not failures,
        failures=failures,
        decoder_calls=len(decoder),
        decode_forward_lengths=[e["input_length"] for e in decoded],
        receiver_context_prefill=arm != "no-context",
    )


def frozen_evidence(lm):
    parameters = list(lm.wrapper.parameters())
    evidence = dict(
        training=lm.wrapper.training,
        training_module_count=sum(m.training for m in lm.wrapper.modules()),
        trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
        total_parameters=sum(p.numel() for p in parameters),
        devices=sorted({str(p.device) for p in parameters}),
        floating_dtypes=sorted(
            {str(p.dtype) for p in parameters if p.is_floating_point()}
        ),
        source_model_loaded=False,
    )
    if (
        evidence["training"]
        or evidence["training_module_count"]
        or evidence["trainable_parameters"]
        or evidence["floating_dtypes"] != ["torch.bfloat16"]
    ):
        raise RuntimeError("receiver must remain frozen BF16 in evaluation mode")
    return evidence


def synchronized_ms(fn, device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, (time.perf_counter() - start) * 1000


def prepare_tokens(case, runtime):
    if not case["question"].strip():
        raise bound.AdmissionError("empty original question")
    query = runtime["prompt"].replace("{question}", case["question"])
    encoded = {}
    for name in ("source", "target"):
        tokenizer = runtime[name + "_tokenizer"]
        protocol = runtime[name + "_protocol"]
        doc, _ = runtime["encode"](tokenizer, case["prefix"])
        question, _ = runtime["encode"](tokenizer, query)
        prefix = protocol.prefix(doc)
        suffix = protocol.suffix(question)
        encoded[name] = dict(
            prefix=prefix, suffix=suffix, total=len(prefix) + len(suffix) + 256
        )
        components = dict(
            document_tokens=len(doc),
            query_tokens=len(question),
            framed_input_tokens=len(prefix) + len(suffix),
            total_with_reserve=encoded[name]["total"],
        )
        if components != case["audited_prefix_metadata"]["lengths"][name]:
            raise bound.AdmissionError(
                "runtime component token lengths differ: " + name
            )
        expected = case["audited_lengths"][name + "_total_with_reserve"]
        if encoded[name]["total"] != expected:
            raise bound.AdmissionError(
                "runtime framing/token length differs from immutable audit: " + name
            )
    if (
        not case["budget"] * 0.9 <= encoded["target"]["total"] <= case["budget"]
        or encoded["source"]["total"] > 40960
    ):
        raise bound.AdmissionError("unchanged actual length/source gates failed")
    return encoded


def reconstruction(native, split, native_vector, split_vector):
    import torch

    if native_vector is None or split_vector is None:
        return dict(passed=False, failures=["missing_first_logits"])
    a, b = native_vector.float(), split_vector.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    cosine = (
        float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)))
        if finite
        else None
    )
    maxabs = float((a - b).abs().max()) if finite else None
    failures = []
    if native["token_ids"] != split["token_ids"]:
        failures.append("greedy_ids_differ")
    both_eos_terminated = native["ended"] is True and split["ended"] is True
    if not both_eos_terminated:
        failures.append("native_or_split_did_not_reach_eos")
    if native["ended"] != split["ended"]:
        failures.append("eos_termination_differs")
    if not finite or cosine < 0.999:
        failures.append("first_logit_cosine_below_0.999")
    if not finite or maxabs > 0.5:
        failures.append("first_logit_max_abs_above_0.5")
    if native.get("generation_error") or split.get("generation_error"):
        failures.append("generation_error")
    return dict(
        passed=not failures,
        failures=failures,
        first_logit_cosine=cosine,
        first_logit_max_abs=maxabs,
        greedy_ids_equal=native["token_ids"] == split["token_ids"],
        eos_equal=native["ended"] == split["ended"],
        both_eos_terminated=both_eos_terminated,
    )


def evaluate_case(case, runtime, lm, *, common_input_load_ms=0.0, arm_sink=None):
    """One externally selected DEV case; gold is used only after each projection."""
    import torch

    if case.get("split") != "dev":
        raise bound.AdmissionError("final/non-DEV evaluation forbidden")
    if not isinstance(common_input_load_ms, (float, int)) or common_input_load_ms < 0:
        raise ValueError("input loading time must be recorded")
    frozen_before = frozen_evidence(lm)
    tokens, token_ms = synchronized_ms(lambda: prepare_tokens(case, runtime), lm.device)
    target = tokens["target"]
    prefix, suffix = target["prefix"], target["suffix"]
    projection = runtime["projection"]
    scoring = runtime["scoring"]
    sidecar_start = time.perf_counter()
    sidecar_bytes = bound.canonical(case["retained_token_to_character"])
    common_sidecar_ms = (time.perf_counter() - sidecar_start) * 1000
    row = dict(
        id=case["id"],
        example_id=case["example_id"],
        budget=case["budget"],
        split="dev",
        cluster_id=case["cluster_id"],
        prefix_sha256=bound.sha(case["prefix"].encode()),
        source_total_with_reserve=tokens["source"]["total"],
        target_total_with_reserve=target["total"],
        input_token_sha256=bound.digest(tokens),
        reserve=256,
        common_input_load_ms=common_input_load_ms,
        tokenization_ms=token_ms,
        common_sidecar_serialization_ms=common_sidecar_ms,
        frozen_before=frozen_before,
        arms={},
    )
    vectors = {}
    trace = ForwardTrace(lm)
    try:
        for arm in ARMS:
            trace.reset()
            lm.forward_lengths.clear()
            if lm.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(lm.device)
            ids, ended, first = [], False, None
            error = None
            started = time.perf_counter()
            arm_start = time.perf_counter()
            try:

                def generate():
                    native_raw = None
                    try:
                        if arm == "split-native":
                            native_raw = lm.capture(prefix)
                        ids_in = (
                            prefix + suffix
                            if arm == "native"
                            else suffix
                            if arm == "split-native"
                            else list(runtime["target_protocol"].front) + suffix
                        )
                        return lm.decode(
                            native_raw,
                            ids_in,
                            eos_ids=runtime["eos"],
                            max_new_tokens=256,
                        )
                    finally:
                        del native_raw

                (ids, ended, first), model_ms = synchronized_ms(generate, lm.device)
            except Exception:
                error = traceback.format_exc()
                if lm.device.type == "cuda":
                    try:
                        torch.cuda.synchronize(lm.device)
                    except Exception:
                        error += traceback.format_exc()
                model_ms = (time.perf_counter() - started) * 1000
            text_started = time.perf_counter()
            try:
                text = runtime["target_tokenizer"].decode(ids, skip_special_tokens=True)
            except Exception:
                text = ""
                error = (error or "") + traceback.format_exc()
            text_ms = (time.perf_counter() - text_started) * 1000
            raw = projection.RawModelOutput(
                text,
                "error" if error else "stop" if ended else "length",
                tuple(ids),
                tuple(runtime["eos"]),
            )
            sidecar_start = time.perf_counter()
            sidecar = json.loads(sidecar_bytes)
            sidecar_ms = (time.perf_counter() - sidecar_start) * 1000
            project_start = time.perf_counter()
            answer = projection.project_prediction(case["prefix"], sidecar, raw)
            projection_ms = (time.perf_counter() - project_start) * 1000
            arm_wall_ms = (time.perf_counter() - arm_start) * 1000
            # Gold is accessed only AFTER no-gold document-assisted projection.
            score = scoring.score_case(
                case["example_id"], answer, case["all_original_annotations"]
            )
            if (
                score["original_annotations_sha256"]
                != case["original_annotations_sha256"]
            ):
                raise bound.AdmissionError(
                    "scorer did not receive complete immutable original annotations"
                )
            positions = verify_trace(
                arm,
                trace.events,
                len(prefix),
                len(suffix),
                len(runtime["target_protocol"].front),
                len(ids),
                ended,
            )
            output = dict(
                token_ids=list(ids),
                ended=bool(ended),
                raw_text=text,
                finish_reason=raw.finish_reason,
                generation_error=error,
                token_ids_scope="complete returned sequence"
                if error is None
                else "no sequence returned by immutable decode after exception; partial tokens unavailable",
                eos_token_ids=list(runtime["eos"]),
                score=score,
                forward_lengths=list(lm.forward_lengths),
                actual_forward_trace=json.loads(json.dumps(trace.events)),
                position_gate=positions,
                timing=dict(
                    model_capture_reconstruction_decode_ms=model_ms,
                    text_decode_ms=text_ms,
                    sidecar_handling_ms=sidecar_ms,
                    document_assisted_projection_ms=projection_ms,
                    audited_arm_wall_ms=arm_wall_ms,
                    standalone_end_to_end_ms=common_input_load_ms
                    + token_ms
                    + common_sidecar_ms
                    + arm_wall_ms,
                    input_boundary="already loaded immutable case; external transport excluded",
                    common_sidecar_serialization_ms=common_sidecar_ms,
                    includes_common_preprocessing=True,
                    includes_projection=True,
                    excludes_gold_scoring=True,
                    excludes_model_load=True,
                ),
                peak_memory_allocated=torch.cuda.max_memory_allocated(lm.device)
                if lm.device.type == "cuda"
                else None,
                peak_memory_reserved=torch.cuda.max_memory_reserved(lm.device)
                if lm.device.type == "cuda"
                else None,
            )
            row["arms"][arm] = output
            vectors[arm] = (
                first.detach().float().cpu().clone() if first is not None else None
            )
            if arm_sink:
                arm_sink(arm, output, vectors[arm])
            del first
            gc.collect()
        row["reconstruction_gate"] = reconstruction(
            row["arms"]["native"],
            row["arms"]["split-native"],
            vectors["native"],
            vectors["split-native"],
        )
        row["all_position_gates_passed"] = all(
            a["position_gate"]["passed"] for a in row["arms"].values()
        )
        row["frozen_after"] = frozen_evidence(lm)
        return row, vectors
    finally:
        trace.close()


def paired_interval(native, no_context, *, seed, draws=10000):
    if len(native) != len(no_context) or not native or draws != 10000:
        raise ValueError("fixed paired 10000-draw bootstrap requires every case pair")
    differences = [int(a) - int(b) for a, b in zip(native, no_context, strict=True)]
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(
        sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)
    )
    return dict(
        difference=sum(differences) / n,
        ci95=[means[249], means[9749]],
        method="paired case bootstrap; nearest-rank 2.5/97.5 percentiles",
        draws=draws,
        seed=seed,
        confidence_interval_is_additional_gate=False,
    )


def summarize(rows, scoring):
    reports = {}
    for budget in bound.BUDGETS:
        panel = [r for r in rows if r["budget"] == budget]
        if len(panel) != 24 or len({r["cluster_id"] for r in panel}) != 24:
            raise bound.AdmissionError(
                "summary requires complete 24-document DEV panel per budget"
            )
        ids = [r["example_id"] for r in panel]
        metrics = {
            arm: scoring.aggregate([r["arms"][arm]["score"] for r in panel], ids)
            for arm in ARMS
        }
        interval = paired_interval(
            [r["arms"]["native"]["score"]["is_correct"] for r in panel],
            [r["arms"]["no-context"]["score"]["is_correct"] for r in panel],
            seed=bound.SEED + budget,
        )
        reconstruction_ok = all(
            r["reconstruction_gate"]["passed"] and r["all_position_gates_passed"]
            for r in panel
        )
        reports[str(budget)] = dict(
            arms=metrics,
            native_minus_no_context=interval,
            native_headroom_passed=interval["difference"] >= 0.15,
            reconstruction_passed=reconstruction_ok,
            native_dev_gates_passed=reconstruction_ok
            and interval["difference"] >= 0.15,
        )
    return dict(
        version=bound.VERSION,
        split="dev",
        budgets=reports,
        final_evaluated=False,
        mapped_arm_evaluated=False,
        transfer_success=False,
        all_native_dev_gates_passed=all(
            r["native_dev_gates_passed"] for r in reports.values()
        ),
    )


def write_json(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
        import os

        os.fsync(stream.fileno())


def run_manifest(manifest_path, manifest_sha, runtime, lm, output_directory):
    """Explicit library call only; externally admitted frozen target is mandatory."""
    import torch

    output = Path(output_directory)
    output.mkdir(exist_ok=False)
    rows = []
    try:
        manifest, cases = bound.load_manifest(manifest_path, manifest_sha)
        modules = components(runtime["source_directory"], runtime["scoring_directory"])
        if (
            type(lm) is not modules["modeling"].FrozenLM
            or runtime["encode"] is not modules["tokenization"].encode_with_offsets
            or runtime["projection"] is not modules["projection"]
            or runtime["scoring"] is not modules["fixed_decision"]
            or runtime["prompt"] != modules["prompt"]
        ):
            raise bound.AdmissionError(
                "runtime is not the pinned native/scoring implementation"
            )
        if frozen_evidence(lm)["devices"] != ["cuda:1"]:
            raise bound.AdmissionError(
                "future Lily admission must place target only on logical cuda:1"
            )
        write_json(
            output / "run-binding.json",
            dict(
                manifest_sha256=manifest_sha,
                manifest=manifest,
                source_files=bound.SOURCE_FILES,
                scoring_files=bound.SCORING_FILES,
                device="cuda:1",
                runtime_binding={
                    k: runtime[k]
                    for k in (
                        "source_revision",
                        "target_revision",
                        "target_config_sha256",
                    )
                },
                operator_admission="external; this module supplies no lock/operator",
                model_load_ms_included=False,
            ),
        )
        for case in cases:
            case_dir = output / bound.sha(case["id"].encode())
            case_dir.mkdir()

            def sink(arm, record, vector):
                write_json(case_dir / (arm + "-output.json"), record)
                if vector is not None:
                    path = case_dir / (arm + "-first-logits.pt")
                    with path.open("xb") as stream:
                        torch.save(vector, stream)
                    write_json(
                        case_dir / (arm + "-vector-receipt.json"),
                        dict(
                            sha256=bound.sha(path.read_bytes()),
                            shape=list(vector.shape),
                            dtype=str(vector.dtype),
                        ),
                    )

            row, _ = evaluate_case(case, runtime, lm, arm_sink=sink)
            write_json(case_dir / "case-row.json", row)
            rows.append(row)
        report = summarize(rows, runtime["scoring"])
        write_json(output / "dev-summary.json", report)
        write_json(
            output / "terminal.json",
            dict(
                status="completed",
                rows=len(rows),
                gates_passed=report["all_native_dev_gates_passed"],
            ),
        )
        return report
    except BaseException:
        failure = dict(
            status="failed", completed_rows=len(rows), error=traceback.format_exc()
        )
        try:
            write_json(output / "failure.json", failure)
            if not (output / "terminal.json").exists():
                write_json(output / "terminal.json", failure)
        except Exception:
            pass  # Receipt failure must not mask the original failure.
        raise
