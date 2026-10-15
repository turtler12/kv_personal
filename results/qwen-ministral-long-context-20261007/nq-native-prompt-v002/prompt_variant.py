"""Frozen prompt-only DEV derivation; external tokenizer/model admission required."""

import copy
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT.parent
CORE = CAMPAIGN / "nq-native-candidate-v001"
CORE_HASHES = {
    "contracts.py": "3767628700deb7339f263ba122dc2002772fa6312c1e883f0ec28292725d1f8b",
    "harness.py": "b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65",
}
PLAN_SHA = "80c568af6a0180111dc38f172fcaaa17352d5555cefe7dffa26f4a62a08fb27a"
PROMPT_SHA = "e91bac9fd81af03f617555b814520e46221037dcd8613fdfd5b21d7da72c3cd9"
MANIFEST_SHA = "1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112"
REVISIONS = dict(source="b968826d9c46dd6066d109eabc6255188de91218",
                 target="62fe147ff09274aafff903249ac86f3e6c827a85")
VERSION = "nq-native-prompt-v002"

for name, expected in CORE_HASHES.items():
    path = CORE / name
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("unreviewed native core: " + name)
sys.path.insert(0, str(CORE))
bound = importlib.import_module("contracts")
h = importlib.import_module("harness")
for module in (bound, h):
    if Path(inspect.getfile(module)).resolve().parent != CORE.resolve():
        raise ValueError("conflicting native core import")


def frozen_prompt():
    bound.regular(CAMPAIGN / "NQ-PROMPT-V002-DEVELOPMENT-PLAN.md", PLAN_SHA)
    return bound.regular(ROOT / "prompt.txt", PROMPT_SHA).read_bytes().decode("utf-8")


def cpu_runtime(source_directory, scoring_directory, source_tokenizer, target_tokenizer):
    """Tokenizers are supplied by an external hash-bound, local-only loader."""
    modules = h.components(source_directory, scoring_directory)
    runtime = dict(source_directory=str(source_directory), scoring_directory=str(scoring_directory),
                   encode=modules["tokenization"].encode_with_offsets,
                   prompt=modules["prompt"], projection=modules["projection"],
                   scoring=modules["fixed_decision"])
    for name, tokenizer in (("source", source_tokenizer), ("target", target_tokenizer)):
        runtime[name + "_tokenizer"] = tokenizer
        runtime[name + "_protocol"] = modules["chat_protocol"].ChatProtocol.build(tokenizer)
    validate_runtime(runtime)
    return runtime


def validate_runtime(runtime):
    modules = h.components(runtime["source_directory"], runtime["scoring_directory"])
    if (runtime["encode"] is not modules["tokenization"].encode_with_offsets
        or runtime["projection"] is not modules["projection"]
        or runtime["scoring"] is not modules["fixed_decision"]
        or runtime["prompt"] != modules["prompt"]):
        raise bound.AdmissionError("runtime differs from original verified implementations")
    for name, revision in REVISIONS.items():
        tokenizer = runtime[name + "_tokenizer"]
        if Path(tokenizer.name_or_path).name != revision:
            raise bound.AdmissionError("wrong tokenizer snapshot: " + name)
        protocol = runtime[name + "_protocol"]
        if (type(protocol) is not modules["chat_protocol"].ChatProtocol
            or protocol != modules["chat_protocol"].ChatProtocol.build(tokenizer)):
            raise bound.AdmissionError("chat framing differs: " + name)
    return modules


def derive_case(original, runtime, prompt):
    """No selection or text mutation: only query-dependent audit fields change."""
    before = bound.digest(original)
    old_tokens = h.prepare_tokens(original, runtime)
    case = copy.deepcopy(original)
    query = prompt.replace("{question}", original["question"])
    case["audited_query_sha256"] = bound.sha(query.encode("utf-8"))
    case["audited_prefix_metadata"]["query_sha256"] = case["audited_query_sha256"]
    streams = {}
    for name in REVISIONS:
        ids, _ = runtime["encode"](runtime[name + "_tokenizer"], query)
        suffix = runtime[name + "_protocol"].suffix(ids)
        prefix = old_tokens[name]["prefix"]
        lengths = case["audited_prefix_metadata"]["lengths"][name]
        lengths.update(query_tokens=len(ids), framed_input_tokens=len(prefix) + len(suffix),
                       total_with_reserve=len(prefix) + len(suffix) + bound.RESERVE)
        case["audited_lengths"][name + "_total_with_reserve"] = lengths["total_with_reserve"]
        streams[name] = dict(prefix_ids_sha256=bound.digest(prefix), suffix_ids_sha256=bound.digest(suffix))
    bound.validate_case(case, original)
    bound.validate_prefix_audit(case, prompt)
    h.prepare_tokens(case, dict(runtime, prompt=prompt))
    if bound.digest(original) != before:
        raise bound.AdmissionError("original case mutated")
    receipt = dict(id=case["id"], original_case_sha256=before, derived_case_sha256=bound.digest(case),
                   audited_query_sha256=case["audited_query_sha256"],
                   audited_lengths=case["audited_lengths"],
                   derived_component_lengths=case["audited_prefix_metadata"]["lengths"],
                   token_streams=streams)
    return case, receipt


def derivation(manifest_path, runtime):
    manifest, originals = bound.load_manifest(manifest_path, MANIFEST_SHA)
    validate_runtime(runtime)
    prompt = frozen_prompt()
    cases, entries, failures = [], [], []
    for original in originals:
        try:
            case, entry = derive_case(original, runtime, prompt)
            cases.append(case)
            entries.append(entry)
        except Exception as exc:
            failures.append(dict(id=original["id"], error=type(exc).__name__ + ": " + str(exc)))
    # Validate the complete immutable bundle again, including all copied reviews/reservations.
    manifest_after, after = bound.load_manifest(manifest_path, MANIFEST_SHA)
    if manifest_after != manifest or after != originals:
        raise bound.AdmissionError("original bundle changed during derivation")
    receipt = dict(version=VERSION, status="failed" if failures else "complete", split="dev",
                   original_manifest_sha256=MANIFEST_SHA, plan_sha256=PLAN_SHA, prompt_sha256=PROMPT_SHA,
                   core_files=CORE_HASHES, source_files=bound.SOURCE_FILES, scoring_files=bound.SCORING_FILES,
                   original_case_ids=[c["id"] for c in originals], cases=entries, failures=failures,
                   tokenizer_snapshots={n: runtime[n + "_tokenizer"].name_or_path for n in REVISIONS},
                   tokenizer_asset_admission="external hash-bound local loader required",
                   original_bundle_unchanged=True, cases_dropped=False, final_evaluated=False,
                   original_partition_and_final_reservations_unchanged=True,
                   scientific_gates_changed=False, model_outcomes_used=False)
    if len(originals) != 48:
        raise bound.AdmissionError("requires exactly the original 48 DEV cases")
    return receipt, cases


def derive_manifest(manifest_path, runtime, output_directory):
    """CPU-only; write fresh completion/failure evidence without touching originals."""
    output = Path(output_directory)
    output.mkdir(exist_ok=False)
    try:
        receipt, _ = derivation(manifest_path, runtime)
        h.write_json(output / "derivation.json", receipt)
        if receipt["status"] != "complete":
            raise bound.AdmissionError("one or more original cases failed; no panel admitted")
        return receipt
    except BaseException:
        try:
            h.write_json(output / "failure.json", dict(status="failed", error=traceback.format_exc()))
        except Exception:
            pass  # Receipt failure must not mask the original failure.
        raise


def run_manifest(manifest_path, derivation_path, derivation_sha, runtime, lm, output_directory):
    """External GPU admission mandatory. Reuse the original evaluator and raw gates."""
    import torch

    output = Path(output_directory)
    output.mkdir(exist_ok=False)
    rows = []
    try:
        expected = json.loads(bound.regular(derivation_path, derivation_sha).read_bytes())
        actual, cases = derivation(manifest_path, runtime)
        if actual != expected or actual["status"] != "complete":
            raise bound.AdmissionError("CPU derivation differs or is incomplete")
        modules = validate_runtime(runtime)
        if type(lm) is not modules["modeling"].FrozenLM or h.frozen_evidence(lm)["devices"] != ["cuda:1"]:
            raise bound.AdmissionError("exact frozen BF16 target on cuda:1 required")
        variant_runtime = dict(runtime, prompt=frozen_prompt())
        h.write_json(output / "run-binding.json", dict(version=VERSION, derivation_sha256=derivation_sha,
                     original_manifest_sha256=MANIFEST_SHA, derivation=actual,
                     operator_admission="external; no lock/admission supplied here",
                     runtime_binding={k: runtime[k] for k in ("source_revision", "target_revision", "target_config_sha256")}))
        for case in cases:
            case_dir = output / bound.sha(case["id"].encode())
            case_dir.mkdir()

            def sink(arm, record, vector):
                h.write_json(case_dir / (arm + "-output.json"), record)
                if vector is not None:
                    path = case_dir / (arm + "-first-logits.pt")
                    with path.open("xb") as stream:
                        torch.save(vector, stream)
                    h.write_json(case_dir / (arm + "-vector-receipt.json"),
                                 dict(sha256=bound.sha(path.read_bytes()), shape=list(vector.shape), dtype=str(vector.dtype)))

            row, _ = h.evaluate_case(case, variant_runtime, lm, arm_sink=sink)
            h.write_json(case_dir / "case-row.json", row)
            rows.append(row)
        report = h.summarize(rows, runtime["scoring"])
        report["prompt_variant"] = VERSION
        report["prompt_sha256"] = PROMPT_SHA
        h.write_json(output / "dev-summary.json", report)
        h.write_json(output / "terminal.json", dict(status="completed", rows=len(rows),
                     gates_passed=report["all_native_dev_gates_passed"]))
        return report
    except BaseException:
        failure = dict(status="failed", completed_rows=len(rows), error=traceback.format_exc())
        try:
            h.write_json(output / "failure.json", failure)
            if not (output / "terminal.json").exists():
                h.write_json(output / "terminal.json", failure)
        except Exception:
            pass  # Receipt failure must not mask the original failure.
        raise
