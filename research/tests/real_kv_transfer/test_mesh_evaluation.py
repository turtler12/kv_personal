from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest
import torch

from router.research.real_kv_transfer import mesh_evaluation


ALIASES = ("source", "middle", "target", "other")


def manifest() -> dict[str, Any]:
    return {
        "models": {
            alias: {
                "identity": f"example/{alias}@{'a' * 40}",
                "model_type": f"type-{alias}",
                "path": f"/models/{alias}",
            }
            for alias in ALIASES
        },
        "maximum_prefix_tokens": 32,
        "maximum_total_tokens": 96,
        "maximum_hops": 2,
    }


def exact_case(case_id: str = "case-1") -> dict[str, Any]:
    return {
        "id": case_id,
        "category": "lookup",
        "record_count": 8,
        "instruction": "instruction",
        "document": "original",
        "counterfactual_document": "changedx",
        "question": "question",
        "answer": "amber",
        "counterfactual_answer": "azure",
    }


def natural_case() -> dict[str, Any]:
    return {
        "id": "natural-1",
        "document": "document",
        "continuation": " continuation",
        "article_sha256": "1" * 64,
        "document_sha256": "2" * 64,
        "continuation_sha256": "3" * 64,
    }


class FakeModel:
    def __init__(self, runtime: "FakeRuntime") -> None:
        self.runtime = runtime

    def __call__(self, **kwargs: Any) -> Any:
        self.runtime.trace.append(
            {
                "model_id": self.runtime.alias,
                "process_id": 10,
                "input_tokens": int(kwargs["input_ids"].shape[-1]),
                "prefix_tokens_forwarded": self.runtime._native_prefix_length,
                "used_native_prefix": bool(self.runtime._native_prefix_length),
                "generated_native_prefix": bool(self.runtime._native_prefix_length),
            }
        )
        return SimpleNamespace(past_key_values={"native": self.runtime.alias})


class FakeRuntime:
    created: list[str] = []

    def __init__(self, _manifest: dict[str, Any], alias: str, device: str,
                 dtype: str, attention: str) -> None:
        del dtype, attention
        self.created.append(alias)
        self.alias = alias
        self.identity = f"example/{alias}@{'a' * 40}"
        self.device = torch.device(device)
        self.tokenizer = SimpleNamespace(alias=alias)
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self.model = FakeModel(self)

    def ids(self, values: list[int]) -> torch.Tensor:
        return torch.tensor([values])

    def answer(self, rendered: dict[str, Any], *, mode: str, max_new_tokens: int) -> dict[str, Any]:
        del rendered, max_new_tokens
        prefills = mode in {"native", "split_native"}
        return {
            "response": mode,
            "tokens": [1],
            "terminated": True,
            "forward_trace": [
                {
                    **_receiver_trace(self.alias),
                    "prefix_tokens_forwarded": 3 if prefills else 0,
                    "used_native_prefix": prefills,
                    "generated_native_prefix": prefills,
                }
            ],
            "first_logits": torch.tensor([1.0]),
        }

    def continuation_nll(self, rendered: dict[str, Any], cache: Any = None) -> dict[str, Any]:
        del rendered
        return {
            "nll": 1.25 if cache is None else 1.26,
            "scored_tokens": 64,
            "forward_trace": [] if cache is None else [_receiver_trace(self.alias, 64)],
        }


def _receiver_trace(alias: str, tokens: int = 2) -> dict[str, Any]:
    return {
        "model_id": alias,
        "process_id": 10,
        "input_tokens": tokens,
        "prefix_tokens_forwarded": 0,
        "used_native_prefix": False,
        "generated_native_prefix": False,
    }


def _render_case(tokenizer: Any, case: dict[str, Any], counterfactual: bool = False) -> dict[str, Any]:
    del case
    return {
        "prefix_ids": [1, 2, 3],
        "suffix_ids": [4, 5],
        "empty_ids": [6],
        "geometry": {"alias": tokenizer.alias, "counterfactual": counterfactual},
    }


def _render_natural(tokenizer: Any, case: dict[str, Any]) -> dict[str, Any]:
    del case
    return {
        "prefix_ids": [1, 2, 3],
        "continuation_ids": list(range(65)),
        "target_ids": list(range(1, 65)),
        "geometry": {"alias": tokenizer.alias},
    }


@pytest.fixture
def fake_stack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    FakeRuntime.created.clear()
    state: dict[str, Any] = {
        "saved": [],
        "loaded": [],
        "transfers": [],
        "map_inputs": [],
        "transfer_options": [],
    }
    monkeypatch.setattr(mesh_evaluation, "ModelRuntime", FakeRuntime)
    monkeypatch.setattr(
        mesh_evaluation.AutoTokenizer,
        "from_pretrained",
        lambda path, **kwargs: SimpleNamespace(alias=Path(path).name),
    )
    monkeypatch.setattr(
        mesh_evaluation.AutoConfig,
        "from_pretrained",
        lambda path, **kwargs: SimpleNamespace(alias=Path(path).name),
    )
    monkeypatch.setattr(mesh_evaluation, "make_codec", lambda config, dtype, device: config)
    monkeypatch.setattr(
        mesh_evaluation,
        "load_adapter",
        lambda path, device, **identities: (
            SimpleNamespace(eval=lambda: SimpleNamespace(name=Path(path).name)),
            {"quality_certified": False},
        ),
    )
    monkeypatch.setattr(mesh_evaluation, "file_digest", lambda path: hashlib.sha256(str(path).encode()).hexdigest())
    monkeypatch.setattr(mesh_evaluation, "render_case", _render_case)
    monkeypatch.setattr(mesh_evaluation, "render_natural", _render_natural)

    def make_message(cache: Any, origin: str, geometries: dict[str, Any],
                     frozen: dict[str, Any], context: str) -> dict[str, Any]:
        del cache, frozen
        return {
            "prefix_tokens": 3,
            "layers": ((torch.ones(1, 1, 3, 2), torch.ones(1, 1, 3, 2)),),
            "metadata": {"current_alias": origin, "geometries": geometries, "context": context},
        }

    def transfer(message: dict[str, Any], target: str, adapter: Any, source_codec: Any,
                 target_codec: Any, adapter_hash: str, frozen: dict[str, Any],
                 **options: Any) -> dict[str, Any]:
        del adapter, source_codec, target_codec, adapter_hash, frozen
        assert options.get("research") is True
        state["transfer_options"].append(dict(options))
        state["transfers"].append(target)
        state["map_inputs"].append(
            {
                "target": target,
                "key_mean": float(message["layers"][0][0].mean()),
                "geometry": message["metadata"]["geometries"],
            }
        )
        return {
            **message,
            "layers": tuple((key + 1, value + 1) for key, value in message["layers"]),
            "metadata": {**message["metadata"], "current_alias": target},
        }

    def save(message: dict[str, Any], path: Path) -> Path:
        state["saved"].append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"wire")
        state["last_message"] = message
        return path

    def load(path: Path, frozen: dict[str, Any]) -> dict[str, Any]:
        del frozen
        state["loaded"].append(path)
        return state["last_message"]

    monkeypatch.setattr(mesh_evaluation, "make_message", make_message)
    monkeypatch.setattr(mesh_evaluation, "transfer_message", transfer)
    monkeypatch.setattr(mesh_evaluation, "save_message", save)
    monkeypatch.setattr(mesh_evaluation, "load_message", load)
    monkeypatch.setattr(mesh_evaluation, "cache_from_message", lambda message, codec, device: message)
    monkeypatch.setattr(
        mesh_evaluation,
        "cache_digest",
        lambda message: hashlib.sha256(
            b"".join(
                mesh_evaluation._tensor_bytes(tensor)
                for pair in message["layers"]
                for tensor in pair
            )
        ).hexdigest(),
    )
    monkeypatch.setattr(
        mesh_evaluation,
        "answer_from_cache",
        lambda runtime, cache, suffix, maximum: {
            "response": f"mapped-{cache['metadata']['context'][:6]}",
            "tokens": [5],
            "terminated": True,
            "first_logits": torch.tensor([1.0]),
            "forward_trace": [_receiver_trace(runtime.alias, len(suffix))],
        },
    )
    for name in ("s-m.pt", "m-t.pt"):
        (tmp_path / name).write_bytes(name.encode())
    return state


def evaluator(
    tmp_path: Path, *, alignment_backend: str = "reference"
) -> mesh_evaluation.RouteEvaluator:
    return mesh_evaluation.RouteEvaluator(
        manifest(),
        ["source", "middle", "target"],
        [tmp_path / "s-m.pt", tmp_path / "m-t.pt"],
        tmp_path / "output",
        device="cpu",
        dtype="float32",
        attention="eager",
        max_new_tokens=2,
        alignment_backend=alignment_backend,
    )


def test_two_hop_exact_route_loads_only_endpoint_lms_and_emits_acceptance_rows(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    route = evaluator(tmp_path)
    assert FakeRuntime.created == ["source", "target"]
    assert set(route.tokenizers) == set(ALIASES)
    assert route.codecs["middle"].alias == "middle"

    streamed: list[list[Mapping[str, Any]]] = []
    rows = route.evaluate_exact([exact_case()], row_sink=lambda batch: streamed.append(list(batch)))
    assert len(rows) == 10
    assert streamed == [rows]
    assert {(row["variant"], row["arm"]) for row in rows} == {
        ("original", arm)
        for arm in (
            "native",
            "split_native",
            "mapped",
            "zero_source",
            "no_context",
            "zero",
            "wrong_source",
        )
    } | {("counterfactual", arm) for arm in ("native", "split_native", "mapped")}
    mapped = next(row for row in rows if row["variant"] == "original" and row["arm"] == "mapped")
    assert [edge["target_model_id"] for edge in mapped["transfer_trace"]] == ["middle", "target"]
    assert all(edge["intermediate_lm_forwarded"] is False for edge in mapped["transfer_trace"])
    assert mapped["transfer_trace"][0]["target_cache_sha256"] == mapped["transfer_trace"][1]["source_cache_sha256"]
    assert all(
        edge["checkpoint_sha256"] == edge["adapter_sha256"]
        for edge in mapped["transfer_trace"]
    )
    assert all(
        edge["source_cache_intervention"] == "none"
        for edge in mapped["transfer_trace"]
    )
    assert mapped["target_context_prefilled"] is False
    assert mapped["alignment_backend"] == "reference"
    assert all(
        edge["alignment_backend"] == "reference" for edge in mapped["transfer_trace"]
    )
    assert mapped["quality_certified"] is False
    native = next(row for row in rows if row["variant"] == "original" and row["arm"] == "native")
    assert native["forward_trace"][0]["prefix_tokens_forwarded"] == 3
    wrong = next(row for row in rows if row["arm"] == "wrong_source")
    counter = next(row for row in rows if row["variant"] == "counterfactual" and row["arm"] == "mapped")
    for field in ("response", "terminated", "measurement_id", "forward_trace", "transfer_trace"):
        assert wrong[field] == counter[field]
    assert wrong["gold"] == "amber"
    zero_source = next(row for row in rows if row["arm"] == "zero_source")
    assert zero_source["source_model_id"] == "source"
    assert zero_source["forward_trace"] == [_receiver_trace("target", 2)]
    assert [
        edge["source_cache_intervention"]
        for edge in zero_source["transfer_trace"]
    ] == ["zero_content", "none"]
    assert zero_source["transfer_trace"][0]["target_cache_sha256"] == (
        zero_source["transfer_trace"][1]["source_cache_sha256"]
    )
    # The intervention reaches the first mapper. Its output then flows normally
    # into the second edge; target-native output is never zeroed after mapping.
    assert fake_stack["map_inputs"][0]["key_mean"] == 1.0
    assert fake_stack["map_inputs"][2]["key_mean"] == 0.0
    assert fake_stack["map_inputs"][3]["key_mean"] == 1.0
    assert fake_stack["map_inputs"][0]["geometry"] == fake_stack["map_inputs"][2]["geometry"]
    assert route.source.trace[-1]["model_id"] == "source"
    assert len(fake_stack["saved"]) == len(fake_stack["loaded"])
    assert len(fake_stack["saved"]) == 4
    assert not any(path.exists() for path in fake_stack["saved"])
    assert fake_stack["transfer_options"]
    assert all(options == {"research": True} for options in fake_stack["transfer_options"])


def test_sparse_backend_propagates_without_changing_zero_source_order(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    route = evaluator(tmp_path, alignment_backend="sparse")
    rows = route.evaluate_exact([exact_case()])

    assert all(row["alignment_backend"] == "sparse" for row in rows)
    assert fake_stack["transfer_options"]
    assert all(
        options == {"research": True, "alignment_backend": "sparse"}
        for options in fake_stack["transfer_options"]
    )
    zero_source = next(row for row in rows if row["arm"] == "zero_source")
    assert [edge["alignment_backend"] for edge in zero_source["transfer_trace"]] == [
        "sparse",
        "sparse",
    ]
    assert [
        edge["source_cache_intervention"] for edge in zero_source["transfer_trace"]
    ] == ["zero_content", "none"]
    assert fake_stack["map_inputs"][2]["key_mean"] == 0.0
    assert fake_stack["map_inputs"][3]["key_mean"] == 1.0


def test_evaluator_rejects_unknown_alignment_backend_before_model_load(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="unknown alignment backend"):
        evaluator(tmp_path, alignment_backend="dense")
    assert FakeRuntime.created == []


def test_natural_route_scores_native_and_mapped_cache(
    fake_stack: dict[str, Any], tmp_path: Path
) -> None:
    row = evaluator(tmp_path).evaluate_natural([natural_case()])[0]
    assert row["native_nll"] == 1.25
    assert row["mapped_nll"] == 1.26
    assert row["zero_source_nll"] == 1.26
    assert row["scored_tokens"] == 64
    assert row["target_ids_sha256"] == mesh_evaluation._json_digest([list(range(1, 65))])
    assert row["forward_trace"] == [_receiver_trace("target", 64)]
    assert row["zero_source_forward_trace"] == [_receiver_trace("target", 64)]
    assert len(row["transfer_trace"]) == 2
    assert [edge["source_cache_intervention"] for edge in row["transfer_trace"]] == [
        "none",
        "none",
    ]
    assert [
        edge["source_cache_intervention"]
        for edge in row["zero_source_transfer_trace"]
    ] == ["zero_content", "none"]
    assert fake_stack["map_inputs"][0]["key_mean"] == 1.0
    assert fake_stack["map_inputs"][2]["key_mean"] == 0.0
    assert fake_stack["map_inputs"][3]["key_mean"] == 1.0
    assert fake_stack["map_inputs"][0]["geometry"] == fake_stack["map_inputs"][2]["geometry"]
    assert row["quality_certified"] is False
    assert row["alignment_backend"] == "reference"


def test_roundtrip_reuses_source_runtime(fake_stack: dict[str, Any], tmp_path: Path) -> None:
    route = mesh_evaluation.RouteEvaluator(
        manifest(),
        ["source", "middle", "source"],
        [tmp_path / "s-m.pt", tmp_path / "m-t.pt"],
        tmp_path / "roundtrip",
        device="cpu",
        dtype="float32",
        attention="eager",
    )
    assert FakeRuntime.created == ["source"]
    assert route.source is route.target


def test_evaluator_verifies_non_lm_snapshots_before_auxiliary_loads(
    fake_stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frozen = manifest()
    frozen["require_model_integrity"] = True
    for spec in frozen["models"].values():
        spec["artifact_manifest"] = {"manifest_sha256": "b" * 64}
    verified: list[str] = []
    monkeypatch.setattr(
        mesh_evaluation,
        "verify_model_spec",
        lambda spec: verified.append(spec["identity"]) or dict(spec),
    )
    mesh_evaluation.RouteEvaluator(
        frozen,
        ["source", "target"],
        [tmp_path / "s-m.pt"],
        tmp_path / "integrity",
        device="cpu",
        dtype="float32",
        attention="eager",
    )
    assert set(verified) == {
        frozen["models"][alias]["identity"] for alias in ("middle", "other")
    }

    missing = manifest()
    missing["require_model_integrity"] = True
    with pytest.raises(ValueError, match="non-LM model .* frozen artifact_manifest"):
        mesh_evaluation.RouteEvaluator(
            missing,
            ["source", "target"],
            [tmp_path / "s-m.pt"],
            tmp_path / "missing-integrity",
            device="cpu",
            dtype="float32",
            attention="eager",
        )


def test_rejects_suffix_or_prefix_length_counterfactual_leaks(
    fake_stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def leaking(tokenizer: Any, case: dict[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        value = _render_case(tokenizer, case, counterfactual)
        if counterfactual:
            value["suffix_ids"] = [9]
        return value

    monkeypatch.setattr(mesh_evaluation, "render_case", leaking)
    with pytest.raises(ValueError, match="suffix IDs differ"):
        evaluator(tmp_path).evaluate_exact([exact_case()])


def test_transport_proof_uses_safe_subprocess_argument_list(
    fake_stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    route = evaluator(tmp_path)
    output = tmp_path / "proof"
    output.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest()))
    monkeypatch.setattr(mesh_evaluation, "_unload_for_receiver", lambda value: None)

    def run(command: list[str], **kwargs: Any) -> None:
        assert isinstance(command, list)
        assert kwargs == {"check": True, "capture_output": True, "text": True}
        receiver = output / "transport-proof-receiver"
        receiver.mkdir()
        logits = torch.tensor([1.0])
        (receiver / "result.json").write_text(
            json.dumps(
                {
                    "first_logits_sha256": hashlib.sha256(mesh_evaluation._tensor_bytes(logits)).hexdigest(),
                    "token_ids": [5],
                    "terminated": True,
                    "process_id": 999999,
                    "loaded_cache_sha256": mesh_evaluation.cache_digest(fake_stack["last_message"]),
                }
            )
        )

    monkeypatch.setattr(mesh_evaluation.subprocess, "run", run)
    proof = mesh_evaluation.transport_proof(
        route,
        exact_case("excluded"),
        manifest_path,
        output,
        device="cpu",
        dtype="float32",
        attention="eager",
        memory_fraction=0.5,
    )
    assert proof["transport_verified"] is True
    assert proof["excluded_case_id"] == "excluded"
    assert proof["producer_process_id"] != proof["receiver_process_id"]
    assert proof["in_memory_cache_sha256"] == proof["loaded_cache_sha256"]
    assert proof["edge_checkpoint_sha256s"] == route.adapter_hashes
    assert proof["final_cache_sha256"] == proof["in_memory_cache_sha256"]
    assert proof["alignment_backend"] == "reference"


def test_cli_streams_rows_and_writes_hashed_completion_sentinel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path = tmp_path / "manifest.json"
    cases_path = tmp_path / "cases.json"
    checkpoint = tmp_path / "edge.pt"
    manifest_path.write_text(json.dumps(manifest()))
    cases_path.write_text(json.dumps([exact_case()]))
    checkpoint.write_bytes(b"checkpoint")

    class StubEvaluator:
        route_id = "direct:source->target"

        def evaluate_exact(
            self, cases: list[dict[str, Any]], row_sink: Any = None, *, retain_rows: bool = True
        ) -> list[dict[str, Any]]:
            assert cases[0]["id"] == "case-1"
            assert retain_rows is False
            rows = [{"case_id": "case-1", "quality_certified": False}]
            row_sink(rows)
            return rows

    monkeypatch.setattr(mesh_evaluation, "initialize_runtime", lambda *args: None)
    monkeypatch.setattr(mesh_evaluation, "RouteEvaluator", lambda *args, **kwargs: StubEvaluator())
    output = tmp_path / "cli-output"
    monkeypatch.setattr(
        mesh_evaluation.sys,
        "argv",
        [
            "mesh_evaluation",
            "--manifest", str(manifest_path),
            "--path", "source", "target",
            "--checkpoint", str(checkpoint),
            "--cases", str(cases_path),
            "--kind", "exact",
            "--output", str(output),
            "--device", "cpu",
            "--dtype", "float32",
        ],
    )
    mesh_evaluation.main()
    assert (output / "DONE.json").is_file()
    assert not (output / "FAILED.json").exists()
    assert len((output / "exact-rows.jsonl").read_text().splitlines()) == 1
    config = json.loads((output / "config.json").read_text())
    assert config["manifest_sha256"] == mesh_evaluation.file_digest(manifest_path)
    assert config["cases_sha256"] == mesh_evaluation.file_digest(cases_path)
    assert config["checkpoint_sha256"] == [mesh_evaluation.file_digest(checkpoint)]
    assert config["arguments"]["alignment_backend"] == "reference"
    assert json.loads((output / "summary.json").read_text())["alignment_backend"] == "reference"
    assert json.loads((output / "DONE.json").read_text())["alignment_backend"] == "reference"


def test_cli_failure_never_writes_done(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest_path = tmp_path / "manifest.json"
    cases_path = tmp_path / "cases.json"
    checkpoint = tmp_path / "edge.pt"
    manifest_path.write_text(json.dumps(manifest()))
    cases_path.write_text(json.dumps([exact_case()]))
    checkpoint.write_bytes(b"checkpoint")

    class FailingEvaluator:
        route_id = "direct:source->target"

        def evaluate_exact(
            self, cases: list[dict[str, Any]], row_sink: Any = None, *, retain_rows: bool = True
        ) -> list[dict[str, Any]]:
            del cases, row_sink, retain_rows
            raise RuntimeError("intentional")

    monkeypatch.setattr(mesh_evaluation, "initialize_runtime", lambda *args: None)
    monkeypatch.setattr(mesh_evaluation, "RouteEvaluator", lambda *args, **kwargs: FailingEvaluator())
    output = tmp_path / "failed-output"
    monkeypatch.setattr(
        mesh_evaluation.sys,
        "argv",
        [
            "mesh_evaluation",
            "--manifest", str(manifest_path),
            "--path", "source", "target",
            "--checkpoint", str(checkpoint),
            "--cases", str(cases_path),
            "--kind", "exact",
            "--output", str(output),
            "--device", "cpu",
            "--dtype", "float32",
        ],
    )
    with pytest.raises(RuntimeError, match="intentional"):
        mesh_evaluation.main()
    assert (output / "FAILED.json").is_file()
    assert not (output / "DONE.json").exists()
