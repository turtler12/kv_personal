"""Behaviorally train a frozen Qwen3-8B -> Qwen3-32B cache translator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

_DEMO = Path(__file__).resolve().parent
_ROOT = _DEMO.parents[1]
for _path in (_DEMO, _ROOT / "research"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from dataset import load_training_splits  # noqa: E402
from engine import _canonical_context_ids, _decode_suffix_ids  # noqa: E402

SOURCE_ID = "Qwen/Qwen3-8B"
SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_ID = "Qwen/Qwen3-32B"
TARGET_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
PROMPT_FORMAT = "engine._canonical_context_ids + engine._decode_suffix_ids(thinking=True, close_thinking=True)"


def _runtime_imports() -> tuple[Any, Any, Any, Any, Any]:
    """Delay Transformers-dependent imports so ``--help`` works everywhere."""
    from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator
    from router.research.real_kv_transfer.cross_family_training import (
        pack_teacher_forcing,
    )
    from router.research.real_kv_transfer.cross_family_multigpu import (
        _capture_content_to_device,
        _model_input_device,
        build_cache_from_content,
    )

    return (
        CacheTranslator,
        pack_teacher_forcing,
        _capture_content_to_device,
        _model_input_device,
        build_cache_from_content,
    )


def _model_input(model: Any) -> torch.device:
    return _runtime_imports()[3](model)


def _module_device(module: torch.nn.Module) -> torch.device:
    tensor = next(iter(module.parameters()), None)
    if tensor is None:
        tensor = next(iter(module.buffers()))
    return tensor.device


def _build_cache(
    content: torch.Tensor, target: Any, batch_size: int = 1, *, folded: bool = False
) -> Any:
    if folded:
        from router.research.real_kv_transfer.cross_family_optimized import (
            build_cache_batched,
        )

        return build_cache_batched(
            content, target, batch_size=batch_size, layer_chunk_size=8
        )
    return _runtime_imports()[4](content, target, batch_size=batch_size)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_width(config: Any) -> int:
    head_dim = int(
        getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    )
    return 2 * int(config.num_key_value_heads) * head_dim


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate_snapshot(path: str, revision: str, name: str) -> None:
    if revision not in Path(path).expanduser().resolve().parts:
        raise ValueError(f"{name} path is not the pinned {revision} snapshot")


def _suffix(tokenizer: Any, query: str) -> str:
    ids, _ = _decode_suffix_ids(tokenizer, query, thinking=True, close_thinking=True)
    return tokenizer.decode(ids, skip_special_tokens=False)


def _context_ids(tokenizer: Any, context: str, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [_canonical_context_ids(tokenizer, context)], dtype=torch.long, device=device
    )


def _target_device_map(
    layer_count: int, devices: Sequence[str], split_layer: int
) -> dict[str, str]:
    if len(devices) != 2 or not 0 < split_layer < layer_count:
        raise ValueError("target requires two devices and an interior split layer")
    first, second = devices
    result = {"model.embed_tokens": first, "model.rotary_emb": first}
    result.update(
        {
            f"model.layers.{index}": first if index < split_layer else second
            for index in range(layer_count)
        }
    )
    result.update({"model.norm": second, "lm_head": second})
    return result


def _validate_models(source: Any, target: Any, production: bool) -> None:
    for name, model in (("source", source), ("target", target)):
        if getattr(model.config, "model_type", None) != "qwen3":
            raise ValueError(f"{name} must be a Qwen3 causal language model")
    if production:
        geometry = (
            int(source.config.num_hidden_layers),
            _content_width(source.config),
            int(target.config.num_hidden_layers),
            _content_width(target.config),
        )
        if geometry != (36, 2048, 64, 2048):
            raise ValueError(f"unexpected Qwen3-8B -> Qwen3-32B geometry: {geometry}")


def _capture_document(
    source: Any,
    target: Any,
    source_tok: Any,
    target_tok: Any,
    document: Mapping[str, Any],
    mapper_device: torch.device,
    token_limit: int = 0,
) -> dict[str, Any]:
    _, _, capture_content, _, _ = _runtime_imports()
    source_ids = _context_ids(
        source_tok, str(document["context"]), _model_input(source)
    )
    target_ids = _context_ids(
        target_tok, str(document["context"]), _model_input(target)
    )
    if (
        source_ids.shape[-1] != target_ids.shape[-1]
        or source_ids[0].cpu().tolist() != target_ids[0].cpu().tolist()
    ):
        raise ValueError("source and target canonical context tokenizations differ")
    original_tokens = int(source_ids.shape[-1])
    if token_limit:
        if original_tokens > token_limit and document.get("questions"):
            raise ValueError(
                "refusing to truncate a supervised training/dev context because its answer facts may be removed"
            )
        source_ids = source_ids[:, :token_limit]
        target_ids = target_ids[:, :token_limit]
    with torch.no_grad():
        source_out = source(input_ids=source_ids, use_cache=True, logits_to_keep=1)
        target_out = target(input_ids=target_ids, use_cache=True, logits_to_keep=1)
        source_content = capture_content(
            source_out.past_key_values, source, mapper_device
        )
        target_content = capture_content(
            target_out.past_key_values, target, mapper_device
        )
    return {
        "id": str(document["id"]),
        "source": source_content.cpu().to(torch.bfloat16),
        "target": target_content.cpu().to(torch.bfloat16),
        "questions": list(document["questions"]),
        "tokens": int(target_ids.shape[-1]),
        "original_tokens": original_tokens,
    }


def load_calibration_records(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError("calibration JSON must be a plain list")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("context"), str)
        ):
            raise ValueError(
                f"calibration record {index} requires string id and context"
            )
        if not item["id"] or not item["context"] or item["id"] in seen:
            raise ValueError(
                "calibration ids/contexts must be non-empty and ids unique"
            )
        seen.add(item["id"])
        records.append({"id": item["id"], "context": item["context"], "questions": []})
    return records


def _stratified_dev(
    documents: Sequence[Mapping[str, Any]], count: int, seed: int
) -> list[Mapping[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for document in documents:
        category = str(document["questions"][-1].get("category", "other"))
        groups.setdefault(category, []).append(document)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected: list[Mapping[str, Any]] = []
    names = sorted(groups)
    while len(selected) < min(count, len(documents)):
        progressed = False
        for name in names:
            if groups[name] and len(selected) < count:
                selected.append(groups[name].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _capture_bytes(token_counts: Sequence[int], source: Any, target: Any) -> int:
    per_token = (
        int(source.config.num_hidden_layers) * _content_width(source.config)
        + int(target.config.num_hidden_layers) * _content_width(target.config)
    ) * 2
    return sum(token_counts) * per_token


def _pack_questions(
    tokenizer: Any,
    questions: Sequence[Mapping[str, Any]],
    device: torch.device,
    eos_id: int,
) -> dict[str, torch.Tensor]:
    cases = [
        {"suffix": _suffix(tokenizer, str(q["query"])), "answer": str(q["answer"])}
        for q in questions
    ]
    return _runtime_imports()[1](tokenizer, cases, device, eos_id)


def _forward_with_content(
    target: Any,
    content: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    folded: bool = False,
) -> torch.Tensor:
    count = int(batch["input_ids"].shape[0])
    prefix = int(content.shape[1])
    cache = _build_cache(content, target, count, folded=folded)
    input_device = _model_input(target)
    input_ids = batch["input_ids"].to(input_device)
    suffix_mask = batch["attention_mask"].to(input_device)
    mask = torch.cat(
        (
            torch.ones(count, prefix, dtype=suffix_mask.dtype, device=input_device),
            suffix_mask,
        ),
        1,
    )
    return target(
        input_ids=input_ids,
        attention_mask=mask,
        past_key_values=cache,
        use_cache=False,
        logits_to_keep=int(input_ids.shape[1]),
    ).logits.float()


def behavioral_step(
    mapper: Any,
    target: Any,
    tokenizer: Any,
    capture: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    mse_weight: float = 0.02,
    kl_weight: float = 0.5,
    auxiliary_capture: Mapping[str, Any] | None = None,
    auxiliary_mse_weight: float = 0.0,
) -> dict[str, float]:
    """Run one update, preserving frozen source/target parameters."""
    device = next(mapper.parameters()).device
    source = capture["source"].to(device, dtype=torch.float32)
    native = capture["target"].to(device, dtype=torch.float32)
    packed = _pack_questions(
        tokenizer,
        capture["questions"],
        _model_input(target),
        int(target.config.eos_token_id),
    )
    prediction = mapper(source)
    mapped_logits = _forward_with_content(target, prediction, packed)
    with torch.no_grad():
        native_logits = _forward_with_content(target, native, packed)
    labels = packed["labels"].to(mapped_logits.device)
    supervised = labels.ne(-100)
    ce = F.cross_entropy(mapped_logits[supervised], labels[supervised]).to(device)
    kl = F.kl_div(
        F.log_softmax(mapped_logits[supervised], -1),
        F.softmax(native_logits.to(mapped_logits.device)[supervised], -1),
        reduction="batchmean",
    ).to(device)
    mse = ((prediction - native) / mapper.y_scale.clamp_min(1e-4)).square().mean()
    auxiliary_mse = torch.zeros((), device=device)
    if auxiliary_capture is not None and auxiliary_mse_weight:
        auxiliary_source = auxiliary_capture["source"].to(device, dtype=torch.float32)
        auxiliary_native = auxiliary_capture["target"].to(device, dtype=torch.float32)
        auxiliary_prediction = mapper(auxiliary_source)
        auxiliary_mse = (
            ((auxiliary_prediction - auxiliary_native) / mapper.y_scale.clamp_min(1e-4))
            .square()
            .mean()
        )
    loss = ce + kl_weight * kl + mse_weight * mse + auxiliary_mse_weight * auxiliary_mse
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite behavioral loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "ce": float(ce.detach()),
        "teacher_kl": float(kl.detach()),
        "norm_mse": float(mse.detach()),
        "auxiliary_norm_mse": float(auxiliary_mse.detach()),
    }


@torch.no_grad()
def fit_ridge_fp64(
    mapper: Any,
    captures: Sequence[Mapping[str, torch.Tensor]],
    regularization: float,
    device: torch.device,
) -> None:
    """Initialize every target layer with true FP64 statistics and solve."""
    if regularization <= 0 or not captures:
        raise ValueError("ridge requires captures and positive regularization")
    for layer in range(int(mapper.weight.shape[0])):
        source_layer = int(mapper.selected[layer])
        x = torch.cat(
            [
                torch.cat((capture["source"][source_layer], capture["source"][0]), -1)
                for capture in captures
            ]
        ).to(device=device, dtype=torch.float64)
        y = torch.cat([capture["target"][layer] for capture in captures]).to(
            device=device, dtype=torch.float64
        )
        x_mean = x.mean(0, keepdim=True)
        y_mean = y.mean(0, keepdim=True)
        x_scale = x.std(0, keepdim=True).clamp_min(0.01)
        y_scale = y.std(0, keepdim=True).clamp_min(0.01)
        x = (x - x_mean) / x_scale
        y = (y - y_mean) / y_scale
        covariance = x.T @ x
        covariance.diagonal().add_(regularization * x.shape[0])
        coefficient = torch.linalg.solve(covariance, x.T @ y)
        mapper.weight[layer].copy_(coefficient.float())
        mapper.x_mean[layer].copy_(x_mean.float())
        mapper.x_scale[layer].copy_(x_scale.float())
        mapper.y_mean[layer].copy_(y_mean.float())
        mapper.y_scale[layer].copy_(y_scale.float())
        print(
            json.dumps(
                {
                    "event": "ridge",
                    "layer": layer + 1,
                    "layers": int(mapper.weight.shape[0]),
                    "rows": int(x.shape[0]),
                    "dtype": "float64",
                }
            ),
            flush=True,
        )


def _generate_one(
    mapper: Any | None,
    target: Any,
    tokenizer: Any,
    capture: Mapping[str, Any],
    question: Mapping[str, Any],
    max_new_tokens: int,
) -> tuple[str, bool]:
    with torch.no_grad():
        if mapper is None:
            content = capture["target"].to(_model_input(target), dtype=torch.float32)
            folded = False
        else:
            device = _module_device(mapper)
            content = mapper(capture["source"].to(device, dtype=torch.float32))
            folded = not any(True for _ in mapper.parameters())
        suffix, _ = _decode_suffix_ids(
            tokenizer, str(question["query"]), thinking=True, close_thinking=True
        )
        input_device = _model_input(target)
        result = target(
            input_ids=torch.tensor([suffix], device=input_device),
            past_key_values=_build_cache(content, target, folded=folded),
            use_cache=True,
            logits_to_keep=1,
        )
        generated: list[int] = []
        eos_value = target.generation_config.eos_token_id
        if eos_value is None:
            eos_value = target.config.eos_token_id
        eos = (
            {int(eos_value)}
            if isinstance(eos_value, int)
            else {int(x) for x in (eos_value or [])}
        )
        terminated = False
        for _ in range(max_new_tokens):
            token = int(result.logits[:, -1].argmax(-1).item())
            if token in eos:
                terminated = True
                break
            generated.append(token)
            result = target(
                input_ids=torch.tensor([[token]], device=input_device),
                past_key_values=result.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    return tokenizer.decode(generated, skip_special_tokens=True).strip(), terminated


def evaluate_dev(
    mapper: Any | None,
    target: Any,
    tokenizer: Any,
    captures: Sequence[Mapping[str, Any]],
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    if mapper is not None:
        mapper.eval()
    correct = total = tokens = 0
    nll = 0.0
    rows = []
    for capture in captures:
        packed = _pack_questions(
            tokenizer,
            capture["questions"],
            _model_input(target),
            int(target.config.eos_token_id),
        )
        with torch.no_grad():
            if mapper is None:
                folded = False
                content = capture["target"].to(
                    _model_input(target), dtype=torch.float32
                )
            else:
                folded = not any(True for _ in mapper.parameters())
                content = mapper(
                    capture["source"].to(_module_device(mapper), dtype=torch.float32)
                )
            logits = _forward_with_content(target, content, packed, folded=folded)
            labels = packed["labels"].to(logits.device)
            mask = labels.ne(-100)
            nll += float(F.cross_entropy(logits[mask], labels[mask], reduction="sum"))
            tokens += int(mask.sum())
        for question in capture["questions"]:
            answer, ended = _generate_one(
                mapper, target, tokenizer, capture, question, max_new_tokens
            )
            passed = ended and answer == str(question["answer"])
            correct += int(passed)
            total += 1
            rows.append(
                {
                    "document_id": capture["id"],
                    "category": question.get("category"),
                    "answer": answer,
                    "gold": question["answer"],
                    "eos": ended,
                    "correct": passed,
                }
            )
    if mapper is not None:
        mapper.train()
    return {
        "accuracy": correct / max(1, total),
        "nll": nll / max(1, tokens),
        "correct": correct,
        "questions": total,
        "documents": len(captures),
        "rows": rows,
    }


def _is_better(
    candidate: Mapping[str, Any], incumbent: Mapping[str, Any] | None
) -> bool:
    return incumbent is None or (
        float(candidate["accuracy"]),
        -float(candidate["nll"]),
    ) > (float(incumbent["accuracy"]), -float(incumbent["nll"]))


def save_checkpoint(path: str | Path, mapper: Any, metadata: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(
        {
            "metadata": dict(metadata),
            "state_dict": {k: v.detach().cpu() for k, v in mapper.state_dict().items()},
        },
        temporary,
    )
    os.replace(temporary, path)


def load_initial_checkpoint(
    path: str | Path, mapper: Any, args: argparse.Namespace
) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("metadata"), dict)
        or not isinstance(payload.get("state_dict"), dict)
    ):
        raise ValueError("initial checkpoint requires metadata and state_dict")
    metadata = payload["metadata"]
    expected = {
        "schema": "onetriangle.qwen-cache-translator.v1",
        "source_model_id": SOURCE_ID,
        "source_revision": args.source_revision,
        "target_model_id": TARGET_ID,
        "target_revision": args.target_revision,
        "source_layers": int(args.source_layers),
        "source_width": int(mapper.weight.shape[1] // 2),
        "target_layers": int(mapper.weight.shape[0]),
        "target_width": int(mapper.weight.shape[2]),
        "rank": int(mapper.down.shape[2]),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"initial checkpoint metadata mismatch: {mismatches}")
    mapper.load_state_dict(payload["state_dict"], strict=True)
    step = metadata.get("step", 0)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("initial checkpoint step must be a non-negative integer")
    return step


def _metadata(
    args: argparse.Namespace,
    mapper: Any,
    splits: Mapping[str, Any],
    step: int,
    dev: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return dict(
        schema="onetriangle.qwen-cache-translator.v1",
        source_model_id=SOURCE_ID,
        source_revision=args.source_revision,
        target_model_id=TARGET_ID,
        target_revision=args.target_revision,
        source_layers=int(args.source_layers),
        source_width=int(mapper.weight.shape[1] // 2),
        target_layers=int(mapper.weight.shape[0]),
        target_width=int(mapper.weight.shape[2]),
        rank=int(mapper.down.shape[2]),
        prompt_format=PROMPT_FORMAT,
        dataset={
            "train_sha256": _digest(splits["train"]),
            "dev_sha256": _digest(splits["dev"]),
            "test_accessed": False,
        },
        objective={
            "answer_eos_ce": 1.0,
            "teacher_kl": args.kl_weight,
            "normalized_cache_mse": args.mse_weight,
            "learning_rate": args.lr,
            "ridge_documents": args.ridge_documents,
            "ridge_tokens_per_document": args.ridge_tokens,
            "ridge_total_documents": args.effective_ridge_documents,
            "calibration_mse_weight": args.calibration_mse_weight,
        },
        training_dtype="float32",
        inference_dtype="bfloat16",
        geometry={
            "source_content_width": int(mapper.weight.shape[1] // 2),
            "mapper_feature_width": int(mapper.weight.shape[1]),
            "target_content_width": int(mapper.weight.shape[2]),
            "target_device_split_layer": args.target_split_layer,
        },
        normalize_keys=False,
        data={
            "training_documents": args.effective_train_documents,
            "effective_train_sha256": args.effective_train_sha256,
            "calibration_documents": args.effective_calibration_documents,
            "calibration_sha256": args.calibration_sha256,
            "calibration_file_sha256": args.calibration_file_sha256,
            "calibration_provenance_sha256": args.calibration_provenance_sha256,
            "calibration_token_limit": args.calibration_token_limit,
            "estimated_capture_bytes": args.estimated_capture_bytes,
            "initial_checkpoint": args.initial_checkpoint,
        },
        native_dev_metrics=args.native_dev_metrics,
        step=step,
        dev_metrics=None
        if dev is None
        else {
            k: dev[k] for k in ("accuracy", "nll", "correct", "questions", "documents")
        },
    )


def train_behavioral(
    args: argparse.Namespace, splits: Mapping[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    CacheTranslator = _runtime_imports()[0]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    production = args.source_device.startswith("cuda")
    if production and torch.cuda.device_count() < 3:
        raise RuntimeError("training requires cuda:0, cuda:1, and cuda:2")
    if production:
        if (args.source_device, args.target_devices, args.target_split_layer) != (
            "cuda:0",
            "cuda:1,cuda:2",
            32,
        ):
            raise ValueError(
                "production layout is fixed at source cuda:0 and target 32 layers each on cuda:1/cuda:2"
            )
        _validate_snapshot(args.source, args.source_revision, "source")
        _validate_snapshot(args.target, args.target_revision, "target")
    source_tok = AutoTokenizer.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False
    )
    target_tok = AutoTokenizer.from_pretrained(
        args.target, local_files_only=True, trust_remote_code=False
    )
    dtype = torch.bfloat16 if production else torch.float32
    source_kwargs = {
        "torch_dtype": dtype,
        "local_files_only": True,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
    }
    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        **source_kwargs,
        **(
            {"device_map": {"": args.source_device}, "low_cpu_mem_usage": True}
            if production
            else {}
        ),
    )
    if not production:
        source.to(args.source_device)
    config = AutoConfig.from_pretrained(
        args.target, local_files_only=True, trust_remote_code=False
    )
    if production:
        device_map = _target_device_map(
            int(config.num_hidden_layers),
            tuple(args.target_devices.split(",")),
            args.target_split_layer,
        )
        target = AutoModelForCausalLM.from_pretrained(
            args.target,
            torch_dtype=dtype,
            device_map=device_map,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
        )
    else:
        target = AutoModelForCausalLM.from_pretrained(
            args.target,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
        ).to(args.source_device)
    source.eval().requires_grad_(False)
    target.eval().requires_grad_(False)
    _validate_models(source, target, production and not args.allow_nonstandard_models)
    device = torch.device(args.source_device)
    train_docs = list(splits["train"])
    random.Random(args.seed).shuffle(train_docs)
    if args.train_documents:
        train_docs = train_docs[: args.train_documents]
    calibration_docs = load_calibration_records(args.calibration_json)
    random.Random(args.seed + 2).shuffle(calibration_docs)
    calibration_docs = calibration_docs[: args.calibration_documents]
    if len(train_docs) + len(calibration_docs) > 512:
        raise ValueError(
            "selected training plus calibration documents exceed the 512-document memory guard; lower --train-documents or --calibration-documents"
        )
    dev_docs = _stratified_dev(
        splits["dev"], min(args.dev_documents, 16), args.seed + 1
    )
    token_counts = []
    for document in [*train_docs, *dev_docs]:
        count = len(_canonical_context_ids(source_tok, str(document["context"])))
        token_counts.append(count)
    for document in calibration_docs:
        count = len(_canonical_context_ids(source_tok, str(document["context"])))
        token_counts.append(min(count, args.calibration_token_limit))
    args.estimated_capture_bytes = _capture_bytes(token_counts, source, target)
    limit_bytes = int(args.max_capture_gib * 1024**3)
    if args.estimated_capture_bytes > limit_bytes:
        estimate = args.estimated_capture_bytes / 1024**3
        raise MemoryError(
            f"estimated CPU BF16 captures require {estimate:.1f} GiB, above --max-capture-gib={args.max_capture_gib}; lower document counts/token limit or explicitly raise the guard"
        )
    args.effective_train_documents = len(train_docs)
    args.effective_train_sha256 = _digest(train_docs)
    args.effective_calibration_documents = len(calibration_docs)
    args.calibration_sha256 = _digest(calibration_docs) if calibration_docs else None
    args.calibration_file_sha256 = (
        _file_digest(args.calibration_json) if args.calibration_json else None
    )
    provenance = (
        Path(args.calibration_json).with_suffix(".provenance.json")
        if args.calibration_json
        else None
    )
    args.calibration_provenance_sha256 = (
        _file_digest(provenance)
        if provenance is not None and provenance.exists()
        else None
    )
    dev_captures = [
        _capture_document(source, target, source_tok, target_tok, doc, device)
        for doc in dev_docs
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    native = evaluate_dev(None, target, target_tok, dev_captures, args.max_new_tokens)
    args.native_dev_metrics = {
        key: native[key]
        for key in ("accuracy", "nll", "correct", "questions", "documents")
    }
    (output / "native-dev.json").write_text(
        json.dumps(native, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"event": "native_dev", **args.native_dev_metrics}), flush=True)
    captures = []
    for index, document in enumerate(train_docs):
        captures.append(
            _capture_document(
                source,
                target,
                source_tok,
                target_tok,
                document,
                device,
            )
        )
        print(
            json.dumps(
                {
                    "event": "capture",
                    "done": index + 1,
                    "total": len(train_docs),
                    "tokens": captures[-1]["tokens"],
                }
            ),
            flush=True,
        )
    calibration_captures = []
    for index, document in enumerate(calibration_docs):
        calibration_captures.append(
            _capture_document(
                source,
                target,
                source_tok,
                target_tok,
                document,
                device,
                args.calibration_token_limit,
            )
        )
        print(
            json.dumps(
                {
                    "event": "capture_calibration",
                    "done": index + 1,
                    "total": len(calibration_docs),
                    "tokens": calibration_captures[-1]["tokens"],
                    "original_tokens": calibration_captures[-1]["original_tokens"],
                }
            ),
            flush=True,
        )
    first = captures[0]
    mapper = CacheTranslator(
        first["source"].shape[0],
        first["source"].shape[-1],
        first["target"].shape[0],
        first["target"].shape[-1],
        args.rank,
    ).to(device)
    args.source_layers = int(first["source"].shape[0])
    if len(captures) < args.ridge_documents and not args.initial_checkpoint:
        raise ValueError(
            f"ridge initialization requires {args.ridge_documents} training documents"
        )
    base_step = 0
    if args.initial_checkpoint:
        base_step = load_initial_checkpoint(args.initial_checkpoint, mapper, args)
        args.effective_ridge_documents = 0
    else:
        ridge_pool = [*calibration_captures, *captures[: args.ridge_documents]]
        args.effective_ridge_documents = len(ridge_pool)
        ridge = [
            {
                "source": item["source"][:, : args.ridge_tokens],
                "target": item["target"][:, : args.ridge_tokens],
            }
            for item in ridge_pool
        ]
        fit_ridge_fp64(mapper, ridge, args.ridge, device)
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=1e-5)
    from router.research.real_kv_transfer.cross_family_optimized import fold_mapper

    serving_mapper = fold_mapper(mapper, torch.bfloat16, layer_chunk_size=8)
    initial = evaluate_dev(
        serving_mapper, target, target_tok, dev_captures, args.max_new_tokens
    )
    initial.update(step=base_step, mapper_precision="folded_bfloat16_chunk8")
    print(
        json.dumps(
            {"event": "dev", **{k: v for k, v in initial.items() if k != "rows"}}
        ),
        flush=True,
    )
    save_checkpoint(
        output / f"step{base_step:05d}.pt",
        mapper,
        _metadata(args, mapper, splits, base_step, initial),
    )
    save_checkpoint(
        output / "best.pt",
        mapper,
        _metadata(args, mapper, splits, base_step, initial),
    )
    best = dict(initial)
    evaluations = [initial]
    (output / "dev-evaluations.json").write_text(
        json.dumps(evaluations, indent=2, sort_keys=True) + "\n"
    )
    del serving_mapper
    for local_step in range(1, args.steps + 1):
        step = base_step + local_step
        _sync(device)
        started = time.perf_counter()
        metrics = behavioral_step(
            mapper,
            target,
            target_tok,
            captures[(local_step - 1) % len(captures)],
            optimizer,
            mse_weight=args.mse_weight,
            kl_weight=args.kl_weight,
            auxiliary_capture=(
                calibration_captures[(local_step - 1) % len(calibration_captures)]
                if calibration_captures
                else None
            ),
            auxiliary_mse_weight=args.calibration_mse_weight,
        )
        _sync(device)
        metrics["step_ms"] = (time.perf_counter() - started) * 1000
        print(json.dumps({"event": "train", "step": step, **metrics}), flush=True)
        if local_step % args.eval_every == 0 or local_step == args.steps:
            serving_mapper = fold_mapper(mapper, torch.bfloat16, layer_chunk_size=8)
            dev = evaluate_dev(
                serving_mapper, target, target_tok, dev_captures, args.max_new_tokens
            )
            dev["step"] = step
            dev["mapper_precision"] = "folded_bfloat16_chunk8"
            evaluations.append(dev)
            print(
                json.dumps(
                    {"event": "dev", **{k: v for k, v in dev.items() if k != "rows"}}
                ),
                flush=True,
            )
            if _is_better(dev, best):
                best = dict(dev)
                save_checkpoint(
                    output / "best.pt",
                    mapper,
                    _metadata(args, mapper, splits, step, dev),
                )
            (output / "dev-evaluations.json").write_text(
                json.dumps(evaluations, indent=2, sort_keys=True) + "\n"
            )
            del serving_mapper
    return {
        "status": "complete",
        "steps": args.steps,
        "final_step": base_step + args.steps,
        "best_step": int(best["step"]),
        "best_dev_accuracy": best["accuracy"],
        "best_dev_nll": best["nll"],
        "checkpoint": str(output / "best.pt"),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-revision", default=TARGET_REVISION)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--ridge-documents", type=int, default=64)
    parser.add_argument("--ridge-tokens", type=int, default=256)
    parser.add_argument("--mse-weight", type=float, default=0.02)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--calibration-json")
    parser.add_argument("--calibration-documents", type=int, default=128)
    parser.add_argument("--calibration-mse-weight", type=float, default=0.0)
    parser.add_argument(
        "--calibration-token-limit",
        "--capture-token-limit",
        dest="calibration_token_limit",
        type=int,
        default=512,
        help="maximum tokens for unsupervised calibration records only; supervised train/dev contexts are never truncated",
    )
    parser.add_argument("--train-documents", type=int, default=0)
    parser.add_argument("--max-capture-gib", type=float, default=64.0)
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--dev-documents", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-devices", default="cuda:1,cuda:2")
    parser.add_argument("--target-split-layer", type=int, default=32)
    parser.add_argument(
        "--allow-nonstandard-models", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if (
        args.steps <= 0
        or args.eval_every <= 0
        or not 1 <= args.dev_documents <= 16
        or not 0 <= args.train_documents <= 512
        or not 0 <= args.calibration_documents <= 512
        or args.calibration_token_limit <= 0
        or args.max_capture_gib <= 0
        or args.calibration_mse_weight < 0
    ):
        raise ValueError(
            "invalid positive limits: dev-documents must be [1,16], train/calibration documents [0,512], and weights non-negative"
        )
    if args.calibration_mse_weight and not args.calibration_json:
        raise ValueError("--calibration-mse-weight requires --calibration-json")
    print(
        json.dumps(
            train_behavioral(args, load_training_splits(args.dataset)), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
