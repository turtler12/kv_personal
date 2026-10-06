"""Source-only, cross-tokenizer KV translation on frozen causal language models.

This file and its cross_family_alignment/training/transport helpers form a standalone GPU experiment. Native
target context is used only for training supervision and named reference arms.
The mapped inference path receives source KV tensors and tokenizer offsets only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

try:
    from .cross_family_alignment import token_overlap_weights, token_right_edge_weights
    from .cross_family_training import enumerate_training_questions, pack_teacher_forcing
    from .cross_family_transport import export_cache, import_cache
except ImportError:
    from cross_family_alignment import token_overlap_weights, token_right_edge_weights
    from cross_family_training import enumerate_training_questions, pack_teacher_forcing
    from cross_family_transport import export_cache, import_cache


COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
NAMES = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow",
         "rose", "lily", "daisy", "iris", "tulip", "poppy", "violet", "fern",
         "eagle", "robin", "swan", "raven", "hawk", "dove", "owl", "finch")


def emit(event, **values):
    print(json.dumps({"event": event, "time": time.time(), **values}, sort_keys=True), flush=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def case_fingerprints(cases):
    fingerprints = [digest({key: case[key] for key in ("prefix", "suffix", "answer")}) for case in cases]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("duplicate examples within an experiment split")
    return fingerprints


def alternate_training_question(case, rng):
    """Use another genuine fact from the same training-only prefix."""
    facts = re.findall(r"The (\w+) box is (\w+)\.", case["prefix"])
    if not facts:
        raise ValueError("training prefix contains no box records")
    name, color = rng.choice(facts)
    suffix, count = re.subn(r"What color is the \w+ box\?", f"What color is the {name} box?", case["suffix"])
    if count != 1:
        raise ValueError("training question does not match the declared task")
    return {**case, "suffix": suffix, "answer": color}


def pairs(cache):
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    if hasattr(cache, "layers"):
        return tuple((x.keys, x.values) for x in cache.layers)
    return tuple(cache)


def dynamic(cache):
    result = DynamicCache()
    for layer, (key, value) in enumerate(cache):
        result.update(key.clone(), value.clone(), layer)
    return result


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def angles(model, length, dtype, device):
    pos = torch.arange(length, device=device)[None]
    cos, sin = model.model.rotary_emb(torch.zeros(1, length, 1, dtype=dtype, device=device), pos)
    return cos[:, None], sin[:, None]


def content_cache(cache, model):
    raw = pairs(cache)
    k = raw[0][0]
    cos, sin = angles(model, k.shape[-2], torch.float32, k.device)
    layers = []
    for key, value in raw:
        key = key.float()
        if key.shape[-1] != cos.shape[-1]:
            raise ValueError("partial rotary embeddings are not supported by this experiment")
        unrotated = (key * cos - rotate_half(key) * sin) / (cos.square() + sin.square())
        layers.append(torch.cat((unrotated[0].transpose(0, 1).flatten(1),
                                 value[0].float().transpose(0, 1).flatten(1)), dim=-1))
    return torch.stack(layers)


def cache_from_content(content, model, normalize_keys=False, batch_size=1):
    count, length, doubled_width = content.shape
    config = model.config
    heads = config.num_key_value_heads
    dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    if doubled_width != 2 * heads * dim or count != config.num_hidden_layers:
        raise ValueError("translated cache does not match target geometry")
    cos, sin = angles(model, length, torch.float32, content.device)
    result = []
    for layer_index, layer in enumerate(content):
        key, value = layer.chunk(2, dim=-1)
        key = key.reshape(length, heads, dim).transpose(0, 1)[None]
        value = value.reshape(length, heads, dim).transpose(0, 1)[None]
        if normalize_keys:
            norm = getattr(model.model.layers[layer_index].self_attn, "k_norm", None)
            if norm is None:
                raise ValueError("key normalization requires a target with explicit k_norm")
            weight = norm.weight.float()
            if bool((weight.abs() < 1e-6).any()):
                raise ValueError("target k_norm has a near-zero weight")
            normalized = key / weight
            key = key * torch.rsqrt(normalized.square().mean(-1, keepdim=True).clamp_min(1e-8))
        key = key * cos + rotate_half(key) * sin
        result.append((key.to(model.dtype).expand(batch_size, -1, -1, -1),
                       value.to(model.dtype).expand(batch_size, -1, -1, -1)))
    return dynamic(result)


def make_cases(tokenizer, seed, count, records, *, stable_history=False, system_prompt=None):
    if not 2 <= records <= len(NAMES):
        raise ValueError("records must be between 2 and the available distinct names")
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        names = rng.sample(NAMES, records)
        colors = [rng.choice(COLORS) for _ in names]
        query = rng.randrange(records)
        if len(set(colors)) == 1:
            colors[(query + 1) % records] = COLORS[(COLORS.index(colors[query]) + 1) % len(COLORS)]
        document = "Box records:\n" + "\n".join(f"The {n} box is {c}." for n, c in zip(names, colors))
        messages = [
            {"role": "system", "content": system_prompt or "Use the supplied box records. Answer each question with only the color, no explanation."},
            {"role": "user", "content": document},
            {"role": "assistant", "content": "I will use these records."},
        ]
        prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        question = {"role": "user", "content": f"What color is the {names[query]} box?"}
        whole = tokenizer.apply_chat_template(messages + [question], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # Qwen3 renders a final assistant history turn differently when a user
        # turn follows it. Derive that history from the actual complete prompt.
        user_boundary = "<|im_start|>user\n"
        if stable_history and user_boundary in whole:
            prefix = whole[:whole.rindex(user_boundary)]
        if not whole.startswith(prefix):
            raise ValueError("chat template prefix is not stable")
        suffix = whole[len(prefix):]
        pid = tokenizer.encode(prefix, add_special_tokens=False)
        sid = tokenizer.encode(suffix, add_special_tokens=False)
        if pid + sid != tokenizer.encode(whole, add_special_tokens=False):
            raise ValueError("tokenization crosses the prefix/suffix split")
        empty = tokenizer.apply_chat_template([messages[0], question], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        other = next(i for i, color in enumerate(colors) if color != colors[query])
        wrong_colors = colors.copy()
        wrong_colors[query], wrong_colors[other] = wrong_colors[other], wrong_colors[query]
        wrong_document = "Box records:\n" + "\n".join(f"The {n} box is {c}." for n, c in zip(names, wrong_colors))
        wrong_prefix = tokenizer.apply_chat_template([messages[0], {"role": "user", "content": wrong_document}, messages[2]], tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if stable_history and user_boundary in whole:
            wrong_whole = tokenizer.apply_chat_template(
                [messages[0], {"role": "user", "content": wrong_document}, messages[2], question],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            boundary = wrong_whole.rindex(user_boundary)
            wrong_prefix = wrong_whole[:boundary]
            if wrong_whole[boundary:] != suffix:
                raise ValueError("counterfactual control changed question suffix")
        if len(tokenizer.encode(wrong_prefix, add_special_tokens=False)) != len(pid):
            raise ValueError("counterfactual control changed target cache length")
        cases.append({"id": f"{seed}-{index}", "prefix": prefix, "suffix": suffix,
                      "empty": empty, "answer": colors[query], "records": records,
                      "wrong_prefix": wrong_prefix, "wrong_answer": wrong_colors[query]})
    return cases


class CacheTranslator(nn.Module):
    """Layer-specific affine maps plus trainable nonlinear low-rank residuals."""

    selected: torch.Tensor
    x_mean: torch.Tensor
    x_scale: torch.Tensor
    y_mean: torch.Tensor
    y_scale: torch.Tensor

    def __init__(self, source_layers, source_width, target_layers, target_width, rank=64):
        super().__init__()
        selected = [round(i * (source_layers - 1) / max(1, target_layers - 1)) for i in range(target_layers)]
        self.register_buffer("selected", torch.tensor(selected, dtype=torch.long))
        width = source_width * 2
        self.register_buffer("x_mean", torch.zeros(target_layers, 1, width))
        self.register_buffer("x_scale", torch.ones(target_layers, 1, width))
        self.register_buffer("y_mean", torch.zeros(target_layers, 1, target_width))
        self.register_buffer("y_scale", torch.ones(target_layers, 1, target_width))
        self.weight = nn.Parameter(torch.zeros(target_layers, width, target_width))
        self.bias = nn.Parameter(torch.zeros(target_layers, 1, target_width))
        self.down = nn.Parameter(torch.randn(target_layers, width, rank) / width ** 0.5)
        self.up = nn.Parameter(torch.zeros(target_layers, rank, target_width))

    def features(self, aligned):
        matched = aligned[self.selected]
        return torch.cat((matched, aligned[:1].expand(matched.shape[0], -1, -1)), dim=-1)

    def forward(self, aligned):
        x = (self.features(aligned).float() - self.x_mean) / self.x_scale
        z = torch.bmm(x, self.weight) + self.bias
        z = z + torch.bmm(F.silu(torch.bmm(x, self.down)), self.up)
        return (z * self.y_scale + self.y_mean).float()

    @torch.no_grad()
    def fit(
        self,
        captures,
        regularization,
        device,
        *,
        accumulation="fp32",
        chunk_rows=8192,
    ):
        if accumulation not in {"fp32", "fp64"}:
            raise ValueError("accumulation must be 'fp32' or 'fp64'")
        if not isinstance(regularization, (int, float)) or not math.isfinite(regularization):
            raise ValueError("regularization must be a finite number")
        if regularization < 0:
            raise ValueError("regularization must be nonnegative")
        if not isinstance(chunk_rows, int) or isinstance(chunk_rows, bool) or chunk_rows <= 0:
            raise ValueError("chunk_rows must be a positive integer")
        if accumulation == "fp64" and regularization == 0:
            raise ValueError("fp64 accumulation requires positive regularization")
        diagnostics = [] if accumulation == "fp64" else None
        for layer in range(self.weight.shape[0]):
            source_index = int(self.selected[layer])
            x = torch.cat([torch.cat((c["source"][source_index], c["source"][0]), dim=-1) for c in captures]).to(device).float()
            y = torch.cat([c["target"][layer] for c in captures]).to(device).float()
            xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            xs, ys = x.std(0, keepdim=True).clamp_min(0.01), y.std(0, keepdim=True).clamp_min(0.01)
            x, y = (x - xm) / xs, (y - ym) / ys
            solve_device = torch.device("cpu") if torch.device(device).type == "mps" else device
            if accumulation == "fp32":
                xtx = x.T @ x
                xtx.diagonal().add_(regularization * x.shape[0])
                rhs = x.T @ y
                coefficient = torch.linalg.solve(
                    xtx.to(solve_device).double(), rhs.to(solve_device).double()
                ).float().to(device)
            else:
                if not bool(torch.isfinite(x).all().item()) or not bool(
                    torch.isfinite(y).all().item()
                ):
                    raise FloatingPointError(
                        f"FP64 ridge inputs are nonfinite at layer {layer}"
                    )
                rows = int(x.shape[0])
                width = int(x.shape[1])
                target_width = int(y.shape[1])
                xtx = torch.zeros(
                    (width, width), dtype=torch.float64, device=solve_device
                )
                rhs = torch.zeros(
                    (width, target_width), dtype=torch.float64, device=solve_device
                )
                y_squared = torch.zeros(
                    target_width, dtype=torch.float64, device=solve_device
                )
                for start in range(0, rows, chunk_rows):
                    stop = min(start + chunk_rows, rows)
                    x_chunk = x[start:stop].to(solve_device, dtype=torch.float64)
                    y_chunk = y[start:stop].to(solve_device, dtype=torch.float64)
                    xtx.addmm_(x_chunk.T, x_chunk, alpha=1.0 / rows)
                    rhs.addmm_(x_chunk.T, y_chunk, alpha=1.0 / rows)
                    y_squared.add_(y_chunk.square().sum(dim=0))
                    del x_chunk, y_chunk
                xtx.diagonal().add_(regularization)
                factor, info = torch.linalg.cholesky_ex(xtx)
                if bool((info != 0).any().item()):
                    raise FloatingPointError(
                        f"FP64 ridge system is not positive definite at layer {layer}"
                    )
                coefficient64 = torch.cholesky_solve(rhs, factor)
                residual_denominator = torch.linalg.vector_norm(rhs).clamp_min(
                    torch.finfo(torch.float64).tiny
                )
                relative_residual = float(
                    (
                        torch.linalg.vector_norm(xtx @ coefficient64 - rhs)
                        / residual_denominator
                    ).item()
                )
                bounds = y_squared.sqrt() / (
                    2.0 * math.sqrt(float(regularization) * rows)
                )
                coefficient = coefficient64.float().to(device)
                column_norms = torch.linalg.vector_norm(
                    coefficient.to(solve_device, dtype=torch.float64), dim=0
                )
                bound_tolerance = 1e-5 * bounds.clamp_min(1.0)
                bound_satisfied = bool(
                    (column_norms <= bounds + bound_tolerance).all().item()
                )
                finite_weight = bool(torch.isfinite(coefficient).all().item())
                if not math.isfinite(relative_residual) or relative_residual > 1e-8:
                    raise FloatingPointError(
                        f"FP64 ridge solve residual is invalid at layer {layer}: "
                        f"{relative_residual}"
                    )
                if not finite_weight:
                    raise FloatingPointError(
                        f"FP64 ridge produced nonfinite weights at layer {layer}"
                    )
                if not bound_satisfied:
                    raise FloatingPointError(
                        f"FP64 ridge violated the SPD coefficient bound at layer {layer}"
                    )
                assert diagnostics is not None
                diagnostics.append(
                    {
                        "layer": layer,
                        "accumulation": "fp64",
                        "normalization_dtype": "float32",
                        "statistics_dtype": "float64",
                        "solve_dtype": "float64",
                        "output_dtype": "float32",
                        "chunk_rows": chunk_rows,
                        "rows": rows,
                        "regularization": float(regularization),
                        "system": "X.T@X/rows + regularization*I",
                        "cholesky_info": int(info.max().item()),
                        "finite_weight": finite_weight,
                        "relative_residual": relative_residual,
                        "max_abs_weight": float(coefficient.abs().max().item()),
                        "max_output_column_l2_norm": float(column_norms.max().item()),
                        "max_spd_ridge_bound": float(bounds.max().item()),
                        "bound_satisfied": bound_satisfied,
                    }
                )
                del factor, info, coefficient64, y_squared, bounds, column_norms
            self.weight[layer].copy_(coefficient)
            self.x_mean[layer].copy_(xm)
            self.x_scale[layer].copy_(xs)
            self.y_mean[layer].copy_(ym)
            self.y_scale[layer].copy_(ys)
            if layer % 8 == 0:
                emit("ridge", layer=layer, rows=x.shape[0])
        return diagnostics


class Experiment:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        torch.manual_seed(args.seed)
        torch.set_num_threads(8)
        self.source_tokenizer = AutoTokenizer.from_pretrained(args.source, use_fast=True, trust_remote_code=False)
        self.target_tokenizer = AutoTokenizer.from_pretrained(args.target, use_fast=True, trust_remote_code=False)
        kwargs = {"torch_dtype": torch.bfloat16, "attn_implementation": args.source_attention or args.attention, "trust_remote_code": False}
        self.source: Any = AutoModelForCausalLM.from_pretrained(args.source, **kwargs)
        kwargs["torch_dtype"] = getattr(torch, args.target_dtype)
        kwargs["attn_implementation"] = args.attention
        self.target: Any = AutoModelForCausalLM.from_pretrained(args.target, **kwargs)
        self.source.to(self.device).eval().requires_grad_(False)
        self.target.to(self.device).eval().requires_grad_(False)
        if self.source.config.model_type == self.target.config.model_type:
            raise ValueError("experiment requires different source and target model types")
        self.target_forward_lengths = []
        def record(module, call_args, call_kwargs):
            ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
            if ids is not None:
                self.target_forward_lengths.append(int(ids.shape[-1]))
        self.target.register_forward_pre_hook(record, with_kwargs=True)
        self.mapper: CacheTranslator | None = None
        self.seen_cases: list[str] = []
        self.seen_prefixes: list[str] = []

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def ids(self, tokenizer, text):
        return torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device=self.device)

    @torch.no_grad()
    def source_features(self, prefix):
        s = self.source_tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
        t = self.target_tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
        weights = torch.tensor(token_overlap_weights(s["offset_mapping"], t["offset_mapping"], text_length=len(prefix)), device=self.device, dtype=torch.float32)
        ids = torch.tensor([s["input_ids"]], device=self.device)
        out = self.source(input_ids=ids, use_cache=True, logits_to_keep=1)
        content = content_cache(out.past_key_values, self.source)
        aligned = torch.matmul(weights, content)
        if self.args.alignment == "right-edge":
            terminal = torch.tensor(token_right_edge_weights(s["offset_mapping"], t["offset_mapping"], text_length=len(prefix)), device=self.device, dtype=torch.float32)
            # Layer zero carries lexical identity, so preserve all constituent pieces.
            # Deeper layers use the final piece's complete causal word state.
            aligned[1:] = torch.matmul(terminal, content[1:])
        return aligned, len(s["input_ids"]), len(t["input_ids"])

    @torch.no_grad()
    def capture(self, cases):
        captured = []
        for index, case in enumerate(cases):
            x, ns, nt = self.source_features(case["prefix"])
            native = self.target(input_ids=self.ids(self.target_tokenizer, case["prefix"]), use_cache=True, logits_to_keep=1)
            y = content_cache(native.past_key_values, self.target)
            captured.append({"source": x.cpu().to(torch.bfloat16), "target": y.cpu().to(torch.bfloat16), "source_tokens": ns, "target_tokens": nt})
            if index % 16 == 0:
                emit("capture", done=index + 1, total=len(cases), source_tokens=ns, target_tokens=nt)
        return captured

    def initialize_mapper(self, captured):
        x, y = captured[0]["source"], captured[0]["target"]
        self.mapper = CacheTranslator(x.shape[0], x.shape[-1], y.shape[0], y.shape[-1], self.args.rank).to(self.device)

    @torch.no_grad()
    def transport_roundtrip(self, case):
        if self.mapper is None:
            raise ValueError("transport requires a trained translator")
        self.target_forward_lengths.clear()
        features, source_tokens, prefix_tokens = self.source_features(case["prefix"])
        cache = cache_from_content(self.mapper(features), self.target, self.args.normalize_keys)
        path = export_cache(cache, self.args.output / "translated-cache.pt", self.args.target,
                            prefix_tokens, {"case_id": case["id"], "source_model": self.args.source})
        config = self.target.config
        geometry = (config.num_hidden_layers, config.num_key_value_heads, config.head_dim)
        restored = import_cache(path, self.args.target, self.device, self.target.dtype, expected_geometry=geometry)
        tensor_equal = all(isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and torch.equal(a, b)
                           for original, imported in zip(pairs(cache), pairs(restored), strict=True)
                           for a, b in zip(original, imported, strict=True))
        suffix = self.ids(self.target_tokenizer, case["suffix"])
        direct = self.target(input_ids=suffix, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        loaded = self.target(input_ids=suffix, past_key_values=restored, use_cache=True, logits_to_keep=1).logits
        (self.args.output / "suffix.txt").write_text(case["suffix"])
        torch.save(direct.detach().cpu().float(), self.args.output / "reference-first-token-logits.pt")
        result = {"case_id": case["id"], "source_tokens": source_tokens, "target_prefix_tokens": prefix_tokens,
                  "transport_bytes": path.stat().st_size, "cache_tensors_bit_identical": tensor_equal,
                  "suffix_logits_bit_identical": torch.equal(direct, loaded),
                  "max_absolute_logit_difference": (direct.float() - loaded.float()).abs().max().item(),
                  "target_forward_lengths": self.target_forward_lengths.copy(),
                  "target_native_context_prefill": False}
        (self.args.output / "transport-result.json").write_text(json.dumps(result, indent=2) + "\n")
        if not tensor_equal or not result["suffix_logits_bit_identical"]:
            raise AssertionError("serialized cache changed receiver continuation")
        if self.target_forward_lengths != [int(suffix.shape[-1])] * 2:
            raise AssertionError("transport test performed an unexpected target forward")
        emit("transport_verified", **result)

    @torch.no_grad()
    def evaluate(self, cases, label, arms=None):
        arms = arms or ("native", "split_native", "mapped", "wrong_source", "wrong_native", "zero", "no_context")
        rows = []
        for index, case in enumerate(cases):
            reference = None
            for arm in arms:
                self.sync()
                self.target_forward_lengths.clear()
                start = time.perf_counter()
                prefix_length = len(self.target_tokenizer.encode(case["prefix"], add_special_tokens=False))
                cache = None
                source_tokens = 0
                if arm == "native":
                    ids = self.ids(self.target_tokenizer, case["prefix"] + case["suffix"])
                elif arm == "wrong_native":
                    ids = self.ids(self.target_tokenizer, case["wrong_prefix"] + case["suffix"])
                elif arm == "no_context":
                    ids = self.ids(self.target_tokenizer, case["empty"])
                elif arm == "split_native":
                    native = self.target(input_ids=self.ids(self.target_tokenizer, case["prefix"]), use_cache=True, logits_to_keep=1)
                    cache = native.past_key_values
                    ids = self.ids(self.target_tokenizer, case["suffix"])
                else:
                    if self.mapper is None:
                        raise ValueError("mapped evaluation requires an initialized translator")
                    document = case["prefix"]
                    if arm == "wrong_source":
                        # Swap two existing facts: token multiset and total geometry stay fixed.
                        document = case["wrong_prefix"]
                    x, source_tokens, translated_length = self.source_features(document)
                    if translated_length != prefix_length:
                        raise ValueError("counterfactual control changed target cache length")
                    original_source_length = len(self.source_tokenizer.encode(case["prefix"], add_special_tokens=False))
                    if source_tokens != original_source_length:
                        raise ValueError("counterfactual control changed source cache length")
                    content = self.mapper(x)
                    if arm == "zero":
                        content = torch.zeros_like(content)
                    cache = cache_from_content(content, self.target, self.args.normalize_keys and arm != "zero")
                    ids = self.ids(self.target_tokenizer, case["suffix"])
                self.sync()
                prepared = time.perf_counter()
                result = self.target(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                first = result.logits[:, -1].float()
                self.sync()
                ttft = time.perf_counter() - start
                generated = []
                terminated = False
                eos = self.target.generation_config.eos_token_id
                eos = {eos} if isinstance(eos, int) else set(eos or [])
                for token_index in range(self.args.max_new_tokens):
                    token = result.logits[:, -1].argmax(-1)
                    if int(token) in eos:
                        terminated = True
                        break
                    generated.append(int(token))
                    if token_index + 1 == self.args.max_new_tokens:
                        break
                    result = self.target(input_ids=token[:, None], past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
                self.sync()
                elapsed = time.perf_counter() - start
                answer = self.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
                gold_first_token = self.target_tokenizer.encode(case["answer"], add_special_tokens=False)[0]
                gold_first_token_nll = -first.log_softmax(-1)[0, gold_first_token].item()
                if arm == "native":
                    reference = first
                kl = None if reference is None else F.kl_div(first.log_softmax(-1), reference.softmax(-1), reduction="batchmean").item()
                row = {"case": case["id"], "arm": arm, "answer": answer, "gold": case["answer"],
                       "correct": terminated and answer.lower().strip(". !\n") == case["answer"],
                       "counterfactual_correct": terminated and answer.lower().strip(". !\n") == case["wrong_answer"],
                       "counterfactual_gold": case["wrong_answer"],
                       "terminated": terminated,
                       "ttft_ms": ttft * 1000, "total_ms": elapsed * 1000,
                       "prepare_ms": (prepared - start) * 1000, "kl_native": kl,
                       "gold_first_token_nll": gold_first_token_nll,
                       "native_top1_match": None if reference is None else bool(first.argmax(-1) == reference.argmax(-1)),
                       "source_tokens": source_tokens, "target_prefix_tokens": prefix_length,
                       "target_input_tokens": int(ids.shape[-1]),
                       "target_context_prefilled": arm in {"native", "split_native", "wrong_native"},
                       "target_forward_lengths": self.target_forward_lengths.copy(), "generated_tokens": generated}
                if arm in {"mapped", "wrong_source", "zero"} and row["target_forward_lengths"][0] != ids.shape[-1]:
                    raise AssertionError("mapped path performed unexpected target prefill")
                rows.append(row)
                with (self.args.output / f"{label}-rows.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
            emit("evaluation", label=label, done=index + 1, total=len(cases), answers={r["arm"]: r["answer"] for r in rows[-len(arms):]})
        summary = {}
        for arm in arms:
            subset = [r for r in rows if r["arm"] == arm]
            summary[arm] = {"correct": sum(r["correct"] for r in subset), "count": len(subset),
                            "accuracy": statistics.mean(r["correct"] for r in subset),
                            "counterfactual_accuracy": statistics.mean(r["counterfactual_correct"] for r in subset),
                            "termination_rate": statistics.mean(r["terminated"] for r in subset),
                            "mean_gold_first_token_nll": statistics.mean(r["gold_first_token_nll"] for r in subset),
                            "median_ttft_ms": statistics.median(r["ttft_ms"] for r in subset),
                            "median_total_ms": statistics.median(r["total_ms"] for r in subset)}
        (self.args.output / f"{label}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        emit("summary", label=label, metrics=summary)
        return summary

    def train(self, cases, captures, validation, initial_accuracy=-1.0, initial_nll=float("inf")):
        if self.mapper is None:
            raise ValueError("training requires an initialized translator")
        optimizer = torch.optim.AdamW(self.mapper.parameters(), lr=self.args.lr, weight_decay=0.001, eps=1e-6, foreach=False)
        rng = random.Random(self.args.seed + 100)
        best_score = (initial_accuracy, -initial_nll)
        self.save(self.args.output / "best.pt", 0)
        (self.args.output / "selection.json").write_text(json.dumps({"step": 0, "accuracy": initial_accuracy,
            "mean_gold_first_token_nll": initial_nll, "rule": "accuracy, then lower first-token NLL; earliest exact tie"}, indent=2) + "\n")
        document_order = []
        coverage = [0] * len(cases)
        for step in range(1, self.args.steps + 1):
            if self.args.all_queries:
                if not document_order:
                    document_order = list(range(len(cases)))
                    rng.shuffle(document_order)
                i = document_order.pop()
                questions = enumerate_training_questions(cases[i])
            else:
                i = rng.randrange(len(cases))
                questions = [alternate_training_question(cases[i], rng) if self.args.augment_queries else cases[i]]
            coverage[i] += len(questions)
            x = captures[i]["source"].to(self.device).float()
            y = captures[i]["target"].to(self.device).float()
            prediction = self.mapper(x)
            mse = ((prediction - y) / self.mapper.y_scale).square().mean()
            eos = self.target.generation_config.eos_token_id
            eos = eos[0] if isinstance(eos, list) else eos
            batch = pack_teacher_forcing(self.target_tokenizer, questions, self.device, eos)
            prefix_mask = batch["attention_mask"].new_ones((len(questions), prediction.shape[1]))
            mask = torch.cat((prefix_mask, batch["attention_mask"]), dim=-1)
            translated = cache_from_content(prediction, self.target, self.args.normalize_keys, len(questions))
            first_supervised = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
            keep = batch["input_ids"].shape[-1] - first_supervised
            out = self.target(input_ids=batch["input_ids"], attention_mask=mask, past_key_values=translated,
                              use_cache=True, logits_to_keep=keep)
            labels = batch["labels"][:, first_supervised:]
            ce = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), labels.reshape(-1))
            loss = ce + self.args.mse_weight * mse
            if not torch.isfinite(loss):
                emit("nonfinite_loss", step=step, ce=float(ce), mse=float(mse))
                raise FloatingPointError("training loss became nonfinite; no checkpoint promoted")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.mapper.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 10 == 0 or step == 1:
                emit("train", step=step, document_index=i, queries=len(questions), loss=loss.item(), ce=ce.item(), mse=mse.item(), grad_norm=float(norm))
            if step % self.args.eval_every == 0 or step == self.args.steps:
                (self.args.output / "training-coverage.json").write_text(json.dumps({
                    "step": step, "all_queries": self.args.all_queries,
                    "documents": [{"id": case["id"], "supervised_questions": count}
                                  for case, count in zip(cases, coverage, strict=True)],
                }, indent=2) + "\n")
                checkpoint = self.args.output / f"step-{step:05}.pt"
                self.save(checkpoint, step)
                summary = self.evaluate(validation, f"dev-step-{step:05}", ("mapped",))
                accuracy = summary["mapped"]["accuracy"]
                nll = summary["mapped"]["mean_gold_first_token_nll"]
                score = (accuracy, -nll)
                if score > best_score:
                    best_score = score
                    self.save(self.args.output / "best.pt", step)
                    (self.args.output / "selection.json").write_text(json.dumps({"step": step, "accuracy": accuracy,
                        "mean_gold_first_token_nll": nll, "rule": "accuracy, then lower first-token NLL; earliest exact tie"}, indent=2) + "\n")

    def save(self, path, step):
        if self.mapper is None:
            raise ValueError("saving requires an initialized translator")
        torch.save({"state_dict": self.mapper.state_dict(), "step": step,
                    "shape": [self.source.config.num_hidden_layers, self.mapper.weight.shape[1] // 2,
                              self.target.config.num_hidden_layers, self.mapper.weight.shape[-1]],
                    "rank": self.mapper.down.shape[-1], "source": self.args.source, "target": self.args.target,
                    "seen_cases": self.seen_cases, "seen_prefixes": self.seen_prefixes,
                    "alignment": self.args.alignment}, path)

    def load(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        if any(not bool(torch.isfinite(value).all()) for value in data["state_dict"].values() if value.is_floating_point()):
            raise ValueError("refusing a checkpoint containing nonfinite translator tensors")
        if data["source"] != self.args.source or data["target"] != self.args.target:
            raise ValueError("checkpoint model identity differs from requested pair")
        if data.get("alignment", "overlap") != self.args.alignment:
            raise ValueError("checkpoint token alignment differs from requested alignment")
        self.mapper = CacheTranslator(*data["shape"], rank=data["rank"]).to(self.device)
        self.mapper.load_state_dict(data["state_dict"])
        self.seen_cases = data.get("seen_cases", [])
        self.seen_prefixes = data.get("seen_prefixes", [])
        emit("checkpoint_loaded", path=str(path), step=data["step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--source-attention", choices=("sdpa", "eager"), help="Defaults to --attention; use the same source kernel during capture and inference")
    parser.add_argument("--target-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--records", type=int, default=8)
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--dev-count", type=int, default=16)
    parser.add_argument("--test-count", type=int, default=48)
    parser.add_argument("--warmup-count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--mse-weight", type=float, default=0.05)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--mode", choices=("baseline", "capture", "train", "dev", "eval", "transport"), default="train")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--capture-path", type=Path)
    parser.add_argument("--augment-queries", action="store_true")
    parser.add_argument("--all-queries", action="store_true", help="Train all factual questions per document in a batch; visit every document each epoch")
    parser.add_argument("--alignment", choices=("overlap", "right-edge"), default="overlap")
    parser.add_argument("--refresh-source-capture", action="store_true")
    parser.add_argument("--normalize-keys", action="store_true")
    parser.add_argument("--verify-transport", action="store_true", help="After final evaluation, verify a serialized translated cache on an excluded warmup case")
    parser.add_argument("--exclude-cases", action="append", type=Path, default=[],
                        help="Additional prior train/dev case JSON to exclude at document level (repeatable)")
    args = parser.parse_args()
    if min(args.train_count, args.dev_count, args.test_count, args.eval_every, args.max_new_tokens, args.rank) <= 0 or args.steps < 0 or args.warmup_count < 0:
        raise ValueError("sample counts, intervals, rank and token limit must be positive; steps nonnegative")
    if args.verify_transport and (args.mode != "eval" or args.warmup_count < 1):
        raise ValueError("--verify-transport requires eval mode and at least one excluded warmup case")
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(json.dumps(vars(args), default=str))
    config.update({"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                   "pid": os.getpid(),
                   "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "training_sha256": hashlib.sha256(Path(__file__).with_name("cross_family_training.py").read_bytes()).hexdigest(),
                   "transport_sha256": hashlib.sha256(Path(__file__).with_name("cross_family_transport.py").read_bytes()).hexdigest(),
                   "alignment_sha256": hashlib.sha256(Path(__file__).with_name("cross_family_alignment.py").read_bytes()).hexdigest()})
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "execution-source.py").write_bytes(Path(__file__).read_bytes())
    (args.output / "execution-alignment.py").write_bytes(Path(__file__).with_name("cross_family_alignment.py").read_bytes())
    (args.output / "execution-training.py").write_bytes(Path(__file__).with_name("cross_family_training.py").read_bytes())
    (args.output / "execution-transport.py").write_bytes(Path(__file__).with_name("cross_family_transport.py").read_bytes())
    exp = Experiment(args)
    metadata = {"source_type": exp.source.config.model_type, "target_type": exp.target.config.model_type,
                "source_config": exp.source.config.to_dict(), "target_config": exp.target.config.to_dict(),
                "source_parameters": sum(p.numel() for p in exp.source.parameters()),
                "target_parameters": sum(p.numel() for p in exp.target.parameters()),
                "gpu": torch.cuda.get_device_name(exp.device) if exp.device.type == "cuda" else str(exp.device)}
    (args.output / "models.json").write_text(json.dumps(metadata, indent=2) + "\n")
    dev = make_cases(exp.target_tokenizer, args.seed + 1, args.dev_count, args.records)
    (args.output / "dev-cases.json").write_text(json.dumps(dev, indent=2) + "\n")
    if args.mode == "baseline":
        exp.evaluate(dev, "baseline", ("native", "split_native", "no_context"))
        (args.output / "DONE.json").write_text(json.dumps({"finished": time.time()}) + "\n")
        return
    if args.mode in {"capture", "train"}:
        train = make_cases(exp.target_tokenizer, args.seed, args.train_count, args.records)
        (args.output / "train-cases.json").write_text(json.dumps(train, indent=2) + "\n")
        exp.seen_cases = case_fingerprints(train) + case_fingerprints(dev)
        exp.seen_prefixes = [digest(case["prefix"]) for case in train + dev]
        if len(set(exp.seen_cases)) != len(exp.seen_cases):
            raise ValueError("training and development cases overlap")
        if len(set(exp.seen_prefixes)) != len(exp.seen_prefixes):
            raise ValueError("training and development documents overlap")
        capture_identity = {"source": args.source, "target": args.target, "train_hashes": case_fingerprints(train),
                            "alignment": args.alignment, "source_attention": args.source_attention or args.attention}
        if args.capture_path:
            bundle = torch.load(args.capture_path, map_location="cpu", weights_only=True, mmap=True)
            # All pre-field captures in this campaign used source SDPA; retain
            # compatibility while new captures explicitly bind the kernel.
            previous_identity = {"alignment": "overlap", "source_attention": "sdpa", **bundle["identity"]}
            if args.refresh_source_capture:
                previous_identity["alignment"] = args.alignment
                previous_identity["source_attention"] = args.source_attention or args.attention
            if previous_identity != capture_identity:
                raise ValueError("capture identity does not match training cases/models")
            captured = bundle["captured"]
            if args.refresh_source_capture:
                refreshed = []
                for index, (case, old) in enumerate(zip(train, captured, strict=True)):
                    x, ns, nt = exp.source_features(case["prefix"])
                    if nt != old["target_tokens"]:
                        raise ValueError("refreshed capture target token count changed")
                    refreshed.append({**old, "source": x.cpu().to(torch.bfloat16), "source_tokens": ns})
                    if index % 32 == 0:
                        emit("source_recapture", done=index + 1, total=len(train))
                captured = refreshed
                torch.save({"identity": capture_identity, "captured": captured}, args.output / "captures.pt")
        else:
            captured = exp.capture(train)
            torch.save({"identity": capture_identity, "captured": captured}, args.output / "captures.pt")
        if args.mode == "capture":
            (args.output / "DONE.json").write_text(json.dumps({"finished": time.time()}) + "\n")
            return
        if args.checkpoint is None:
            exp.initialize_mapper(captured)
        else:
            previous_seen = exp.seen_cases
            previous_prefixes = exp.seen_prefixes
            exp.load(args.checkpoint)
            exp.seen_cases = list(set(exp.seen_cases + previous_seen))
            exp.seen_prefixes = list(set(exp.seen_prefixes + previous_prefixes))
        assert exp.mapper is not None
        if args.checkpoint is None:
            exp.mapper.fit(captured, args.ridge, exp.device)
        exp.save(args.output / "ridge.pt", 0)
        baseline = exp.evaluate(dev, "dev-ridge", ("native", "mapped", "wrong_source", "no_context"))
        if args.steps:
            exp.train(train, captured, dev, baseline["mapped"]["accuracy"], baseline["mapped"]["mean_gold_first_token_nll"])
    else:
        if args.checkpoint is None:
            raise ValueError("eval requires --checkpoint")
        exp.load(args.checkpoint)
        if args.mode == "transport":
            exp.transport_roundtrip(dev[0])
            (args.output / "DONE.json").write_text(json.dumps({"finished": time.time()}) + "\n")
            return
        if args.mode == "dev":
            exp.evaluate(dev, "dev-checkpoint", ("native", "mapped", "wrong_source", "no_context"))
            (args.output / "DONE.json").write_text(json.dumps({"finished": time.time()}) + "\n")
            return
        test = make_cases(exp.target_tokenizer, args.seed + 10000, args.test_count, args.records)
        exclusion_manifest = []
        for case_path in args.exclude_cases:
            excluded = json.loads(case_path.read_text())
            exp.seen_cases.extend(case_fingerprints(excluded))
            exp.seen_prefixes.extend(digest(case[key]) for case in excluded for key in ("prefix", "wrong_prefix") if key in case)
            exclusion_manifest.append({"path": str(case_path), "cases": len(excluded),
                                       "sha256": hashlib.sha256(case_path.read_bytes()).hexdigest()})
        (args.output / "exclusion-manifest.json").write_text(json.dumps(exclusion_manifest, indent=2) + "\n")
        if set(case_fingerprints(test)) & set(exp.seen_cases):
            raise ValueError("held-out cases overlap translator development")
        if {digest(case[key]) for case in test for key in ("prefix", "wrong_prefix")} & set(exp.seen_prefixes):
            raise ValueError("held-out documents overlap translator development")
        (args.output / "test-cases.json").write_text(json.dumps(test, indent=2) + "\n")
        emit("frozen_test", cases_sha256=digest(test), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        warmup = []
        if args.warmup_count:
            warmup = make_cases(exp.target_tokenizer, args.seed + 20000, args.warmup_count, args.records)
            (args.output / "warmup-cases.json").write_text(json.dumps(warmup, indent=2) + "\n")
            exp.evaluate(warmup, "excluded-warmup")
        exp.evaluate(test, "heldout")
        if args.verify_transport:
            if not args.warmup_count:
                raise ValueError("--verify-transport requires at least one excluded warmup case")
            exp.transport_roundtrip(warmup[0])
    (args.output / "DONE.json").write_text(json.dumps({"finished": time.time()}) + "\n")


if __name__ == "__main__":
    main()
