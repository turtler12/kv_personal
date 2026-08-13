"""Deterministic research harness for decoder KV-cache transfer.

This module uses a small NumPy decoder rather than claiming compatibility with a
hosted model. It provides executable controls for the invariants a real transfer
experiment must satisfy:

* same-model prefill plus incremental decode equals a full forward pass;
* caches from exactly shared layers are reusable;
* raw caches from changed layers are not directly reusable;
* a mapping must improve held-out cache and next-token errors before it is useful.

Run it with ``uv run python -m router.research.kv_transfer``.
"""

# Pyright's NumPy 2 overloads expose partially unknown implementation shapes even
# when every public array boundary below is explicitly typed and runtime-checked.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ToyConfig:
    """Shape of a controlled decoder-only transformer."""

    vocab_size: int = 97
    d_model: int = 24
    num_heads: int = 3
    num_layers: int = 4
    mlp_multiplier: int = 2

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.d_model <= 0 or self.num_heads <= 0 or self.num_layers <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        if self.mlp_multiplier <= 0:
            raise ValueError("mlp_multiplier must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads


@dataclass(frozen=True, slots=True)
class LayerWeights:
    """Learned matrices for one pre-normalized transformer block."""

    w_q: FloatArray
    w_k: FloatArray
    w_v: FloatArray
    w_o: FloatArray
    w_up: FloatArray
    w_down: FloatArray


@dataclass(frozen=True, slots=True)
class LayerCache:
    """Post-RoPE keys and values, shaped tokens x heads x head-dimension."""

    keys: FloatArray
    values: FloatArray


KvCache = tuple[LayerCache, ...]


@dataclass(frozen=True, slots=True)
class CacheAffineMap:
    """Affine source-to-target map for canonical keys and cache values."""

    key_coefficients: FloatArray
    value_coefficients: FloatArray


@dataclass(frozen=True, slots=True)
class TransferMetrics:
    """Held-out transfer quality; cache aggregates exclude exact shared layers."""

    direct_cache_nrmse: float
    mapped_cache_nrmse: float
    direct_logit_nrmse: float
    mapped_logit_nrmse: float
    direct_next_token_agreement: float
    mapped_next_token_agreement: float


@dataclass(frozen=True, slots=True)
class ProbeReport:
    """Reproducible evidence emitted by the controlled transfer probe."""

    seed: int
    train_prompts: int
    test_prompts: int
    shared_layers: int
    same_model_max_logit_error: float
    target_cache_max_logit_error: float
    direct_cache_nrmse_by_layer: tuple[float, ...]
    mapped_cache_nrmse_by_layer: tuple[float, ...]
    transfer: TransferMetrics
    same_model_control_passed: bool
    shared_layer_control_passed: bool
    cross_model_difference_observed: bool
    mapping_improved_cache: bool
    mapping_improved_logits: bool
    mapping_preserved_or_improved_agreement: bool

    @property
    def passed(self) -> bool:
        """Whether all required experiment controls passed."""
        return (
            self.same_model_control_passed
            and self.shared_layer_control_passed
            and self.cross_model_difference_observed
            and self.mapping_improved_cache
            and self.mapping_improved_logits
        )


@dataclass(frozen=True, slots=True)
class ToyDecoder:
    """A deterministic multi-layer causal decoder that exposes its KV tensors."""

    config: ToyConfig
    token_embedding: FloatArray
    layers: tuple[LayerWeights, ...]
    lm_head: FloatArray

    @classmethod
    def random(cls, config: ToyConfig, *, seed: int) -> ToyDecoder:
        """Create a deterministic checkpoint with standard variance scaling."""
        rng = np.random.default_rng(seed)
        d_model = config.d_model
        hidden = d_model * config.mlp_multiplier

        def matrix(rows: int, columns: int, fan_in: int) -> FloatArray:
            return np.asarray(
                rng.normal(size=(rows, columns)) / math.sqrt(fan_in),
                dtype=np.float64,
            )

        layers = tuple(
            LayerWeights(
                w_q=matrix(d_model, d_model, d_model),
                w_k=matrix(d_model, d_model, d_model),
                w_v=matrix(d_model, d_model, d_model),
                w_o=matrix(d_model, d_model, d_model),
                w_up=matrix(d_model, hidden, d_model),
                w_down=matrix(hidden, d_model, hidden),
            )
            for _ in range(config.num_layers)
        )
        return cls(
            config=config,
            token_embedding=matrix(config.vocab_size, d_model, d_model),
            layers=layers,
            lm_head=matrix(d_model, config.vocab_size, d_model),
        )

    def perturbed(
        self,
        *,
        seed: int,
        scale: float,
        shared_layers: int,
    ) -> ToyDecoder:
        """Return a related checkpoint with an exactly shared lower-layer prefix."""
        if not 0 <= shared_layers <= self.config.num_layers:
            raise ValueError("shared_layers must be within the model depth")
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("scale must be finite and non-negative")
        rng = np.random.default_rng(seed)

        def perturb(value: FloatArray) -> FloatArray:
            noise = rng.normal(size=value.shape) / math.sqrt(max(value.shape[0], 1))
            return np.asarray(value + scale * noise, dtype=np.float64)

        layers: list[LayerWeights] = []
        for index, layer in enumerate(self.layers):
            if index < shared_layers:
                layers.append(layer)
                continue
            layers.append(
                LayerWeights(
                    w_q=perturb(layer.w_q),
                    w_k=perturb(layer.w_k),
                    w_v=perturb(layer.w_v),
                    w_o=perturb(layer.w_o),
                    w_up=perturb(layer.w_up),
                    w_down=perturb(layer.w_down),
                )
            )
        return ToyDecoder(
            config=self.config,
            token_embedding=(
                self.token_embedding if shared_layers > 0 else perturb(self.token_embedding)
            ),
            layers=tuple(layers),
            lm_head=perturb(self.lm_head),
        )

    def forward(self, token_ids: Sequence[int]) -> tuple[FloatArray, KvCache]:
        """Run a full causal prefill and return per-position logits plus KV cache."""
        ids = _token_ids(token_ids, self.config.vocab_size)
        hidden = np.asarray(self.token_embedding[ids], dtype=np.float64)
        positions = np.arange(len(ids), dtype=np.float64)
        causal_mask = np.triu(np.ones((len(ids), len(ids)), dtype=bool), k=1)
        caches: list[LayerCache] = []

        for layer in self.layers:
            normalized = _rms_norm(hidden)
            queries = _split_heads(normalized @ layer.w_q, self.config)
            keys = _apply_rope(_split_heads(normalized @ layer.w_k, self.config), positions)
            values = _split_heads(normalized @ layer.w_v, self.config)
            queries = _apply_rope(queries, positions)
            scores = np.einsum("thd,shd->hts", queries, keys, optimize=True)
            scores = scores / math.sqrt(self.config.head_dim)
            scores = np.where(causal_mask[np.newaxis, :, :], -1e30, scores)
            probabilities = _softmax(scores, axis=-1)
            context = np.einsum("hts,shd->thd", probabilities, values, optimize=True)
            hidden = hidden + _merge_heads(context) @ layer.w_o
            mlp_input = _rms_norm(hidden)
            hidden = hidden + _gelu(mlp_input @ layer.w_up) @ layer.w_down
            caches.append(LayerCache(keys=keys, values=values))

        return np.asarray(_rms_norm(hidden) @ self.lm_head, dtype=np.float64), tuple(caches)

    def decode_token(self, token_id: int, prefix_cache: KvCache) -> FloatArray:
        """Decode one token against a supplied prefix cache and return its logits."""
        if len(prefix_cache) != self.config.num_layers:
            raise ValueError("cache layer count does not match target model")
        ids = _token_ids([token_id], self.config.vocab_size)
        hidden = np.asarray(self.token_embedding[ids], dtype=np.float64)
        prefix_length = _cache_length(prefix_cache)
        positions = np.asarray([prefix_length], dtype=np.float64)

        for index, layer in enumerate(self.layers):
            cached = prefix_cache[index]
            _validate_cache_shape(cached, self.config, prefix_length)
            normalized = _rms_norm(hidden)
            query = _apply_rope(_split_heads(normalized @ layer.w_q, self.config), positions)[0]
            new_key = _apply_rope(_split_heads(normalized @ layer.w_k, self.config), positions)
            new_value = _split_heads(normalized @ layer.w_v, self.config)
            keys = np.concatenate((cached.keys, new_key), axis=0)
            values = np.concatenate((cached.values, new_value), axis=0)
            scores = np.einsum("hd,thd->ht", query, keys, optimize=True)
            scores = scores / math.sqrt(self.config.head_dim)
            probabilities = _softmax(scores, axis=-1)
            context = np.einsum("ht,thd->hd", probabilities, values, optimize=True)
            hidden = hidden + context.reshape(1, self.config.d_model) @ layer.w_o
            mlp_input = _rms_norm(hidden)
            hidden = hidden + _gelu(mlp_input @ layer.w_up) @ layer.w_down

        return np.asarray((_rms_norm(hidden) @ self.lm_head)[0], dtype=np.float64)


def fit_cache_maps(
    source_caches: Sequence[KvCache],
    target_caches: Sequence[KvCache],
    *,
    ridge: float = 1e-6,
) -> tuple[CacheAffineMap, ...]:
    """Fit one affine key map and one affine value map per layer."""
    if len(source_caches) != len(target_caches) or not source_caches:
        raise ValueError("source and target training caches must be non-empty and paired")
    layer_count = len(source_caches[0])
    if any(len(cache) != layer_count for cache in (*source_caches, *target_caches)):
        raise ValueError("all training caches must have the same layer count")

    maps: list[CacheAffineMap] = []
    for layer_index in range(layer_count):
        # Cached keys include a position-dependent RoPE rotation. Fit in the
        # canonical pre-RoPE basis so one map does not have to approximate a
        # different conjugated transform at every token position.
        source_keys = _canonical_key_rows(source_caches, layer_index)
        target_keys = _canonical_key_rows(target_caches, layer_index)
        source_values = _value_rows(source_caches, layer_index)
        target_values = _value_rows(target_caches, layer_index)
        maps.append(
            CacheAffineMap(
                key_coefficients=_fit_affine(source_keys, target_keys, ridge),
                value_coefficients=_fit_affine(source_values, target_values, ridge),
            )
        )
    return tuple(maps)


def map_cache(source: KvCache, maps: Sequence[CacheAffineMap]) -> KvCache:
    """Transform a source-model cache into the target model's cache basis."""
    if len(source) != len(maps):
        raise ValueError("cache and map layer counts differ")
    transformed: list[LayerCache] = []
    for layer, mapping in zip(source, maps, strict=True):
        positions = np.arange(layer.keys.shape[0], dtype=np.float64)
        canonical_keys = _apply_rope(layer.keys, -positions)
        mapped_keys = _apply_affine(canonical_keys, mapping.key_coefficients)
        transformed.append(
            LayerCache(
                keys=_apply_rope(mapped_keys, positions),
                values=_apply_affine(layer.values, mapping.value_coefficients),
            )
        )
    return tuple(transformed)


def run_probe(
    *,
    seed: int = 17,
    train_prompts: int = 192,
    test_prompts: int = 48,
    shared_layers: int = 1,
    perturbation: float = 0.12,
) -> ProbeReport:
    """Train and evaluate a cache map on disjoint deterministic prompts."""
    if train_prompts < 2 or test_prompts < 1:
        raise ValueError("train_prompts must be at least 2 and test_prompts at least 1")
    config = ToyConfig()
    if not 1 <= shared_layers < config.num_layers:
        raise ValueError(
            f"shared_layers must be between 1 and {config.num_layers - 1} so the probe "
            "has both compatible and changed-layer controls"
        )
    if not math.isfinite(perturbation) or perturbation <= 0:
        raise ValueError("perturbation must be finite and greater than zero")
    source = ToyDecoder.random(config, seed=seed)
    target = source.perturbed(
        seed=seed + 1,
        scale=perturbation,
        shared_layers=shared_layers,
    )
    rng = np.random.default_rng(seed + 2)
    train = _prompts(rng, train_prompts, config.vocab_size)
    test = _prompts(rng, test_prompts, config.vocab_size)

    source_train = [source.forward(prompt)[1] for prompt in train]
    target_train = [target.forward(prompt)[1] for prompt in train]
    maps = fit_cache_maps(source_train, target_train)

    same_model_errors: list[float] = []
    target_cache_errors: list[float] = []
    direct_cache_errors: list[list[float]] = [[] for _ in range(config.num_layers)]
    mapped_cache_errors: list[list[float]] = [[] for _ in range(config.num_layers)]
    direct_logit_errors: list[float] = []
    mapped_logit_errors: list[float] = []
    direct_agreements: list[bool] = []
    mapped_agreements: list[bool] = []

    for prompt in test:
        prefix = prompt[:-1]
        next_token = prompt[-1]
        source_full_logits, _source_full_cache = source.forward(prompt)
        source_prefix_cache = source.forward(prefix)[1]
        source_incremental = source.decode_token(next_token, source_prefix_cache)
        same_model_errors.append(float(np.max(np.abs(source_full_logits[-1] - source_incremental))))

        target_full_logits, _target_full_cache = target.forward(prompt)
        target_prefix_cache = target.forward(prefix)[1]
        target_incremental = target.decode_token(next_token, target_prefix_cache)
        target_cache_errors.append(
            float(np.max(np.abs(target_full_logits[-1] - target_incremental)))
        )

        mapped_prefix_cache = map_cache(source_prefix_cache, maps)
        direct_logits = target.decode_token(next_token, source_prefix_cache)
        mapped_logits = target.decode_token(next_token, mapped_prefix_cache)
        expected_logits = target_full_logits[-1]
        direct_logit_errors.append(_nrmse(direct_logits, expected_logits))
        mapped_logit_errors.append(_nrmse(mapped_logits, expected_logits))
        expected_token = int(np.argmax(expected_logits))
        direct_agreements.append(int(np.argmax(direct_logits)) == expected_token)
        mapped_agreements.append(int(np.argmax(mapped_logits)) == expected_token)

        for layer_index in range(config.num_layers):
            direct_cache_errors[layer_index].append(
                _layer_cache_nrmse(
                    source_prefix_cache[layer_index], target_prefix_cache[layer_index]
                )
            )
            mapped_cache_errors[layer_index].append(
                _layer_cache_nrmse(
                    mapped_prefix_cache[layer_index], target_prefix_cache[layer_index]
                )
            )

    direct_by_layer = tuple(_mean(values) for values in direct_cache_errors)
    mapped_by_layer = tuple(_mean(values) for values in mapped_cache_errors)
    direct_cache = _mean(
        [value for layer in direct_cache_errors[shared_layers:] for value in layer]
    )
    mapped_cache = _mean(
        [value for layer in mapped_cache_errors[shared_layers:] for value in layer]
    )
    direct_logits = _mean(direct_logit_errors)
    mapped_logits = _mean(mapped_logit_errors)
    direct_agreement = _rate(direct_agreements)
    mapped_agreement = _rate(mapped_agreements)
    same_model_error = max(same_model_errors)
    target_cache_error = max(target_cache_errors)
    shared_control = all(direct_by_layer[index] < 1e-12 for index in range(shared_layers))
    changed_layers = direct_by_layer[shared_layers:]

    return ProbeReport(
        seed=seed,
        train_prompts=train_prompts,
        test_prompts=test_prompts,
        shared_layers=shared_layers,
        same_model_max_logit_error=same_model_error,
        target_cache_max_logit_error=target_cache_error,
        direct_cache_nrmse_by_layer=direct_by_layer,
        mapped_cache_nrmse_by_layer=mapped_by_layer,
        transfer=TransferMetrics(
            direct_cache_nrmse=direct_cache,
            mapped_cache_nrmse=mapped_cache,
            direct_logit_nrmse=direct_logits,
            mapped_logit_nrmse=mapped_logits,
            direct_next_token_agreement=direct_agreement,
            mapped_next_token_agreement=mapped_agreement,
        ),
        same_model_control_passed=same_model_error < 1e-10 and target_cache_error < 1e-10,
        shared_layer_control_passed=shared_control,
        cross_model_difference_observed=bool(changed_layers)
        and max(changed_layers) > 1e-4
        and direct_logits > 1e-5,
        mapping_improved_cache=mapped_cache < direct_cache,
        mapping_improved_logits=mapped_logits < direct_logits,
        mapping_preserved_or_improved_agreement=mapped_agreement >= direct_agreement,
    )


def _prompts(
    rng: np.random.Generator,
    count: int,
    vocab_size: int,
) -> list[list[int]]:
    prompts: list[list[int]] = []
    for _ in range(count):
        length = int(rng.integers(5, 14))
        prompts.append([int(value) for value in rng.integers(0, vocab_size, size=length)])
    return prompts


def _token_ids(token_ids: Sequence[object], vocab_size: int) -> NDArray[np.int64]:
    if not token_ids:
        raise ValueError("at least one token is required")
    parsed: list[int] = []
    for token in token_ids:
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError("token IDs must be integers")
        if token < 0 or token >= vocab_size:
            raise ValueError("token ID is outside the model vocabulary")
        parsed.append(token)
    return np.asarray(parsed, dtype=np.int64)


def _rms_norm(values: FloatArray, epsilon: float = 1e-6) -> FloatArray:
    scale = np.sqrt(np.mean(np.square(values), axis=-1, keepdims=True) + epsilon)
    return np.asarray(values / scale, dtype=np.float64)


def _split_heads(values: FloatArray, config: ToyConfig) -> FloatArray:
    return np.asarray(
        values.reshape(values.shape[0], config.num_heads, config.head_dim),
        dtype=np.float64,
    )


def _merge_heads(values: FloatArray) -> FloatArray:
    return np.asarray(values.reshape(values.shape[0], -1), dtype=np.float64)


def _apply_rope(values: FloatArray, positions: FloatArray) -> FloatArray:
    head_dim = values.shape[-1]
    frequencies = 1.0 / (10_000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    angles = positions[:, np.newaxis] * frequencies[np.newaxis, :]
    cosine = np.cos(angles)[:, np.newaxis, :]
    sine = np.sin(angles)[:, np.newaxis, :]
    even = values[..., 0::2]
    odd = values[..., 1::2]
    rotated = np.empty_like(values)
    rotated[..., 0::2] = even * cosine - odd * sine
    rotated[..., 1::2] = even * sine + odd * cosine
    return np.asarray(rotated, dtype=np.float64)


def _softmax(values: FloatArray, *, axis: int) -> FloatArray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return np.asarray(exponentials / np.sum(exponentials, axis=axis, keepdims=True))


def _gelu(values: FloatArray) -> FloatArray:
    coefficient = math.sqrt(2.0 / math.pi)
    return np.asarray(
        0.5 * values * (1.0 + np.tanh(coefficient * (values + 0.044715 * values**3))),
        dtype=np.float64,
    )


def _cache_length(cache: KvCache) -> int:
    lengths = {layer.keys.shape[0] for layer in cache}
    lengths.update(layer.values.shape[0] for layer in cache)
    if len(lengths) != 1:
        raise ValueError("all cache layers must have the same token length")
    return lengths.pop()


def _validate_cache_shape(cache: LayerCache, config: ToyConfig, length: int) -> None:
    expected = (length, config.num_heads, config.head_dim)
    if cache.keys.shape != expected or cache.values.shape != expected:
        raise ValueError(
            f"cache shape must be {expected}, got {cache.keys.shape}/{cache.values.shape}"
        )


def _canonical_key_rows(caches: Sequence[KvCache], layer_index: int) -> FloatArray:
    rows: list[FloatArray] = []
    for cache in caches:
        keys = cache[layer_index].keys
        positions = np.arange(keys.shape[0], dtype=np.float64)
        canonical = _apply_rope(keys, -positions)
        rows.append(np.asarray(canonical.reshape(canonical.shape[0], -1), dtype=np.float64))
    return np.concatenate(rows, axis=0)


def _value_rows(caches: Sequence[KvCache], layer_index: int) -> FloatArray:
    rows: list[FloatArray] = []
    for cache in caches:
        value = cache[layer_index].values
        rows.append(np.asarray(value.reshape(value.shape[0], -1), dtype=np.float64))
    return np.concatenate(rows, axis=0)


def _fit_affine(source: FloatArray, target: FloatArray, ridge: float) -> FloatArray:
    if source.shape[0] != target.shape[0]:
        raise ValueError("source and target maps need paired rows")
    if source.shape[1] != target.shape[1]:
        raise ValueError("controlled probe requires equal source and target cache dimensions")
    if ridge < 0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative")
    augmented = np.concatenate((source, np.ones((source.shape[0], 1))), axis=1)
    regularizer = np.eye(augmented.shape[1], dtype=np.float64) * ridge
    regularizer[-1, -1] = 0.0
    coefficients = np.linalg.solve(
        augmented.T @ augmented + regularizer,
        augmented.T @ target,
    )
    return np.asarray(coefficients, dtype=np.float64)


def _apply_affine(values: FloatArray, coefficients: FloatArray) -> FloatArray:
    original_shape = values.shape
    flattened = values.reshape(values.shape[0], -1)
    augmented = np.concatenate((flattened, np.ones((flattened.shape[0], 1))), axis=1)
    mapped = augmented @ coefficients
    return np.asarray(mapped.reshape(original_shape), dtype=np.float64)


def _layer_cache_nrmse(observed: LayerCache, expected: LayerCache) -> float:
    observed_values = np.concatenate((observed.keys.ravel(), observed.values.ravel()))
    expected_values = np.concatenate((expected.keys.ravel(), expected.values.ravel()))
    return _nrmse(observed_values, expected_values)


def _nrmse(observed: FloatArray, expected: FloatArray) -> float:
    denominator = float(np.linalg.norm(expected))
    difference = float(np.linalg.norm(observed - expected))
    return difference / max(denominator, 1e-12)


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return math.fsum(values) / len(values)


def _rate(values: Sequence[bool]) -> float:
    if not values:
        raise ValueError("rate requires at least one value")
    return sum(values) / len(values)


def _format_report(report: ProbeReport) -> str:
    lines = [
        "KV transfer probe",
        f"same-model max logit error: {report.same_model_max_logit_error:.3e}",
        f"target-cache max logit error: {report.target_cache_max_logit_error:.3e}",
        "direct cache NRMSE by layer: "
        + ", ".join(f"{value:.4f}" for value in report.direct_cache_nrmse_by_layer),
        "mapped cache NRMSE by layer: "
        + ", ".join(f"{value:.4f}" for value in report.mapped_cache_nrmse_by_layer),
        f"changed-layer direct cache NRMSE: {report.transfer.direct_cache_nrmse:.4f}",
        f"changed-layer mapped cache NRMSE: {report.transfer.mapped_cache_nrmse:.4f}",
        f"direct logit NRMSE: {report.transfer.direct_logit_nrmse:.4f}",
        f"mapped logit NRMSE: {report.transfer.mapped_logit_nrmse:.4f}",
        f"direct next-token agreement: {report.transfer.direct_next_token_agreement:.1%}",
        f"mapped next-token agreement: {report.transfer.mapped_next_token_agreement:.1%}",
        f"required controls: {'PASS' if report.passed else 'FAIL'}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the deterministic transfer probe and emit human or JSON evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-prompts", type=int, default=192)
    parser.add_argument("--test-prompts", type=int, default=48)
    parser.add_argument("--shared-layers", type=int, default=1)
    parser.add_argument("--perturbation", type=float, default=0.12)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        report = run_probe(
            seed=cast(int, args.seed),
            train_prompts=cast(int, args.train_prompts),
            test_prompts=cast(int, args.test_prompts),
            shared_layers=cast(int, args.shared_layers),
            perturbation=cast(float, args.perturbation),
        )
    except ValueError as exc:
        parser.error(str(exc))
    if cast(bool, args.as_json):
        payload = asdict(report)
        payload["passed"] = report.passed
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
