"""FineWeb calibration selection + content-space KV capture.

Lifted logic from the research capture stage: for each calibration document, run the
model with use_cache, strip RoPE off the keys (content space; values untouched),
subsample the sequence by a stride, and stack into a [layers, 1, heads, seq, dim]
tensor. Prefill and decode caches MUST be captured from identical tokens + stride so
their (batch, kv-heads, seq) axes line up for the ridge fit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from .cache_adapter import to_legacy_cache
from .data import load_and_select_dataset_samples, tokenize_samples
from .decode import _torch, model_device, runtime_dtype
from .modeling import QwenRotaryAdapter
from .registry import FINEWEB, DatasetPin


@dataclass(frozen=True, slots=True)
class CalibrationSpec:
    """Calibration selection matching the original config (configs/kv-transfer/*.yaml).

    Defaults reproduce the research fit: 50 train docs (train_prompts) selected from a
    600-candidate deterministic window (requested = train+selection = 75, candidate = 75*8)
    under the DEFAULT namespace, tokenized to exactly 1024 tokens, strided by 4.
    """

    dataset: DatasetPin = FINEWEB
    train_sequences: int = 50          # counts.train_prompts
    selection_prompts: int = 25        # data.selection_prompts (affects candidate window)
    sequence_length: int = 1024        # data.calibration_sequence_length
    capture_stride: int = 4            # transfer.capture_stride
    scan_limit: int = 10_000           # data.scan_limit
    namespace: str = "qwen3-kv-transfer-v1"  # data.py default (original passed none)
    dedupe: bool = False               # drop repeated documents (datasets with one row per question)
    # Chat-format calibration: each sequence = user-turn header + document + end-of-turn + assistant
    # header (Qwen3 template, thinking off), so the mapper sees every chat special token.
    chat_wrap: bool = False

    def key(self) -> str:
        payload = {
            "dataset_id": self.dataset.dataset_id,
            "name": self.dataset.name,
            "split": self.dataset.split,
            "revision": self.dataset.revision,
            "id_key": self.dataset.id_key,
            "train_sequences": self.train_sequences,
            "selection_prompts": self.selection_prompts,
            "sequence_length": self.sequence_length,
            "capture_stride": self.capture_stride,
            "namespace": self.namespace,
        }
        if self.dedupe:  # only non-default fields enter the key, so existing mapper keys are unchanged
            payload["dedupe"] = True
        if self.chat_wrap:
            payload["chat_wrap"] = True
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["dataset"] = asdict(self.dataset)
        out["key"] = self.key()
        return out


def select_calibration_tokens(
    spec: CalibrationSpec, tokenizer: Any
) -> tuple[list[list[int]], list[list[int]]]:
    """Return (train, selection) token batches, disjoint, matching the original pipeline.

    Overscan (requested*8 candidates), tokenize to exact length, take the first
    `requested` = train+selection eligible docs, then split: first train_sequences for
    fitting, next selection_prompts held out for k-selection.
    """

    requested = spec.train_sequences + spec.selection_prompts
    manifest = load_and_select_dataset_samples(
        path=spec.dataset.dataset_id,
        name=spec.dataset.name,
        split=spec.dataset.split,
        count=min(requested * 8, spec.scan_limit),
        text_key=spec.dataset.text_key,
        id_key=spec.dataset.id_key,
        namespace=spec.namespace,
        streaming=True,
        loader_kwargs={"revision": spec.dataset.revision},
        max_rows=spec.scan_limit,
    )
    samples = manifest.samples
    if spec.dedupe:
        seen: set[str] = set()
        samples = tuple(x for x in samples if not (x.content_hash in seen or seen.add(x.content_hash)))
    tokenized = tokenize_samples(
        samples,
        tokenizer,
        sequence_length=spec.sequence_length,
        add_special_tokens=False,
        require_exact_length=True,
    )
    docs = [list(sample.token_ids) for sample in tokenized[:requested]]
    if spec.chat_wrap:  # keep length exact: header + document[:L - header - footer] + footer
        from .benchmarks.spec import CHAT_CLOSE, CHAT_OPEN

        head = tokenizer.encode(CHAT_OPEN, add_special_tokens=False)
        foot = tokenizer.encode(CHAT_CLOSE, add_special_tokens=False)
        body = spec.sequence_length - len(head) - len(foot)
        docs = [head + doc[:body] + foot for doc in docs]
    if len(docs) < requested:
        raise ValueError(
            f"only {len(docs)} calibration docs reached {spec.sequence_length} tokens; "
            f"needed {requested} (raise scan_limit)"
        )
    return docs[: spec.train_sequences], docs[spec.train_sequences : requested]


def capture_content_cache(
    model: Any, token_batches: list[list[int]], *, stride: int, dtype: str
) -> tuple[Any, Any]:
    """Return (keys, values) each shaped [layers, 1, kv_heads, seq_total, head_dim].

    Keys are in content space (RoPE stripped); values are untouched. Captured on the
    model's device, moved to CPU for stacking.
    """

    torch = _torch()
    rotary = QwenRotaryAdapter(model)
    device = model_device(model)
    rt_dtype = runtime_dtype(dtype)
    per_layer_keys: list[list[Any]] = []
    per_layer_values: list[list[Any]] = []
    for tokens in token_batches:
        input_ids = torch.tensor([tokens], device=device, dtype=torch.long)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=True)
        legacy = to_legacy_cache(output.past_key_values)
        positions = torch.arange(input_ids.shape[1], device=device)
        if not per_layer_keys:
            per_layer_keys = [[] for _ in legacy]
            per_layer_values = [[] for _ in legacy]
        for layer_index, (key, value) in enumerate(legacy):
            content_key = rotary.strip_keys(key.float(), positions).to(dtype=rt_dtype)
            per_layer_keys[layer_index].append(content_key[:, :, ::stride, :].cpu())
            per_layer_values[layer_index].append(value.to(dtype=rt_dtype)[:, :, ::stride, :].cpu())
        del input_ids, output, legacy
    keys = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_keys])
    values = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_values])
    return keys, values


# Long-document, in-domain calibration: QuALITY TRAIN articles (disjoint from the validation
# questions we score), 4096-token sequences. Stride 16 keeps the same number of fitted positions
# as the default (50 x 4096 / 16 = 50 x 1024 / 4) and 6 held-out articles keep the stride-1
# selection capture the same size, so memory matches the default fit.
QUALITY_TRAIN = DatasetPin(
    dataset_id="tasksource/QuALITY", name=None, split="train",
    revision="4892b065e6a40f44fa61bc406df4c35fe91e9290", text_key="article",
)
CALIBRATIONS: dict[str, CalibrationSpec] = {
    "fineweb-1k": CalibrationSpec(),
    "quality-4k": CalibrationSpec(dataset=QUALITY_TRAIN, train_sequences=50, selection_prompts=6,
                                  sequence_length=4096, capture_stride=16, scan_limit=2523, dedupe=True),
    # 4x the default's fitted positions (200 vs 50 FineWeb docs, same length/stride): the k-sweep's
    # held-out NRMSE rises from k=2 on (overfitting), i.e. the ridge map is data-limited. 10
    # selection docs keep the stride-1 held-out capture small enough to fit beside 4x train data.
    "fineweb-4x": CalibrationSpec(train_sequences=200, selection_prompts=10),
    # 16x: only practical with the streamed fit (`kvt learn --stream`).
    "fineweb-16x": CalibrationSpec(train_sequences=800, selection_prompts=10),
    "stream-smoke": CalibrationSpec(train_sequences=6, selection_prompts=2),  # end-to-end test only
    # Same 800 FineWeb docs as fineweb-16x, chat-wrapped -> isolates the effect of the format.
    "fineweb-chat-16x": CalibrationSpec(train_sequences=800, selection_prompts=10, chat_wrap=True),
    "chat-smoke": CalibrationSpec(train_sequences=6, selection_prompts=2, chat_wrap=True),
}
DEFAULT_CALIBRATION = "fineweb-1k"
