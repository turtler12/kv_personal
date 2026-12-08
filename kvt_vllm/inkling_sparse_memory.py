"""Keep individual context-bearing donor keys/values at omitted source positions."""

import math
import re
from collections import Counter

import torch

from kvt_vllm.inkling_attention_adapter import ResidentAttention, apply_head_correction
from kvt_vllm.inkling_lexical import ResidentLexical
from kvt_vllm.inkling_worker import _require
from scripts.inkling_lexical_adapter import gather_features


def anchor_positions(ids, head, end, spans, tokenizer, slots):
    """Stratify omitted positions, then choose a content token within each stratum."""
    available = []
    start = head
    for a, b in spans:
        _require(start <= a < b <= end, "invalid evidence spans")
        available.extend(range(start, a))
        start = b
    available.extend(range(start, end))
    _require(available and slots > 0, "need genuinely omitted context")
    freq = Counter(ids[head:end])
    query = set(ids[end:])
    # Cache per token rather than repeatedly decoding a long prompt.
    words = {ids[i]: tokenizer.decode([ids[i]], skip_special_tokens=True).strip() for i in available}

    def importance(i):
        token = ids[i]
        word = words[token]
        literal = any(c.isdigit() for c in word)
        content = any(c.isalnum() for c in word)
        rarity = math.log1p((end - head) / freq[token])
        return content * rarity + 2 * (content and token in query) + 2 * literal + bool(re.search("[A-Z]", word))

    count = min(slots, len(available))
    chosen = []
    for i in range(count):
        group = available[i * len(available) // count : (i + 1) * len(available) // count]
        middle = group[len(group) // 2]
        chosen.append(max(group, key=lambda j: (importance(j), -abs(j - middle))))
    return chosen


class SparseProjection:
    """Apply joint lexical and attention-trained head weights to original, unpooled states."""

    def __init__(self, lexical, attention, baseline, provenance, device):
        self.base = ResidentLexical(lexical, baseline, provenance, device)
        self.corrector = ResidentAttention(attention, self.base)
        _require(self.base.format == "inkling-joint-lexical-kv-v1", "expected joint K/V projection")
        self.digest = self.corrector.adapter_sha256

    def prepare(self, ids, positions):
        self.base.bind(ids)
        pos = torch.tensor(positions, device=self.base.table.device, dtype=torch.long)
        self.lex = gather_features(self.base.table, self.base.ids, pos, self.base.width)

    def predict(self, visit, state, rows):
        key = f"{visit}.{state}"
        weights = self.base.weights[key]
        x = torch.cat([*rows, self.lex], dim=1)
        native_shape = (len(x), 8, 128)
        pred = (x @ weights).bfloat16().float().reshape(native_shape)
        return apply_head_correction(pred, self.corrector.weights[key]).flatten(1)
