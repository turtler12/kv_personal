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
import re
from dataclasses import asdict, dataclass, replace
from typing import Any

from .cache_adapter import to_legacy_cache
from .data import load_and_select_dataset_samples, tokenize_samples
from .decode import _torch, model_device, runtime_dtype
from .modeling import QwenRotaryAdapter
from .registry import FINEWEB, DatasetPin


@dataclass(frozen=True, slots=True)
class CalibrationSpec:
    """The documents (and their capture) a mapper's BASE fit uses. Every doc-defining field is REQUIRED -- nothing
    about the data is ever assumed (in particular not the capture stride). Prefer building runs through the typed
    ``kvt.runconfig.RunConfig``; this spec is what the mapper store keys on (``key()``).

    Historical note: the original research config was 50 train + 25 selection FineWeb docs x 1024 tokens at
    stride 4 from a 10k-row window (preset ``fineweb-1k`` / ``FINEWEB_1K``).
    """

    train_sequences: int               # fit documents
    selection_prompts: int             # held-out documents for k-selection / NRMSE (also widens the candidate window)
    sequence_length: int               # tokens per document
    capture_stride: int                # every stride-th position of a document is a fit sample
    scan_limit: int                    # rows of the corpus window scanned for eligible documents (NOT in the key)
    dataset: DatasetPin = FINEWEB
    namespace: str = "qwen3-kv-transfer-v1"  # selection namespace (re-seeding appends "-ns<N>")
    dedupe: bool = False               # drop repeated documents (datasets with one row per question)
    # Chat-format calibration: each sequence = user-turn header + document + end-of-turn + assistant
    # header (Qwen3 template, thinking off), so the mapper sees every chat special token.
    chat_wrap: bool = False
    # Store-key tag ONLY: names the LEARNED stage of runs that share these base docs (legacy free text such as
    # "kv-r16-d500-L8k-D8k-v2"; typed RunConfigs generate a collision-proof one). Does not affect the documents.
    tag: str = ""
    # Eligibility length for document selection (0 = sequence_length). When > sequence_length, docs are
    # selected among those reaching draw_length and then truncated to sequence_length -- so a shorter
    # context uses the SAME documents as the longer one (one-variable length contrasts).
    draw_length: int = 0
    # Opt-in SECOND scan window (kvt/fineweb_long.py, e.g. "rows250k-2250k"): cached long FineWeb docs
    # from rows past needle2's protected rows. Its eligible docs are appended AFTER every eligible doc of
    # the primary window [0, scan_limit), ranked by the same selection key -> the first docs are exactly
    # the plain spec's. Empty = primary window only (old behaviour and keys).
    extra_pool: str = ""
    # Task corpora only (kvt/task_corpus.py, dataset kvt-task/<bench>): natural-length documents taken while the
    # running token total stays <= token_cap; sequence_length is then the per-document MAXIMUM (never truncated).
    # 0 = not a task corpus (key unchanged).
    token_cap: int = 0
    # BOS-start families (Mistral 3 `<s>`): every doc = [tokenizer.bos_token_id] + content[:sequence_length - 1].
    # Eligibility is unchanged (the doc set and order are the bos=False ones). False = old behaviour and keys.
    bos: bool = False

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
        if self.tag:
            payload["tag"] = self.tag
        if self.draw_length:
            payload["draw_length"] = self.draw_length
        if self.extra_pool:
            payload["extra_pool"] = self.extra_pool
        if self.token_cap:
            payload["token_cap"] = self.token_cap
        if self.bos:
            payload["bos"] = True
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

    With ``spec.extra_pool``, a primary window short of `requested` eligible docs is first ranked in
    FULL (all scan_limit rows; its eligible order extends the overscanned one, so earlier docs are
    unchanged), then the pool's docs are appended as a second tier in selection-key order (docs whose
    content duplicates a primary-window row are skipped). The pool is only read when needed.
    """

    from .task_corpus import is_task

    if is_task(spec.dataset):  # task-specific corpus: natural-length documents + the bench's val docs
        if spec.bos:
            raise ValueError("bos is implemented for fixed-length corpora only, not task corpora")
        from .task_corpus import select_tokens

        return select_tokens(spec, tokenizer)
    if spec.token_cap:
        raise ValueError("token_cap applies only to task corpora (kvt/task_corpus.py)")
    requested = spec.train_sequences + spec.selection_prompts
    # Candidates are selected BEFORE the exact-length filter, so longer targets need a bigger
    # candidate pool: only a small fraction of FineWeb docs reach e.g. 4096 tokens. Oversample
    # quadratically in length (8x at 1024 -- unchanged from the original pipeline -- 128x at 4096),
    # capped by scan_limit. scan_limit must therefore also grow for long presets (see fineweb_at).
    elig = max(spec.sequence_length, spec.draw_length)  # docs must reach this length to be eligible
    factor = max(1, elig // 1024)
    oversample = 8 if factor == 1 else 8 * factor * factor
    from . import domain, evalmatched

    extra = {}
    count = min(requested * oversample, spec.scan_limit)
    if domain.is_domain(spec.dataset):  # local domain-matched pool (kvt/domain.py; opt-in experiment)
        name = domain.pool_name(spec.dataset)
        pool, n_elig, exact = domain.eligible_records(name, spec.dataset.revision, elig)
        if len(pool) > spec.scan_limit:  # the window = the pool's first scan_limit rows (source order), as for
            pool = pool[:spec.scan_limit]  # FineWeb's streamed window; the selection keys of those rows are unchanged
            n_elig = sum(bool(r["text"]) for r in pool) if exact else len(pool)
        if exact and n_elig < requested:
            raise ValueError(f"only {n_elig} docs of domain pool {name} reach {elig} tokens; needed {requested}")
        extra = {"dataset_loader": lambda *a, **k: pool}
        # Docs below `elig` are blanked (kept rows -> unchanged selection keys), so with exact stored token counts
        # every candidate is eligible: the first `requested` by key ARE the selection (a 2x margin only guards a
        # tokenizer mismatch). This equals ranking the whole pool and length-filtering, minus the tokenisation.
        count = min(2 * requested, n_elig) if exact else min(count, len(pool))
    elif evalmatched.is_evalmatched(spec.dataset):  # local eval-matched long-QA corpus (opt-in experiment)
        pool = evalmatched.records(evalmatched.corpus_name(spec.dataset))
        extra = {"dataset_loader": lambda *a, **k: pool}
        count = min(count, len(pool))  # small finite corpus: rank ALL of it, then the length filter
    if spec.extra_pool and (extra or spec.dataset != FINEWEB):
        raise ValueError(f"extra_pool {spec.extra_pool!r} is a FineWeb-Edu pool; dataset is {spec.dataset.dataset_id}")

    def primary(count: int) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        if not extra:  # HF-streamed corpus (FineWeb): persistent token-count cache, same docs (kvt/tokcache.py)
            from .tokcache import select_primary

            hit = select_primary(spec.dataset, tokenizer, count=count, max_rows=spec.scan_limit,
                                 namespace=spec.namespace, dedupe=spec.dedupe, elig=elig, limit=requested,
                                 allow_empty=bool(spec.extra_pool))
            if hit is not None:
                return hit
        manifest = load_and_select_dataset_samples(
            **extra,
            path=spec.dataset.dataset_id,
            name=spec.dataset.name,
            split=spec.dataset.split,
            count=count,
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
            sequence_length=elig,
            add_special_tokens=False,
            require_exact_length=True,
            allow_empty=bool(spec.extra_pool),
        )
        return samples, tokenized

    samples, tokenized = primary(count)
    if spec.extra_pool and len(tokenized) < requested:
        if count < spec.scan_limit:  # exhaust the whole primary window before the second tier
            samples, tokenized = primary(spec.scan_limit)
        if len(tokenized) < requested:
            tokenized = tokenized + _extra_tier(spec, tokenizer, elig, requested - len(tokenized),
                                                exclude={x.content_hash for x in samples})
    docs = [list(sample.token_ids)[: spec.sequence_length] for sample in tokenized[:requested]]
    from .chat import seq_prefix_ids

    start = seq_prefix_ids(tokenizer)  # GLM: [gMASK] <sop> (position 0 never a raw token); every other family: []
    if start:
        if spec.chat_wrap:
            raise ValueError("chat_wrap carries Qwen3 markup; not for a family with a sequence start")
        docs = [start + doc[: spec.sequence_length - len(start)] for doc in docs]
    if spec.bos:
        docs = _prepend_bos(docs, tokenizer, spec, start)
    if spec.chat_wrap:  # keep length exact: header + document[:L - header - footer] + footer
        from .benchmarks.spec import CHAT_CLOSE, CHAT_OPEN

        head = tokenizer.encode(CHAT_OPEN, add_special_tokens=False)
        foot = tokenizer.encode(CHAT_CLOSE, add_special_tokens=False)
        body = spec.sequence_length - len(head) - len(foot)
        docs = [head + doc[:body] + foot for doc in docs]
    if len(docs) < requested:
        raise ValueError(
            f"only {len(docs)} calibration docs reached {elig} tokens; "
            f"needed {requested} (raise scan_limit{' or extend the extra pool' if spec.extra_pool else ''})"
        )
    return docs[: spec.train_sequences], docs[spec.train_sequences : requested]


def _prepend_bos(docs: list[list[int]], tokenizer: Any, spec: CalibrationSpec, start: list[int]) -> list[list[int]]:
    """``spec.bos``: [bos_token_id] + doc[:sequence_length - 1] for every doc (length stays sequence_length).

    The doc SET and ORDER are exactly the bos=False ones: eligibility above is still computed on the raw content at
    the unchanged threshold ``max(sequence_length, draw_length)`` content tokens (one more than the bos doc needs),
    and the content is only truncated by one token here -- so docs[i][1:] == bos-free docs[i][:sequence_length - 1].
    Refused with chat_wrap (Qwen3 markup), with a family sequence start (GLM's [gMASK] <sop> already opens every
    doc), for a tokenizer without a BOS token (Qwen3), and for content that already starts with the BOS id."""
    if spec.chat_wrap:
        raise ValueError("bos and chat_wrap are mutually exclusive (chat_wrap carries Qwen3 markup)")
    if start:
        raise ValueError(f"bos refused: this family already prepends its own sequence start {start}")
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    bos = getattr(tok, "bos_token_id", None)
    if bos is None:
        raise ValueError(f"bos=True but the tokenizer {type(tok).__name__} has no bos_token_id (e.g. Qwen3): "
                         "leave base.bos False for this family")
    bos = int(bos)
    out = []
    for i, doc in enumerate(docs):
        if doc and int(doc[0]) == bos:
            raise ValueError(f"bos refused: calibration doc {i} content already starts with the BOS id {bos}")
        out.append([bos] + list(doc[: spec.sequence_length - 1]))
    if not all(int(d[0]) == bos and bos not in d[1:2] for d in out):  # guard: exactly one BOS, at position 0
        raise ValueError("bos: a calibration doc does not start with exactly one BOS")
    print(f"[kvt] stage-1 docs: BOS guard OK -- all {len(out)} docs start with exactly one BOS (id {bos})", flush=True)
    return out


def _extra_tier(spec: CalibrationSpec, tokenizer: Any, elig: int, need: int,
                exclude: set[str]) -> tuple[Any, ...]:
    """Up to ``need`` eligible docs of ``spec.extra_pool`` in selection-key order (lazy tokenization)."""
    from .fineweb_long import examples
    from .tokcache import select_pool

    hit = select_pool(spec.extra_pool, spec.dataset, tokenizer, namespace=spec.namespace, elig=elig, need=need,
                      exclude=exclude, dedupe=spec.dedupe)
    if hit is not None:
        return hit

    out: list[Any] = []
    seen = set(exclude)
    chunk: list[Any] = []

    def flush() -> None:
        out.extend(tokenize_samples(chunk, tokenizer, sequence_length=elig, add_special_tokens=False,
                                    require_exact_length=True, allow_empty=True))
        chunk.clear()

    for ex in examples(spec.extra_pool, dataset=spec.dataset, namespace=spec.namespace, min_tokens=elig):
        if ex.content_hash in seen:
            continue
        if spec.dedupe:
            seen.add(ex.content_hash)
        chunk.append(ex)
        if len(chunk) == 32:
            flush()
            if len(out) >= need:
                break
    if chunk:
        flush()
    return tuple(out[:need])


IDENTITY_TOKENS = 256  # a learned-stage doc is "the same document" as a base doc if these prefix tokens match


DOC_OVERLAP = ("exclude", "allow")  # learned-stage docs vs the base fit's docs (see disjoint_docs)


def disjoint_docs(spec: CalibrationSpec, tokenizer: Any, *, length: int, n_train: int, n_heldout: int,
                  dataset: DatasetPin | None = None, draw_length: int = 0,
                  heldout_first: bool = False, overlap: str = "exclude") -> tuple[list[list[int]], list[list[int]]]:
    """(train, held-out) docs for a LEARNED stage (HeteroFold calibration / KVLingo distillation), disjoint
    BY IDENTITY from the base fit's train+selection docs (``spec``), drawn from ``dataset`` (default: the
    base corpus) at ``length`` tokens (eligibility ``max(length, draw_length)``, deterministic order).

    Identity = the first IDENTITY_TOKENS tokens. (Skipping the first train+selection docs by COUNT is only
    correct when the learned stage uses the base's eligibility length; at a different length the two
    orders differ and base docs leak into the learned stage.) With the base's own length this reproduces
    the old skip-by-count split exactly. ``heldout_first`` puts the held-out block before the train block,
    so the held-out set stays fixed as n_train varies (a docs sweep then nests its training sets).

    ``overlap="allow"`` (opt-in; 1013 sweep §4.1): NO exclusion -- the first n_train + n_heldout docs of the corpus
    in selection-key order at ``length`` (eligibility ``max(length, draw_length)``), whether or not they are base
    docs; the base selection is not even computed. Same order / split as the exclude path otherwise.
    """
    if overlap not in DOC_OVERLAP:
        raise ValueError(f"overlap must be one of {DOC_OVERLAP}, got {overlap!r}")
    need = n_train + n_heldout
    if overlap == "allow":
        ds = dataset or spec.dataset
        big = replace(spec, dataset=ds, sequence_length=length, draw_length=draw_length,
                      train_sequences=need, selection_prompts=0, extra_pool=spec.extra_pool if ds == FINEWEB else "")
        pool, _ = select_calibration_tokens(big, tokenizer)
        pool = pool[:need]
        if heldout_first:
            return pool[n_heldout:], pool[:n_heldout]
        return pool[:n_train], pool[n_train:]
    base_tr, base_sel = select_calibration_tokens(spec, tokenizer)
    k = IDENTITY_TOKENS
    base_keys = {tuple(d[:k]) for d in (*base_tr, *base_sel)}
    n_base = len(base_tr) + len(base_sel)
    big = replace(spec, dataset=dataset or spec.dataset, sequence_length=length, draw_length=draw_length,
                  train_sequences=n_base + need, selection_prompts=0,
                  extra_pool=spec.extra_pool if (dataset or spec.dataset) == FINEWEB else "")
    head, _ = select_calibration_tokens(big, tokenizer)
    pool = [d for d in head if tuple(d[:k]) not in base_keys]
    # Fewer than n_base base docs fall in the head when the learned stage's eligibility order differs from the base's
    # (e.g. 16k base, 1k calibration on a small corpus): extend the request until `need` non-base docs are found.
    # A larger request only APPENDS to the head (selection takes a prefix of one key order), so runs that never
    # reached this branch select exactly as before.
    while len(pool) < need:
        big = replace(big, train_sequences=big.train_sequences + need - len(pool))
        try:
            head, _ = select_calibration_tokens(big, tokenizer)
        except ValueError:  # corpus exhausted
            break
        pool = [d for d in head if tuple(d[:k]) not in base_keys]
    if len(pool) < need:
        raise ValueError(f"only {len(pool)} docs disjoint from the base fit; need {n_train} train + {n_heldout} held-out")
    pool = pool[:need]
    if heldout_first:
        return pool[n_heldout:], pool[:n_heldout]
    return pool[:n_train], pool[n_train:]


def split_prefix_continuation(
    doc_tokens: list[int], continuation_len: int
) -> tuple[list[int], list[int], int]:
    """Split one calibration document into (prefix, continuation, split_index).

    The prefix is translated / prefilled; the continuation is the supervised span (the
    decode model's next-token distribution is compared over these positions). The split
    index ``s = len(doc) - continuation_len`` is the handoff point. Shared by every method
    that needs a prefix/continuation split so they agree on the lengths (``ridge_distill``
    uses it now; heterofold's attention-output calibration tail window is the same concept
    and can adopt this helper in a later, coordinated change).
    """

    total = len(doc_tokens)
    if continuation_len < 1 or continuation_len >= total:
        raise ValueError(
            f"continuation_len must satisfy 1 <= continuation_len < {total}, got {continuation_len}"
        )
    split = total - continuation_len
    return doc_tokens[:split], doc_tokens[split:], split


def capture_content_cache(
    model: Any, token_batches: list[list[int]], *, stride: int, dtype: str, device: Any = "cpu",
    allocate: Any = None,
) -> tuple[Any, Any]:
    """Return (keys, values) each shaped [layers, 1, kv_heads, seq_total, head_dim].

    Keys are in content space (RoPE stripped); values are untouched. Captured on the
    model's device and written straight into preallocated tensors on ``device`` (default CPU; each document's
    strided slice lands at its offset along the sequence axis), so host RAM peaks at the
    final capture size -- not the ~2.5x of the former per-layer list + torch.cat +
    torch.stack. The values (and their order) are identical to that former construction.

    ``allocate(shape, dtype) -> (keys, values)`` (optional) supplies the output tensors instead (e.g. file-backed
    capture-store tensors, :mod:`kvt.capstore`). The forward keeps only the last position's logits
    (``logits_to_keep=1``): only the cache is used, and a full [seq, vocab] logits tensor is ~10-20 GB at 32k.
    """

    torch = _torch()
    if not token_batches:
        raise ValueError("capture_content_cache needs at least one token batch")
    if stride <= 0:
        raise ValueError("stride must be positive")
    rotary = QwenRotaryAdapter(model)
    model_dev = model_device(model)
    rt_dtype = runtime_dtype(dtype)
    kept = [len(range(0, len(tokens), stride)) for tokens in token_batches]  # == len(x[::stride])
    seq_total = sum(kept)
    keys = values = None
    offset = 0
    for tokens, n_kept in zip(token_batches, kept):
        input_ids = torch.tensor([tokens], device=model_dev, dtype=torch.long)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        legacy = to_legacy_cache(output.past_key_values)
        positions = torch.arange(input_ids.shape[1], device=model_dev)
        if keys is None:
            batch, heads, _seq, dim = (int(v) for v in legacy[0][0].shape)
            shape = (len(legacy), batch, heads, seq_total, dim)
            if allocate is not None:
                keys, values = allocate(shape, rt_dtype)
            else:
                keys = torch.empty(shape, dtype=rt_dtype, device=device)
                values = torch.empty(shape, dtype=rt_dtype, device=device)
        if len(legacy) != keys.shape[0]:
            raise RuntimeError("layer count changed between calibration documents")
        for layer_index, (key, value) in enumerate(legacy):
            content_key = rotary.strip_keys(key.float(), positions).to(dtype=rt_dtype)
            keys[layer_index, :, :, offset:offset + n_kept, :].copy_(content_key[:, :, ::stride, :])
            values[layer_index, :, :, offset:offset + n_kept, :].copy_(
                value.to(dtype=rt_dtype)[:, :, ::stride, :]
            )
            del content_key
        offset += n_kept
        del input_ids, output, legacy
    return keys, values


def fineweb_at(length: int, *, stride: int, train_sequences: int, selection_prompts: int,
               scan_limit: int) -> CalibrationSpec:
    """FineWeb-Edu documents at ``length`` tokens. Every field explicit (the old version derived the stride as
    length // 256 and the scan window as length // 1024 * 10k silently; the presets below spell those out)."""

    return CalibrationSpec(sequence_length=length, capture_stride=stride, train_sequences=train_sequences,
                           selection_prompts=selection_prompts, scan_limit=scan_limit)


# The original research calibration: 50 train + 25 selection FineWeb-Edu docs x 1024 tokens, stride 4, 10k rows.
FINEWEB_1K = fineweb_at(1024, stride=4, train_sequences=50, selection_prompts=25, scan_limit=10_000)
NAMESPACE = FINEWEB_1K.namespace


def _evalmatched_pin(name: str) -> DatasetPin:
    from .evalmatched import pin

    return pin(name)


def _domain_pin(name: str) -> DatasetPin:
    from .domain import pin

    return pin(name)


class _Calibrations(dict):
    """Preset table that also resolves ``fineweb-<L>k-<tag>`` on demand: the named preset's base
    docs with a store-key-only ``tag`` (CalibrationSpec.tag), so learned-stage variants (e.g. KVLingo
    rank/doc sweeps ``fineweb-1k-kv-r4-d200``) get their own mapper slot without a code edit."""

    def __missing__(self, name: str) -> CalibrationSpec:
        # Registered typed run configs (kvt/runconfig.py register): "rc-<run_hash>" -> that run's spec.
        if isinstance(name, str) and name.startswith("rc-"):
            from .runconfig import load_registered

            spec = load_registered(name).calibration_spec()
            self[name] = spec
            return spec
        # Longest existing preset P with name == P + "-" + tag (P is a base fineweb-* preset that has
        # no tag of its own): same base docs as P, store-key-only tag.
        # Leading STRUCTURAL tokens right after the base change the docs for real (and the key):
        #   -s<N> capture stride, -n<N> train docs, -sel<N> selection docs, -ns<N> re-seeded doc set
        #   (namespace), -t<N> truncate the same docs to N k tokens, -x append the long-doc extra pool
        #   (kvt/fineweb_long.py DEFAULT_POOL) as a second tier after the primary window.
        # Everything from the first non-structural token on is the store-key-only tag.
        if isinstance(name, str):
            bases = [k for k in list(self) if name.startswith(k + "-") and not self[k].tag]
            if bases:
                base = max(bases, key=len)
                spec = self[base]
                toks = name[len(base) + 1:].split("-")
                while toks:
                    if toks[0] == "x":
                        from .fineweb_long import DEFAULT_POOL

                        spec = replace(spec, extra_pool=DEFAULT_POOL)
                        toks.pop(0)
                        continue
                    m = re.fullmatch(r"(sel|ns|s|n|t)(\d+)", toks[0])
                    if not m:
                        break
                    kind, val = m.group(1), int(m.group(2))
                    spec = (replace(spec, capture_stride=val) if kind == "s" else
                            replace(spec, train_sequences=val) if kind == "n" else
                            replace(spec, selection_prompts=val) if kind == "sel" else
                            # -t<N>: truncate the SAME docs to N k tokens (stride unchanged)
                            replace(spec, draw_length=max(spec.draw_length, spec.sequence_length),
                                    sequence_length=val * 1024) if kind == "t" else
                            replace(spec, namespace=f"{spec.namespace}-ns{val}"))
                    toks.pop(0)
                if toks:
                    spec = replace(spec, tag="-".join(toks))
                self[name] = spec
                return spec
        raise KeyError(name)


CALIBRATIONS: dict[str, CalibrationSpec] = _Calibrations({
    "fineweb-1k": FINEWEB_1K,
    # FineWeb-Edu at longer contexts (same corpus) -- sweep the HeteroFold calibration length by
    # picking a longer preset: `kvt learn --map-method heterofold --calibration fineweb-4k ...`.
    # Longer presets scan more documents to find enough that reach the target length; very long
    # presets may run out of eligible FineWeb docs (learn raises a clear error if so).
    "fineweb-2k": fineweb_at(2048, stride=8, train_sequences=50, selection_prompts=12, scan_limit=20_000),
    "fineweb-4k": fineweb_at(4096, stride=16, train_sequences=50, selection_prompts=6, scan_limit=40_000),
    "fineweb-8k": fineweb_at(8192, stride=32, train_sequences=50, selection_prompts=6, scan_limit=80_000),
    # 16k scans up to 160k FineWeb rows -- still below needle2's 200k haystack offset (no overlap).
    "fineweb-16k": fineweb_at(16384, stride=64, train_sequences=50, selection_prompts=6, scan_limit=160_000),
    # stride control: same 16k docs, 4x denser capture (1024 fitted positions/doc, 64 under 1k tokens)
    "fineweb-16k-s16": fineweb_at(16384, stride=16, train_sequences=50, selection_prompts=6, scan_limit=160_000),
    # 32k: primary scan capped at 160k rows (fineweb_at's default 320k would cross needle2's protected
    # rows [200k, 250k)); [0, 160k) holds 64 docs >= 32,768 tokens. Use with -x (e.g. fineweb-32k-s16-x,
    # 2,048 fitted positions/doc) so larger doc counts draw from the long-doc extra pool.
    "fineweb-32k": fineweb_at(32768, stride=128, train_sequences=50, selection_prompts=6, scan_limit=160_000),
    # sample-count control at 4k: 200 docs at stride 16 -> ~51k fitted positions (= fineweb-16k-s16)
    "fineweb-4k-n200": fineweb_at(4096, stride=16, train_sequences=200, selection_prompts=6, scan_limit=40_000),
    # 4x the default's fitted positions (200 vs 50 FineWeb docs, same length/stride): the k-sweep's
    # held-out NRMSE rises from k=2 on (overfitting), i.e. the ridge map is data-limited. 10
    # selection docs keep the stride-1 held-out capture small enough to fit beside 4x train data.
    # n_train doc-count sweep at the default 1024 context (same FineWeb corpus, stride 4): vary only
    # the number of training documents. fineweb-1k == n50. (Used by the archived archive/tools/ntrain_sweep.py.)
    "fineweb-n100": replace(FINEWEB_1K, train_sequences=100),
    "fineweb-n200": replace(FINEWEB_1K, train_sequences=200),
    "fineweb-n400": replace(FINEWEB_1K, train_sequences=400, scan_limit=20_000),
    # Learned-stage doc-count sweep on the standard fineweb-1k base (same 50 base docs, 1024 ctx);
    # only the store key differs. Pair with --attn-cal-train N (heterofold) / --distill-docs N.
    "fineweb-1k-docs200": replace(FINEWEB_1K, tag="docs200"),
    "fineweb-1k-docs500": replace(FINEWEB_1K, tag="docs500"),
    "fineweb-1k-docs1000": replace(FINEWEB_1K, tag="docs1000"),
    "fineweb-n500": replace(FINEWEB_1K, train_sequences=500, scan_limit=20_000),
    "fineweb-n1000": replace(FINEWEB_1K, train_sequences=1000, scan_limit=40_000),
    "fineweb-4x": replace(FINEWEB_1K, train_sequences=200, selection_prompts=10),
    # 16x: only practical with the streamed fit (`kvt learn --stream`).
    "fineweb-16x": replace(FINEWEB_1K, train_sequences=800, selection_prompts=10),
    "stream-smoke": replace(FINEWEB_1K, train_sequences=6, selection_prompts=2),  # end-to-end test only
    # Same 800 FineWeb docs as fineweb-16x, chat-wrapped -> isolates the effect of the format.
    "fineweb-chat-16x": replace(FINEWEB_1K, train_sequences=800, selection_prompts=10, chat_wrap=True),
    "chat-smoke": replace(FINEWEB_1K, train_sequences=6, selection_prompts=2, chat_wrap=True),
    # Pipeline control only (tools/identity_mapper.py): store slot for an exact identity mapper A == A.
    "identity-control": replace(FINEWEB_1K, tag="identity-control"),
    # PER-BENCHMARK eval-matched corpora (the intended design): each long-QA benchmark's mapper is fit only on
    # that benchmark's own non-eval documents (kvt/evalmatched.py). Same 2048-token prefixes, stride 2.
    # Docs = min(available, FineWeb sibling's 50 base + 6 selection); 2048 tokens at stride 2 = 1024 samples/doc,
    # the same per-doc and total sample count as the fineweb-16k-s16 sibling. BAMBOO has only 24 eligible papers.
    "evalmatched-quality": CalibrationSpec(dataset=_evalmatched_pin("quality"), scan_limit=10_000, sequence_length=2048, capture_stride=2,
                                           train_sequences=50, selection_prompts=6),
    "evalmatched-contractnli": CalibrationSpec(dataset=_evalmatched_pin("contractnli"), scan_limit=10_000, sequence_length=2048,
                                               capture_stride=2, train_sequences=50, selection_prompts=6),
    "evalmatched-bamboo": CalibrationSpec(dataset=_evalmatched_pin("bamboo"), scan_limit=10_000, sequence_length=2048, capture_stride=2,
                                          train_sequences=20, selection_prompts=4),
    # LongHealth 2-fold patient split (kvt/evalmatched.py): 49 / 54 windows of 2048 tokens -> 43 + 6 for BOTH folds.
    "evalmatched-longhealth_f1": CalibrationSpec(dataset=_evalmatched_pin("longhealth_f1"), scan_limit=10_000, sequence_length=2048,
                                                 capture_stride=2, train_sequences=43, selection_prompts=6),
    "evalmatched-longhealth_f2": CalibrationSpec(dataset=_evalmatched_pin("longhealth_f2"), scan_limit=10_000, sequence_length=2048,
                                                 capture_stride=2, train_sequences=43, selection_prompts=6),
})

# DOMAIN-MATCHED corpora (kvt/domain.py; opt-in experiment "does the training-document distribution matter?"):
# each preset is its FineWeb sibling with ONLY the corpus swapped -- identical doc counts (50 train + 6 selection),
# tokens per doc, eligibility length, capture stride, namespace and scan_limit; extra_pool (a FineWeb-only
# second tier) is dropped. Learned stages (HeteroFold calibration, KVLingo distillation; sweep suffixes
# `-hf-...` / `-kv-...` via the resolver) draw from the SAME domain pool (evalmatched.is_evalmatched admits it).
DOMAIN_POOLS = ("gutenberg-fiction", "atticus-contracts",  # the experiment's pools
                "gutenberg-scifi", "gutenberg-sff", "contracts")  # earlier, narrower pools (unused)
DOMAIN_SIBLINGS = {16: "fineweb-16k-s16", 32: "fineweb-32k-s16-x"}
for _pool in DOMAIN_POOLS:
    for _L, _sib in DOMAIN_SIBLINGS.items():
        CALIBRATIONS[f"domain-{_pool}-{_L}k-s16"] = replace(CALIBRATIONS[_sib], dataset=_domain_pin(_pool),
                                                            extra_pool="")
# The one preset whose eval arms are UNLABELLED ("A->B" instead of "A->B@<preset>") in the result caches -- a
# historical cache-key convention (kvt/evaluate_benchmark.py arm labels), NOT a default: every entry point requires
# an explicit --calibration / RunConfig.
DEFAULT_CALIBRATION = "fineweb-1k"
