"""DynamicPrefill: the end-to-end production harness.

Everything this class does is backed by a measured result from the 11-02..11-05
campaign (see FINAL_REPORT.md):

  - chunk 400 tok, doc-level selection (recall .85@8k vs .73 flat@32k)
  - bm25+embed RRF query scoring, options/hints appended (+.04-.09)
  - window <= 16k hard cap (mapper cliff at ~32k: acc -> floor)
  - m128+sink1 production controls on the mapped arm (1M-campaign gates)
  - confidence routing: low selection confidence -> receiver prefills the
    window natively (dyn_native tracked oracle within .03 everywhere, incl.
    the ContractNLI failure where mapped would silently degrade)
  - session index: chunk + BM25 stats + embeddings built once per context,
    reused across questions (~10s at 5M tokens, then ~0.1s/question)

Usage (on a pod):
    from dynamic_harness.dynamic_prefill import DynamicPrefill
    dp = DynamicPrefill(prefill="q25-3B", decode="q25-72B",
                        mapper="~/kvt/mappers/.../mapper-...safetensors",
                        source_device="cuda:0", target_device="cuda:1,2,3,4,5,6,7")
    session = dp.open(context_text)              # or open_docs([(id, text), ...])
    out = session.ask("What is ...?", hints=["option A", "option B"])
    out.text, out.route, out.timing, out.selection
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from kvt import arm as arm_mod
from kvt.mapper import load_mapper_artifact
from kvt.modeling import QwenRotaryAdapter
from kvt.registry import load_model

from .chunking import Chunk, chunk_documents, chunk_text
from .harness import SelectionResult, select_doc_level
from . import embed_sel

MAX_WINDOW = 16_000          # mapper context cliff (FINAL_REPORT part 1, exp 5)
MIN_CONFIDENCE_RATIO = 1.30  # top1/top2 doc-score ratio; below -> native route
                             # (measured: QuALITY median 1.73 & gold 20/20; ContractNLI
                             #  median 1.10 & gold 2/20 - validate_production probe)


@dataclass
class AskResult:
    text: str
    route: str                     # "mapped" | "native_window"
    selection: dict
    timing: dict
    window_tokens: int


@dataclass
class Session:
    dp: "DynamicPrefill"
    chunks: list[Chunk]
    index_seconds: float
    doc_tokens: dict = field(default_factory=dict)

    def ask(self, question: str, hints: list[str] | None = None,
            budget: int = MAX_WINDOW, max_new_tokens: int = 256,
            force_route: str | None = None) -> AskResult:
        return self.dp._ask(self, question, hints or [], min(budget, MAX_WINDOW),
                            max_new_tokens, force_route)


class DynamicPrefill:
    def __init__(self, prefill: str, decode: str, mapper: str,
                 source_device: str = "cuda:0", target_device: str = "cuda:1",
                 embed_model: str = "BAAI/bge-small-en-v1.5",
                 selector: str = "bm25+embed",
                 native_window: int = 128, native_sink: int = 1):
        self.selector = selector
        self.native_window, self.native_sink = native_window, native_sink
        self.source_device = source_device
        self.tid = target_device.split(",")[0]
        print("DynamicPrefill: loading models ...", flush=True)
        a = load_model(prefill, device=source_device)
        b = load_model(decode, device=target_device)
        self.A, self.B, self.tok = a.model.eval(), b.model.eval(), b.tokenizer
        self.artifact = load_mapper_artifact(mapper, device=self.tid)
        self.srope, self.trope = QwenRotaryAdapter(self.A), QwenRotaryAdapter(self.B)
        if "embed" in selector:
            embed_sel.load(embed_model, device=source_device)

    # ---- sessions -------------------------------------------------------
    def open(self, context: str) -> Session:
        return self.open_docs([("ctx", context)])

    def open_docs(self, docs: list[tuple[str, str]]) -> Session:
        t0 = time.perf_counter()
        chunks = chunk_documents(docs, target_tokens=400)
        if "embed" in self.selector:   # warm the embedding cache now, not on Q1
            embed_sel.embed_scores(chunks, "warmup")
        s = Session(self, chunks, time.perf_counter() - t0)
        for c in chunks:
            s.doc_tokens[c.doc_id] = s.doc_tokens.get(c.doc_id, 0) + c.est_tokens
        print(f"session: {len(docs)} docs, {len(chunks)} chunks, "
              f"index {s.index_seconds:.1f}s", flush=True)
        return s

    # ---- internals ------------------------------------------------------
    def _confidence(self, sel: SelectionResult, chunks: list[Chunk]) -> float:
        """top1/top2 doc-score ratio: ~1.0 = selection cannot tell documents
        apart (homogeneous corpus), >1.3 = a clear winner exists."""
        by_doc: dict = {}
        for c, s in zip(chunks, sel.scores):
            if s > 0:
                by_doc[c.doc_id] = by_doc.get(c.doc_id, 0.0) + s
        tops = sorted(by_doc.values(), reverse=True)[:2]
        if not tops:
            return 0.0
        if len(tops) == 1 or tops[1] <= 0:
            return 99.0
        return tops[0] / tops[1]

    def _ask(self, s: Session, question: str, hints: list[str], budget: int,
             max_new_tokens: int, force_route: str | None) -> AskResult:
        timing: dict = {}
        query = question + (" " + " ".join(hints) if hints else "")

        t0 = time.perf_counter()
        sel = select_doc_level(s.chunks, query, budget, selector=self.selector)
        timing["selector_s"] = time.perf_counter() - t0
        conf = self._confidence(sel, s.chunks)
        window = sel.assemble()

        route = force_route or ("mapped" if conf >= MIN_CONFIDENCE_RATIO else "native_window")
        tail_text = f"Question: {question}\nAnswer:"
        ctx_ids = self.tok(f"Document:\n{window}\n\n", return_tensors="pt",
                           add_special_tokens=False).input_ids
        tail_ids = self.tok(tail_text, return_tensors="pt", add_special_tokens=False).input_ids

        with torch.inference_mode():
            if route == "mapped":
                cache, timing2 = self._mapped_cache(ctx_ids)
                timing.update(timing2)
            else:  # receiver prefills the window natively (confidence fallback)
                t0 = time.perf_counter()
                cache = arm_mod.native_prefix_cache(self.B, ctx_ids.to(self.tid))
                torch.cuda.synchronize()
                timing["b_window_prefill_s"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            text = self._greedy(cache, tail_ids, max_new_tokens)
            timing["decode_s"] = time.perf_counter() - t0

        return AskResult(
            text=text, route=route,
            selection={"confidence": round(conf, 3), "selector": self.selector,
                       "selected_tokens": sel.selected_tokens,
                       "retained_fraction": round(sel.retained_fraction, 5),
                       "docs": sorted({c.doc_id for c in sel.selected})[:8]},
            timing={k: round(v, 3) for k, v in timing.items()},
            window_tokens=int(ctx_ids.shape[1]),
        )

    def _mapped_cache(self, ctx_ids: torch.Tensor) -> tuple:
        timing = {}
        replay = min(self.native_window, int(ctx_ids.shape[1]) - 1)
        split = int(ctx_ids.shape[1]) - replay
        t0 = time.perf_counter()
        a_cache = arm_mod.native_prefix_cache(self.A, ctx_ids[:, :split].to(self.source_device))
        torch.cuda.synchronize()
        timing["a_prefill_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        cache = arm_mod.bridge_cache(self.A, self.B, self.artifact, a_cache,
                                     bridge="mapped", source_rope=self.srope,
                                     target_rope=self.trope)
        ids_b = ctx_ids.to(self.tid)
        if self.native_sink > 0:
            native = arm_mod.native_prefix_cache(self.B, ids_b[:, : self.native_sink])
            if hasattr(arm_mod, "splice_native_sink"):
                cache = arm_mod.splice_native_sink(native, cache, self.native_sink)
            else:
                sk = self.native_sink
                cache = tuple(
                    (torch.cat([nk.to(bk.device, bk.dtype), bk[:, :, sk:]], dim=2),
                     torch.cat([nv.to(bv.device, bv.dtype), bv[:, :, sk:]], dim=2))
                    for (nk, nv), (bk, bv) in zip(native, cache))
        if replay > 0:
            cache = arm_mod.run_on_prefix(self.B, ids_b[:, split:], cache).cache
        torch.cuda.synchronize()
        timing["map_s"] = time.perf_counter() - t0
        return cache, timing

    def _greedy(self, cache: tuple, tail_ids: torch.Tensor, max_new: int) -> str:
        out = arm_mod.run_on_prefix(self.B, tail_ids.to(self.tid), cache)
        cache = out.cache
        tokens: list[int] = []
        nxt = int(out.logits.argmax(-1).item())
        eos = set(self.tok.all_special_ids or [])
        for _ in range(max_new):
            if nxt in eos:
                break
            tokens.append(nxt)
            step = arm_mod.run_on_prefix(
                self.B, torch.tensor([[nxt]], device=self.tid), cache)
            cache = step.cache
            nxt = int(step.logits.argmax(-1).item())
        return self.tok.decode(tokens, skip_special_tokens=True).strip()
