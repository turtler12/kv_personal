"""Wall-time benchmark of the GLM-5 fit at its real sizes (1018): where the time goes, before / after a speedup.

    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_DOMAIN_DIR=... KVT_SELFSTUDY_DIR=... KVT_GLM5_POLICY=... \\
        python tools/glm5_stage2_bench.py --docs 8 [--experts default|eager] [--capture-docs 1] [--out x.json]

Measures, on the run config's real data (sweeps/1018_glm5_sup1k.json):
  * stage 1: one base doc (31,488 tokens) captured at stride 16 on both models (= kvt.glm5_map.capture_moments), and
    the stride-1 held-out NRMSE pass of one doc -> s / doc;
  * stage 2 on the first ``--docs`` train docs (fit order) and held-out docs, inside fp8_input_grads (the fit's
    setting), with a stage-1 map from the captured doc(s): teacher pass (kvt.glm5_map.teacher_logits), held-out
    student pass (no grad), training doc (forward + backward) -> s / doc each, by doc length;
  * the projection: per optimizer step (eff_batch docs, teacher memoised or not), per held-out check (100 docs; the
    first one also computes the 100 teachers), and the fit for N steps.
``--experts eager`` reproduces the pre-2026-10-18 setting (the eager per-expert loop in every stage-2 pass).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _sync() -> None:
    import torch

    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", default="sweeps/1018_glm5_sup1k.json")
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--capture-docs", type=int, default=1)
    ap.add_argument("--capture-chunks", type=int, nargs="+", default=[1024],
                    help="KVT_PREFILL_CHUNK values timed for the stage-1 capture (the first is used for the map)")
    ap.add_argument("--experts", choices=["default", "eager"], default="default")
    ap.add_argument("--steps", type=int, nargs="+", default=[100, 200, 640])
    ap.add_argument("--batched", type=int, nargs="*", default=[],
                    help="also time doc_kl_many with these docs-per-forward (held-out no-grad, train fwd+bwd)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import torch

    from kvt.calibration import select_calibration_tokens
    from kvt.distill import DistillConfig
    from kvt.fp8_grad import experts_implementation, fp8_input_grads
    from kvt.glm5_map import (capture_moments, doc_kl, doc_kl_many, heldout_nrmse, solve_base, stage2_docs,
                              teacher_logits)
    from kvt.registry import load_model, load_tokenizer, resolve
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    cfg = DistillConfig.resolve(rc.stage_configs()[1])
    tok = load_tokenizer("glm4.7-flash")
    src = load_model("glm4.7-flash", device="cuda:0").model.eval()
    tgt = load_model("glm5.3", device="cuda:0").model.eval()
    for m in (src, tgt):
        for p in m.parameters():
            p.requires_grad_(False)
    out: dict = {"experts": a.experts, "experts_impl_loaded": experts_implementation(tgt)}
    dev0 = torch.device("cuda:0")

    # stage 1
    train_tokens, sel_tokens = select_calibration_tokens(rc.calibration_spec(), tok)
    caps = {}
    acc = None
    for ch in a.capture_chunks:
        os.environ["KVT_PREFILL_CHUNK"] = str(ch)
        _sync()
        t0 = time.time()
        got = capture_moments(src, tgt, train_tokens[: a.capture_docs], stride=rc.base.stride, device=dev0,
                              label=f"bench chunk {ch}")
        _sync()
        caps[ch] = (time.time() - t0) / a.capture_docs
        acc = acc or got
        torch.cuda.empty_cache()
    os.environ["KVT_PREFILL_CHUNK"] = str(a.capture_chunks[0])
    cap = caps[a.capture_chunks[0]]
    sp, tp = resolve("glm4.7-flash"), resolve("glm5.3")
    base = solve_base(acc, int(cfg.nu), rc.ridge_lambda, ids=(sp.model_id, sp.revision, tp.model_id, tp.revision),
                      index_intercept=True).to(dev0)
    del acc
    torch.cuda.empty_cache()
    t0 = time.time()
    heldout_nrmse(src, tgt, {"b": base}, sel_tokens[:1], label="bench")
    _sync()
    nr = time.time() - t0
    out["stage1"] = {"doc_tokens": len(train_tokens[0]), "capture_s_per_doc": round(cap, 1),
                     "capture_s_per_doc_by_chunk": {str(k): round(v, 1) for k, v in caps.items()},
                     "peak_gib_after_capture": {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1)
                                                for i in range(torch.cuda.device_count())},
                     "heldout_nrmse_s_per_doc": round(nr, 1),
                     "projected_h": round((len(train_tokens) * cap + len(sel_tokens) * nr) / 3600, 2)}
    print(f"[bench] stage 1: {out['stage1']}", flush=True)

    # stage 2
    tr, he, trc, hec, _st = stage2_docs(cfg, tok, os.environ["KVT_GLM5_POLICY"])
    n = a.docs
    rows = []
    prev = None
    if a.experts == "eager":
        prev = experts_implementation(tgt)
        tgt.set_experts_implementation("eager")
    try:
        with fp8_input_grads(tgt):
            for kind, docs, conts in (("train", tr[:n], trc[:n]), ("heldout", he[:n], hec[:n])):
                for i, (d, c) in enumerate(zip(docs, conts)):
                    _sync()
                    t0 = time.time()
                    teacher = teacher_logits(tgt, d, c).to("cpu")
                    _sync()
                    t_teacher = time.time() - t0
                    t0 = time.time()
                    if kind == "heldout":
                        with torch.no_grad():
                            float(doc_kl(src, tgt, base, d, c, adapters=None, teacher=teacher, train_dev=dev0))
                    else:
                        ad = {(t, k): ((torch.randn(base.weights[f"{t}.{k}"].shape[0], 16, device=dev0) * 0.02)
                                       .requires_grad_(True), torch.zeros(16, base.weights[f"{t}.{k}"].shape[1],
                                                                          device=dev0).requires_grad_(True))
                              for t in range(base.n_target) for k in ("key", "value")}
                        loss = doc_kl(src, tgt, base, d, c, adapters=ad, teacher=teacher, train_dev=dev0)
                        loss.backward()
                    _sync()
                    t_student = time.time() - t0
                    rows.append({"kind": kind, "i": i, "tokens": len(d), "cont": c, "teacher_s": round(t_teacher, 2),
                                 "student_s": round(t_student, 2)})
                    print(f"[bench] {rows[-1]}", flush=True)
                    torch.cuda.empty_cache()
        batched = {}
        with fp8_input_grads(tgt):
            for bsz in a.batched:
                for kind, docs, conts in (("heldout", he[:bsz], hec[:bsz]), ("train", tr[:bsz], trc[:bsz])):
                    ts = [teacher_logits(tgt, d, c).to("cpu") for d, c in zip(docs, conts)]
                    ad = None
                    if kind == "train":
                        ad = {(t, k): ((torch.randn(base.weights[f"{t}.{k}"].shape[0], 16, device=dev0) * 0.02)
                                       .requires_grad_(True), torch.zeros(16, base.weights[f"{t}.{k}"].shape[1],
                                                                          device=dev0).requires_grad_(True))
                              for t in range(base.n_target) for k in ("key", "value")}
                    _sync()
                    t0 = time.time()
                    try:
                        if kind == "heldout":
                            with torch.no_grad():
                                doc_kl_many(src, tgt, base, docs, conts, adapters=None, teachers=ts, train_dev=dev0)
                        else:
                            sum(doc_kl_many(src, tgt, base, docs, conts, adapters=ad, teachers=ts,
                                            train_dev=dev0)).backward()
                        _sync()
                        batched[f"{kind}_b{bsz}"] = {"s_per_doc": round((time.time() - t0) / bsz, 2),
                                                     "mean_tokens": round(statistics.mean(map(len, docs)))}
                    except torch.OutOfMemoryError as e:
                        batched[f"{kind}_b{bsz}"] = {"oom": str(e)[:120]}
                    print(f"[bench] batched {batched}", flush=True)
                    torch.cuda.empty_cache()
        out["batched"] = batched
    finally:
        if prev is not None:
            tgt.set_experts_implementation(prev)
    peak = {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())}
    tr_rows = [r for r in rows if r["kind"] == "train"][1:] or [r for r in rows if r["kind"] == "train"]  # skip warm-up
    he_rows = [r for r in rows if r["kind"] == "heldout"]
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")  # noqa: E731
    # scale the measured docs to the corpus' mean length (teacher ~ tokens, student ~ continuation)
    all_tr_len, all_he_len = statistics.mean(map(len, tr)), statistics.mean(map(len, he))
    t_rate = mean([r["teacher_s"] / r["tokens"] for r in tr_rows + he_rows])
    s_train = mean([r["student_s"] for r in tr_rows])
    s_held = mean([r["student_s"] for r in he_rows])
    teacher_tr, teacher_he = t_rate * all_tr_len, t_rate * all_he_len
    step_nomemo = cfg.eff_batch * (teacher_tr + s_train)
    step_memo = cfg.eff_batch * s_train
    check = len(he) * s_held
    first_check = check + len(he) * teacher_he
    proj = {}
    for steps in a.steps:
        epochs_new = min(1.0, steps * cfg.eff_batch / len(tr))  # with a full teacher memo: one teacher per train doc
        h_memo = (steps * step_memo + epochs_new * len(tr) * teacher_tr + first_check
                  + (steps // cfg.eval_every - 1) * check) / 3600
        h_nomemo = (steps * step_nomemo + first_check + (steps // cfg.eval_every - 1) * check) / 3600
        proj[str(steps)] = {"h_full_teacher_memo": round(h_memo, 1), "h_no_train_memo": round(h_nomemo, 1)}
    out["stage2"] = {"rows": rows, "peak_gib": peak, "teacher_s_per_token": round(t_rate, 5),
                     "train_doc_student_s": round(s_train, 1), "heldout_doc_student_s": round(s_held, 1),
                     "mean_train_doc_tokens": round(all_tr_len), "step_s_no_memo": round(step_nomemo),
                     "step_s_teacher_memoised": round(step_memo), "heldout_check_s": round(check),
                     "first_heldout_check_s": round(first_check), "projection": proj}
    print(json.dumps({k: v for k, v in out["stage2"].items() if k != "rows"}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
