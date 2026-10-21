"""Synthetic LEGACY fixtures written by the OLD writers (run in a SEPARATE process, never next to the new kvt):

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \\
        /home/xiaoqingsun004/kv_cache/tests/golden/K-migrate/make_legacy.py

Writes ``legacy/`` (a miniature legacy root) and ``expect.json`` / ``expect.safetensors`` next to this file:

* maps: three ``TransferMapArtifact`` files through ``mapper.save_mapper_artifact`` (per-head means that differ =
  rwridge-like; uncentered zero means = the KVLingo base, with an MLP residual on one layer; centered with equal means)
  and one ``Glm5Map`` through ``Glm5Map.save``; their old digests and the old apply
  (``map_source_cache_to_target_cache`` / the ``glm5_map.map_cache`` products) on fixed inputs, fp32 and bf16;
* GLM moments: an old ``glm5_map.Moments`` over random features, checkpointed by ``ResumeState.save_tensors`` exactly
  as ``capture_moments`` does, and the old ``solve_base`` maps (nu 2, both index-intercept variants);
* a policy-answers dir: prompt rows, the old ``mixed_thinking_requests`` / ``policy_store_path`` store files (Qwen3-8B
  tokenizer, offline) and a ``policy_answers_manifest``-shaped manifest;
* reason result files at the old ``results_path`` / ``native_results_path`` (first pass + retry, a loser candidate)
  and what old ``reason_ci.discover`` picks; evaluate-benchmark caches through ``cache.ResultCache`` and what old
  ``analysis._rowvals`` selects;
* an old A+LoRA fit (``<name>.lora.safetensors`` + ``.lora.json``) and an old ``sft_small.save_checkpoint`` of a tiny
  Qwen3 model.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LEG = HERE / "legacy"
if LEG.exists():
    shutil.rmtree(LEG)
LEG.mkdir(parents=True)
os.environ["KVT_REASON_ROOT"] = str(LEG / "reason")
os.environ["KVT_CACHE_ROOT"] = str(LEG / "cache")
os.environ["KVT_RESUME_ROOT"] = str(LEG / "resume")
os.environ["KVT_SFT_ROOT"] = str(LEG / "sft1015")
sys.path.insert(0, "/home/xiaoqingsun004/kvt_ref/tools")

from kvt import cache as old_cache  # noqa: E402
from kvt import glm5_map, mapper, reason, resume  # noqa: E402
from kvt.analysis import _rowvals, _want  # noqa: E402

expect: dict = {}
tensors: dict[str, torch.Tensor] = {}
g = torch.Generator().manual_seed(1234)


def rnd(*shape: int, scale: float = 1.0) -> torch.Tensor:
    return (scale * torch.randn(*shape, generator=g)).float()


# ------------------------------------------------------------------------------------------------- transfer maps
S_KV, HD, T_KV, N_SRC, N_TGT, T = 2, 4, 2, 3, 4, 5


def transfer_map(name: str, *, center: str, mlp: bool) -> mapper.TransferMapArtifact:
    layers = []
    for t in range(N_TGT):
        src = (min(N_SRC - 1, t), max(0, t - 1)) if t % 2 else (t % N_SRC,)
        d_in = len(src) * S_KV * HD
        maps = {}
        for kind in ("key", "value"):
            shared = rnd(d_in)
            hm = []
            for h in range(T_KV):
                xm = torch.zeros(d_in) if center == "zero" else shared if center == "equal" else rnd(d_in)
                ym = torch.zeros(HD) if center == "zero" else rnd(HD)
                hm.append(mapper.LinearHeadMap(weights=rnd(d_in, HD, scale=0.3), x_mean=xm, y_mean=ym,
                                               source_layers=src, target_layer=t, target_head=h, kind=kind))
            maps[kind] = tuple(hm)
        key_mlp = mapper.MlpResidual(up=rnd(d_in, 3, scale=0.3), bias=rnd(3), down=rnd(3, T_KV * HD, scale=0.3)) \
            if (mlp and t == 1) else None
        layers.append(mapper.TargetLayerMap(target_layer=t, source_layers=src, key_maps=maps["key"],
                                            value_maps=maps["value"], key_mlp=key_mlp))
    return mapper.TransferMapArtifact(source_model_id="Qwen/Qwen3-1.7B", source_revision="r" * 40,
                                      target_model_id="Qwen/Qwen3-8B", target_revision="s" * 40,
                                      layer_maps=tuple(layers), source_kv_heads=S_KV, head_dim=HD,
                                      metadata={"fit": "ridge_distill", "nrmse": "0.5", "gpu": "NVIDIA H200"})


src_cache = tuple(mapper.CacheLayer(keys=rnd(1, S_KV, T, HD), values=rnd(1, S_KV, T, HD)) for _ in range(N_SRC))
for i, layer in enumerate(src_cache):
    tensors[f"in.k.{i}"], tensors[f"in.v.{i}"] = layer.keys, layer.values
(LEG / "mappers").mkdir()
for name, center, mlp in (("rwlike", "per_head", False), ("kvlingo", "zero", True), ("ridge", "equal", False)):
    art = transfer_map(name, center=center, mlp=mlp)
    path = LEG / "mappers" / f"{name}.safetensors"
    mapper.save_mapper_artifact(art, path)
    loaded = mapper.load_mapper_artifact(path)
    expect[f"digest.{name}"] = loaded.digest()
    for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        cache = tuple(mapper.CacheLayer(keys=c.keys.to(dt), values=c.values.to(dt)) for c in src_cache)
        out = mapper.map_source_cache_to_target_cache(cache, mapper.load_mapper_artifact(path, dtype=dt))
        for t, c in enumerate(out):
            tensors[f"out.{name}.{dt_name}.{t}.k"] = c.keys.float()
            tensors[f"out.{name}.{dt_name}.{t}.v"] = c.values.float()

# a store slot with a manifest row and a selection file (digest lookup by the plotted rows)
store = LEG / "mappers" / "1.7B-to-8B"
store.mkdir()
shutil.copyfile(LEG / "mappers" / "ridge.safetensors", store / "mapper-k8-l0.01-s16-std0-kvx-ridge_distill.safetensors")
json.dump([{"path": "/old/abs/path/mapper-k8-l0.01-s16-std0-kvx-ridge_distill.safetensors",
            "digest": expect["digest.ridge"], "k": 8, "sha256": "x"}], (store / "manifest.json").open("w"))
json.dump({"selected_digest": expect["digest.ridge"], "selected_k": 8, "heldout_nrmse": {"pooled": 0.4},
           "stage2": {"best_step": 3}}, (store / "selection-l0.01-s16-std0-kvx-ridge_distill.json").open("w"))

# ------------------------------------------------------------------------------------------------- Glm5Map
G_SRC, G_TGT, DK, DV, DI, NU = 3, 4, 4, 6, 3, 2
bands = [tuple(sorted(range(G_SRC), key=lambda s, t=t: abs(s - t * (G_SRC - 1) / (G_TGT - 1)))[:NU])
         for t in range(G_TGT)]
weights = {}
for t, _band in enumerate(bands):
    weights[f"{t}.key"] = rnd(NU * DK, DK, scale=0.3)
    weights[f"{t}.value"] = rnd(NU * DV, DV, scale=0.3)
    if t in (1, 3):
        weights[f"{t}.index"] = rnd(NU * (DK + DV), DI, scale=0.3)
        if t == 3:
            weights[f"{t}.index_bias"] = rnd(DI)
glm = glm5_map.Glm5Map("zai-org/GLM-4.7-Flash", "a" * 40, "zai-org/GLM-5.3", "b" * 40, bands, weights,
                       {"fit": "ridge_distill", "nu": str(NU)})
glm.save(LEG / "mappers" / "glm5.safetensors")
glm2 = glm5_map.load(LEG / "mappers" / "glm5.safetensors")
expect["digest.glm5"] = glm2.digest()
feats = {"key": [rnd(T, DK) for _ in range(G_SRC)], "value": [rnd(T, DV) for _ in range(G_SRC)]}
for s in range(G_SRC):
    tensors[f"glm.in.rope_k.{s}"], tensors[f"glm.in.latent.{s}"] = feats["key"][s], feats["value"][s]
for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):   # glm5_map.map_cache products
    f = {k: [v.to(dt) for v in vs] for k, vs in feats.items()}
    w = {k: v.to(dt) for k, v in glm2.weights.items()}
    for t, band in enumerate(glm2.source_layers):
        xk, xv = glm5_map.band_inputs(f, band)
        tensors[f"glm.out.{dt_name}.{t}.rope_k"] = (xk @ w[f"{t}.key"]).float()
        tensors[f"glm.out.{dt_name}.{t}.latent"] = (xv @ w[f"{t}.value"]).float()
        if glm2.has_index(t):
            ix = torch.cat([xk, xv], -1) @ w[f"{t}.index"]
            if f"{t}.index_bias" in w:
                ix = ix + w[f"{t}.index_bias"]
            tensors[f"glm.out.{dt_name}.{t}.index"] = ix.float()

# ------------------------------------------------------------------------------------------------- GLM moments
tgt_dims = [(DK, DV, DI if t in (1, 3) else 0) for t in range(G_TGT)]
acc = glm5_map.Moments(G_SRC, (DK, DV), tgt_dims, "cpu")
for _doc in range(2):
    n = 40
    src = {"key": [rnd(n, DK).bfloat16().float() for _ in range(G_SRC)],
           "value": [rnd(n, DV).bfloat16().float() for _ in range(G_SRC)]}
    tgt = {"key": [rnd(n, DK).bfloat16().float() for _ in range(G_TGT)],
           "value": [rnd(n, DV).bfloat16().float() for _ in range(G_TGT)],
           "index": [rnd(n, DI).bfloat16().float() if t in (1, 3) else None for t in range(G_TGT)]}
    acc.add(src, tgt)
rs = resume.ResumeState("glm4.7-flash", "glm5.3", "glm5_moments-0123456789abcdef",
                        {"kind": "glm5_moments", "moments_key": "0123456789abcdef", "gpu": "cpu"})
rs.save_tensors("moments", {f: getattr(acc, f) for f in glm5_map._MOMENT_FIELDS}, docs_done=2, n=acc.n,
                n_src=acc.n_src, src_dims=list(acc.src_dims), tgt_dims=[list(d) for d in acc.tgt_dims])
ids = ("zai-org/GLM-4.7-Flash", "a" * 40, "zai-org/GLM-5.3", "b" * 40)
for icpt in (False, True):
    base = glm5_map.solve_base(acc, NU, 0.01, ids=ids, index_intercept=icpt)
    expect[f"moments.bands.{icpt}"] = [list(b) for b in base.source_layers]
    for k, v in base.weights.items():
        tensors[f"solve.{icpt}.{k}"] = v.float()

# ------------------------------------------------------------------------------------------------- policy answers
from kvt.chat import QWEN3  # noqa: E402
from kvt.distill import mixed_thinking_requests, natural_policy_stats, policy_store_path  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218",
                                    local_files_only=True)
rows = [{"id": f"row-{i}", "context": f"Context number {i}: the meeting decided to ship the {i}th release.",
         "instruction": "" if i % 3 == 2 else f"Summarize item {i}.", "thinking": i % 2 == 0,
         "family": ["web", "dialogue", "chat"][i % 3]} for i in range(6)]
N_HE, N_TR, CONT = 2, 4, 40
order = list(range(N_HE, N_HE + N_TR)) + list(range(N_HE))      # fit index -> prompt position
prompts, thinking = [], []
for c in order:
    r = rows[c]
    content = r["context"] + "\n\n" + r["instruction"] if r["instruction"] else r["context"]
    prompts.append(tok.encode(QWEN3.head + content, add_special_tokens=False))
    thinking.append(r["thinking"])
tails, reqs = mixed_thinking_requests(tok, prompts, thinking, CONT)
pdir = LEG / "policy_answers" / "8B" / "cap40"
pdir.mkdir(parents=True)
store_files = []
for r in reqs:
    stop = sorted(r["stop_ids"])
    conts = []
    for j, _i in enumerate(r["idx"]):
        n = 3 + 7 * j
        turn = [int(x) for x in torch.randint(100, 5000, (min(n, r["cap"]),), generator=g)]
        if n < r["cap"]:
            turn[-1] = stop[0]
        conts.append(turn)
    path = policy_store_path("8B", r["prefixes"], r["cap"], seed=0, sampling=r["sampling"], stop_ids=r["stop_ids"],
                             item_keys=r["item_keys"])
    rec = {"decode": "8B", "cont_len": r["cap"], "seed": 0, "sampling": r["sampling"], "continuations": conts,
           "stop": stop, "stats": natural_policy_stats(conts, r["cap"], set(stop))}
    (pdir / path.name).write_text(json.dumps(rec))
    corpus_idx = [order[i] for i in r["idx"]]
    store_files.append({"name": path.name, "rows": len(conts), "thinking": bool(r["flag"]), "cont_len": r["cap"],
                        "row_ids": [rows[c]["id"] for c in corpus_idx], "row_corpus_index": corpus_idx,
                        "truncated_from": None})
json.dump({"model": "8B", "n_rows": N_TR + N_HE, "n_train_rows": N_TR, "n_heldout_rows": N_HE, "cap": CONT,
           "store_files": store_files, "seed_rule": "item_seed(seed=0, str(fit index))"},
          (pdir / "manifest.json").open("w"), indent=1)
expect["policy"] = {"rows": rows, "tails": {"think": tails[thinking.index(True)], "nothink": tails[thinking.index(False)]},
                    "files": [f["name"] for f in store_files]}

# ------------------------------------------------------------------------------------------------- reason results
SAMPLING, NOTHINK = reason.SAMPLING, reason.SAMPLING_NOTHINK


def row(i: int, *, fin: bool, text: str, looped: bool = False, max_new: int | None = None, ids: bool = False) -> dict:
    r = {"id": f"q{i}", "arm": "B", "pred": "B" if fin else None, "gold": "B", "correct": fin, "finished": fin,
         "score": None, "looped": looped, "gen_tokens": 7, "think_closed": "</think>" in text, "think_tokens": 3,
         "prompt_tokens": 100 + i, "context_tokens": 80, "text": text, "sampler": "continuous-v1"}
    if max_new is not None:
        r["max_new"] = max_new
    if ids:
        r["gen_ids"] = [11, 12, i]
    r["outcome"] = reason.outcome(r)
    r["correct"] = r["outcome"] == "correct"
    return r


def write(path: Path, header: dict, rows_: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([json.dumps(header)] + [json.dumps(r) for r in rows_]) + "\n")


bench = "quality_d50q10_think"
base_settings = {"bench": bench, "arm": "B", "version": reason.REASON_VERSION, "sampling": SAMPLING, "seed": 0,
                 "max_new": 4096}
texts = {0: "<think>x</think>\n\nAnswer: B<|im_end|>", 1: "<think>long", 2: "<think>y</think>\n\nAnswer: C<|im_end|>",
         3: "<think>loop loop loop"}
first_rows = [row(0, fin=True, text=texts[0]), row(1, fin=False, text=texts[1]), row(2, fin=True, text=texts[2]),
              row(3, fin=False, text=texts[3], looped=True), row(9, fin=True, text=texts[0])]
ns = {**reason.native_settings(base_settings, model="8B"), "batch": 16}
write(reason.native_results_path(bench, "8B", ns), {"settings": ns, "batch": 16, "sampler": "continuous-v1"},
      first_rows)
ns_small = {**reason.native_settings(base_settings, model="8B"), "batch": 8}      # a loser: fewer rows
write(reason.native_results_path(bench, "8B", ns_small), {"settings": ns_small, "batch": 8}, first_rows[:2])
rset = {**base_settings, "retry_of_max_new": 4096, "context_cap": reason.CONTEXT_CAP, "max_new": 8192}
nrs = {**reason.native_settings(rset, model="8B"), "batch": 16}
write(reason.native_results_path(bench, "8B", nrs), {"settings": nrs, "batch": 16},
      [row(1, fin=True, text="<think>z</think>\n\nAnswer: B<|im_end|>", max_new=8000)])
mset = {**base_settings, "arm": "A->B@rc-8660e1807241", "mapper_digest": expect["digest.ridge"]}
mrows = [dict(r, arm="A->B@rc-8660e1807241") for r in first_rows[:3]]
write(reason.results_path(bench, "1.7B", "8B", "A->B@rc-8660e1807241", mset), {"settings": mset}, mrows)
# a traces file of the task split (thinking on: max_new = 1024 + 64), rows with and without gen_ids
tset = {"bench": "quality_task_train", "native": "full", "model": "8B", "version": reason.REASON_VERSION,
        "sampling": SAMPLING, "seed": 0, "max_new": 1088, "batch": 32}
write(reason.native_results_path("quality_task_train", "8B", tset), {"settings": tset},
      [row(0, fin=True, text=texts[0], ids=True), row(1, fin=False, text=texts[1])])

import reason_ci as RC  # noqa: E402

found = RC.discover(bench, "1.7B-8B", first_max_new=4096, seed=0)
expect["discover"] = {arm: {"first": str(Path(f.first).relative_to(LEG)),
                            "retry": str(Path(f.retry).relative_to(LEG)) if f.retry else None}
                      for arm, f in found.items()}
first = reason.read_results(found["B"].first)
retry = reason.read_results(found["B"].retry)
expect["merged_outcomes"] = {i: r["outcome"] for i, r in reason.merge_retry(first, retry).items()}

# ------------------------------------------------------------------------------------------------- choice caches
for model, mid in (("8B", "Qwen/Qwen3-8B"), ("1.7B", "Qwen/Qwen3-1.7B")):
    c = old_cache.native_cache(model, "quality_d50q10_abcd")
    for i in range(4):
        comp = {"benchmark": "quality_d50q10_abcd", "exact_id": f"q{i}", "dtype": "bfloat16",
                "prefill": "amortized-ctx-v1", "arm": "native", "model_id": mid, "model_rev": "r"}
        val = {"choice_nll": [1.0 + i, 0.5, 2.0, 3.0], "predicted": 1, "label": 1 if i != 2 else 0,
               "correct": i != 2, "option_mass": 0.9}
        c.put(old_cache.make_key(comp), comp, val)
    comp = {"benchmark": "quality_d50q10_abcd", "exact_id": "q0", "dtype": "float32", "prefill": "amortized-ctx-v1",
            "arm": "native", "model_id": mid, "model_rev": "r"}   # another dtype: filtered out
    c.put(old_cache.make_key(comp), comp, {"predicted": 0, "label": 1, "correct": False})
    c.flush()
t = old_cache.transfer_cache("1.7B", "8B", "quality_d50q10_abcd")
for i in range(4):
    for dig in (expect["digest.ridge"], "f" * 64):
        comp = {"benchmark": "quality_d50q10_abcd", "exact_id": f"q{i}", "dtype": "bfloat16",
                "prefill": "amortized-ctx-v1", "arm": "A->B(ctx)@rc-8660e1807241", "prefill_id": "Qwen/Qwen3-1.7B",
                "prefill_rev": "r", "decode_id": "Qwen/Qwen3-8B", "decode_rev": "s", "mapper_digest": dig}
        lab = 1 if i != 2 else 0
        pred = 0 if dig != "f" * 64 else 1
        val = {"choice_nll": [0.2, 1.0, 2.0, 3.0], "predicted": pred, "label": lab, "correct": pred == lab}
        t.put(old_cache.make_key(comp), comp, val)
t.flush()
w_nat = _want("quality_d50q10_abcd", True, arm="native", model_id="Qwen/Qwen3-8B")
w_map = _want("quality_d50q10_abcd", True, arm="A->B(ctx)@rc-8660e1807241", mapper_digest=expect["digest.ridge"])
expect["rowvals.native"] = {k: v[0] for k, v in _rowvals(old_cache.native_cache("8B", "quality_d50q10_abcd").path,
                                                         w_nat).items()}
expect["rowvals.map"] = {k: v[0] for k, v in _rowvals(t.path, w_map).items()}

# ------------------------------------------------------------------------------------------------- controls
from safetensors.torch import save_file  # noqa: E402

lroot = LEG / "reason_mappers"
lroot.mkdir()
lora = {}
for li in range(2):
    for proj, (i_, o_) in (("q_proj", (8, 16)), ("down_proj", (24, 8))):
        lora[f"model.layers.{li}.self_attn.{proj}.A" if proj == "q_proj" else f"model.layers.{li}.mlp.{proj}.A"] = \
            rnd(i_, 3)
        lora[f"model.layers.{li}.self_attn.{proj}.B" if proj == "q_proj" else f"model.layers.{li}.mlp.{proj}.B"] = \
            rnd(3, o_)
save_file(lora, str(lroot / "lora_r3_task_quality.lora.safetensors"),
          metadata={"kind": "lora_task", "task": "quality", "rank": "3", "alpha": "3.0", "es_best_step": "10"})
json.dump({"kind": "lora_task", "arm": "A@lora:lora_r3_task_quality", "args": {"rank": 3, "alpha": 3.0},
           "es_best_step": 10, "es_curve": json.dumps({"0": 0.5, "5": 0.4, "10": 0.3}), "lora_sha256": "abc",
           "gpu": "NVIDIA H200", "train_ids": [f"t{i}" for i in range(100)]},
          (lroot / "lora_r3_task_quality.lora.json").open("w"))
json.dump({"kind": "lora_task", "args": {"rank": 3, "alpha": 3.0}, "es_best_step": 0, "selected_step_0": "A",
           "es_curve": json.dumps({"0": 0.5})}, (lroot / "lora_r3_task_qmsum.lora.json").open("w"))

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from kvt import sft_small  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=8, tie_word_embeddings=True)
model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
sft_small.save_checkpoint(model, "q_fkdf_lr5e-06_s0-ep3", {"base": "1.7B", "bench": "qmsum", "epoch": 3}, None, 1.0)
expect["sft_digest"] = sft_small.read_record("q_fkdf_lr5e-06_s0-ep3")["digest"]

from safetensors.torch import save_file as _save  # noqa: E402

_save({k: v.contiguous() for k, v in tensors.items()}, str(HERE / "expect.safetensors"))
(HERE / "expect.json").write_text(json.dumps(expect, indent=1, sort_keys=True))
print("wrote", HERE / "expect.json", len(tensors), "tensors")
