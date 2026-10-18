"""Which native result file would kvt.reason --batch auto write on this GPU (no generation)."""
import importlib, sys, torch
importlib.import_module("kvt.reason_benches")
R = importlib.import_module("kvt.reason")
from kvt.registry import load_tokenizer
gpu = float(torch.cuda.get_device_properties(0).total_memory)
for model, bench, first, mx in [("32B","zebralogic",4096,8192),("14B","zebralogic",4096,8192),("32B","deveval",1024,4096),
                                ("32B","qmsum",512,1024),("14B","deveval",1024,4096),("14B","qmsum",512,1024)]:
    b = R.REASON_BENCHES[bench]; items = b.load(); tok = load_tokenizer(model)
    pad = max(len(R.build_ids(tok, it, with_context=True, thinking=b.thinking)[0]) for it in items)
    for st_max, retry in ((first, None), (mx, first)):
        s = {"bench": bench, "arm": "B", "version": R.REASON_VERSION, "sampling": R.SAMPLING, "seed": 0, "max_new": st_max}
        if not b.thinking:
            s["thinking"] = False; s["sampling"] = R.SAMPLING_NOTHINK
        if retry:
            s["retry_of_max_new"] = retry; s["context_cap"] = R.CONTEXT_CAP
        nb = R.auto_batch(model, None, pad_to=pad, max_new=st_max, gpu_bytes=gpu)
        ns = {**R.native_settings(s, model=model), "batch": nb}
        p = R.native_results_path(bench, model, ns)
        print(model, bench, st_max, "batch", nb, p.name, "EXISTS" if p.exists() else "new")
