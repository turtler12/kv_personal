"""Prepare or run fresh same-host TTFT cells for calibrated deployed keys.

Preparation copies archived source and input bundles. Running requires an
explicit quality gate binding the selected scales, and actual GPU idleness.
Only container IDs created by the existing timing supervisors are cleaned up.
"""

import argparse
import fcntl
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(root, archive, selection):
    root.mkdir(exist_ok=False, parents=True)
    shutil.copytree(archive / "code", root / "code")
    shutil.copyfile(selection, root / "selection.json")
    scales = read(selection)
    assert set(scales) == {str(v) for v in range(5, 48, 6)}
    assert all(r["candidate"] == "baseline" and 0 < r["scale"] < 3 for r in scales.values())
    target = root / "code/kvt_vllm/inkling_compact_fast_timing.py"
    before = sha(target)
    source = target.read_text()
    needle = '                    _require(bool(pred.isfinite().all()), "nonfinite compact projection")'
    assert source.count(needle) == 1
    # QA transform loads BF16 predicted slots, multiplies in FP32, casts to BF16.
    scale_dict = {int(k): float(v["scale"]) for k, v in scales.items()}
    hook = (
        '                    if state == "cached_k":\n'
        "                        pred = (pred.float() * " + repr(scale_dict) + "[visit]).bfloat16()\n"
    )
    target.write_text(source.replace(needle, hook + needle))
    compile(target.read_text(), str(target), "exec")
    runtime = root / "code/kvt_vllm/inkling_linked_anchor_runtime.py"
    runtime_source = runtime.read_text()
    arms = 'for arm in ("timing", "mapped", "evidence_only"):'
    assert runtime_source.count(arms) == 1
    runtime.write_text(runtime_source.replace(arms, 'for arm in ("timing",):'))
    compile(runtime.read_text(), str(runtime), "exec")
    cfg = read(archive / "config.json")
    cfg.update(
        output=str(root),
        code=str(root / "code"),
        profile_timeout_seconds=1500,
        mini_port=19260,
        small_port=19261,
        stock_port=19262,
        stock_case_count=3,
        stock_container_prefix="inkling-plato-stock",
        backend_module="kvt_vllm.inkling_linked_anchor_runtime",
    )
    for length in (131072, 262144):
        out = root / str(length)
        out.mkdir()
        shutil.copyfile(archive / str(length) / "runtime-only.json", out / "runtime-only.json")
    save(root / "config.json", cfg)
    save(
        root / "prepared.json",
        dict(
            selection_sha256=sha(selection),
            source_archive=str(archive),
            archived_mapper_sha256=before,
            patched_mapper_sha256=sha(target),
            runtime_sha256=sha(runtime),
            synthetic_warmups=0,
            phase_order=["native128K", "mapped128K", "native256K", "mapped256K"],
            input_sha256={str(n): sha(root / str(n) / "runtime-only.json") for n in (131072, 262144)},
        ),
    )


def check_gate(root):
    gate = read(root / "quality-gate.json")
    assert gate["quality_at_least_original"] is True
    assert gate["selection_sha256"] == sha(root / "selection.json")
    assert gate["quality_receipt_sha256"] == sha(Path(gate["quality_receipt"]))
    return gate


def run(root):
    cfg, preparation = read(root / "config.json"), read(root / "prepared.json")
    gate = check_gate(root)
    assert preparation["selection_sha256"] == sha(root / "selection.json")
    for path, expected in [
        ("kvt_vllm/inkling_compact_fast_timing.py", "patched_mapper_sha256"),
        ("kvt_vllm/inkling_linked_anchor_runtime.py", "runtime_sha256"),
    ]:
        assert sha(root / "code" / path) == preparation[expected]
    sys.path.insert(0, str(root / "code"))
    from scripts.inkling_compact_timing_runner import gpu_idle
    from scripts.inkling_long_quality_stock import run as stock_run
    from scripts.inkling_selective_timing_runner import run_profile

    with (root / "supervisor.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for length in (131072, 262144):
            out = root / str(length)
            assert sha(out / "runtime-only.json") == preparation["input_sha256"][str(length)]
            bundle = read(out / "runtime-only.json")
            jobs = [j for j in bundle["plan"]["items"] if j["declared_window"] == length]
            assert len(jobs) == 3
            current = dict(
                cfg,
                inputs=str(out / "runtime-only.json"),
                shared_directory="/dev/shm/inkling-plato-" + str(length),
                panel_intent=dict(
                    planned_prompt_ids=[j["uid"] for j in jobs],
                    planned_native_controls=0,
                    planned_selective_requests=3,
                    additional_native_head_captures=3,
                    bounded_donor_forwards=3,
                    planned_candidate_arm="plato-scaled-deployed",
                    max_donor_tokens=1024,
                ),
            )
            spec = dict(length=length, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=8192)
            save(out / "quality-gate.json", gate)
            for name in ("native", "mapped"):
                with Path(cfg["gpu_lock"]).open("a") as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX)
                    if not gpu_idle():
                        raise RuntimeError("GPU owner active; no timing launched")
                    check_gate(root)
                    save(root / "status.json", dict(phase=name, length=length, state="running"))
                    started = time.time()
                    if name == "native":
                        stock_run(current, spec, out, bundle)
                    else:
                        run_profile(current, spec, out)
                        outcome = read(out / "profiles" / str(length) / "outcome.json")
                        assert outcome["status"] == "complete", outcome
                    save(out / (name + "-finished.json"), dict(started=started, ended=time.time()))
        save(root / "status.json", dict(state="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.archive, args.selection)
    else:
        run(args.root)
