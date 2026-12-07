"""Measure one cold request up to its receiver's completed next-token logits.

The start is taken on the receiver before asking Mini to prefill. The end is
recorded on the receiver's tensor-parallel workers before token sampling.
"""

import os
import time
from pathlib import Path


def clock_domain():
    """Identify receiver processes whose Linux monotonic timestamps can be compared."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        return None
    return f"{boot}/{namespace}" if boot and namespace else None


def _sync_logits(worker, logits):
    import torch
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    with gpu_sync_allowed():
        torch.cuda.synchronize(worker.device)
    # Non-leader ranks may return None when the logits processor gathers on rank 0.
    return isinstance(logits, torch.Tensor) and logits.is_cuda and logits.numel() > 0


def arm_worker(worker, nonce):
    previous = getattr(worker, "_inkling_clock_state", None)
    if previous and previous.get("handle") is not None:
        previous["handle"].remove()
    state = {"rank": int(worker.rank), "nonce": nonce, "domain": clock_domain(),
             "supported": False, "calls": 0, "has_logits": False, "logits_ready_ns": None}
    worker._inkling_clock_state = state

    def after_projection(module, inputs, output):
        state["calls"] += 1
        if state["calls"] != 1:
            return
        try:
            state["has_logits"] = _sync_logits(worker, output)
            state["logits_ready_ns"] = time.monotonic_ns()
        except (ImportError, RuntimeError, ValueError):
            state["supported"] = False

    if nonce and state["domain"]:
        try:
            processor = worker.model_runner.get_model().logits_processor
            state["handle"] = processor.register_forward_hook(after_projection)
            state["supported"] = True
        except (AttributeError, RuntimeError, TypeError):
            pass
    return {k: state[k] for k in ("rank", "nonce", "domain", "supported")}


def read_worker(worker, nonce):
    state = getattr(worker, "_inkling_clock_state", None)
    if not state or nonce != state["nonce"]:
        return {"rank": int(worker.rank), "nonce": nonce, "domain": clock_domain(),
                "supported": False, "calls": 0, "has_logits": False, "logits_ready_ns": None}
    handle = state.pop("handle", None)
    if handle is not None:
        handle.remove()
    worker._inkling_clock_state = None
    return state


def prefill_result(nonce, start_ns, domain, records, world):
    """Return an elapsed duration only for a single proven projection on every rank."""
    basis = "receiver_monotonic_start_to_synchronized_logits"
    reason = None
    if not nonce or not domain or type(start_ns) is not int or start_ns <= 0:
        reason = "receiver clock unavailable"
    elif (world < 1 or len(records) != world
          or any(not isinstance(r, dict) or type(r.get("rank")) is not int for r in records)
          or {r["rank"] for r in records} != set(range(world))):
        reason = "incomplete receiver ranks"
    elif any(r.get("nonce") != nonce or r.get("domain") != domain for r in records):
        reason = "receiver clock domain or request mismatch"
    elif any(r.get("supported") is not True or r.get("calls") != 1 for r in records):
        reason = "expected one synchronized logits projection per rank"
    elif any(type(r.get("logits_ready_ns")) is not int or r["logits_ready_ns"] < start_ns for r in records):
        reason = "invalid projection timestamp"
    elif not any(r.get("has_logits") is True for r in records):
        reason = "no receiver rank produced logits"
    elapsed = None if reason else (max(r["logits_ready_ns"] for r in records) - start_ns) / 1e6
    return {"prefill_to_logits_ms": elapsed, "basis": basis, "reason": reason}
