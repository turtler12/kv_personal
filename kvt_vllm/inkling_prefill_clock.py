"""Measure one cold request up to its receiver's completed next-token logits.

The start is taken on the receiver before asking Mini to prefill. Protocol 2
records the final expected prefill projection, before token sampling. Earlier
chunks only increment a counter; they do not synchronize or take timestamps.
Protocol 1 records are not accepted or reinterpreted by this implementation.
"""

import os
import time
from pathlib import Path

PROTOCOL = 2


def projection_plan(computed_prompt_tokens, batch_tokens):
    """Single-request, uncached native work (full prompt or restored suffix)."""
    if any(type(value) is not int or value <= 0 for value in (computed_prompt_tokens, batch_tokens)):
        raise ValueError("positive integer computed prompt tokens and batch budget required")
    return {"protocol": PROTOCOL, "computed_prompt_tokens": computed_prompt_tokens,
            "batch_tokens": batch_tokens,
            "expected_projection_calls": (computed_prompt_tokens + batch_tokens - 1) // batch_tokens}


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


def arm_worker(worker, nonce, computed_prompt_tokens, expected_projection_calls):
    previous = getattr(worker, "_inkling_clock_state", None)
    if previous and previous.get("handle") is not None:
        previous["handle"].remove()
    state = {"rank": int(worker.rank), "nonce": nonce, "domain": clock_domain(),
             "protocol": PROTOCOL, "computed_prompt_tokens": computed_prompt_tokens,
             "expected_projection_calls": expected_projection_calls, "batch_tokens": None,
             "supported": False, "calls": 0, "has_logits": False, "logits_ready_ns": None,
             "timestamped_projection": None, "error": None}
    worker._inkling_clock_state = state

    def after_projection(module, inputs, output):
        state["calls"] += 1
        if state["calls"] > state["expected_projection_calls"]:
            state.update(supported=False, has_logits=False, logits_ready_ns=None,
                         timestamped_projection=None, error="unexpected extra logits projection")
            return
        if state["calls"] != state["expected_projection_calls"]:
            return
        try:
            state["has_logits"] = _sync_logits(worker, output)
            state["logits_ready_ns"] = time.monotonic_ns()
            state["timestamped_projection"] = state["calls"]
        except (ImportError, RuntimeError, ValueError) as exc:
            state.update(supported=False, error=f"final projection synchronization failed: {type(exc).__name__}")

    if nonce and state["domain"]:
        try:
            scheduler = worker.vllm_config.scheduler_config
            plan = projection_plan(computed_prompt_tokens, scheduler.max_num_batched_tokens)
            if (type(expected_projection_calls) is not int or expected_projection_calls != plan["expected_projection_calls"]
                    or scheduler.max_num_seqs != 1):
                raise ValueError("projection contract disagrees with single-request scheduler")
            state.update(plan)
            processor = worker.model_runner.get_model().logits_processor
            state["handle"] = processor.register_forward_hook(after_projection)
            state["supported"] = True
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            state["error"] = f"unsupported projection contract/hook: {type(exc).__name__}"
    return {k: state[k] for k in ("rank", "nonce", "domain", "supported", "protocol", "computed_prompt_tokens",
                                 "batch_tokens", "expected_projection_calls", "error")}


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


def prefill_result(nonce, start_ns, domain, records, world, *, plan):
    """Accept only the exact v2 final-projection contract on every receiver rank."""
    basis = "receiver_monotonic_start_to_final_expected_synchronized_logits_v2"
    reason = None
    try:
        valid_plan = (type(plan["expected_projection_calls"]) is int
                      and plan == projection_plan(plan["computed_prompt_tokens"], plan["batch_tokens"]))
    except (KeyError, TypeError, ValueError):
        valid_plan = False
    if not nonce or not domain or type(start_ns) is not int or start_ns <= 0:
        reason = "receiver clock unavailable"
    elif not valid_plan:
        reason = "invalid expected projection contract"
    elif (type(world) is not int or world < 1 or not isinstance(records, (list, tuple)) or len(records) != world
          or any(not isinstance(r, dict) or type(r.get("rank")) is not int for r in records)
          or {r["rank"] for r in records} != set(range(world))):
        reason = "incomplete receiver ranks"
    elif any(r.get("nonce") != nonce or r.get("domain") != domain for r in records):
        reason = "receiver clock domain or request mismatch"
    elif any(any(type(r.get(key)) is not int or r.get(key) != value for key, value in plan.items()) for r in records):
        reason = "receiver projection contract or protocol mismatch"
    elif any(r.get("supported") is not True or type(r.get("calls")) is not int
             or r["calls"] != plan["expected_projection_calls"] or type(r.get("timestamped_projection")) is not int
             or r["timestamped_projection"] != plan["expected_projection_calls"] for r in records):
        reason = "missing or unexpected final logits projection"
    elif any(type(r.get("logits_ready_ns")) is not int or r["logits_ready_ns"] < start_ns for r in records):
        reason = "invalid projection timestamp"
    elif not any(r.get("has_logits") is True for r in records):
        reason = "no receiver rank produced logits"
    elapsed = None if reason else (max(r["logits_ready_ns"] for r in records) - start_ns) / 1e6
    return {"prefill_to_logits_ms": elapsed, "basis": basis, "protocol": PROTOCOL, "reason": reason}
