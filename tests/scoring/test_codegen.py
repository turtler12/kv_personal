"""Synthetic, network-free tests for HumanEval/MBPP pass@1 execution."""

from __future__ import annotations

from kvt.scoring import humaneval, mbpp
from kvt.scoring.codegen import program_of, run_program


def test_humaneval_completion_and_full_function() -> None:
    assert humaneval.harness_lock(None) is None
    payload = {"kind": "humaneval", "prompt": "def add(a, b):\n    ", "entry_point": "add",
               "test": "def check(fn):\n    assert fn(2, 3) == 5"}
    assert run_program(program_of("return a + b", payload), payload, timeout_s=2)[0] == "pass"
    assert run_program(program_of("```python\ndef add(a, b):\n    return a - b\n```", payload), payload,
                       timeout_s=2)[0] == "fail"


def test_mbpp_pass_fail_timeout_and_no_network_or_gpu() -> None:
    assert mbpp.harness_lock(None) is None
    payload = {"kind": "mbpp", "test_imports": [], "test_list": ["assert double(4) == 8"]}
    assert run_program("def double(x): return x * 2", payload, timeout_s=2)[0] == "pass"
    assert run_program("def double(x): return x", payload, timeout_s=2)[0] == "fail"
    assert run_program("while True: pass", payload, timeout_s=0.2)[0] == "timeout"
    guarded = {"kind": "mbpp", "test_imports": [],
               "test_list": ["assert network_blocked", "assert process_blocked", "assert gpu_hidden"]}
    code = """\nimport os, socket\ntry:\n    socket.socket()\n    network_blocked = False\nexcept PermissionError:\n    network_blocked = True\ntry:\n    os.system('true')\n    process_blocked = False\nexcept PermissionError:\n    process_blocked = True\ngpu_hidden = os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'none'\n"""
    assert run_program(code, guarded, timeout_s=2)[0] == "pass"
