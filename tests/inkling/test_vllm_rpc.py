"""Named worker extension dispatch keeps the native worker and arguments intact."""
import importlib

import pytest

from kvt_vllm.inkling_rpc import WORKER_EXTENSION, InklingRPCWorkerExtension


@pytest.mark.parametrize("name,module,function,args", [
    ("inkling_embeddings", "inkling_training", "embedding_rpc", ([2, 5, 9], 16, "/tmp/capture", "artifact")),
    ("inkling_geometry", "inkling_pilot", "worker_geometry", ("revision",)),
    ("inkling_placement", "inkling_online", "placement_rpc", ()),
    ("inkling_arm_prefill_clock", "inkling_prefill_clock", "arm_worker", ("request", 32768, 32)),
    ("inkling_read_prefill_clock", "inkling_prefill_clock", "read_worker", ("request",)),
])
def test_named_rpc_preserves_worker_arguments_and_return(monkeypatch, name, module, function, args):
    implementation = importlib.import_module("kvt_vllm." + module)
    result, calls = {"verified": True}, []
    monkeypatch.setattr(implementation, function, lambda *values: calls.append(values) or result)
    worker = InklingRPCWorkerExtension()
    assert getattr(worker, name)(*args) is result
    assert calls == [(worker, *args)]
    module_name, class_name = WORKER_EXTENSION.rsplit(".", 1)
    assert getattr(importlib.import_module(module_name), class_name) is InklingRPCWorkerExtension
