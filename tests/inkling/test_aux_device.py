from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_aux_device import capture_pages, slots_for
from kvt_vllm.inkling_worker import InklingWorkerState
from scripts.inkling_fused_io_gate import fixture


@pytest.mark.parametrize("anchor,early", [(5, False), (11, True), (17, True)])
def test_native_auxiliary_reads_only_retained_pages_with_exact_bytes(anchor, early):
    length = 11
    src, _ = fixture(length, True)
    visits, tables = [], {}
    for i in range(48):
        template = src.visits[i % 6]
        v = replace(
            template,
            logical_visit=i,
            physical_layer=i,
            attention_name=f"a{i}",
            convolution_name=f"c{i}",
            kv=template.kv.clone(),
            conv=template.conv.clone(),
        )
        table = torch.arange(1, v.kv.shape[0]).flip(0)
        tables[v.attention_name] = tables[v.convolution_name] = table
        for p in range(length):
            b, slot = table[p // 4], p % 4
            v.kv[b, :, slot, :] = torch.arange(v.kv.shape[-1]) + i + p
            v.conv[b, :, slot, :] = torch.arange(v.conv.shape[-1]) - i - p
        visits.append(v)
    bridge = InklingWorkerState(visits, rank=0, world=1)
    reference = bridge.export_request(tables, length, request_id="test")
    signature = bridge._signature()
    slots, byte_count = slots_for(signature, length, anchor, early)
    packed = torch.full((byte_count // 2,), float("nan"), dtype=torch.bfloat16)

    def tensor(rank, visit, name):
        assert rank == 0
        offset, size, shape = slots[visit, name]
        return packed.narrow(0, offset, size).view(shape)

    arena = SimpleNamespace(slots=slots, tensor=tensor, config=dict(length=length, signature=signature, anchor=anchor))
    capture_pages(bridge, tables, arena)
    assert not packed.isnan().any()
    count = anchor * 6 + 2 if early else (anchor + 1) // 6 * 2
    assert len(slots) == count
    for visit, name in slots:
        assert torch.equal(tensor(0, visit, name), reference["states"][visit]["groups"][name])
