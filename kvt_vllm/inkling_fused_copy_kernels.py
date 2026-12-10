"""Three grouped paged-state gather/scatter launches; no token selection."""

import triton
import triton.language as tl


@triton.jit
def paged_copy(packed, metadata, RESTORE: tl.constexpr, BLOCK: tl.constexpr):
    owner = tl.program_id(1)
    meta = metadata + owner * 14
    cache = tl.load(meta + 0).to(tl.pointer_type(tl.bfloat16))
    table = tl.load(meta + 1).to(tl.pointer_type(tl.int64))
    source_offset = tl.load(meta + 2)
    count = tl.load(meta + 3)
    start_token = tl.load(meta + 4)
    first_block = tl.load(meta + 5)
    page_size = tl.load(meta + 6)
    heads = tl.load(meta + 7)
    width = tl.load(meta + 8)
    channel_offset = tl.load(meta + 9)
    stride_block = tl.load(meta + 10)
    stride_head = tl.load(meta + 11)
    stride_token = tl.load(meta + 12)
    stride_channel = tl.load(meta + 13)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = index < count
    token = start_token + index // (heads * width)
    head = (index // width) % heads
    channel = index % width
    physical_block = tl.load(table + token // page_size - first_block, mask=active, other=0)
    native = cache + physical_block * stride_block + head * stride_head + (token % page_size) * stride_token
    native += (channel_offset + channel) * stride_channel
    shared = packed + source_offset + index
    if RESTORE:
        value = tl.load(shared, mask=active, other=0)
        tl.store(native, value, mask=active)
    else:
        value = tl.load(native, mask=active, other=0)
        tl.store(shared, value, mask=active)
