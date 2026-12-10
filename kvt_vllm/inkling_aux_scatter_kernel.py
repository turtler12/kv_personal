"""One peer-write launch for all predicted auxiliary global banks and ranks."""

import triton as tr
import triton.language as tl


@tr.jit
def gather_auxiliary(pointers, embeddings, output, row_offset, rows: tl.constexpr, banks: tl.constexpr,
                     BLOCK: tl.constexpr):
    width: tl.constexpr = banks*1024+4608
    embeddings = embeddings.to(tl.pointer_type(tl.bfloat16))
    index = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    row, col = index//width, index % width
    valid = row < rows
    is_bank = col < banks*1024
    bank, within = col//1024, col % 1024
    source = tl.load(pointers+bank*8+within//128, mask=valid & is_bank, other=0)
    source = source.to(tl.pointer_type(tl.bfloat16))
    value = tl.load(source+(row+row_offset)*128+within % 128, mask=valid & is_bank, other=0)
    embedding = tl.load(embeddings+(row+row_offset)*4608+col-banks*1024,
                        mask=valid & ~is_bank, other=0)
    tl.store(output+index, tl.where(is_bank, value, embedding), mask=valid)


@tr.jit
def scatter_auxiliary(values, pointers, row_offset, rows: tl.constexpr, groups: tl.constexpr,
                      BLOCK: tl.constexpr):
    group, rank = tl.program_id(1), tl.program_id(2)
    index = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    row, col = index//128, index % 128
    mask = row < rows
    value = tl.load(values + (row*groups+group)*1024 + rank*128 + col, mask=mask, other=0)
    destination = tl.load(pointers + group*8+rank).to(tl.pointer_type(tl.bfloat16))
    tl.store(destination + (row+row_offset)*128+col, value, mask=mask)
