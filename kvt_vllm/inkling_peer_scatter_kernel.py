"""Write one mapped BF16 matrix directly to the eight native-rank arenas."""

import triton
import triton.language as tl


@triton.jit
def scatter(y, pointers, rows: tl.constexpr, width: tl.constexpr, world: tl.constexpr,
            row_offset, replica: tl.constexpr, BLOCK: tl.constexpr):
    rank = tl.program_id(1)
    target = tl.load(pointers+rank).to(tl.pointer_type(tl.bfloat16))
    index = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    active = index < rows*width
    source_width = width if replica else width*world
    source = (index//width)*source_width+index%width
    if not replica:
        source += rank*width
    value = tl.load(y+source, mask=active, other=0)
    tl.store(target+row_offset*width+index, value, mask=active)
