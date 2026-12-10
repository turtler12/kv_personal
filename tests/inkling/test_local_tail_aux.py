from types import SimpleNamespace

import pytest

from kvt_vllm.inkling_local_tail import AVAILABLE
from kvt_vllm.inkling_local_tail_aux import replaced, validate_convolution_contract
from kvt_vllm.inkling_training import STATES


@pytest.mark.parametrize('anchor,source', [(11, 5), (17, 11)])
def test_native_convolution_fit_covers_every_omitted_late_state(anchor, source):
    maps = {f'{v}.{s}': None for v in range(source+6, 48, 6) for s in ('conv_attn', 'conv_mlp')}
    validate_convolution_contract(anchor, True, SimpleNamespace(source_visit=source, maps=maps))
    assert all(replaced(v, s, anchor, True) for v in range(anchor, 48, 6)
               for s in ('cached_k', 'cached_v', 'conv_attn', 'conv_mlp'))
    assert all(not replaced(v, s, anchor, True) for v in range(anchor, 48, 6)
               for s in ('conv_k', 'conv_v'))
    assert (5, 'conv_k') in AVAILABLE and (5, 'conv_attn') not in AVAILABLE


def test_source_at_auxiliary_boundary_has_not_completed_attention():
    with pytest.raises(ValueError, match='completed exact'):
        validate_convolution_contract(11, True, SimpleNamespace(source_visit=11, maps={}))


def test_missing_new_anchor_convolution_cannot_be_silently_zeroed():
    maps = {f'{v}.{s}': None for v in range(17, 48, 6) for s in ('conv_attn', 'conv_mlp')}
    with pytest.raises(ValueError, match='omits'):
        validate_convolution_contract(11, True, SimpleNamespace(source_visit=5, maps=maps))


def test_all_local_states_remain_mapped_after_exact_early_prefix():
    for v in range(18, 48):
        if v % 6 != 5:
            assert all(not replaced(v, s, 17, True) for s in STATES)
