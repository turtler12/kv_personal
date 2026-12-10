"""CPU checks for full-byte schedule auditing and lifetime guards."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm import inkling_schedule_parity as audit
from kvt_vllm.inkling_cuda_arena import layout
from kvt_vllm.inkling_live import _slots
from kvt_vllm.inkling_transfer import digest


def target_fixture():
    ids = list(range(9))
    signature = [dict(visit=i, hidden_size=4, heads=2, head_dim=2, kernel_size=3,
                      window=None if i % 6 == 5 else 5) for i in range(48)]
    entry = dict(identity=dict(world=8), signature=signature)
    config = dict(length=len(ids), prefix_sha256=digest(ids), source=entry, target=entry, source_visit_limit=24)
    slots, _ = _slots(config)
    groups = layout(slots)
    tensors = {key: torch.arange((end - start) // 2).to(torch.bfloat16) for key, (start, end) in groups.items()}
    arena = SimpleNamespace(config=config, slots=slots, groups=groups, local_buffer=tensors.__getitem__,
                            ready=lambda role, rank: dict(prefix_length=len(ids), prefix_sha256=digest(ids)))
    return arena, ids, tensors


def test_packed_hash_covers_exact_bf16_bytes_across_chunks():
    tensor = torch.tensor([0, 1, -2, 3.125], dtype=torch.bfloat16)
    expected = hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
    assert audit.packed_sha256(tensor, chunk_bytes=3) == expected
    tensor.view(torch.uint8)[-1] ^= 1
    assert audit.packed_sha256(tensor, chunk_bytes=3) != expected
    with pytest.raises(ValueError, match="BF16"):
        audit.packed_sha256(tensor.float())


def test_all_eight_ranks_all_states_and_final_byte_are_audited():
    arena, ids, tensors = target_fixture()
    before = audit.target_hashes(arena, ids)
    assert len(before) == 8 and all(r['slots'] == 48 * 6 for r in before)
    tensors['target/7'].view(torch.uint8)[-1] ^= 1
    after = audit.target_hashes(arena, ids)
    assert before[:7] == after[:7]
    assert before[7]['packed_bf16_sha256'] != after[7]['packed_bf16_sha256']


def test_missing_slot_spare_capacity_and_wrong_prefix_fail():
    arena, ids, tensors = target_fixture()
    with pytest.raises(ValueError, match="prefix"):
        audit.target_hashes(arena, ids + [9])
    tensors['target/0'] = torch.cat([tensors['target/0'], torch.zeros(1, dtype=torch.bfloat16)])
    with pytest.raises(ValueError, match="spare capacity"):
        audit.target_hashes(arena, ids)
    arena, ids, _ = target_fixture()
    del arena.slots['target/7/47/conv_mlp']
    with pytest.raises(ValueError, match="slot geometry"):
        audit.target_hashes(arena, ids)


def test_donor_trace_requires_complete_tokens_and_depth_on_every_rank():
    traces = [[dict(tokens=8, visits=24), dict(tokens=1, visits=24)] for _ in range(8)]
    assert audit.validate_trace(dict(donor_step_trace=traces), 8, 9, 24) == traces
    traces[7][-1]['visits'] = 48
    with pytest.raises(ValueError, match="logical depth"):
        audit.validate_trace(dict(donor_step_trace=traces), 8, 9, 24)
    with pytest.raises(ValueError, match="missing donor"):
        audit.validate_trace({}, 8, 9, 24)


def test_parallel_failure_waits_for_other_capture_before_returning(monkeypatch):
    head_started, head_done, release = threading.Event(), threading.Event(), threading.Event()
    real_wait = audit.wait

    def join(futures):
        assert len(futures) == 2
        release.set()
        return real_wait(futures)

    monkeypatch.setattr(audit, "wait", join)

    class Mini:
        def call(self, *_):
            assert head_started.wait(2)
            raise RuntimeError("donor failed")

    class Small:
        def call(self, *_):
            head_started.set()
            assert release.wait(2)
            head_done.set()
            return {}

    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(RuntimeError, match="donor failed"):
            audit.capture_pair(pool, Mini(), Small(), {}, {}, concurrent=True)
        assert head_done.is_set()


def test_second_submit_failure_still_joins_first_future(monkeypatch):
    done, release = threading.Event(), threading.Event()
    real_wait = audit.wait

    def join(futures):
        assert len(futures) == 1
        release.set()
        return real_wait(futures)

    monkeypatch.setattr(audit, "wait", join)

    class Mini:
        def call(self, *_):
            assert release.wait(2)
            done.set()
            return {}

    with ThreadPoolExecutor(1) as executor:
        class FailingPool:
            calls = 0

            def submit(self, *args):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("submit failed")
                return executor.submit(*args)

        with pytest.raises(RuntimeError, match="submit failed"):
            audit.capture_pair(FailingPool(), Mini(), None, {}, {}, concurrent=True)
        assert done.is_set()


def test_serial_schedule_is_opening_then_donor():
    calls = []
    small = SimpleNamespace(call=lambda *args: calls.append('head') or {})
    mini = SimpleNamespace(call=lambda *args: calls.append('mini') or dict(donor=True))
    assert audit.capture_pair(None, mini, small, {}, {}, concurrent=False) == dict(donor=True)
    assert calls == ['head', 'mini']


def test_receiver_requires_all_ranks_and_complete_suffix():
    ids, prefix = list(range(16)), 12
    receipts = [dict(rank=rank, prefix_length=prefix, prefix_sha256=digest(ids[:prefix]), prompt_length=len(ids),
                     native_prompt_start=prefix, native_prompt_stop=len(ids), native_tokens_expected=4,
                     native_tokens_scheduled=4, native_tokens_observed=4, prefill_complete=True,
                     native_prefill_chunks=[dict(start=12, stop=16, scheduled=4, observed=4, restored_prefix=True)])
                for rank in range(8)]
    terminal = dict(token_ids=[7], original_prompt_tokens=16, injected_tokens=12,
                    native_prompt_tokens=4, load_receipts=receipts)
    assert len(audit.validate_receiver(terminal, ids, prefix, [7])) == 8
    receipts[7]['native_tokens_observed'] = 3
    with pytest.raises(ValueError, match="incomplete extent"):
        audit.validate_receiver(terminal, ids, prefix, [7])
