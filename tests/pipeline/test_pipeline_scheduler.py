"""GPU-slot scheduling: lowest aligned block, no co-location, tokens, budgets, starvation guard, moldable steps."""

from __future__ import annotations

from dataclasses import replace

from kvt.pipeline.base import Resources, StepKey
from kvt.pipeline.scheduler import Scheduler


def k(i: int) -> StepKey:
    return StepKey("eval", f"{i:016x}")


def r(gpus: int, **tokens: int) -> Resources:
    return Resources(gpus=gpus, cpu_threads=4, host_ram_gb=8.0, tokens=tokens)


def test_lowest_aligned_then_contiguous_block_and_release() -> None:
    s = Scheduler(8)
    assert s.allocate(k(1), r(1)) == (0,)
    assert s.allocate(k(2), r(2)) == (2, 3)        # aligned: 0-1 stays a pair once GPU 0 frees
    assert s.allocate(k(3), r(4)) == (4, 5, 6, 7)
    assert s.allocate(k(4), r(1)) == (1,)
    s.release(k(2))
    s.release(k(4))
    assert s.allocate(k(5), r(4)) is None          # 1-3 free but not 4 contiguous
    assert s.allocate(k(6), r(3)) == (1, 2, 3)     # no aligned run of 3 free: the lowest contiguous one
    assert s.busy() == set(range(8))
    assert s.allocate(k(7), r(0)) == ()            # CPU steps take no GPU
    assert s.allocate(k(8), r(9)) is None and not s.fits(r(9))


def test_tokens_and_budgets() -> None:
    s = Scheduler(2, cpu_threads=8)
    assert s.allocate(k(1), r(0, io_heavy=1)) == ()
    assert s.allocate(k(2), r(0, io_heavy=1)) == ()
    assert s.allocate(k(3), r(0, io_heavy=1)) is None          # io_heavy capacity 2
    assert s.allocate(k(4), r(0, **{"openrouter:x": 1})) is None  # cpu budget 8 used by two 4-thread steps
    s.release(k(1))
    assert s.allocate(k(4), r(0, **{"openrouter:x": 1})) == ()
    s.release(k(2))
    assert s.allocate(k(5), r(0, **{"openrouter:x": 1})) is None  # one step per endpoint


def test_pick_in_order_and_starvation_guard() -> None:
    now = [0.0]
    s = Scheduler(4, starve_s=100, clock=lambda: now[0])
    s.allocate(k(1), r(1))                                    # GPU 0 busy
    got = s.pick([(k(9), r(4)), (k(2), r(1)), (k(3), r(0))])
    assert [a.key for a in got] == [k(2), k(3)]               # big step does not fit yet; others go
    s.release(k(1))
    now[0] = 50
    got = s.pick([(k(9), r(4)), (k(4), r(1))])                # not starving yet: GPU 0 goes to the small step
    assert [a.key for a in got] == [k(4)]
    now[0] = 200                                              # k9 has waited 200 s > 100 s
    s.release(k(2))
    got = s.pick([(k(9), r(4)), (k(5), r(1)), (k(6), r(0))])
    assert [a.key for a in got] == [k(6)]                     # small GPU steps blocked, CPU steps not
    s.release(k(4))
    got = s.pick([(k(9), r(4)), (k(5), r(1))])
    assert [a.key for a in got] == [k(9)] and s.placed[k(9)].gpus == (0, 1, 2, 3)


def test_adopt_rejects_clashes() -> None:
    s = Scheduler(2)
    s.adopt(k(1), (1,), r(1))
    assert s.allocate(k(2), r(2)) is None
    assert s.allocate(k(3), r(1)) == (0,)
    try:
        s.adopt(k(4), (0,), r(1))
    except ValueError:
        pass
    else:
        raise AssertionError("adopt over a held GPU must fail")


def m(*widths: int) -> Resources:
    alts = tuple(Resources(gpus=w, cpu_threads=4, host_ram_gb=8.0, tp=w) for w in widths)
    return replace(alts[-1], layouts=alts)


def test_moldable_takes_its_share_of_the_free_gpus() -> None:
    s = Scheduler(4)
    s.allocate(k(1), r(1))                                    # a stats step on GPU 0
    got = s.pick([(k(2), m(2, 4))])
    assert got[0].gpus == (2, 3) and got[0].res.tp == 2       # starts now, narrower, not reserving 4
    s.release(k(1))
    got = s.pick([(k(3), m(2, 4))])
    assert got[0].gpus == (0, 1)
    s = Scheduler(4)
    assert s.pick([(k(4), m(2, 4))])[0].gpus == (0, 1, 2, 3)  # alone: the widest
    s = Scheduler(4)
    got = s.pick([(k(5), m(2, 4)), (k(6), m(2, 4))])
    assert [a.gpus for a in got] == [(0, 1), (2, 3)]          # two at once: half each
    s = Scheduler(4)
    s.allocate(k(1), r(1))
    assert s.pick([(k(7), r(4))]) == []                       # not moldable: waits
    s = Scheduler(8)
    got = s.pick([(k(8), m(2, 4, 8)), (k(9), m(2, 4, 8)), (k(10), m(2, 4, 8))])
    assert [a.res.gpus for a in got] == [2, 2, 4]             # shares 8 // 3, 6 // 2, 4 // 1


def test_starving_moldable_blocks_only_below_its_narrowest() -> None:
    now = [0.0]
    s = Scheduler(4, starve_s=100, clock=lambda: now[0])
    s.allocate(k(1), r(1))
    s.adopt(k(2), (2,), r(1))                                 # GPUs 1 and 3 free: no pair
    assert s.pick([(k(9), m(2, 4)), (k(3), r(1))])[0].key == k(3)
    s.release(k(3))
    now[0] = 200
    assert s.pick([(k(9), m(2, 4)), (k(4), r(1))]) == []      # starving at 2 GPUs: 1-GPU steps wait
    s.release(k(2))
    now[0] = 300
    got = s.pick([(k(9), m(2, 4)), (k(4), r(1))])
    assert [(a.key, a.gpus) for a in got] == [(k(9), (2, 3)), (k(4), (1,))]   # narrower now, nothing reserved


def test_a_claim_keeps_a_share_for_the_fit_it_feeds() -> None:
    s = Scheduler(4)
    assert [a.gpus for a in s.pick([(k(1), m(2, 4)), (k(2), r(1))])] == [(0, 1), (2,)]   # a step behind keeps one
    s = Scheduler(4)
    got = s.pick([(k(1), m(2, 4)), (k(2), r(1))], claims={k(2)})
    assert [(a.key, a.gpus) for a in got] == [(k(1), (0, 1)), (k(2), (2,))]   # stats feeding another fit: half each


def test_every_fit_molds_around_fixed_size_steps() -> None:
    """Fits with every degree 1 / 2 / 4: two share 4 GPUs 2+2, one alone takes 4, one beside two 1-GPU evals 2."""
    s = Scheduler(4)
    assert [a.gpus for a in s.pick([(k(1), m(1, 2, 4)), (k(2), m(1, 2, 4))])] == [(0, 1), (2, 3)]
    s = Scheduler(4)
    assert [a.gpus for a in s.pick([(k(1), m(1, 2, 4))])] == [(0, 1, 2, 3)]
    s = Scheduler(4)
    got = s.pick([(k(1), m(1, 2, 4)), (k(2), r(1)), (k(3), r(1))])
    assert [(a.key, a.gpus) for a in got] == [(k(1), (0, 1)), (k(2), (2,)), (k(3), (3,))]
    s = Scheduler(8)
    got = s.pick([(k(1), m(1, 2, 4, 8)), *[(k(i), r(1)) for i in range(2, 52)]])
    assert got[0].res.gpus == 4 and len(got) == 5                          # fixed-size steps keep at most half
    s = Scheduler(4)
    assert [a.gpus for a in s.pick([(k(1), m(1, 2, 4)), (k(2), r(4))])] == [(0, 1, 2, 3)]   # over half: no reserve
