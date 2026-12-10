"""CPU mmap lifetime and callback cleanup; physical GPU reload is a separate gate."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_vllm_live import prepared
from test_vllm_map import trained as trained

from kvt_vllm.inkling_live import LiveMapper
from kvt_vllm.inkling_receiver_logit_plans import ScopedPlans
from scripts.inkling_ridge_apply import ResidentRidge


def test_scheduler_releases_real_mmaps_and_can_reopen_for_second_request(trained, tmp_path):
    directory, _, kwargs, owner = prepared(tmp_path, trained)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        LiveMapper(resident, owner, provenance=kwargs["provenance"], batch_rows=2).run("mapped")
    plans = ScopedPlans(tmp_path, kwargs["target_identity"], kwargs["target_identity"]["world"])
    request = SimpleNamespace(
        kv_transfer_params={"inkling_artifact": "arena"}, prompt_token_ids=list(range(14))
    )
    for _ in range(3):
        attached = plans.arena("arena")
        assert len(plans.receipts(request, 9)) == plans.world
        assert not plans.arenas and attached.buffer.closed
        assert not owner.buffer.closed
    request.prompt_token_ids[0] = 999
    attached = plans.arena("arena")
    with pytest.raises(ValueError, match="prefix"):
        plans.receipts(request, 9)
    assert not plans.arenas and attached.buffer.closed
    owner.close()


@pytest.mark.parametrize("method", ["start_load_kv", "wait_for_save"])
@pytest.mark.parametrize("fail", [False, True])
def test_worker_releases_only_after_synchronous_callback_returns(monkeypatch, method, fail):
    events = []

    class CallbackBase:
        def start_load_kv(self, *_args, **_kwargs):
            events.append("synchronized_parent")
            if fail:
                raise RuntimeError("parent failure")
            return 7

        wait_for_save = start_load_kv

    monkeypatch.setitem(
        sys.modules, "kvt_vllm.inkling_live_connector", SimpleNamespace(InklingLiveConnector=CallbackBase)
    )
    path = Path(__file__).parents[2] / "kvt_vllm/inkling_receiver_logit_connector.py"
    spec = importlib.util.spec_from_file_location("isolated_logit_connector_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    connector = object.__new__(module.ReceiverLogitConnector)
    connector.plans = SimpleNamespace(release_views=lambda: events.append("release"))
    args = (None,) if method == "start_load_kv" else ()
    if fail:
        with pytest.raises(RuntimeError, match="parent failure"):
            getattr(connector, method)(*args)
    else:
        assert getattr(connector, method)(*args) == 7
    assert events == ["synchronized_parent", "release"]
