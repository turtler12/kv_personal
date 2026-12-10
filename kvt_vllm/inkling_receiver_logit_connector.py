"""Calibration-only connector releasing each synchronized CPU arena attachment."""

from kvt_vllm.inkling_live_connector import InklingLiveConnector
from kvt_vllm.inkling_receiver_logit_plans import ScopedPlans


class ReceiverLogitConnector(InklingLiveConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.plans = ScopedPlans(self.root, self.identity, self.world)

    def start_load_kv(self, forward_context, **kwargs):
        try:
            return super().start_load_kv(forward_context, **kwargs)
        finally:
            # restore_request synchronizes before returning. Its tensor views
            # are gone here, so unmapping cannot race a GPU copy.
            self.plans.release_views()

    def wait_for_save(self):
        try:
            return super().wait_for_save()
        finally:
            # capture_into likewise synchronizes before publishing completion.
            self.plans.release_views()
