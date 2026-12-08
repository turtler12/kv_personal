"""Same CPU-routed service with independent, packed native head and donor requests."""

from functools import partial
from pathlib import Path

from kvt_vllm import inkling_compact_parallel_timing as packed
from kvt_vllm import inkling_lexical_panel_timing as panel
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_compact_shared import bounded_embeddings
from kvt_vllm.inkling_transfer import digest, file_digest

SCOPE = "lexical-concentration-dev64-packed-concurrent-cold-v1"


def implementation():
    return digest([packed.implementation_sha(), panel.implementation(), file_digest(Path(__file__))])


class BoundedSelectiveWorker(selective.SelectiveWorker):
    embedding_pool = staticmethod(bounded_embeddings)


class Service(selective.Service, packed.Service):
    # The bounded Mini worker supplies the real QKV proof. Small uses the
    # packed connector to verify every opening row from its own native forward.
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        # The bounded path exports only complete global donor KV and the exact
        # 12-token Small opening. No continuing local-window snapshot is needed.
        # Keep the same chunk setting on native controls and mapped suffixes.
        if role == "mini":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_lexical_parallel_timing.BoundedSelectiveWorker"
            settings["kv_transfer_config"]["kv_connector"] = "BoundedSourceConnector"
        settings["max_num_batched_tokens"] = 2048 if role == "mini" else 8192

    def implementation_digest(self):
        return implementation()


def measure(args):
    return panel.measure(
        args, measurement=partial(selective.measure_one, parallel_head=True), identity=implementation, scope=SCOPE
    )


if __name__ == "__main__":
    panel.base.main(service_class=Service, measure_fn=measure, description=__doc__)
