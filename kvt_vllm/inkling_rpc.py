"""Named worker RPCs for pinned vLLM without callable/pickle transport.

vLLM mixes this extension into its native worker. RPC payloads contain method
names and ordinary arguments; each method runs the existing implementation on
that same loaded worker without changing model execution or tensor signatures.
"""

WORKER_EXTENSION = "kvt_vllm.inkling_rpc.InklingRPCWorkerExtension"


class InklingRPCWorkerExtension:
    def inkling_embeddings(self, input_ids, stride, directory, artifact):
        from kvt_vllm.inkling_training import embedding_rpc

        return embedding_rpc(self, input_ids, stride, directory, artifact)

    def inkling_geometry(self, revision):
        from kvt_vllm.inkling_pilot import worker_geometry

        return worker_geometry(self, revision)

    def inkling_placement(self):
        from kvt_vllm.inkling_online import placement_rpc

        return placement_rpc(self)

    def inkling_arm_prefill_clock(self, nonce, computed_prompt_tokens, expected_projection_calls):
        from kvt_vllm.inkling_prefill_clock import arm_worker

        return arm_worker(self, nonce, computed_prompt_tokens, expected_projection_calls)

    def inkling_read_prefill_clock(self, nonce):
        from kvt_vllm.inkling_prefill_clock import read_worker

        return read_worker(self, nonce)
