"""Run with the pinned decoder Python to test its actual connector API."""

import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

try:
    import onetriangle_connector as module
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
except ImportError:
    module = None

from cache_exchange import TARGET_MODEL, TARGET_REVISION
from profiles import get_profile


@unittest.skipIf(module is None, "requires the pinned vLLM decoder environment")
class ConnectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        names = [f"model.layers.{index}.self_attn.attn" for index in range(64)]
        spec = FullAttentionSpec(
            block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
        )
        self.cache_config = KVCacheConfig(4, [], [KVCacheGroupSpec(names, spec)])
        self.config = NS(
            kv_transfer_config=KVTransferConfig(
                kv_connector="OneTriangleConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={"shared_storage_path": self.temp.name},
            ),
            cache_config=NS(
                enable_prefix_caching=False, cache_dtype="auto", block_size=16
            ),
            parallel_config=NS(
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                tensor_parallel_size=1,
            ),
            model_config=NS(
                model=TARGET_MODEL,
                revision=TARGET_REVISION,
                dtype=torch.bfloat16,
                quantization=None,
                hf_overrides={},
                hf_config=NS(
                    model_type="qwen3",
                    num_hidden_layers=64,
                    num_key_value_heads=8,
                    head_dim=128,
                    rope_parameters={"rope_type": "default", "rope_theta": 1000000},
                    max_position_embeddings=40960,
                ),
            ),
        )

    def make(self):
        return module.OneTriangleConnector(
            self.config, KVConnectorRole.WORKER, self.cache_config
        )

    def test_accepts_actual_upstream_configuration_types(self):
        self.assertEqual(self.make().block_size, 16)

    def test_cross_family_profiles_bind_geometry_and_parallel_heads(self):
        for name in ("llama8b-to-qwen14b", "llama8b-to-qwen72b"):
            profile = get_profile(name)
            for tp in (1, 2, 4):
                with self.subTest(profile=name, tp=tp):
                    self.config.kv_transfer_config.kv_connector_extra_config.update(
                        profile=name, allow_cuda_ipc=True
                    )
                    self.config.parallel_config.tensor_parallel_size = tp
                    self.config.model_config.model = profile.target_model
                    self.config.model_config.revision = profile.target_revision
                    self.config.model_config.hf_config = NS(
                        model_type=profile.target_type,
                        num_hidden_layers=profile.layers,
                        num_key_value_heads=profile.kv_heads,
                        num_attention_heads=profile.query_heads,
                        hidden_size=profile.head_dim * profile.query_heads,
                        vocab_size=profile.vocab_size,
                        rope_parameters={
                            "rope_type": "default",
                            "rope_theta": profile.rope_theta,
                        },
                        max_position_embeddings=profile.max_position_embeddings,
                    )
                    names = [
                        f"model.layers.{i}.self_attn.attn"
                        for i in range(profile.layers)
                    ]
                    spec = FullAttentionSpec(
                        block_size=16,
                        num_kv_heads=profile.kv_heads // tp,
                        head_size=profile.head_dim,
                        dtype=torch.bfloat16,
                    )
                    self.cache_config = KVCacheConfig(
                        4, [], [KVCacheGroupSpec(names, spec)]
                    )
                    connector = self.make()
                    self.assertEqual(connector.profile, profile)
                    self.assertEqual(connector.tp_size, tp)
                    self.config.model_config.hf_config.num_hidden_layers += 1
                    with self.assertRaises(ValueError):
                        self.make()

    def test_cuda_ipc_requires_an_explicit_boolean_operator_flag(self):
        self.assertFalse(self.make().allow_cuda_ipc)
        extra = self.config.kv_transfer_config.kv_connector_extra_config
        extra["allow_cuda_ipc"] = True
        self.assertTrue(self.make().allow_cuda_ipc)
        extra["allow_cuda_ipc"] = "true"
        with self.assertRaisesRegex(ValueError, "CUDA IPC"):
            self.make()

    def test_accepts_only_the_exact_offline_target_snapshot_path(self):
        cache = Path(self.temp.name) / "hub"
        snapshot = cache / "models--Qwen--Qwen3-32B" / "snapshots" / TARGET_REVISION
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        self.config.model_config.model = str(snapshot)
        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)):
            self.make()
            self.config.model_config.model = str(snapshot.parent / "another-revision")
            with self.assertRaises(ValueError):
                self.make()

    def test_rejects_wrong_model_rope_quantization_and_allocation(self):
        self.config.model_config.model = "another/model"
        with self.assertRaises(ValueError):
            self.make()
        self.config.model_config.model = TARGET_MODEL
        self.config.model_config.hf_config.rope_parameters["rope_theta"] = 10000
        with self.assertRaises(ValueError):
            self.make()
        self.config.model_config.hf_config.rope_parameters["rope_theta"] = 1000000
        self.config.model_config.quantization = "fp8"
        with self.assertRaises(ValueError):
            self.make()
        self.config.model_config.quantization = None
        self.cache_config.kv_cache_groups[0].layer_names.pop()
        with self.assertRaises(ValueError):
            self.make()

    def test_register_rejects_missing_names_and_overlapping_views(self):
        connector = self.make()
        with self.assertRaises(ValueError):
            connector.register_kv_caches({})
        cache = NS(
            ndim=4,
            shape=(4, 8, 16, 256),
            dtype=torch.bfloat16,
            device=NS(type="cuda"),
            stride=lambda: (32768, 4096, 256, 1),
        )
        caches = {
            name: cache for name in self.cache_config.kv_cache_groups[0].layer_names
        }
        connector.register_kv_caches(caches)
        self.assertEqual(len(connector.kv_caches), 64)
        cache.stride = lambda: (1, 1, 1, 1)
        with self.assertRaises(ValueError):
            connector.register_kv_caches(caches)

    def _worker(self):
        connector = self.make()
        connector.kv_caches = {
            name: torch.full((4, 8, 16, 256), 7, dtype=torch.bfloat16)
            for name in self.cache_config.kv_cache_groups[0].layer_names
        }
        connector.bind_connector_metadata(
            module.ImportMetadata(
                [module.ImportRequest("req-1", "a" * 32, 16, [1, 2], list(range(40)))]
            )
        )
        return connector

    def test_bad_safetensor_fails_only_affected_blocks_and_drains_report(self):
        connector = self._worker()
        tensor = torch.zeros(8, 16, 128, dtype=torch.bfloat16)

        def load(root, manifest, index):
            if index == 63:
                raise module.SafetensorError("malformed payload")
            return tensor, tensor

        with (
            patch.object(module, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(module, "read_manifest", return_value={"prefix_length": 16}),
            patch.object(module, "load_layer", side_effect=load),
            patch.object(torch.cuda, "synchronize"),
        ):
            connector.start_load_kv(NS())
        for cache in connector.kv_caches.values():
            self.assertTrue(bool((cache[1] == 0).all()))
            self.assertTrue(bool((cache[[0, 2, 3]] == 7).all()))
        self.assertEqual(connector.get_block_ids_with_load_errors(), {1})
        self.assertEqual(connector.get_block_ids_with_load_errors(), set())

    def test_fatal_cuda_errors_are_not_misreported_as_recoverable_payload_errors(self):
        connector = self._worker()
        tensor = torch.zeros(8, 16, 128, dtype=torch.bfloat16)
        with (
            patch.object(module, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(module, "read_manifest", return_value={"prefix_length": 16}),
            patch.object(module, "load_layer", return_value=(tensor, tensor)),
            patch.object(
                torch.cuda, "synchronize", side_effect=RuntimeError("CUDA fatal")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA fatal"):
                connector.start_load_kv(NS())
        self.assertEqual(connector.get_block_ids_with_load_errors(), set())


if __name__ == "__main__":
    unittest.main()
