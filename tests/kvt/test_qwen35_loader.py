"""CPU-only tests for Qwen3.5-9B / Qwen3.8-27B registration and text-only loading."""

from __future__ import annotations

import sys
import types
import unittest
from dataclasses import replace
from unittest import mock

from kvt.modeling import infer_model_shape
from kvt.qwen35_loader import (
    TOKENIZER_MODEL_ID,
    TOKENIZER_REVISION,
    expected_geometry,
    load_qwen35_text,
    require_transformers,
    validate_geometry,
)
from kvt.registry import CUSTOM_LOADERS, REGISTRY, load_model, load_tokenizer, resolve, split_pair


def _text_config(name: str) -> types.SimpleNamespace:
    spec = resolve(name)
    geometry = expected_geometry(spec)
    layer_types = [
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(geometry.layers)
    ]
    return types.SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=geometry.layers,
        hidden_size=geometry.hidden_size,
        num_attention_heads=geometry.attention_heads,
        num_key_value_heads=geometry.kv_heads,
        head_dim=geometry.head_dim,
        linear_num_key_heads=geometry.linear_num_key_heads,
        linear_num_value_heads=geometry.linear_num_value_heads,
        linear_key_head_dim=geometry.linear_key_head_dim,
        linear_value_head_dim=geometry.linear_value_head_dim,
        linear_conv_kernel_dim=geometry.linear_conv_kernel_dim,
        max_position_embeddings=geometry.max_position_embeddings,
        vocab_size=geometry.vocab_size,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": geometry.rope_theta,
            "partial_rotary_factor": geometry.rotary_dim / geometry.head_dim,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
        layer_types=layer_types,
    )


class RegistryTest(unittest.TestCase):
    def test_official_pins_and_custom_loader(self) -> None:
        source = REGISTRY["qwen35-9B"]
        receiver = REGISTRY["qwen38-27B"]
        self.assertEqual(source.model_id, "Qwen/Qwen3.5-9B")
        self.assertEqual(source.revision, "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
        self.assertEqual(receiver.model_id, "Qwen/Qwen3.8-27B")
        self.assertEqual(receiver.revision, "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
        self.assertEqual(CUSTOM_LOADERS["qwen35-9B"], "qwen35_text")
        self.assertEqual(CUSTOM_LOADERS["qwen38-27B"], "qwen35_text")
        self.assertEqual(split_pair("qwen35-9B-to-qwen38-27B"), ("qwen35-9B", "qwen38-27B"))

    def test_registry_tokenizer_dispatches_both_arms_to_receiver(self) -> None:
        marker = object()
        with mock.patch("kvt.qwen35_loader.load_tokenizer", return_value=marker) as factory:
            self.assertIs(load_tokenizer("qwen35-9B"), marker)
            self.assertIs(load_tokenizer("qwen38-27B"), marker)
        self.assertEqual(factory.call_count, 2)

    def test_registry_model_dispatches_to_text_loader(self) -> None:
        marker = object()
        with mock.patch("kvt.qwen35_loader.load_qwen35_text", return_value=marker) as factory:
            self.assertIs(load_model("qwen35-9B", device="cpu", dtype="auto", local_files_only=True), marker)
        factory.assert_called_once_with(
            REGISTRY["qwen35-9B"], device="cpu", dtype="auto", local_files_only=True
        )


class GeometryTest(unittest.TestCase):
    def test_registered_geometry_accepts_both_models(self) -> None:
        source = validate_geometry(_text_config("qwen35-9B"), REGISTRY["qwen35-9B"])
        receiver = validate_geometry(_text_config("qwen38-27B"), REGISTRY["qwen38-27B"])
        self.assertEqual((source.layers, source.linear_num_value_heads), (32, 32))
        self.assertEqual((receiver.layers, receiver.linear_num_value_heads), (64, 48))
        self.assertEqual((source.rotary_dim, receiver.rotary_dim), (64, 64))

    def test_nested_rope_parameters_feed_generic_shape_validation(self) -> None:
        config = _text_config("qwen35-9B")
        shape = infer_model_shape(types.SimpleNamespace(model_type="qwen3_5", text_config=config))
        self.assertEqual(shape.rope_theta, 10_000_000.0)
        self.assertEqual((shape.layers, shape.kv_heads, shape.head_dim), (32, 4, 256))

    def test_geometry_rejects_deltanet_width_change(self) -> None:
        config = _text_config("qwen38-27B")
        config.linear_num_value_heads = 47
        with self.assertRaisesRegex(ValueError, "linear_num_value_heads mismatch"):
            validate_geometry(config, REGISTRY["qwen38-27B"])

    def test_geometry_rejects_layer_pattern_change(self) -> None:
        config = _text_config("qwen35-9B")
        config.layer_types[0] = "full_attention"
        with self.assertRaisesRegex(ValueError, r"3 linear-attention \+ 1 full-attention"):
            validate_geometry(config, REGISTRY["qwen35-9B"])

    def test_unregistered_revision_is_rejected(self) -> None:
        spec = replace(REGISTRY["qwen35-9B"], revision="0" * 40)
        with self.assertRaisesRegex(ValueError, "no registered Qwen3.5 hybrid geometry"):
            validate_geometry(_text_config("qwen35-9B"), spec)


class LoaderTest(unittest.TestCase):
    def test_text_loader_uses_source_weights_and_receiver_tokenizer(self) -> None:
        calls: dict[str, tuple[object, dict]] = {}
        text = _text_config("qwen35-9B")
        parent = types.SimpleNamespace(model_type="qwen3_5", text_config=text)
        tokenizer = object()
        model = object()

        def config_factory(model_id: str, **kwargs):
            calls["config"] = (model_id, kwargs)
            return parent

        def tokenizer_factory(model_id: str, **kwargs):
            calls["tokenizer"] = (model_id, kwargs)
            return tokenizer

        def model_factory(model_id: str, **kwargs):
            calls["model"] = (model_id, kwargs)
            return model

        bundle = load_qwen35_text(
            REGISTRY["qwen35-9B"],
            device="cpu",
            dtype="auto",
            local_files_only=True,
            config_factory=config_factory,
            tokenizer_factory=tokenizer_factory,
            model_factory=model_factory,
        )
        self.assertIs(bundle.config, text)
        self.assertIs(bundle.tokenizer, tokenizer)
        self.assertIs(bundle.model, model)
        self.assertEqual(calls["config"][0], "Qwen/Qwen3.5-9B")
        self.assertEqual(calls["model"][0], "Qwen/Qwen3.5-9B")
        self.assertIs(calls["model"][1]["config"], text)
        self.assertEqual(calls["model"][1]["device_map"], {"": "cpu"})
        self.assertEqual(calls["model"][1]["dtype"], "auto")
        self.assertEqual(calls["tokenizer"][0], TOKENIZER_MODEL_ID)
        self.assertEqual(calls["tokenizer"][1]["revision"], TOKENIZER_REVISION)
        self.assertTrue(calls["tokenizer"][1]["local_files_only"])

    def test_transformers_58_and_517_are_supported(self) -> None:
        for version in ("5.8.0", "5.17.1"):
            with self.subTest(version=version), mock.patch.dict(
                sys.modules, {"transformers": types.SimpleNamespace(__version__=version)}
            ):
                require_transformers()
        with mock.patch.dict(sys.modules, {"transformers": types.SimpleNamespace(__version__="5.7.9")}):
            with self.assertRaisesRegex(RuntimeError, "transformers >= 5.8"):
                require_transformers()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
