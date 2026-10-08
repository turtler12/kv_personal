"""CPU exactness test: HeteroFold calibration (kvt.attn_calib.calibrate_artifact) after the long-context
memory work gives the SAME artifact as before (the pre-change implementation is loaded verbatim from git
history) -- with all target layers in one group and when the host budget forces layer groups (each group
re-captures its layers' tensors). Also checks the logits_to_keep/layer-subset native capture.
Tiny random Qwen3 models (fp32, CPU); models and docs are patched in, nothing is downloaded.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

REPO = Path(__file__).resolve().parents[2]
REF_COMMIT = "85feb8ea"  # last commit with the pre-change calibrate_artifact
N_KV, HEAD_DIM, VOCAB = 2, 16, 97


def _model(layers: int, seed: int, hidden: int):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=N_KV, head_dim=HEAD_DIM,
                      max_position_embeddings=256, tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).eval()


def _base(n_src: int, n_tgt: int, k: int, seed: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(seed)
    in_f = k * N_KV * HEAD_DIM
    layer_maps = []
    for t in range(n_tgt):
        lo = min(n_src - k, (t * n_src) // n_tgt)
        src = tuple(range(lo, lo + k))
        maps = {}
        for kind in ("key", "value"):
            x_mean = 0.1 * torch.randn(in_f, generator=g)
            maps[kind] = tuple(LinearHeadMap(
                weights=torch.randn(in_f, HEAD_DIM, generator=g) / in_f ** 0.5, x_mean=x_mean,
                y_mean=0.1 * torch.randn(HEAD_DIM, generator=g), source_layers=src, target_layer=t,
                target_head=h, kind=kind) for h in range(N_KV))
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=maps["key"],
                                         value_maps=maps["value"]))
    return TransferMapArtifact(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r",
                               layer_maps=tuple(layer_maps), source_kv_heads=N_KV, head_dim=HEAD_DIM)


def _reference_module():
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{REF_COMMIT}:kvt/attn_calib.py"],
                             check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    import kvt  # noqa: F401  (package for the module's relative imports)

    spec = importlib.util.spec_from_loader("kvt._attn_calib_reference", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "kvt"
    sys.modules[spec.name] = mod
    exec(compile(src, "attn_calib_reference.py", "exec"), mod.__dict__)
    return mod


def _run(mod, seq: int = 48):
    from kvt.calibration import CalibrationSpec

    models = {"S": _model(3, seed=1, hidden=48), "T": _model(4, seed=2, hidden=64)}
    g = torch.Generator().manual_seed(7)
    docs = [torch.randint(0, VOCAB, (seq,), generator=g).tolist() for _ in range(5)]
    base = _base(3, 4, k=2, seed=3)
    cfg = mod.AttnCalibConfig(rank=4, epochs=2, tail_window=8, cal_train=3, cal_heldout=2, lr=1e-2)
    torch.manual_seed(123)
    with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)), \
            mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])):
        return mod.calibrate_artifact("S", "T", base, k=0, calibration=CalibrationSpec(), device="cpu",
                                      dtype="float32", config=cfg)


def _weights(art):
    return [torch.as_tensor(x) for lm in art.layer_maps for hm in (*lm.key_maps, *lm.value_maps)
            for x in (hm.weights, hm.y_mean)]


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestAttnCalibMemoryExactness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref_mod = _reference_module()
        if cls.ref_mod is None:
            raise unittest.SkipTest(f"git history ({REF_COMMIT}) unavailable for the reference implementation")
        cls.ref = _weights(_run(cls.ref_mod))

    def _assert_bitwise(self, art) -> None:
        new = _weights(art)
        self.assertEqual(len(new), len(self.ref))
        for a, b in zip(new, self.ref, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_single_group_identical(self) -> None:
        import kvt.attn_calib as new

        with mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": "1000"}):
            self._assert_bitwise(_run(new))

    def test_layer_groups_identical(self) -> None:
        """Budget below one group of all layers -> per-group re-capture; result must not change."""
        import kvt.attn_calib as new

        per_layer = 5 * 4 * 48 * N_KV * HEAD_DIM * 4  # docs x 4 tensors x seq x n_kv*d x fp32
        for layers_per_group in (1, 3):
            gb = (layers_per_group * per_layer + 1) / 2**30
            with mock.patch.dict("os.environ", {"KVT_CALIB_HOST_GB": repr(gb)}):
                self.assertEqual(len(new._layer_groups(4, per_layer)), -(-4 // layers_per_group))
                self._assert_bitwise(_run(new))

    def test_native_capture_subset_and_logits_to_keep(self) -> None:
        import kvt.attn_calib as new

        tgt = _model(4, seed=2, hidden=64)
        tokens = torch.randint(0, VOCAB, (1, 40), generator=torch.Generator().manual_seed(8))
        full_new = new._native_attention_capture(tgt, tokens, 8)
        full_ref = self.ref_mod._native_attention_capture(tgt, tokens, 8)
        sub = new._native_attention_capture(tgt, tokens, 8, layer_ids=[1, 3])
        for part_new, part_ref, part_sub in zip(full_new, full_ref, sub, strict=True):
            for a, b in zip(part_new, part_ref, strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(part_sub[0], part_ref[1]) and torch.equal(part_sub[1], part_ref[3]))


if __name__ == "__main__":
    unittest.main()
