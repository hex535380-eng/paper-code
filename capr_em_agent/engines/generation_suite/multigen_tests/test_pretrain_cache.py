# -*- coding: utf-8 -*-
"""Regression: build_pretrain_cache must work for every neural generator kind
(once caught a NameError: ft_lr in the VAE pretrain branch)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestPretrainCacheBuild(unittest.TestCase):
    def test_all_kinds_build_without_name_error(self):
        from multigen.neural import build_pretrain_cache
        smi = ["CCO", "c1ccccc1", "O=[N+]([O-])N", "CC(=O)O", "NCCN",
               "C1=CC=CC=C1", "CCOC", "CCN", "CCC", "CCCC"] * 20
        # VAE uses layers=2 in the paper protocol; a 2-layer decoder hidden
        # state must be replicated across layers (regression for hidden-size
        # RuntimeError and the earlier ft_lr NameError).
        specs = {"transformer": 1, "vae": 2}
        for kind, layers in specs.items():
            cache = build_pretrain_cache(
                kind, smi, smi[:8], maxlen=60, batch=16, device="cpu", seed=1,
                pretrain_epochs=1, layers=layers, dim=32, heads=4)
            self.assertEqual(cache["kind"], kind)
            self.assertTrue(cache["history"][-1]["loss"] > 0)

    def test_vae_multilayer_finetune_and_sample(self):
        from multigen.neural import build_pretrain_cache, fine_tune_from_cache
        smi = ["CCO", "c1ccccc1", "O=[N+]([O-])N", "CC(=O)O", "NCCN",
               "C1=CC=CC=C1", "CCOC", "CCN", "CCC", "CCCC"] * 30
        cache = build_pretrain_cache(
            "vae", smi, smi[:8], maxlen=60, batch=16, device="cpu", seed=1,
            pretrain_epochs=1, layers=2, dim=64)
        samples, _, _, _ = fine_tune_from_cache(
            cache, smi[:10], 24, epochs=1, batch=16, device="cpu", seed=1,
            temperature=1.0, top_k=10)
        self.assertEqual(len(samples), 24)


if __name__ == "__main__":
    unittest.main()
