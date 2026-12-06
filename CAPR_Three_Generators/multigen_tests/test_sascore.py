# -*- coding: utf-8 -*-
"""Standard Ertl & Schuffenhauer (2009) SAScore integration tests.

Confirms the per-round SAScore is produced by the canonical RDKit-contrib
implementation (fragment contributions + complexity penalties, 1 easy ...
10 hard), is deterministic, and degrades safely on invalid input.
"""
import sys
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.properties import predictor as predictor_mod


SIMPLE = ["c1ccccc1", "CCN", "CCCC", "CC(=O)O", "c1ccncc1"]
# Larger, ring-bearing, hetero-rich structure: clearly more complex than benzene.
COMPLEX = ("CCCC12CCC3C4CCC(C4CCC3C1CCC2)C5=CC(=O)C=C5")


class StandardSAScoreTests(unittest.TestCase):
    def test_vendored_module_is_erdkit_contrib(self):
        mod = predictor_mod._load_sascorer()
        self.assertTrue(hasattr(mod, "calculateScore"))
        self.assertTrue(hasattr(mod, "readFragmentScores"))
        data = ROOT / "src" / "properties" / "sa_score" / "fpscores.pkl.gz"
        self.assertTrue(data.exists())

    def test_version_tag_present(self):
        self.assertIsInstance(predictor_mod.SASCORE_VERSION, str)
        self.assertTrue(predictor_mod.SASCORE_VERSION.startswith("ertl"))

    def test_scores_in_unit_interval_scale(self):
        for s in SIMPLE:
            v = predictor_mod._sascore(s)
            self.assertTrue(math.isfinite(v), s)
            self.assertGreaterEqual(v, 1.0)
            self.assertLessEqual(v, 10.0)

    def test_deterministic_across_calls(self):
        first = [predictor_mod._sascore(s) for s in SIMPLE]
        second = [predictor_mod._sascore(s) for s in SIMPLE]
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)

    def test_complex_molecule_harder_than_benzene(self):
        self.assertGreater(predictor_mod._sascore(COMPLEX),
                           predictor_mod._sascore("c1ccccc1"))

    def test_invalid_smiles_returns_nan(self):
        self.assertTrue(np.isnan(predictor_mod._sascore("not_a_smiles")))

    def test_modern_morgan_generator_matches_legacy_sparse_counts(self):
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
        modern = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        for smi in SIMPLE + [COMPLEX, "C[N+](=O)[O-]"]:
            mol = Chem.MolFromSmiles(smi)
            legacy_counts = rdMolDescriptors.GetMorganFingerprint(mol, 2).GetNonzeroElements()
            modern_counts = modern.GetSparseCountFingerprint(mol).GetNonzeroElements()
            self.assertEqual(dict(legacy_counts), dict(modern_counts), smi)

    def test_matches_external_reference_implementation(self):
        import importlib.util
        ext_path = (ROOT / "external" / "RNN_generation" / "utils"
                    / "SA_Score" / "sascorer.py")
        spec = importlib.util.spec_from_file_location("ext_sascorer", ext_path)
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        from rdkit import Chem, rdBase
        vendored = predictor_mod._load_sascorer()
        with rdBase.BlockLogs():
            for s in SIMPLE + [COMPLEX]:
                mol = Chem.MolFromSmiles(s)
                self.assertAlmostEqual(vendored.calculateScore(mol),
                                       ext.calculateScore(mol), places=10)


if __name__ == "__main__":
    unittest.main()
