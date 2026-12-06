import unittest
from pathlib import Path
from multigen.common import canonical
ROOT = Path(__file__).resolve().parents[1]


class TestBasics(unittest.TestCase):
    def test_canonical(self):
        self.assertEqual(canonical('CCO'), 'CCO')
        self.assertIsNone(canonical('invalidxyz'))

    def test_model_shapes(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        from multigen.neural import TransformerLM, SeqVAE
        x = torch.randint(0, 10, (2, 12))
        self.assertEqual(TransformerLM(10, maxlen=16)(x).shape, (2, 12, 10))
        self.assertEqual(SeqVAE(10)(x)[0].shape, (2, 11, 10))


if __name__ == '__main__':
    unittest.main()
