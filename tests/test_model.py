import unittest

import torch

from model import ProteinNet


class ProteinNetForwardTest(unittest.TestCase):
    def test_sequence_forward_shape(self):
        model = ProteinNet(
            d_hidden=32,
            dim=16,
            d_in=21,
            d_embedding=8,
            heads=2,
            dim_head=8,
            integer_sequence=True,
        )
        sequences = torch.randint(0, 20, (2, 12))
        sequences[1, -4:] = 20
        angles = model(sequences)
        self.assertEqual(tuple(angles.shape), (2, 12, 12, 2))
        self.assertTrue(torch.all(angles <= 1))
        self.assertTrue(torch.all(angles >= -1))

    def test_pssm_forward_shape(self):
        model = ProteinNet(
            d_hidden=32,
            dim=16,
            d_in=49,
            d_embedding=8,
            heads=2,
            dim_head=8,
            integer_sequence=False,
        )
        features = torch.randn(2, 10, 49)
        angles = model(features)
        self.assertEqual(tuple(angles.shape), (2, 10, 12, 2))


if __name__ == "__main__":
    unittest.main()
