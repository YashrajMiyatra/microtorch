from __future__ import annotations
import unittest
from microtorch import Embedding


class TestEmbedding(unittest.TestCase):
    def test_1d_lookup_and_sparse_grad(self):
        emb = Embedding(num_embeddings=5, embedding_dim=3)
        # Repeat index 1 twice to verify gradient accumulation
        out = emb([1, 3, 1])
        self.assertEqual(out.shape, (3, 3))
        loss = out.sum()
        loss.backward()

        self.assertIsNotNone(emb.weight.grad)
        # Row 1 received gradient 2.0 per dim; row 3 received 1.0; row 0 received 0.0
        for j in range(3):
            self.assertAlmostEqual(emb.weight.grad._flat[0 * 3 + j], 0.0)
            self.assertAlmostEqual(emb.weight.grad._flat[1 * 3 + j], 2.0)
            self.assertAlmostEqual(emb.weight.grad._flat[3 * 3 + j], 1.0)

    def test_2d_batch_lookup_and_validation(self):
        emb = Embedding(num_embeddings=4, embedding_dim=2)
        out = emb([[0, 2], [3, 1]])
        self.assertEqual(out.shape, (2, 2, 2))
        self.assertAlmostEqual(out._flat[0], emb.weight._flat[0])
        self.assertAlmostEqual(out._flat[2], emb.weight._flat[4])

        with self.assertRaises(IndexError):
            emb([0, 4])
        with self.assertRaises(ValueError):
            emb([])
        with self.assertRaises(ValueError):
            Embedding(0, 4)


if __name__ == "__main__":
    unittest.main()
