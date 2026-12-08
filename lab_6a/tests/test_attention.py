import unittest
import numpy as np
from self_attention_lab import parameter_counts, self_attention, softmax, softmax_jacobian


class TestAttention(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(parameter_counts(4, 3), dict(qkv=36, attention_entries=16, attention_trainable=0, mlp=312))
        self.assertEqual(parameter_counts(4, 3, 5)['mlp'], 137)

    def test_softmax(self):
        z = np.array([-3., 1., 100., 5., -1.])
        y = softmax(z)
        self.assertAlmostEqual(y.sum(), 1)
        self.assertTrue(np.all(y > 0))
        np.testing.assert_allclose(y, softmax(z + 1000), rtol=1e-14)

    def test_jacobian(self):
        z = np.array([-1., 0., 2.])
        h = 1e-5
        numeric = np.column_stack([(softmax(z + h * e) - softmax(z - h * e)) / (2*h) for e in np.eye(3)])
        np.testing.assert_allclose(softmax_jacobian(z), numeric, atol=1e-10)

    def test_saturation(self):
        j = softmax_jacobian([-3, 1, 100, 5, -1])
        self.assertGreater(j[2, 2], 0)
        self.assertLess(np.max(np.abs(j)), 1e-40)
        np.testing.assert_allclose(j.sum(axis=1), 0, atol=1e-55)

    def test_equivariance(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3, 4))
        w = [rng.normal(size=(3, 3)) for _ in range(3)]
        b = [rng.normal(size=3) for _ in range(3)]
        p = np.eye(4)[:, [2, 0, 3, 1]]
        y, a = self_attention(x, *w, *b)
        yp, ap = self_attention(x @ p, *w, *b)
        np.testing.assert_allclose(yp, y @ p, atol=1e-12)
        np.testing.assert_allclose(ap, p.T @ a @ p, atol=1e-12)
        np.testing.assert_allclose(a.sum(axis=0), 1)


if __name__ == '__main__':
    unittest.main()
