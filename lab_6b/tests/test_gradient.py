import unittest
import numpy as np
from gradient_lab import X, Y, MODELS, objective, golden_section, find_minima, predict, loss, numerical_gradient, train


class TestGradient(unittest.TestCase):
    def test_golden(self):
        x, _ = golden_section(lambda x: (x-2)**2, -3, 5)
        self.assertAlmostEqual(x, 2, places=7)

    def test_minima(self):
        minima = find_minima()
        self.assertGreaterEqual(len(minima), 1)
        self.assertLess(min(v for _,v,_ in minima), objective(0.65))

    def test_models(self):
        np.testing.assert_allclose(predict('linear', [2,1], [0,1]), [1,3])
        np.testing.assert_allclose(predict('quadratic', [2,3,1], [0,2]), [1,15])
        np.testing.assert_allclose(predict('relu', [1,1,0,-1,1,-2,0], [0,1,3]), [0,1,0])

    def test_numeric_gradient(self):
        p = np.array([0.2, 0.3])
        e = predict('linear', p, X)-Y
        expected = np.array([2*np.dot(e,X)+0.2*p[0], 2*e.sum()])
        np.testing.assert_allclose(numerical_gradient('linear', p, X, Y, penalty=.1), expected, atol=1e-8)

    def test_penalty(self):
        self.assertAlmostEqual(loss('linear', [2,3], X,Y,.1)-loss('linear',[2,3],X,Y), .4)

    def test_all_methods(self):
        for model in MODELS:
            for method in ('gd','sgd','nesterov','adam'):
                with self.subTest(model=model, method=method):
                    p, history, updates = train(model, method, 3, epochs=100)
                    self.assertTrue(np.all(np.isfinite(p)))
                    self.assertLess(history[-1], history[0])
                    self.assertEqual(updates, 100 if method=='gd' else 400)

    def test_reproducibility(self):
        a = train('relu','adam',3,epochs=10,seed=12)
        b = train('relu','adam',3,epochs=10,seed=12)
        np.testing.assert_array_equal(a[0], b[0])

    def test_linear_reference(self):
        p, _, _ = train('linear',epochs=1500)
        expected = np.linalg.lstsq(np.column_stack([X,np.ones_like(X)]), Y,rcond=None)[0]
        np.testing.assert_allclose(p, expected, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
