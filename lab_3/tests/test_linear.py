import unittest
from pathlib import Path
import numpy as np
from lipo_linear import load_data, fit_ols, diagnostics


class TestOLS(unittest.TestCase):
    def setUp(self):
        self.names, self.x, self.y = load_data(Path(__file__).resolve().parents[1]/'lipo.csv')

    def test_data(self):
        self.assertEqual(self.x.shape,(82,24))

    def test_known_coefficients(self):
        x = np.arange(6.)[:,None]
        y = 2+3*x[:,0]+np.array([1,-2,1,0,0,0])
        np.testing.assert_allclose(fit_ols(x,y)['b'],[2,3])

    def test_reference(self):
        m = fit_ols(self.x,self.y)
        self.assertAlmostEqual(m['r2'],0.83798935895,places=9)
        self.assertAlmostEqual(m['s'],0.76874167019,places=9)
        self.assertEqual(m['df'],57)

    def test_residuals(self):
        e=fit_ols(self.x,self.y)['residuals']
        np.testing.assert_allclose(np.c_[np.ones(82),self.x].T@e,0,atol=1e-8)

    def test_intervals(self):
        m=fit_ols(self.x,self.y)
        self.assertTrue(np.all(m['low']<m['b']))
        self.assertTrue(np.all(m['high']>m['b']))

    def test_singular(self):
        with self.assertRaises(ValueError):
            fit_ols(np.ones((6,2)),np.arange(6))

    def test_diagnostics(self):
        d=diagnostics(self.x,fit_ols(self.x,self.y)['residuals'])
        self.assertTrue(np.all(d['vif']>=1))
        self.assertTrue(0<=d['bp_p']<=1)
