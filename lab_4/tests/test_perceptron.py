import unittest
from pathlib import Path
import numpy as np
from lipo_perceptron import load_data, standardize, predict, loss_and_gradients, fit_perceptron, feature_importance, metrics


class TestPerceptron(unittest.TestCase):
    def test_data(self):
        _,x,y=load_data(Path(__file__).resolve().parents[1]/'lipo.csv')
        self.assertEqual(x.shape,(82,24)); self.assertEqual(y.shape,(82,))

    def test_standardize(self):
        x=np.array([[1.,2],[3,2],[5,2]])
        m,s=standardize(x); z=(x-m)/s
        np.testing.assert_allclose(z.mean(0),0); np.testing.assert_allclose(z.std(0),[1,0])

    def test_prediction(self):
        w=(np.array([[1.,-1.]]),np.zeros(2),np.array([2.,3.]),1.)
        np.testing.assert_allclose(predict(np.array([[2.],[-2.]]),w),[5,7])

    def test_gradients(self):
        x=np.array([[1.,2.],[2.,1.]])
        y=np.array([2.,3.]); w=[np.array([[.3,.4],[.5,.6]]),np.array([.1,.2]),np.array([.7,.8]),np.array(.1)]
        _,g=loss_and_gradients(x,y,w)
        for j in range(4):
            for idx in np.ndindex(w[j].shape):
                old=w[j][idx]; w[j][idx]=old+1e-6; plus=loss_and_gradients(x,y,w)[0]
                w[j][idx]=old-1e-6; minus=loss_and_gradients(x,y,w)[0]; w[j][idx]=old
                self.assertAlmostEqual((plus-minus)/2e-6,np.asarray(g[j])[idx],places=6)

    def test_learning(self):
        x=np.linspace(-1,1,30)[:,None]; y=2*x[:,0]+1
        m=fit_perceptron(x,y,4,max_iter=5000)
        self.assertLess(m['history'][-1],.01)
        self.assertLess(m['history'][-1],m['history'][0])

    def test_limit(self):
        m=fit_perceptron(np.array([[0.],[1.]]),np.array([0.,1.]),2,delta=1e-12,max_iter=1)
        self.assertEqual(m['iterations'],1); self.assertFalse(m['converged'])

    def test_seed(self):
        x=np.array([[0.],[1.]]); y=np.array([0.,1.])
        a=fit_perceptron(x,y,2,max_iter=10); b=fit_perceptron(x,y,2,max_iter=10)
        np.testing.assert_array_equal(a['history'],b['history'])

    def test_importance(self):
        w=(np.array([[2.]]),np.array([1.]),np.array([3.]),0.)
        imp,d=feature_importance(np.array([[0.],[1.]]),w)
        np.testing.assert_allclose(imp,[6]); np.testing.assert_allclose(d,[6])

    def test_invalid(self):
        with self.assertRaises(ValueError): fit_perceptron(np.ones((2,1)),np.ones(2),0)

    def test_metrics(self):
        self.assertEqual(metrics(np.array([1.,2.]),np.array([1.,2.]))['r2'],1.)
