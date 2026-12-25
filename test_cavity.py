import unittest
import tomllib
import numpy as np
from cavity_core.grid import Mesh, Fields
from cavity_core.operators import matrix, balance, momentum, gradient
from cavity_core.simple import correct, solve
from cavity_core.output import profiles


class CavityTests(unittest.TestCase):
    def test_rectangular(self):
        m = Mesh(6,8)
        f = Fields(m)
        f.fx[1:-1] = np.random.default_rng(1).normal(size=(5,8))
        a,b = momentum(m,f,.01,1)
        np.testing.assert_allclose((a@np.ones(48)).reshape(m.shape),
                                   balance(f.fx,f.fy)+momentum(m,Fields(m),.01,1)[0].toarray().sum(1).reshape(m.shape),atol=1e-14)
        f.p[:] = np.arange(6)[:,None]*m.dx
        np.testing.assert_allclose(gradient(f.p,m)[0],1)
        f.p[:] = (-1.)**np.arange(6)[:,None]
        self.assertGreater(correct(m,f,np.ones(m.shape),.3),1)
        np.testing.assert_allclose(balance(f.fx,f.fy),0,atol=1e-12)
        self.assertEqual(abs(f.fx[[0,-1]]).max()+abs(f.fy[:,[0,-1]]).max(),0)

    def test_ghia(self):
        with open('cavity.toml','rb') as stream:
            settings = tomllib.load(stream)['numerics']
        m = Mesh(40,40)
        f = Fields(m)
        solve(m,f,100,1,settings,lambda *args: None)
        u,v = profiles(m,f,1)
        for profile, coords, ref in [
            (u,[.1719,.4531,.5,.7344,.9531],[-.10150,-.21090,-.20581,.00332,.68717]),
            (v,[.0938,.2344,.5,.8047,.9063],[.12317,.17527,.05454,-.24533,-.16914])]:
            error = np.interp(coords,*profile)-ref
            print('RMS, max',np.sqrt(np.mean(error**2)),abs(error).max())
            self.assertLess(abs(error).max(),.06)

    def test_parallel_momentum(self):
        from cavity_core.linear import workers, predictor
        m = Mesh(6,8)
        a, _ = momentum(m,Fields(m),.01,1)
        b = np.random.default_rng(3).normal(size=(48,2))
        with workers({'cores':2}) as pool:
            result = predictor(a,b,pool)
        np.testing.assert_allclose(a@result,b,atol=1e-12)

    def test_metal_pressure(self):
        import importlib.util
        if not importlib.util.find_spec('mlx'):
            self.skipTest('Optional MLX unavailable')
        from cavity_core.linear import pressure
        a = matrix(np.ones((5,8)),np.ones((6,7)))
        rhs = np.random.default_rng(5).normal(size=48)
        rhs -= rhs.mean()
        dp = pressure(a,rhs,'gpu')
        np.testing.assert_allclose(a@np.r_[0,dp],rhs,atol=1e-9)
