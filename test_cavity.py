import unittest
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
import numpy as np
from cavity_core.grid import Mesh, Fields
from cavity_core.operators import matrix, balance, momentum, gradient
from cavity_core.simple import correct, solve
from cavity_core.output import profiles


class CavityTests(unittest.TestCase):
    def test_rectangular(self):
        """
        Check rectangular indexing, pressure sensitivity, wall flux and local continuity on 6 x 8 cells.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        m = Mesh(6,8)
        f = Fields(m)
        # Advect a constant field to isolate the net flux and wall diffusion.
        f.fx[1:-1] = np.random.default_rng(1).normal(size=(5,8))
        a,b = momentum(m,f,.01,1)
        np.testing.assert_allclose((a@np.ones(48)).reshape(m.shape),
                                   balance(f.fx,f.fy)+momentum(m,Fields(m),.01,1)[0].toarray().sum(1).reshape(m.shape),atol=1e-14)
        # A linear pressure ramp should give a unit gradient even at the walls.
        f.p[:] = np.arange(6)[:,None]*m.dx
        np.testing.assert_allclose(gradient(f.p,m)[0],1)
        # Alternating pressure must drive a face response before correction.
        f.p[:] = (-1.)**np.arange(6)[:,None]
        self.assertGreater(correct(m,f,np.ones(m.shape),.3),1)
        np.testing.assert_allclose(balance(f.fx,f.fy),0,atol=1e-12)
        self.assertEqual(abs(f.fx[[0,-1]]).max()+abs(f.fy[:,[0,-1]]).max(),0)

    def test_ghia(self):
        """
        Compare five samples on each 40 x 40 centerline with Ghia et al. at Re = 100.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        # Load the numerical controls used by the regression case.
        with open('cavity.toml','rb') as stream:
            settings = tomllib.load(stream)['numerics']
        settings.update(residual="max", tolerance=1e-4, max_iterations=1000,
                        coupling="simple",convection="upwind")
        m = Mesh(40,40)
        f = Fields(m)
        solve(m,f,.01,1,settings,lambda *args: None)
        u,v = profiles(m,f,1)
        # Sample the two Ghia profiles at their respective published coordinates.
        for profile, coords, ref in [
            (u,[.1719,.4531,.5,.7344,.9531],[-.10150,-.21090,-.20581,.00332,.68717]),
            (v,[.0938,.2344,.5,.8047,.9063],[.12317,.17527,.05454,-.24533,-.16914])]:
            error = np.interp(coords,*profile)-ref
            print('RMS, max',np.sqrt(np.mean(error**2)),abs(error).max())
            self.assertLess(abs(error).max(),.06)

    def test_parallel_momentum(self):
        """
        Check both columns of the 48 x 2 threaded momentum solution against the source.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        from cavity_core.linear import workers, predictor
        m = Mesh(6,8)
        a, _ = momentum(m,Fields(m),.01,1)
        b = np.random.default_rng(3).normal(size=(48,2))
        # Verify both momentum equations with the original sparse operator.
        with workers({'cores':2}) as pool:
            result = predictor(a,b,pool)
        np.testing.assert_allclose(a@result,b,atol=1e-12)

    def test_metal_pressure(self):
        """
        Check the Metal pressure correction against the full 48-row CPU operator.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        import importlib.util
        if not importlib.util.find_spec('mlx'):
            self.skipTest('Optional MLX unavailable')
        from cavity_core.linear import pressure
        a = matrix(np.ones((5,8)),np.ones((6,7)))
        rhs = np.random.default_rng(5).normal(size=48)
        # Enforce compatibility with the closed-domain pressure nullspace.
        rhs -= rhs.mean()
        dp = pressure(a,rhs,'gpu')
        np.testing.assert_allclose(a@np.r_[0,dp],rhs,atol=1e-9)

    def test_iteration_limit(self):
        """
        Check that a two-sweep run saves both history rows and the final field.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        import tempfile
        from pathlib import Path
        from cavity_core import LidDrivenCavity
        # Load the numerical controls used by the regression case.
        with open('cavity.toml','rb') as stream:
            case = tomllib.load(stream)
        # Isolate the short run from the main simulation results.
        with tempfile.TemporaryDirectory() as directory:
            case['mesh'] = dict(nx=6, ny=8)
            case["fluid"] = dict(density=1., dynamic_viscosity=.01)
            case["initial"] = dict(u=0., v=0., p=0.)
            case['compute'] = dict(device='cpu', cores=1)
            case['numerics'].update(max_iterations=2,coupling='simple')
            case['output']['directory'] = directory
            solver = LidDrivenCavity(case)
            solver.main()
            self.assertFalse(solver.converged)
            self.assertTrue((Path(directory)/'solution.vtu').is_file())
            self.assertEqual(len((Path(directory)/'history.csv').read_text().splitlines()), 3)

    def test_multigrid(self):
        """
        Check the full pressure residual on a 16 x 24 grid after V-cycles.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        from cavity_core.multigrid import solve_pressure
        a = matrix(np.ones((15,24)),np.ones((16,23)))
        rhs = np.random.default_rng(9).normal(size=384)
        # Enforce compatibility with the closed-domain pressure nullspace.
        rhs -= rhs.mean()
        dp = solve_pressure(a,rhs,(16,24))
        np.testing.assert_allclose(a@np.r_[0,dp],rhs,atol=5e-10)

    def test_simplec_central(self):
        """
        Compare 16 x 16 SIMPLEC fields from native and direct momentum solves.

        Parameters:
        -----------
        None. The test constructs its own case.

        Returns:
        --------
        None. A failed check raises AssertionError.
        """
        from pathlib import Path
        # Load the numerical controls used by the regression case.
        with open('cavity.toml','rb') as stream:
            settings = tomllib.load(stream)['numerics']
        settings.update(coupling='simplec', convection='central', tolerance=1e-6,
                        max_iterations=2000, velocity_relaxation=.7, pressure_relaxation=.3)
        mesh = Mesh(16,16)
        # Generate the direct LU reference with the same coupling and convection.
        reference = Fields(mesh)
        self.assertTrue(solve(mesh,reference,.01,1,settings,lambda *args: None))
        # Compare all corrected fields when the native library is available.
        if Path('cavity_core/stencil.so').exists():
            flow = Fields(mesh)
            self.assertTrue(solve(mesh,flow,.01,1,settings,lambda *args: None,
                                  dict(momentum='bicgstab',cores=4,pressure='multigrid')))
            for key in ('u','v','p','fx','fy'):
                np.testing.assert_allclose(getattr(flow,key),getattr(reference,key),atol=1e-8)

    def test_local_momentum_defect(self):
        """
        Exercise a localized error below the relative L2 stopping threshold.

        Parameters:
        -----------
        None. Both velocity columns contain 1024 unit sources.

        Returns:
        --------
        None. Checks the maximum cell defect after the restart.
        """
        from pathlib import Path
        from scipy.sparse import eye
        from cavity_core.linear import stencil_predictor
        if not Path('cavity_core/stencil.so').exists():
            self.skipTest('Build the native kernel with make')

        # The first guess passes the L2 test but fails the cellwise check.
        rhs = np.ones((1024,2))
        old = rhs.copy()
        old[0,0] += 2e-10
        velocity = stencil_predictor(eye(1024,format='csr'),rhs,old,32,2)
        self.assertLessEqual(abs(velocity-rhs).max(),1e-10)

    def test_reconstruction(self):
        """
        Verify flow reversal, wall reflection, quadratic weights and bounded slopes.

        Parameters:
        -----------
        None. Uses a 6 x 4 linear field and three scalar slope pairs.

        Returns:
        --------
        None. Compares reconstructed face flows with analytical values.
        """
        from cavity_core.convection import schemes, face_correction, quick
        q = np.broadcast_to((np.arange(6)+.5)[:,None],(6,4))
        flux = np.tile([1.,-1.,1.,-1.],(5,1))
        for name in schemes:
            # Half a cell of extrapolation cancels the sign of the oriented flux.
            np.testing.assert_allclose(face_correction(q,flux,0,0,6,name),.5)
            np.testing.assert_allclose(face_correction(q.T,flux.T,1,0,6,name),.5)
            np.testing.assert_allclose(face_correction(q*0,flux,0,0,0,name),0)

        # For q=x² centered at U the exact midpoint value is 1/4.
        self.assertEqual(quick(-1.,1.),.25)
        for name in ('muscl','limited_quick','tvd'):
            delta = schemes[name](np.array([1.,-1.,0.]),np.array([.1,1.,1.]))
            self.assertTrue(0 <= delta[0] <= .1)
            np.testing.assert_equal(delta[1:],0)

    def test_conservative_sources(self):
        """
        Check cancellation of deferred momentum transport on a rectangular mesh.

        Parameters:
        -----------
        None. Uses randomly signed face fluxes on 6 x 8 cells.

        Returns:
        --------
        None. Both integrated source differences must sum to roundoff.
        """
        from cavity_core.simple import equations, schemes
        m = Mesh(6,8)
        f = Fields(m)
        rng = np.random.default_rng(12)
        for data in (f.u,f.v,f.fx[1:-1],f.fy[:,1:-1]):
            data[:] = rng.normal(size=data.shape)
        a,b = equations(m,f,.01,1,'upwind')
        for scheme in schemes:
            operator,source = equations(m,f,.01,1,scheme)
            self.assertEqual((a-operator).nnz,0)
            np.testing.assert_allclose((source-b).sum(axis=0),0,atol=1e-13)
            self.assertGreater(abs(source-b).max(),0)

    def test_initial_state(self):
        """
        Check nonzero initialization and early rejection of invalid controls.

        Parameters:
        -----------
        None. Reads the case and overrides mesh and initial values in memory.

        Returns:
        --------
        None. Checks velocity, pressure and shared face arrays.
        """
        from cavity_core import LidDrivenCavity
        import logging
        with open('cavity.toml','rb') as stream:
            case = tomllib.load(stream)
        case.update(mesh=dict(nx=6,ny=8),initial=dict(u=.5,v=-.25,p=3.))
        runner = LidDrivenCavity(case)
        runner.log = logging.getLogger('test')
        runner.pre_process()
        f = runner.fields
        np.testing.assert_allclose(f.p,3.)
        np.testing.assert_allclose(f.fx[1:-1],.5/8)
        np.testing.assert_allclose(f.fy[:,1:-1],-.25/6)
        self.assertEqual(abs(f.fx[[0,-1]]).max()+abs(f.fy[:,[0,-1]]).max(),0)
        case['output']['interval'] = 0
        with self.assertRaisesRegex(ValueError,'interval'):
            LidDrivenCavity(case)

    def test_reference_plots(self):
        """
        Verify rectangular plot exports and Reynolds-specific profile matching.

        Parameters:
        -----------
        None. Supplies two scaled reference velocities on a 7 x 5 grid.

        Returns:
        --------
        None. Checks the six PNG signatures and the two signed differences.
        """
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from cavity_core.post import reference_profiles, plot_case
        mesh = Mesh(7,5)
        fields = Fields(mesh)
        fields.u.fill(.5)
        fields.v.fill(-.25)
        self.assertFalse(reference_profiles(500))

        # Sample the center using a non-unit lid speed to check normalization.
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory/'reference.csv'
            path.write_text('re,component,coordinate,velocity\n500,u,.5,.25\n500,v,.5,-.125\n')
            plot_case(directory,mesh,fields,2,500,reference_profiles(500,path),False)
            for name in ('pressure','u','v','streamlines','vectors','centerlines'):
                self.assertTrue((directory/f'{name}.png').read_bytes().startswith(b'\x89PNG'))
            np.testing.assert_allclose(np.loadtxt(directory/'comparison.csv',delimiter=',',
                                                  skiprows=1,usecols=4),0)

    def test_dimensional_similarity(self):
        """
        Verify similarity of momentum, pressure and face flow at fixed Re.

        Parameters:
        -----------
        None. Scale density by three and speed by two on a 10 x 12 grid.

        Returns:
        --------
        None. Compare both velocities, pressure, face flows and residuals.
        """
        with open('cavity.toml','rb') as stream:
            settings = tomllib.load(stream)['numerics']
        m = Mesh(10,12)
        settings.update(max_iterations=1000,tolerance=1e-6,convection='muscl',
                        coupling='simplec',residual='max')
        histories = []
        fields = []
        for rho, speed in [(1.,1.),(3.,2.)]:
            # Match Re = 100 on the unit square by scaling dynamic viscosity.
            f = Fields(m)
            history = []
            self.assertTrue(solve(m,f,rho*speed/100,speed,settings,
                                  lambda *row: history.append(row),rho=rho))
            histories.append(history)
            fields.append(f)
        np.testing.assert_allclose(histories[0], histories[1],atol=1e-11)
        for key, scale in [('u',2),('v',2),('p',12),('fx',6),('fy',6)]:
            np.testing.assert_allclose(getattr(fields[1],key),scale*getattr(fields[0],key),atol=1e-11)
