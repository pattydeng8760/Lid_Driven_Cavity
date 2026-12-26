"""Transient cavity regression and physical timestep checks."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from cavity_core import LidDrivenCavity
from cavity_core.__main__ import tomllib
from cavity_core.operators import balance


class TimeTests(unittest.TestCase):
    def setUp(self):
        """
        Prepare an isolated rectangular cavity at Re = 10.

        Parameters:
        -----------
        None. Uses two independent velocity components on 8 x 6 cells.

        Returns:
        --------
        None. Sets the case dictionary and temporary output folder.
        """
        with open('cavity.toml','rb') as stream:
            self.case = tomllib.load(stream)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.case.update(mesh=dict(nx=8,ny=6),compute=dict(cores=1,device='cpu'),
                         initial=dict(u=0.,v=0.,p=0.),fluid=dict(density=2.,dynamic_viscosity=.2),
                         walls=dict(lid_velocity=1.),output=dict(directory=directory.name,interval=100,plots=False))
        self.case['numerics'].update(coupling='piso',convection='central',tolerance=1e-7)
        self.case["output"]["gif"] = False
        self.case['time'].update(inner_tolerance=1e-12,save_interval=1000,cfl_limit=.8,max_outer=30)

    def integrate(self, method, steps):
        """
        Integrate to 0.08 seconds from rest with a fixed lid.

        Parameters:
        -----------
        method : str
            Time integrator name.
        steps : int
            Number of equal physical steps.

        Returns:
        --------
        Fields, corrected cell arrays (8, 6) and shared face flows.
        """
        self.case['time'].update(method=method,steps=steps,dt=.08/steps)
        with contextlib.redirect_stdout(io.StringIO()):
            return LidDrivenCavity(self.case).main()

    def test_time_refinement(self):
        """
        Measure temporal self-convergence of the moving-lid startup.

        Parameters:
        -----------
        None. Compare three step counts at a common time.

        Returns:
        --------
        None. Check the velocity order and corrected continuity.
        """
        for method in ('forward_euler','backward_euler','rk2','ab2','crank_nicolson'):
            with self.subTest(method=method):
                u = []
                for steps in (16,32,64):
                    f = self.integrate(method,steps)
                    self.assertLess(abs(balance(f.fx,f.fy)).max(),1e-11)
                    self.assertEqual(abs(f.fx[[0,-1]]).max()+abs(f.fy[:,[0,-1]]).max(),0)
                    u.append(np.stack((f.u,f.v)))
                order = np.log2(np.linalg.norm(u[0]-u[1])/np.linalg.norm(u[1]-u[2]))
                print(method,order)
                expected = 1 if 'euler' in method else 2
                self.assertAlmostEqual(order,expected,delta=.2)

    def test_cfl(self):
        """
        Exercise startup lid and viscous restrictions on the 8 x 6 mesh.

        Parameters:
        -----------
        None. The initial cavity is at rest.

        Returns:
        --------
        None. Check rejection before history is created.
        """
        for method,dt in [('forward_euler',.05),('backward_euler',63.),('ab2',.02)]:
            self.case['time'].update(method=method,dt=dt)
            with self.assertRaisesRegex(ValueError,'CFL'), contextlib.redirect_stdout(io.StringIO()):
                LidDrivenCavity(self.case).main()
            self.assertFalse((self.path/'history.csv').exists())

    def test_snapshots(self):
        """
        Check saved physical times, final partial interval and wall confinement.

        Parameters:
        -----------
        None. Use five steps and a two-step snapshot interval.

        Returns:
        --------
        None. Validate PVD entries and finite nonzero velocities.
        """
        self.case['output'].update(gif=True,gif_fps=20)
        self.case['time']['save_interval'] = 2
        f = self.integrate("backward_euler",5)
        frames = ET.parse(self.path/'flow.pvd').findall('Collection/DataSet')
        np.testing.assert_allclose([float(row.get('timestep')) for row in frames],[.032,.064,.08])
        for row in frames:
            ET.parse(self.path/row.get('file'))
        self.assertGreater(f.u.max(),0.)

        # Cumulative elapsed time includes every completed step and reporting overhead.
        history = np.genfromtxt(self.path/'history.csv',names=True,delimiter=',')
        # Backward Euler accepts only corrected momentum defects below tolerance.
        for key in ('u_residual','v_residual'):
            self.assertTrue(np.all(history[key] < self.case['time']['inner_tolerance']))
        np.testing.assert_allclose(history['continuity'],history['max_divergence'])
        log = next(self.path.glob('log*.txt')).read_text()
        for label in ('u-momentum','v-momentum','Continuity'):
            self.assertEqual(log.count(label+' '),5)
        self.assertEqual(history.dtype.names[-2:],('step_wall_s','run_wall_s'))
        self.assertTrue(np.all(history['step_wall_s'] > 0))
        self.assertTrue(np.all(np.diff(np.r_[0,history['run_wall_s']]) >= history['step_wall_s']))

        # Check the final frame decodes and the temporary workspace is gone.
        from PIL import Image
        folder = self.path/'animations'
        names = {'velocity.gif','streamlines.gif','pressure.gif'}
        self.assertEqual({p.name for p in folder.iterdir()},names)
        for name in names:
            with Image.open(folder/name) as gif:
                self.assertEqual(gif.n_frames,3)
                for index in range(3):
                    gif.seek(index)
                    self.assertEqual(gif.info['duration'],50)
                    gif.load()
        self.assertFalse(list(self.path.rglob('*.png')))

    def test_exact_decay(self):
        """
        Verify the five integrators against an exponential solenoidal mode.

        Parameters:
        -----------
        None. Replace transport by a diagonal drag with decay rate 5 per second.

        Returns:
        --------
        None. Compare both (8, 6) component arrays to the exact velocity.
        """
        from unittest.mock import patch
        from scipy.sparse import eye
        from cavity_core.time_stepping import advance
        from cavity_core.simple import average
        from cavity_core.utils import setup_logging

        # A compact stream function makes interpolated normal flows divergence-free.
        psi = np.zeros((8,6))
        psi[3:5,2:4] = .005
        u = np.gradient(psi,axis=1)*6
        v = -np.gradient(psi,axis=0)*8
        exact = np.stack((u,v))*np.exp(-5*.08)
        drag = 5*2/(8*6)*eye(48,format='csr')
        for method in ('forward_euler','backward_euler','rk2','ab2','crank_nicolson'):
            errors = []
            for steps in (8,16):
                self.case['time'].update(method=method,dt=.08/steps,steps=steps)
                runner = LidDrivenCavity(self.case)
                with contextlib.redirect_stdout(io.StringIO()), setup_logging(self.path,self.case) as runner.log:
                    runner.pre_process()
                    f = runner.fields
                    f.u[:],f.v[:] = u,v
                    f.fx[1:-1] = 2*average(u,0)/6
                    f.fy[:,1:-1] = 2*average(v,1)/8
                    with patch('cavity_core.time_stepping.piso.equations',
                               return_value=(drag,np.zeros((48,2)))):
                        advance(runner)
                errors.append(np.linalg.norm(np.stack((f.u,f.v))-exact))
            expected = 1 if 'euler' in method else 2
            self.assertAlmostEqual(np.log2(errors[0]/errors[1]),expected,delta=.2,msg=method)

    def test_scheme_cfl_limits(self):
        """
        Check implicit and explicit timestep bounds at the acceptance threshold.

        Parameters:
        -----------
        None. Use a stationary 8 x 6 interior with a unit lid speed.

        Returns:
        --------
        None. Verify the limit and reject the next larger representable dt.
        """
        from cavity_core import Mesh, Fields
        from cavity_core.time_stepping import check_cfl, validate_time
        mesh = Mesh(8,6)
        fields = Fields(mesh)
        options = self.case['time'].copy()
        options.pop('cfl_limit')
        for method, rate in [('forward_euler',38),('rk2',38),('ab2',76),
                             ('backward_euler',8/500),('crank_nicolson',8/500)]:
            options.update(method=method,dt=1/rate)
            validate_time(options)
            self.assertAlmostEqual(check_cfl(mesh,fields,2,.2,1,options),8/rate)
            options['dt'] = np.nextafter(1/rate,np.inf)
            with self.assertRaisesRegex(ValueError,'CFL'):
                check_cfl(mesh,fields,2,.2,1,options)
