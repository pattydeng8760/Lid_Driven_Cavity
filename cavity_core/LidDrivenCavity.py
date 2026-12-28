import csv
import time
from pathlib import Path
import numpy as np
from .validation import validate
from .post import reference_profiles, plot_case, plot_residuals
from .grid import Mesh, Fields
from .simple import solve
from .time_stepping import advance, check_cfl
from .output import write_vtu, profiles
from .utils import setup_logging


class LidDrivenCavity:
    def __init__(self, case):
        """
        Group physical parameters, iteration controls and output paths for one run.

        Parameters:
        -----------
        case : dict
            one parsed TOML case

        Returns:
        --------
        None. Stores the configuration on this instance.
        """
        # Read the physical case and collect solver controls.
        validate(case)
        self.case = case
        self.lid = case['walls']['lid_velocity']
        self.rho = case['fluid']['density']
        self.mu = case['fluid']['dynamic_viscosity']
        self.re = self.rho*self.lid/self.mu  # Unit width [m]
        self.transient = case["numerics"].get("coupling") == "piso"
        self.settings = case['numerics']
        # Configure result paths and progress reporting.
        self.directory = Path(case['output']['directory'])
        self.interval = case['output']['interval']

    def pre_process(self):
        """
        Validate the case and prescribe the initial cell and face data.

        Parameters:
        -----------
        self.case : dict
            TOML controls including optional uniform u, v and p.

        Returns:
        --------
        None. Initializes cell fields (nx, ny) and both shared face arrays.
        """
        validate(self.case)
        initial = self.case.get('initial', {})
        self.reference = {} if self.transient else reference_profiles(self.re, self.case['output'].get('reference'))
        self.prepare_grid()

        # Initialize interior normal flows per unit depth. Walls remain impermeable.
        f = self.fields
        for key in ('u','v','p'):
            getattr(f,key).fill(initial.get(key,0.0))
        f.fx[1:-1] = self.rho*f.u[:-1]*self.mesh.dy
        f.fy[:,1:-1] = self.rho*f.v[:,:-1]*self.mesh.dx
        if self.transient:
            # Check startup CFL with both the initial state and the driven lid.
            cfl = check_cfl(self.mesh,f,self.rho,self.mu,self.lid,self.case['time'])
            self.log.info('----> Initial CFL = %g', cfl)
        self.log.info('----> Initial u=%g, v=%g, p=%g', f.u[0,0],f.v[0,0],f.p[0,0])

    def prepare_grid(self):
        """
        Initialize the unit cavity at rest.

        Parameters:
        -----------
        self.case["mesh"] : dict with integer nx and ny

        Returns:
        --------
        None. Stores one Mesh and one Fields object on the runner.
        """
        # Create the uniform control volumes and allocate the solution.
        self.mesh = Mesh(**self.case['mesh'])
        self.fields = Fields(self.mesh)

    def log_settings(self):
        """
        Print the effective case settings grouped by TOML section.

        Parameters:
        -----------
        self.case : dict
            Case options for one simulation.
        self.mesh : Mesh
            Grid with (nx, ny) cells and computed spacings.

        Returns:
        --------
        None. Sends the same summary to the terminal and case log.
        """
        # Include defaults for optional solver choices without modifying the case.
        sections = {
            'mesh': dict(self.case['mesh'], dx=self.mesh.dx, dy=self.mesh.dy),
            'fluid': self.case['fluid'],
            'walls': self.case['walls'],
            'numerics': {'coupling': 'simple', 'convection': 'upwind', **self.settings},
            'compute': {'device': 'cpu', 'momentum': 'lu', 'pressure': 'direct',
                        'cores': 1, **self.case.get('compute', {})},
            'output': self.case['output'],
        }

        if self.transient:
            sections['time'] = self.case['time']
        # Align values across all sections for comparison between runs.
        width = max(len(key) for options in sections.values() for key in options)
        for section, options in sections.items():
            self.log.info('----> [%s]', section)
            for key, value in options.items():
                self.log.info('    %-*s = %s', width, key, value)

    def record(self, iteration, *errors):
        """
        Save each outer residual and report selected sweeps.

        Parameters:
        -----------
        iteration : int
            one-based sweep number
        *errors : four scalars
            normalized u, v, predicted and corrected divergence defects

        Returns:
        --------
        None. Appends one six-column history row including elapsed seconds.
        """
        elapsed = time.perf_counter() - self.start
        # Retain every sweep for subsequent convergence analysis.
        self.writer.writerow([iteration, *errors, elapsed])
        # Always display the first and final residuals.
        if (iteration in (1, self.settings['max_iterations']) or
                iteration % self.interval == 0 or max(errors) < self.settings['tolerance']):
            self.log.info('%8d   %.5e   %.5e   %.5e   %.5e   %8.2f',
                          iteration, *errors, elapsed)

    def run_simple(self):
        """
        Run the coupled equations and report the termination condition.

        Parameters:
        -----------
        self.mesh : Mesh
            shape (nx, ny)
        self.fields : Fields
            initial solution and fluxes

        Returns:
        --------
        None. Updates fields, sets self.converged and writes history.csv.
        """
        self.log.info('Beginning SIMPLE solve'.center(80, '.'))
        if self.settings.get('residual') == 'normalized_rms':
            self.log.info('Normalized RMS (peak over first 5 sweeps), div after = absolute maximum')
        self.log.info('    Iter   x-momentum    y-momentum    div before    div after     time [s]')
        # Keep the residual file open throughout the nonlinear solve.
        with (self.directory/'history.csv').open('w', buffering=1) as stream:
            self.writer = csv.writer(stream)
            self.writer.writerow(['iteration','u','v','predicted_div','corrected_div','seconds'])
            self.converged = solve(self.mesh, self.fields, self.mu, self.lid, self.settings, self.record, self.case.get('compute'), rho=self.rho)
        # Distinguish the tolerance exit from a capped run.
        if self.converged:
            self.log.info('----> SIMPLE converged')
        else:
            self.log.warning('WARNING: SIMPLE reached %d iterations without convergence. Saving final fields.',
                             self.settings['max_iterations'])

    def save_results(self):
        """
        Export spatial fields and both centerline profiles.

        Parameters:
        -----------
        self.fields : Fields
            final solution on self.mesh

        Returns:
        --------
        None. Writes one VTU file and two coordinate/velocity CSV files.
        """
        path = self.directory/'solution.vtu'
        write_vtu(path, self.mesh, self.fields, self.lid, self.rho)
        self.log.info('----> Saved %s', path)
        # Write the centerline coordinates alongside their velocity components.
        for name, data in zip(['u','v'], profiles(self.mesh,self.fields,self.lid)):
            np.savetxt(self.directory/f'{name}.csv', np.column_stack(data), delimiter=',',
                       header='coordinate,velocity', comments='')
        self.log.info('----> Saved history.csv, u.csv and v.csv in %s', self.directory)

    def post_process(self):
        """
        Export the final sweep and render flow diagnostics.

        Parameters:
        -----------
        self.fields : Fields
            Corrected cell arrays (nx, ny) and shared face flows.

        Returns:
        --------
        None. Saves numerical data and optional PNG figures.
        """
        self.save_results()
        if self.case['output'].get('plots',True):
            if self.transient:
                self.log.info('----> Transient centerlines at t=%g s', self.case['time']['steps']*self.case['time']['dt'])
            elif not self.reference:
                self.log.info('----> No reference at Re=%g. Plotting computed profiles only.', self.re)
            plot_residuals(self.directory)
            plot_case(self.directory,self.mesh,self.fields,self.lid,self.re,
                      self.reference,self.converged,self.rho,
                      self.case['time']['steps']*self.case['time']['dt'] if self.transient else None)
            self.log.info('----> Saved contours, streamlines, vectors and centerlines in %s', self.directory)

    def main(self):
        """
        Coordinate grid preparation, steady iteration and post-processing.

        Parameters:
        -----------
        self.case : dict
            settings supplied at initialization

        Returns:
        --------
        Fields, final cell values (nx, ny) and x/y fluxes (nx+1, ny), (nx, ny+1)
        """
        self.start = time.perf_counter()  # Wall-clock start [s]
        self.directory.mkdir(exist_ok=True, parents=True)
        with setup_logging(self.directory, self.case) as self.log:
            self.log.info(('Transient' if self.transient else 'Steady') + ' lid-driven cavity')
            # Prepare, solve and export within one logging session.
            self.pre_process()
            self.log_settings()
            if self.transient:
                advance(self)
            else:
                self.run_simple()
            self.post_process()
            self.log.info('The total run wall time is %.3f s', time.perf_counter()-self.start)
        return self.fields
