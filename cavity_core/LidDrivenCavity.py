import csv
import time
from pathlib import Path
import numpy as np
from .grid import Mesh, Fields
from .simple import solve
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
        self.case = case
        self.lid = case['walls']['lid']
        self.re = case['fluid']['re']
        self.settings = case['numerics']
        # Configure result paths and progress reporting.
        self.directory = Path(case['output']['directory'])
        self.interval = case['output']['interval']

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
            self.converged = solve(self.mesh, self.fields, self.re, self.lid, self.settings, self.record, self.case.get('compute'))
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
        write_vtu(path, self.mesh, self.fields, self.lid)
        self.log.info('----> Saved %s', path)
        # Write the centerline coordinates alongside their velocity components.
        for name, data in zip(['u','v'], profiles(self.mesh,self.fields,self.lid)):
            np.savetxt(self.directory/f'{name}.csv', np.column_stack(data), delimiter=',',
                       header='coordinate,velocity', comments='')
        self.log.info('----> Saved history.csv, u.csv and v.csv in %s', self.directory)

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
            self.log.info('Steady lid-driven cavity'.center(80, '.'))
            # Prepare, solve and export within one logging session.
            self.prepare_grid()
            self.log_settings()
            self.run_simple()
            self.save_results()
            self.log.info('The total compute time is %.3f s', time.perf_counter()-self.start)
        return self.fields
