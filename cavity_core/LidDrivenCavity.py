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
        self.case = case
        self.lid = case['walls']['lid']
        self.re = case['fluid']['re']
        self.settings = case['numerics']
        self.directory = Path(case['output']['directory'])
        self.interval = case['output']['interval']

    def prepare_grid(self):
        self.mesh = Mesh(**self.case['mesh'])
        self.fields = Fields(self.mesh)
        self.log.info('----> Grid %d x %d, dx=%g, dy=%g', *self.mesh.shape,
                      self.mesh.dx, self.mesh.dy)

    def record(self, iteration, *errors):
        elapsed = time.perf_counter() - self.start
        self.writer.writerow([iteration, *errors, elapsed])
        if iteration == 1 or iteration % self.interval == 0 or max(errors) < self.settings['tolerance']:
            self.log.info('%8d   %.5e   %.5e   %.5e   %.5e   %8.2f',
                          iteration, *errors, elapsed)

    def run_simple(self):
        self.log.info('----> Compute %s', self.case.get('compute', {'device':'cpu','cores':1}))
        self.log.info('Beginning SIMPLE solve'.center(80, '.'))
        self.log.info('    Iter   x-momentum    y-momentum    div before    div after     time [s]')
        with (self.directory/'history.csv').open('w', buffering=1) as stream:
            self.writer = csv.writer(stream)
            self.writer.writerow(['iteration','u','v','predicted_div','corrected_div','seconds'])
            solve(self.mesh, self.fields, self.re, self.lid, self.settings, self.record, self.case.get('compute'))
        self.log.info('----> SIMPLE converged')

    def save_results(self):
        path = self.directory/'solution.vtu'
        write_vtu(path, self.mesh, self.fields, self.lid)
        self.log.info('----> Saved %s', path)
        for name, data in zip(['u','v'], profiles(self.mesh,self.fields,self.lid)):
            np.savetxt(self.directory/f'{name}.csv', np.column_stack(data), delimiter=',',
                       header='coordinate,velocity', comments='')
        self.log.info('----> Saved history.csv, u.csv and v.csv in %s', self.directory)

    def main(self):
        self.start = time.perf_counter()
        self.directory.mkdir(exist_ok=True, parents=True)
        with setup_logging(self.directory) as self.log:
            self.log.info('Steady lid-driven cavity'.center(80, '.'))
            self.log.info('----> Re=%g, lid speed=%g, settings=%s', self.re, self.lid, self.settings)
            self.prepare_grid()
            self.run_simple()
            self.save_results()
            self.log.info('The total compute time is %.3f s', time.perf_counter()-self.start)
        return self.fields
