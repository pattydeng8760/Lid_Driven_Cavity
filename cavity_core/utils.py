import logging
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


@contextmanager
def setup_logging(directory, case):
    """
    Mirror progress to the terminal and a case-specific log file.

    Parameters:
    -----------
    directory : Path
        existing output folder
    case : dict
        one parsed TOML case

    Returns:
    --------
    Yields one logging.Logger for the duration of the run.
    """
    grid = case['mesh']
    numerics = case['numerics']
    # Read the solver choices for the case label.
    compute = case.get('compute', {})
    device = compute.get('device', 'cpu')
    pressure = 'metal_cg' if device == 'gpu' else compute.get('pressure', 'direct')
    # Group cases by spacing and solver settings, then by local start time.
    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    filename = (
        f"log_cavity_dx{1/grid['nx']:.10g}_dy{1/grid['ny']:.10g}"
        f"_Re{case['fluid']['density']*case['walls']['lid_velocity']/case['fluid']['dynamic_viscosity']:g}"
        f"_U{case['walls']['lid_velocity']:g}_rho{case['fluid']['density']:g}"
        f"_{numerics.get('coupling', 'simple')}_{numerics.get('convection', 'upwind')}"
        f"_{device}_{compute.get('momentum', 'lu')}_{pressure}"
        f"_cores{compute.get('cores', 1)}_tol{numerics['tolerance']:g}_{stamp}.txt"
    )
    if '/' in filename:
        raise ValueError("Solver names cannot contain path separators")
    path = directory / filename
    repeat = 1
    # Reserve a unique filename even for concurrent starts within one minute.
    while True:
        try:
            stream = path.open('x')
            break
        except FileExistsError:
            repeat += 1  # Same-minute run index
            path = directory / f"{Path(filename).stem}_{repeat}.txt"
    logger = logging.Logger('cavity', logging.INFO)
    # Mirror messages to both destinations for the lifetime of this case.
    with stream:
        logger.addHandler(logging.StreamHandler(sys.stdout))
        logger.addHandler(logging.StreamHandler(stream))
        logger.info('----> Log file %s', path)
        try:
            yield logger
        except Exception:
            # Python prints the uncaught traceback on stderr. Keep a copy in the file.
            logger.removeHandler(logger.handlers[0])
            logger.exception('Cavity solve failed')
            raise
        finally:
            for handler in logger.handlers:
                handler.close()
