"""Fixed physical time integration for the collocated cavity."""
from .piso import advance, check_cfl, validate_time
