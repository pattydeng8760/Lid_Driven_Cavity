"""Physical and numerical case checks before field allocation."""
import math
from .convection import schemes


def validate(case):
    """
    Check the cavity input before starting a calculation.

    Parameters:
    -----------
    case : dict
        Parsed TOML sections for a single run.

    Returns:
    --------
    None. Invalid cases raise ValueError with the setting name.
    """
    if 're' in case.get('fluid',{}) or 'lid' in case.get('walls',{}):
        raise ValueError("Use fluid.density, fluid.dynamic_viscosity and walls.lid_velocity")
    # Validate required sections and numeric types before arithmetic.
    numerics = case.get('numerics',{})
    transient = isinstance(numerics,dict) and numerics.get('coupling') == 'piso'
    required = 'tolerance' if transient else 'velocity_relaxation pressure_relaxation tolerance max_iterations'
    for section, keys in dict(mesh='nx ny',fluid='density dynamic_viscosity',walls='lid_velocity',
                              numerics=required,
                              output='directory interval',initial='',compute='').items():
        values = case.get(section,{})
        if not isinstance(values,dict):
            raise ValueError(f'Invalid section {section}')
        for key in keys.split():
            if key not in values:
                raise ValueError(f'Missing {section}.{key}')
            value = values[key]
            if key == 'directory':
                if not isinstance(value,str) or not value.strip():
                    raise ValueError('Specify an output directory')
            elif key in ('nx','ny','interval','max_iterations'):
                if type(value) is not int or value < (3 if key in ('nx','ny') else 1):
                    raise ValueError(f'Invalid {section}.{key}')
            elif type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'Expected finite positive {section}.{key}')

    # Check optional fields and compatible algorithm selections.
    for key,value in case.get('initial',{}).items():
        if key not in ('u','v','p') or type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError(f'Invalid initial.{key}')
    controls = case['numerics']
    compute = case.get('compute',{})
    for options,key,choices in [(controls,'convection',('upwind','central',*schemes)),
                                (controls,'coupling',('simple','simplec','piso')),
                                (controls,'residual',('max','normalized_rms')),
                                (compute,'device',('cpu','gpu')),
                                (compute,'momentum',('lu','bicgstab')),
                                (compute,'pressure',('direct','multigrid'))]:
        if options.get(key,choices[0]) not in choices:
            raise ValueError(f'Choose {key} from {choices}')
    if not transient and max(controls['velocity_relaxation'],controls['pressure_relaxation']) > 1:
        raise ValueError('Relaxation cannot exceed 1')
    if controls.get('coupling') == 'simplec' and controls['velocity_relaxation'] == 1:
        raise ValueError('SIMPLEC requires velocity relaxation below 1')
    cores = compute.get('cores',1)
    if type(cores) is not int or cores < 1 or (compute.get('momentum','lu')=='lu' and cores>2):
        raise ValueError('Check compute.cores for the momentum solver')
    if compute.get('device') == 'gpu' and compute.get('pressure') == 'multigrid':
        raise ValueError('Multigrid requires CPU')
    if type(case['output'].get('plots',True)) is not bool:
        raise ValueError('output.plots must be a boolean')

    if type(case['output'].get('gif',True)) is not bool:
        raise ValueError('output.gif must be a boolean')
    fps = case['output'].get('gif_fps',20)
    if type(fps) is not int or not 1 <= fps <= 50:
        raise ValueError('Choose output.gif_fps between 1 and 50')

    if controls.get('coupling') == 'piso':
        from .time_stepping import validate_time
        validate_time(case.get('time',{}))
