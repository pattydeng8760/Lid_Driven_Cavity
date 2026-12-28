"""PISO on cell velocities and shared normal mass flows per unit depth."""
import csv
from time import perf_counter
import math
import numpy as np
from scipy.sparse import diags
from .. import linear
from ..operators import balance, gradient
from ..simple import equations, average, project_fluxes
from ..output import write_vtu
from ..animation import animation


IMPLICIT_METHODS = ('backward_euler','crank_nicolson')
IMPLICIT_CFL_LIMIT = 500.0  # Operational guard for implicit transport


def validate_time(options):
    """
    Validate physical time controls before starting the calculation.

    Parameters:
    -----------
    options : dict
        Parsed time section.

    Returns:
    --------
    None. Invalid controls raise ValueError.
    """
    if not isinstance(options,dict) or options.get('method') not in (
            'forward_euler','backward_euler','rk2','ab2','crank_nicolson'):
        raise ValueError('Choose time.method from forward_euler, backward_euler, rk2, ab2, crank_nicolson')
    for name in ('dt','inner_tolerance'):
        value = options.get(name)
        if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Expected positive time.{name}')
    for name, minimum in [('steps',1),('correctors',2),('max_outer',1),('save_interval',1)]:
        value = options.get(name)
        if type(value) is not int or value < minimum:
            raise ValueError(f'time.{name} must be an integer >= {minimum}')
    if options['method'] not in IMPLICIT_METHODS:
        limit = options.get('cfl_limit',1.0)
        if type(limit) not in (int,float) or not 0 < limit <= 1:
            raise ValueError('Explicit time.cfl_limit must be in (0, 1]')


def check_cfl(m, f, rho, mu, lid, options):
    """
    Check the multidimensional Courant number and explicit diffusion budget.

    Parameters:
    -----------
    m, f : Mesh, Fields
        Cell velocities (nx, ny) and integrated x/y face mass flows.
    rho, mu, lid : float
        Density [kg/m³], viscosity [Pa s] and lid speed [m/s].
    options : dict
        Fixed timestep, scheme and allowed CFL.

    Returns:
    --------
    float, maximum advective Courant estimate. Raises before an unsafe step.
    """
    # Include the moving wall even when the interior starts from rest.
    if not all(np.isfinite(field).all() for field in (f.u,f.v,f.p,f.fx,f.fy)):
        raise FloatingPointError('Nonfinite field in PISO stage')
    rate = max(lid,abs(f.u).max())/m.dx + abs(f.v).max()/m.dy
    face_rate = (abs(f.fx).max()+abs(f.fy).max())/(rho*m.volume)
    rate = max(rate,face_rate)
    budget = rate
    if options['method'] in IMPLICIT_METHODS:
        limit = IMPLICIT_CFL_LIMIT
    else:
        limit = options.get('cfl_limit',1.0)
        # A corner sees two half-cell wall distances and two interior faces.
        budget += 3*mu/rho*(m.dx**-2+m.dy**-2)
        if options['method'] == 'ab2':
            budget *= 2
    allowed = limit/budget
    if not math.isfinite(budget) or options['dt'] > allowed:
        raise ValueError(f"CFL/stability check failed for {options['method']}: "
                         f"dt={options['dt']:g} s, CFL={rate*options['dt']:g}, limit={limit:g}, maximum estimated dt={allowed:.8g} s")
    return options['dt']*rate


def velocity(f):
    """
    Pack velocity in sparse row order.

    Parameters:
    -----------
    f : Fields
        Two cell arrays (nx, ny).

    Returns:
    --------
    ndarray (nx*ny, 2) in u, v order.
    """
    return np.column_stack((f.u.ravel(),f.v.ravel()))


def transport(m, f, mu, lid, scheme):
    """
    Calculate the integrated nonpressure force for explicit stages.

    Parameters:
    -----------
    m, f : Mesh, Fields
        Grid and advecting solution at the evaluation time.
    mu, lid : float
        Dynamic viscosity and top wall speed.
    scheme : str
        Spatial convection selection.

    Returns:
    --------
    ndarray (nx*ny, 2), net transport force per unit depth.
    """
    a, b = equations(m,f,mu,lid,scheme,pressure=False)
    return b-a@velocity(f)


def stage(m, f, base, forcing, duration, theta, case, pool):
    """
    Predict momentum and apply PISO neighbor corrections at one stage.

    Parameters:
    -----------
    m, f : Mesh, Fields
        Uniform grid and mutable stage state.
    base : tuple
        Old velocities (N,2), x and y mass flows (nx+1,ny), (nx,ny+1).
    forcing : ndarray (N,2)
        Known transport force per depth. N = nx*ny.
    duration, theta : float
        Stage duration [s] and implicit transport fraction.
    case, pool : dict, executor or None
        Physical parameters, controls and reusable momentum workers.

    Returns:
    --------
    Predictor count, scaled momentum defects and continuity before the first correction of the final outer sweep.
    Updates the stage fields and shared mass flows in place.
    """
    controls = case['time']
    compute = case.get('compute',{})
    rho = case['fluid']['density']
    lid = case['walls']['lid_velocity']
    device = 'multigrid' if compute.get('pressure')=='multigrid' else compute.get('device','cpu')
    old, fx, fy = base
    mass = rho*m.volume/duration
    count = controls['max_outer'] if theta else 1
    for outer in range(1,count+1):
        # Freeze transport at the latest corrected state for the implicit predictor.
        previous = velocity(f)
        source = mass*old + forcing
        if theta:
            a,b = equations(m,f,case['fluid']['dynamic_viscosity'],lid,
                            case['numerics'].get('convection','upwind'),pressure=False)
            operator = theta*a + diags(np.full(old.shape[0],mass))
            source += theta*b
            diagonal = operator.diagonal()
            if np.any(diagonal <= 0):
                raise ValueError('Nonpositive PISO momentum diagonal. Reduce dt.')
        else:
            diagonal = np.full(old.shape[0],mass)

        # Predict with the current pressure and retain the old conservative flow.
        grad = np.column_stack([g.ravel() for g in gradient(f.p,m)])
        rhs = source-m.volume*grad
        if not theta:
            predicted = rhs/mass
        elif compute.get('momentum') == 'bicgstab':
            predicted = linear.stencil_predictor(operator,rhs,previous,m.ny,compute.get('cores',1))
        else:
            predicted = linear.predictor(operator,rhs,pool)
        d = m.volume/diagonal.reshape(m.shape)
        x = rho*average(d,0)*m.dy/m.dx
        y = rho*average(d,1)*m.dx/m.dy
        # Interpolate the integrated nonpressure acceleration. Use the physical
        # time mobility here so a varying momentum diagonal cannot bias CN.
        increment = (forcing+theta*(b-a@predicted))/mass if theta else forcing/mass
        previous_x = f.fx.copy()
        previous_y = f.fy.copy()
        f.fx[1:-1] = fx[1:-1]-duration*m.dy/m.dx*np.diff(f.p,axis=0)
        f.fy[:,1:-1] = fy[:,1:-1]-duration*m.dx/m.dy*np.diff(f.p,axis=1)
        f.u[:],f.v[:] = predicted.T.reshape(2,*m.shape)

        # Subsequent passes propagate the previous velocity change through
        # the off-diagonal momentum coefficients before restoring continuity.
        for correction in range(controls['correctors']):
            du,dv = increment.T.reshape(2,*m.shape)
            f.fx[1:-1] += rho*m.dy*average(du,0)
            f.fy[:,1:-1] += rho*m.dx*average(dv,1)
            dp,rhs = project_fluxes(m,f,x,y,device)
            if correction == 0:
                predicted_div = abs(rhs).max()/(rho*m.volume*lid)
            f.p += dp
            delta = increment if correction else np.zeros_like(increment)
            delta = delta - m.volume*np.column_stack([g.ravel() for g in gradient(dp,m)])/diagonal[:,None]
            f.u += delta[:,0].reshape(m.shape)
            f.v += delta[:,1].reshape(m.shape)
            if theta:
                increment = delta - (operator@delta)/diagonal[:,None]
            else:
                break  # Diagonal explicit predictor has no neighbor defect.

        # Evaluate the time-discrete momentum defect after pressure correction.
        # Explicit stages already include all transport in the known force.
        error = mass*(velocity(f)-old)-forcing
        if theta:
            error -= theta*transport(m,f,case['fluid']['dynamic_viscosity'],lid,
                                     case['numerics'].get('convection','upwind'))
        error += m.volume*np.column_stack([g.ravel() for g in gradient(f.p,m)])
        residuals = abs(error).max(axis=0)/(mass*lid)
        if not np.isfinite(residuals).all():
            raise FloatingPointError('Nonfinite PISO momentum residual')

        # Face transport must also settle before accepting an implicit step.
        change = max(abs(f.fx-previous_x).max()/m.dy,abs(f.fy-previous_y).max()/m.dx)/(rho*lid)
        if not theta or max(*residuals,change) < controls['inner_tolerance']:
            return outer, residuals, predicted_div
    raise RuntimeError('PISO momentum defect above inner_tolerance. Reduce dt or increase max_outer.')


def advance(runner):
    """
    Advance a fixed-step transient case and export accepted physical states.

    Parameters:
    -----------
    runner : LidDrivenCavity
        Prepared case with cell fields (nx, ny) and shared face mass flows.

    Returns:
    --------
    None. Writes physical-time history, VTU snapshots and a ParaView collection.
    """
    case, m, f = runner.case, runner.mesh, runner.fields
    options = case['time']
    run_start = getattr(runner, "start", perf_counter())
    method, dt = options['method'], options['dt']
    compute = case.get('compute',{})
    lid, rho, mu = runner.lid, runner.rho, runner.mu
    scheme = runner.settings.get('convection','upwind')
    previous = None
    run_dir = runner.directory
    frames = []
    collection = run_dir/'flow.pvd'
    runner.log.info('Beginning PISO integration, %s, dt=%g s', method,dt)

    # Project incompatible uniform starts onto the impermeable cavity constraint.
    if abs(balance(f.fx,f.fy)).max() > 0:
        stage(m,f,(velocity(f),f.fx.copy(),f.fy.copy()),np.zeros((f.u.size,2)),dt,0,case,None)
        f.p.fill(case.get('initial',{}).get('p',0.0))

    # Start a fresh collection so a stopped run cannot show the previous case.
    collection.unlink(missing_ok=True)
    with animation(runner) as snapshot, linear.workers(dict(device=compute.get('device','cpu'),
                             cores=compute.get('cores',1) if compute.get('momentum','lu')=='lu' else 1)) as pool, \
            (run_dir/'history.csv').open('w',buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(['step','time_s','cfl','outer','max_divergence','kinetic_energy','u_residual','v_residual','continuity','predicted_div','step_wall_s','run_wall_s'])
        for step in range(1,options['steps']+1):
            start = perf_counter()
            check_cfl(m,f,rho,mu,lid,options)
            base = velocity(f),f.fx.copy(),f.fy.copy()
            # Evaluate known transport at the old time for the explicit contributions.
            if method != 'backward_euler':
                force = transport(m,f,mu,lid,scheme)
            theta = {'backward_euler':1.,'crank_nicolson':.5}.get(method,0.)
            if method == 'rk2':
                stage(m,f,base,force,dt/2,0,case,pool)
                check_cfl(m,f,rho,mu,lid,options)
                force = transport(m,f,mu,lid,scheme)
            elif method == 'ab2':
                current = force
                if previous is not None:
                    force = (3*current-previous)/2
                previous = current
            elif theta:
                force = np.zeros_like(base[0]) if theta == 1 else .5*force

            # Only publish finite, mass-conserving states that pass the CFL guard.
            outer, residuals, predicted_div = stage(m,f,base,force,dt,theta,case,pool)
            cfl = check_cfl(m,f,rho,mu,lid,options)
            divergence = abs(balance(f.fx,f.fy)).max()/(rho*m.volume)
            continuity = divergence/lid  # Unit cavity width [m]
            energy = .5*rho*m.volume*np.sum(f.u**2+f.v**2)
            if not np.isfinite([cfl,divergence,energy]).all() or divergence/lid > runner.settings['tolerance']:
                raise FloatingPointError(f'PISO continuity or finite-value check failed at step {step}')
            if step % options['save_interval'] == 0 or step == options['steps']:
                path = run_dir/f'flow_{step:07d}.vtu'
                write_vtu(path,m,f,lid,rho)
                if snapshot is not None:
                    snapshot(step,step*dt)
                frames.append(f'<DataSet timestep="{step*dt:.16g}" file="{path.name}"/>')
                collection.write_text('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian"><Collection>'
                                                + ''.join(frames) + '</Collection></VTKFile>')
            # Use a common endpoint after all scheduled snapshot work.
            end = perf_counter()
            step_wall_s = end-start
            run_wall_s = end-run_start
            writer.writerow([step,step*dt,cfl,outer,divergence,energy,*residuals,continuity,predicted_div,step_wall_s,run_wall_s])
            runner.log.info(
                '\n%s\nTime step %d / %d\n'
                '    Current physical time    = %.10g s / %.10g s\n'
                '    Timestep size            = %.10g s\n\n'
                '    CFL                      = %.5g\n'
                '    Outer passes             = %d\n'
                '    Residuals (scaled maximum)\n'
                '        u-momentum           = %.5e\n'
                '        v-momentum           = %.5e\n'
                '        Continuity           = %.5e\n\n'
                '    Maximum divergence       = %.5e 1/s\n'
                '    Kinetic energy per depth = %.6e J/m\n\n'
                '    Step wall time           = %.6f s\n'
                '    Total run wall time      = %.6f s\n%s\n',
                '-'*65,step,options['steps'],step*dt,options['steps']*dt,dt,
                cfl,outer,*residuals,continuity,divergence,energy,step_wall_s,run_wall_s,'-'*65)
    runner.log.info('Completed %d physical steps, t=%g s. Saved %s',options['steps'],
                    options['steps']*dt,collection)
    runner.converged = True  # All requested physical steps completed
