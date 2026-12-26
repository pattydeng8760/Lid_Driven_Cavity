import numpy as np
from scipy.sparse import diags
from . import linear
from .convection import schemes, face_correction
from .operators import balance, gradient, matrix, momentum


def average(a, axis):
    """
    Interpolate adjacent cell values to interior faces.

    Parameters:
    -----------
    a : ndarray
        shape (nx, ny)
    axis : int
        0 along x or 1 along y

    Returns:
    --------
    ndarray, shape (nx-1, ny) for x or (nx, ny-1) for y.
    """
    return (a[:-1]+a[1:])/2 if axis == 0 else (a[:,:-1]+a[:,1:])/2


def correct(m, f, d, alpha, device="cpu", mobility=None, rms=False,rho=1.0):
    """
    Enforce cell continuity using the momentum-interpolated face fluxes.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    d : ndarray (nx
        ny), relaxed predictor mobility
    alpha : float
        pressure relaxation
    device : str
        cpu, gpu or multigrid
    mobility : optional ndarray (nx
        ny), velocity correction coefficient

    rms : bool
        Select RMS instead of maximum for the predicted imbalance.

    rho : float
        Constant density [kg/m³].

    Returns:
    --------
    Scalar predicted flux imbalance per volume. Updates u, v, p and face flows in place.
    """
    gx, gy = gradient(f.p,m)
    mobility = d if mobility is None else mobility
    # Scale interpolated mobility by face area over center distance.
    x = rho*average(mobility,0)*m.dy/m.dx
    y = rho*average(mobility,1)*m.dx/m.dy
    fx, fy = f.fx[1:-1], f.fy[:,1:-1]
    # Reconstruct interior normal fluxes while preserving impermeable walls.
    fx[:] = rho*average(f.u+d*gx,0)*m.dy - x*np.diff(f.p,axis=0)
    fy[:] = rho*average(f.v+d*gy,1)*m.dx - y*np.diff(f.p,axis=1)
    dp, rhs = project_fluxes(m,f,x,y,device)
    # Apply the full velocity correction and relax the pressure increment.
    px, py = gradient(dp,m)
    f.u -= mobility*px
    f.v -= mobility*py
    f.p += alpha*dp  # Relaxed pressure update
    return (np.sqrt(np.mean(rhs**2)) if rms else abs(rhs).max())/(rho*m.volume)


def project_fluxes(m,f,x,y,device):
    """
    Solve the pinned pressure equation and correct shared face flows.

    Parameters:
    -----------
    m, f : Mesh, Fields
        Cell geometry and predicted mass flows on the two face grids.
    x, y : ndarray (nx-1, ny), (nx, ny-1)
        Internal pressure conductances including density.
    device : str
        cpu, gpu or multigrid.

    Returns:
    --------
    Pressure increment (nx, ny) and negative predicted imbalance (nx*ny,).
    """
    fx, fy = f.fx[1:-1], f.fy[:,1:-1]
    # Use the negative predicted outflow as the pressure source.
    a = matrix(x,y)
    rhs = -balance(f.fx,f.fy).ravel()
    dp = np.zeros_like(f.p)
    # Keep the first pressure increment fixed at zero for every backend.
    if device == "multigrid":
        from .multigrid import solve_pressure
        dp.ravel()[1:] = solve_pressure(a,rhs,m.shape)
    else:
        dp.ravel()[1:] = linear.pressure(a, rhs, device)
    # Correct shared face fluxes before updating cell velocities.
    fx -= x*np.diff(dp,axis=0)
    fy -= y*np.diff(dp,axis=1)
    return dp, rhs


def equations(m,f,mu,lid,scheme, pressure=True):
    """
    Include the integrated pressure force in both momentum sources.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    mu : float
        dynamic viscosity for constant density
    lid : float
        upper wall speed in the positive x direction
    scheme : str
        convection discretization
    pressure : bool
        Include pressure forces for the steady predictor.

    Returns:
    --------
    Sparse operator (N, N) and source (N, 2) ordered by u and v, N = nx*ny.
    """
    a, source = momentum(m,f,mu,lid,"upwind" if scheme in schemes else scheme)
    gx, gy = gradient(f.p,m) if pressure else (np.zeros(m.shape),np.zeros(m.shape))
    rhs = np.column_stack(((source-m.volume*gx).ravel(),(-m.volume*gy).ravel()))
    if scheme in schemes:
        # Move the difference from implicit upwind to the source. Both
        # adjacent cells see the same correction with opposite signs.
        for component, q in enumerate((f.u,f.v)):
            x = face_correction(q,f.fx[1:-1],0,0,0,scheme)
            y = face_correction(q,f.fy[:,1:-1],1,0,lid if component == 0 else 0,scheme)
            source_q = rhs[:,component].reshape(m.shape)
            source_q[:-1] -= x
            source_q[1:] += x
            source_q[:,:-1] -= y
            source_q[:,1:] += y
    return a, rhs


def solve(m,f,mu,lid,settings,record,compute=None,rho=1.0):
    """
    Select the linear solvers and manage the CPU worker lifetime.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    mu : float
        Dynamic viscosity [Pa s]
    lid : float
        upper wall speed in the positive x direction
    settings : dict
        numerical schemes, relaxation and stopping criteria
    record : callable
        accepts the sweep number and four scalar residuals
    compute : optional dict
        device, momentum, pressure and cores

    rho : float
        Uniform fluid density [kg/m³].

    Returns:
    --------
    bool, True on convergence and False at the iteration limit. Updates f in place.
    """
    # Read solver choices and validate compatible backends.
    compute = compute or {}
    device = compute.get("device","cpu")
    cores = compute.get("cores",1)
    method = compute.get("momentum","lu")
    if method not in ("lu","bicgstab") or type(cores) is not int or cores < 1:
        raise ValueError("Check momentum solver and positive worker count")
    pressure = compute.get("pressure","direct")
    if pressure not in ("direct","multigrid") or (device=="gpu" and pressure=="multigrid"):
        raise ValueError("Multigrid requires CPU")
    # Reuse the LU worker pool across all SIMPLE sweeps.
    with linear.workers(dict(device=device,cores=cores if method=="lu" else 1)) as pool:
        return iterations(m,f,mu,lid,settings,record,pool,pressure if pressure=="multigrid" else device, cores if method=="bicgstab" else 0,rho)


def iterations(m,f,mu,lid,settings,record,pool,device,threads,rho):
    """
    Iterate the steady SIMPLE or SIMPLEC equations to the residual tolerance.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    mu : float
        Dynamic viscosity [Pa s]
    lid : float
        upper wall speed in the positive x direction
    settings : dict
        numerical schemes, relaxation and stopping criteria
    record : callable
        accepts the sweep number and four scalar residuals
    pool : ThreadPoolExecutor or None
        two LU workers or a shared factorization
    device : str
        cpu, gpu or multigrid pressure path
    threads : int
        OpenMP thread count or zero for LU

    rho : float
        Uniform fluid density [kg/m³].

    Returns:
    --------
    bool, True on convergence and False at the iteration limit. Updates f in place.
    """
    scheme = settings.get("convection","upwind")
    coupling = settings.get("coupling","simple")
    if coupling not in ("simple","simplec"):
        raise ValueError("Choose simple or simplec")
    alpha = settings['velocity_relaxation']
    beta = settings['pressure_relaxation']
    tol = settings['tolerance']
    if not (rho > 0 and mu > 0 and lid > 0 and 0 < alpha <= 1 and 0 < beta <= 1 and tol > 0):
        raise ValueError("Check density, viscosity, lid speed, relaxation and tolerance")
    # Select the outer residual norm.
    mode = settings.get('residual', 'max')
    if mode not in ('max', 'normalized_rms'):
        raise ValueError('Choose max or normalized_rms')
    rms = mode == 'normalized_rms'
    reference = np.zeros(3)  # Independent startup peaks for u, v and predicted continuity

    a,b = equations(m,f,mu,lid,scheme)
    for step in range(1,settings['max_iterations']+1):
        # Relax the momentum diagonal and preserve the fixed point in the source.
        extra = (1/alpha-1)*a.diagonal()
        old = np.column_stack((f.u.ravel(),f.v.ravel()))  # One row per cell
        relaxed = a+diags(extra)
        rhs = b+extra[:,None]*old
        # Predict both components with the same relaxed operator.
        if threads:
            predictor = linear.stencil_predictor(relaxed,rhs,old,m.ny,threads)
        else:
            predictor = linear.predictor(relaxed,rhs,pool)
        f.u[:], f.v[:] = predictor.T.reshape(2,*m.shape)
        # Compute the cell response to the pressure gradient.
        d = alpha*m.volume/a.diagonal().reshape(m.shape)
        mobility = d
        if coupling == "simplec":
            # Approximate neighboring velocity increments by the local increment.
            denominator = np.asarray(relaxed.sum(axis=1)).reshape(m.shape)
            if alpha == 1 or np.any(denominator <= 0):
                raise ValueError("SIMPLEC needs positive row sums and velocity relaxation below one")
            mobility = m.volume/denominator
        # Reassemble the physical equations with the corrected advecting fluxes.
        defect = correct(m,f,d,beta,device,mobility,rms,rho)
        a,b = equations(m,f,mu,lid,scheme)
        velocity = np.column_stack((f.u.ravel(),f.v.ravel()))
        # Normalize the largest integrated defects by the cell volume and lid scales.
        error = a@velocity-b
        residual = abs(error).max(axis=0)/(rho*m.volume*lid**2)
        if rms:
            # Freeze the reference after five sweeps. Keep corrected continuity
            # absolute because pressure correction already drives it to roundoff.
            current = np.r_[np.sqrt(np.mean(error**2,axis=0))/(rho*m.volume*lid**2), defect/lid]
            if step <= 5:
                reference = np.maximum(reference,current)
            scaled = current / np.where(reference > 0, reference, 1.0)
            residual, defect = scaled[:2], scaled[2]*lid
        metrics = [*residual,defect/lid,abs(balance(f.fx,f.fy)).max()/(rho*m.volume*lid)]
        if not np.isfinite(metrics).all():
            raise FloatingPointError(step)
        # Check all four residuals after recording this sweep.
        record(step,*metrics)
        if (not rms or step >= 5) and max(metrics) < tol:
            return True
    return False
