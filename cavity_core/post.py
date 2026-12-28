"""Headless cavity plots and centerline comparisons."""
import numpy as np
from .output import profiles


# Matplotlib MathText renders LaTeX expressions on headless hosts.
magnitude_label = r'$|\mathbf{U}|/U_{\mathrm{lid}}$'
pressure_label = r'$p/(\rho U_{\mathrm{lid}}^2)$'


def plot_residuals(directory):
    """Plot predictor continuity and both momentum defects from solver history."""
    from matplotlib.figure import Figure

    history = np.genfromtxt(directory/'history.csv', delimiter=',', names=True, ndmin=1)
    transient = 'step' in history.dtype.names
    if transient:
        axis = 'step'
        columns = ('predicted_div', 'u_residual', 'v_residual')
    else:
        axis = 'iteration'
        columns = ('predicted_div', 'u', 'v')
    if 'predicted_div' not in history.dtype.names:
        raise ValueError('Pre-correction continuity requires a new PISO history')

    fig = Figure(figsize=(8, 4.8), layout='constrained')
    ax = fig.subplots()
    labels = ['Continuity (before correction)', r'$u$-momentum', r'$v$-momentum']
    for column, label in zip(columns, labels):
        values = history[column]
        ax.semilogy(history[axis], np.ma.masked_less_equal(values, 0), label=label, lw=1.5)
    ax.set(xlabel=r'Physical step $n$' if transient else r'Iteration $k$', ylabel=r'Residual $R$')
    ax.grid(alpha=.25, which='both')
    ax.legend()
    fig.savefig(directory/'residuals.png', dpi=180)


def reference_profiles(re, path=None):
    """
    Read nondimensional vertical u and horizontal v comparison data.

    Parameters:
    -----------
    re : float
        Reynolds number of the active case.
    path : str or None
        CSV with columns re,component,coordinate,velocity.

    Returns:
    --------
    dict of (n, 2) arrays with position and normalized velocity for each component.
    """
    if path:
        rows = np.genfromtxt(path, delimiter=',', names=True, dtype=None,
                             encoding='utf8', ndmin=1)
        result = {}
        for key in ('u','v'):
            subset = rows[(rows['re']==re) & (rows['component']==key)]
            if not len(subset):
                raise ValueError(f'Missing {key} reference at Re={re}')
            data = np.column_stack((subset['coordinate'],subset['velocity'])).astype(float)
            if not np.isfinite(data).all() or np.any((data[:,0]<0)|(data[:,0]>1)):
                raise ValueError('Check reference coordinates and velocities')
            result[key] = data
        return result

    # Selected interior samples from Ghia, Ghia and Shin (1982), Tables I and II.
    if re == 100:
        return dict(u=np.array([[.1719,-.10150],[.4531,-.21090],[.5,-.20581],
                                [.7344,.00332],[.9531,.68717]]),
                    v=np.array([[.0938,.12317],[.2344,.17527],[.5,.05454],
                                [.8047,-.24533],[.9063,-.16914]]))
    return {}


def plot_case(directory, m, f, lid, re, reference, converged, rho=1.0, time_s=None):
    """
    Render four cell quantities, two flow overlays and centerline cuts.

    Parameters:
    -----------
    directory : Path
        Case output folder.
    m : Mesh
        Cartesian grid of shape (nx, ny).
    f : Fields
        Cell velocity and pressure arrays (nx, ny).
    lid, re : float
        Lid speed and Reynolds number.
    reference : dict
        Optional u and v arrays (n, 2), coordinate and scaled velocity.
    converged : bool
        Outer convergence status for the plot titles.
    time_s : float or None
        Physical output time [s] for transient fields.

    rho : float
        Uniform fluid density [kg/m³].

    Returns:
    --------
    None. Writes six PNG files and a comparison CSV when reference data exist.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    # Append physical wall values around the cell data for velocity plotting.
    x = np.r_[0,(np.arange(m.nx)+.5)*m.dx,1]
    y = np.r_[0,(np.arange(m.ny)+.5)*m.dy,1]
    u = np.pad(f.u.T/lid,1)
    v = np.pad(f.v.T/lid,1)
    u[-1,1:-1] = 1  # Side walls own the two display corners
    speed = np.hypot(u,v)
    title = rf'$\mathrm{{Re}} = {re:g}$' + ('' if converged else ' (unconverged)')

    # Keep pressure on the native cell centers and scale by the inertial pressure scale.
    if time_s is not None:
        title += rf', $t = {time_s:g}\,\mathrm{{s}}$'
    for name, values, label in [('pressure',f.p.T/(rho*lid**2),pressure_label),('u',u,r'$u/U_{\mathrm{lid}}$'),
                                ('v',v,r'$v/U_{\mathrm{lid}}$'),('streamlines',speed,magnitude_label),
                                ('vectors',speed,magnitude_label)]:
        fig = Figure(figsize=(6,5),layout='constrained')
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        coords = (x[1:-1],y[1:-1]) if name == 'pressure' else (x,y)
        contour = ax.contourf(*coords,values,levels=40,cmap='viridis')
        fig.colorbar(contour,ax=ax,label=label)
        if name == 'streamlines':
            # Streamplot needs equal spacing across the wall-adjacent intervals.
            from scipy.interpolate import RegularGridInterpolator
            xs, ys = np.meshgrid(np.linspace(0,1,m.nx+2),np.linspace(0,1,m.ny+2))
            us, vs = RegularGridInterpolator((y,x),np.stack((u,v),axis=-1))((ys,xs)).transpose(2,0,1)
            if speed.max() > 0:
                ax.streamplot(xs,ys,us,vs,color='white',density=1.3,linewidth=.65)
        elif name == 'vectors':
            # Subsample the interior so arrows remain legible on fine meshes.
            i = slice(1,-1,max(1,m.nx//24))
            j = slice(1,-1,max(1,m.ny//24))
            ax.quiver(x[i],y[j],u[j,i],v[j,i],color='white',scale=12)
        ax.set(xlabel='$x/L$',ylabel='$y/L$',aspect='equal',title=f'{label if name in ("u","v") else name.capitalize()}   {title}')
        fig.savefig(directory/f'{name}.png',dpi=180)

    # Compare profiles at the physical sample locations with the same lid scaling.
    fig = Figure(figsize=(9,4.5),layout='constrained')
    FigureCanvasAgg(fig)
    rows = []
    for ax, key, coord, (position,velocity) in zip(fig.subplots(1,2),'uv','yx',profiles(m,f,lid)):
        ax.plot(position,velocity/lid,label='Finite volume')
        if reference:
            locations, measured = reference[key].T
            sampled = np.interp(locations,position,velocity/lid)
            ax.scatter(locations,measured,facecolors='none',edgecolors='red',label='Reference')
            rows.extend((key,z,q,r,q-r) for z,q,r in zip(locations,sampled,measured))
        ax.set(xlabel=f'${coord}/L$', ylabel=rf'${key}/U_{{\mathrm{{lid}}}}$',
               title='$x/L = 0.5$' if key=='u' else '$y/L = 0.5$')
        ax.legend()
        ax.grid(alpha=.25)
    fig.suptitle(title)
    fig.savefig(directory/'centerlines.png',dpi=180)
    if rows:
        np.savetxt(directory/'comparison.csv',rows,fmt='%s',delimiter=',',
                   header='component,coordinate,computed,reference,error',comments='')
