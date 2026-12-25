import numpy as np
from scipy.sparse import diags


def balance(x, y):
    """
    Sum outward flows over each control volume.

    Parameters:
    -----------
    x : ndarray
        shape (nx+1, ny), flow toward positive x
    y : ndarray
        shape (nx, ny+1), flow toward positive y

    Returns:
    --------
    ndarray, shape (nx, ny), integrated imbalance per unit depth.
    """
    return np.diff(x, axis=0) + np.diff(y, axis=1)


def gradient(p, m):
    """
    Compute the pressure gradient at cell centers.

    Parameters:
    -----------
    p : ndarray
        shape (nx, ny), pressure or pressure increment
    m : Mesh
        unit square with (nx, ny) cells

    Returns:
    --------
    Two arrays of shape (nx, ny), dp/dx and dp/dy respectively.
    """
    return np.gradient(p, m.dx, m.dy, edge_order=2)


def matrix(x, y):
    """
    Assemble a conservative operator from shared internal face coefficients.

    Parameters:
    -----------
    x : ndarray
        shape (nx-1, ny), x-normal coefficients
    y : ndarray
        shape (nx, ny-1), y-normal coefficients

    Returns:
    --------
    Sparse matrix (nx*ny, nx*ny) with zero row sums.
    """
    nx, ny = x.shape[0]+1, y.shape[1]+1
    # Pad exterior coefficients before flattening in C order.
    east = np.pad(x, ((0,1),(0,0))).ravel()
    north = np.pad(y, ((0,0),(0,1))).ravel()
    # Collect all four face contributions on the diagonal.
    diagonal = east + north + np.roll(east, ny) + np.roll(north, 1)
    return diags([diagonal,-east[:-ny],-north[:-1]], [0,ny,1],
                 shape=(nx*ny,)*2, format='csr') + diags(
                 [-east[:-ny],-north[:-1]], [-ny,-1], shape=(nx*ny,)*2, format='csr')


def wall_terms(m, mu, lid):
    """
    Integrate no-slip diffusion over the four walls.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    mu : float
        dynamic viscosity for unit density
    lid : float
        upper wall speed in the positive x direction

    Returns:
    --------
    Two arrays (nx, ny), diagonal increment and horizontal lid forcing.
    """
    diagonal = np.zeros(m.shape)
    source = np.zeros(m.shape)
    # Accumulate both adjoining wall terms at the corners.
    diagonal[[0,-1],:] += 2*mu*m.dy/m.dx
    diagonal[:,[0,-1]] += 2*mu*m.dx/m.dy
    source[:,-1] = 2*mu*m.dx/m.dy*lid
    return diagonal, source


def momentum(m, f, mu, lid, scheme="upwind"):
    """
    Assemble frozen convection and diffusion for both velocity components.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    mu : float
        dynamic viscosity for unit density
    lid : float
        upper wall speed in the positive x direction
    scheme : str
        upwind or central

    Returns:
    --------
    Sparse matrix (nx*ny, nx*ny) and lid source (nx, ny).
    """
    x, y = f.fx[1:-1], f.fy[:,1:-1]
    # Upwind adds half the absolute face flux to the centered diffusion stencil.
    if scheme == "central":
        x_diffusion = np.full_like(x,mu*m.dy/m.dx)
        y_diffusion = np.full_like(y,mu*m.dx/m.dy)
        a = matrix(x_diffusion,y_diffusion)
    elif scheme == "upwind":
        a = matrix(mu*m.dy/m.dx + abs(x)/2, mu*m.dx/m.dy + abs(y)/2)
    else:
        raise ValueError("Choose upwind or central")
    wall, source = wall_terms(m, mu, lid)
    a += diags((wall + balance(f.fx,f.fy)/2).ravel())
    # Insert the antisymmetric part of the oriented convective transport.
    for flux, stride in [(x,m.ny),(np.pad(y,((0,0),(0,1))).ravel()[:-1],1)]:
        upper = diags(flux.ravel()/2, stride, shape=a.shape)
        a = a + upper - upper.T
    return a, source
