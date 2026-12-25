"""Geometric pressure V-cycle with Galerkin coarse operators."""
import numpy as np
from scipy.sparse import csr_matrix, kron
from scipy.sparse.linalg import splu


def interpolation(n):
    """
    Map coarse cell values onto fine cell centers.

    Parameters:
    -----------
    n : even int
        number of fine cells along one axis

    Returns:
    --------
    CSR interpolation matrix (n, n/2).
    """
    # Linear interpolation between coarse centers, constant extension at walls.
    position = (np.arange(n)+0.5)/2-0.5  # Fine centers in coarse index units
    left = np.floor(position).astype(int)
    fraction = position-left
    columns = np.clip(np.r_[left,left+1],0,n//2-1)
    return csr_matrix((np.r_[1-fraction,fraction],(np.tile(np.arange(n),2),columns)),
                      shape=(n,n//2))


def solve_pressure(a, rhs, shape):
    """
    Solve the closed-cavity pressure equation using geometric V-cycles.

    Parameters:
    -----------
    a : sparse matrix
        shape (N, N), N = nx*ny cells
    rhs : ndarray
        shape (N,), compatible pressure source with zero sum
    shape : tuple (nx
        ny), fine grid dimensions

    Returns:
    --------
    ndarray (N-1,), pressure increments excluding the reference cell.
    """
    levels = []
    coarse = a
    nx,ny = shape
    # Coarsen both axes together while the fine cells form complete 2 x 2 groups.
    while min(nx,ny) >= 8 and nx%2 == ny%2 == 0:
        prolong = kron(interpolation(nx),interpolation(ny),format='csr')
        restrict = prolong.T.tocsr()
        levels.append((coarse,0.67/coarse.diagonal(),prolong,restrict))
        coarse = (restrict@coarse@prolong).tocsr()
        nx,ny = nx//2,ny//2
    # Factor the reference-constrained coarse equation once per pressure solve.
    lu = splu(coarse[1:,1:].tocsc())

    def cycle(level,b):
        """
        Apply one recursive V-cycle to a residual at the current resolution.

        Parameters:
        -----------
        level : int
            zero on the finest grid
        b : ndarray (N_level,)
            restricted residual

        Returns:
        --------
        ndarray (N_level,), correction shifted to zero at the first cell.
        """
        x = np.zeros_like(b)
        # Solve directly at the bottom of the hierarchy.
        if level == len(levels):
            x[1:] = lu.solve(b[1:])
            return x
        operator, weight, prolong, restrict = levels[level]
        # Smooth the fine-scale error before restriction.
        for _ in range(3):
            x += weight*(b-operator@x)
        # Restrict the remaining defect and interpolate the coarse correction.
        x += prolong@cycle(level+1,restrict@(b-operator@x))
        # Damp interpolation errors after the coarse update.
        for _ in range(3):
            x += weight*(b-operator@x)
        return x-x[0]  # Fix the level reference

    dp = np.zeros_like(rhs)
    tolerance = max(1e-15,1e-10*abs(rhs).max())  # Absolute floor near roundoff
    # Check the original fine-grid equation before another V-cycle.
    # Stop on the maximum fine-grid pressure defect.
    for _ in range(50):
        error = rhs-a@dp
        if abs(error).max() <= tolerance:
            return dp[1:]
        dp += cycle(0,error-error.mean())
    raise RuntimeError('Pressure V-cycles failed to converge')
