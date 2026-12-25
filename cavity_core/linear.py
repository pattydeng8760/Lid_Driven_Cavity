"""Sparse CPU solves and optional Metal pressure correction."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from scipy.sparse.linalg import splu


def workers(settings):
    """
    Select the execution context for momentum factorization.

    Parameters:
    -----------
    settings : dict
        CPU worker count and pressure device

    Returns:
    --------
    Context manager yielding a two-worker pool or None.
    """
    cores = settings.get('cores', 1)
    if type(cores) is not int or cores not in (1, 2):
        raise ValueError('Choose one or two momentum workers')
    if settings.get('device', 'cpu') not in ('cpu', 'gpu'):
        raise ValueError('Choose cpu or gpu')
    return ThreadPoolExecutor(2) if cores == 2 else nullcontext()


def predictor(a, rhs, pool):
    """
    Solve the two relaxed momentum equations by sparse LU.

    Parameters:
    -----------
    a : sparse matrix
        shape (N, N), N = nx*ny cells
    rhs : ndarray (N
        2), integrated x and y sources
    pool : ThreadPoolExecutor or None
        two LU workers or a shared factorization

    Returns:
    --------
    ndarray (N, 2), predicted u and v.
    """
    # Reuse one LU factorization for both velocity sources in serial.
    if pool is None:
        return splu(a.tocsc()).solve(rhs)
    # Each worker owns its factorization and sparse buffers.
    tasks = [pool.submit(factor_solve, a.copy(), column) for column in rhs.T]
    return np.column_stack([task.result() for task in tasks])


def factor_solve(a, rhs):
    """
    Factor a sparse system and solve one right-hand side.

    Parameters:
    -----------
    a : sparse matrix
        shape (N, N), N = nx*ny cells
    rhs : ndarray (N,)
        source vector

    Returns:
    --------
    ndarray (N,), solution in cell order.
    """
    return splu(a.tocsc()).solve(rhs)


def pressure(a, rhs, device):
    """
    Solve for the pressure increment with the first cell fixed to zero.

    Parameters:
    -----------
    a : sparse matrix
        shape (N, N), N = nx*ny cells
    rhs : ndarray
        shape (N,), compatible pressure source with zero sum
    device : str
        cpu or gpu

    Returns:
    --------
    ndarray (N-1,), pressure increments excluding the reference cell.
    """
    # Eliminate the reference pressure row and column for direct LU.
    if device == 'cpu':
        return factor_solve(a[1:,1:], rhs[1:])
    from .metal import solve_pressure
    return solve_pressure(a, rhs)[1:]


def stencil_predictor(a, rhs, old, ny, cores):
    """
    Solve both momentum components with the native OpenMP stencil.

    Parameters:
    -----------
    a : sparse matrix
        shape (N, N), N = nx*ny cells
    rhs : ndarray (N
        2), relaxed sources
    old : ndarray (N
        2), initial u and v
    ny : int
        flattened stride between x neighbors
    cores : int
        requested OpenMP team size

    Returns:
    --------
    Contiguous float64 array (N, 2) of predicted velocities.
    """
    import ctypes
    from pathlib import Path
    # Bind the C interface and constrain the NumPy buffer layout.
    kernel = ctypes.CDLL(str(Path(__file__).with_name('stencil.so'))).momentum_solve
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    kernel.argtypes = [ctypes.c_int]*3 + [array]*3 + [ctypes.c_double]
    n = a.shape[0]
    # Pack P, W, E, S and N blocks with zero padding at missing neighbors.
    coefficients = np.zeros((5,n))
    for row, offset in enumerate([0,-ny,ny,-1,1]):
        coefficients[row,max(0,-offset):n-max(0,offset)] = a.diagonal(offset)
    x = old.copy(order='C')  # Preserve the previous iterate
    # BiCGSTAB uses relative L2 norms. A localized defect can still exceed
    # the independent maximum cell residual, especially on a large mesh.
    source = np.ascontiguousarray(rhs)
    limit = 1e-10*abs(rhs).max()
    for attempt, tolerance in enumerate((1e-11, 1e-13, 1e-14)):
        status = kernel(n,ny,cores,coefficients,source,x,tolerance)
        error = abs(a@x-rhs).max()
        if status and np.isfinite(error) and error <= limit:
            return x

        # Restart with a fresh residual. Discard a broken recurrence.
        if not np.isfinite(error):
            x[:] = old
    raise RuntimeError(f'OpenMP momentum failed after {attempt+1} attempts at {cores} threads '
                       f'(status={status}, max residual={error:.6e}, limit={limit:.6e})')
