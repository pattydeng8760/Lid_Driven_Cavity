"""Mixed precision CG on the mean-free pressure subspace."""
import numpy as np
import mlx.core as mx


@mx.compile
def cg_step(weights, neighbors, residual, direction, norm):
    """
    Advance conjugate gradients while removing the constant pressure mode.

    Parameters:
    -----------
    weights : MLX float32 (N
        5), stencil entries
    neighbors : MLX int32 (N
        5), column indices
    residual
        direction : MLX float32 (N,) each
    norm : MLX scalar
        squared residual norm

    Returns:
    --------
    Solution increment, residual and direction (N,) each, then the updated squared norm (scalar).
    """
    # Apply the pressure stencil and advance along the conjugate direction.
    product = mx.sum(weights * direction[neighbors], axis=1)
    step = norm / mx.sum(direction * product)
    # Normalize the largest integrated defects by the cell volume and lid scales.
    residual = residual - step * product
    # Normalize the largest integrated defects by the cell volume and lid scales.
    residual = residual - mx.mean(residual)
    updated = mx.sum(residual * residual)
    return step * direction, residual, residual + updated/norm * direction, updated


def solve_pressure(a, rhs):
    """
    Refine GPU pressure corrections using a double-precision CPU residual.

    Parameters:
    -----------
    a : sparse matrix
        shape (N, N), N = nx*ny cells
    rhs : ndarray
        shape (N,), compatible pressure source with zero sum

    Returns:
    --------
    float64 ndarray (N,), pressure correction including the pinned cell.
    """
    if not mx.metal.is_available():
        raise RuntimeError('Metal device required')
    a = a.tocsr()
    n = len(rhs)
    # Convert variable-length CSR rows to five fixed slots per GPU cell.
    rows = np.repeat(np.arange(n), np.diff(a.indptr))
    slots = np.arange(a.nnz) - a.indptr[rows]
    weights = np.zeros((n,5), dtype=np.float32)
    neighbors = np.zeros((n,5), dtype=np.int32)
    weights[rows,slots] = a.data
    neighbors[rows,slots] = a.indices
    result = np.zeros(n)
    scale = np.linalg.norm(rhs)
    with mx.stream(mx.gpu):
        w, indices = mx.array(weights), mx.array(neighbors)
        # Recompute the true residual in float64 before each refinement pass.
        for _ in range(6):
            error = rhs - a@result
            if np.linalg.norm(error) <= max(1e-15,1e-10*scale):
                return result
            # Project out the constant mode and scale the residual for float32 CG.
            error -= error.mean()
            size = np.linalg.norm(error)
            if size == 0:
                break
            r = mx.array((error/size).astype(np.float32))
            direction = r
            norm = mx.sum(r*r)  # Squared L2 norm
            delta = mx.zeros_like(r)
            # Accumulate the normalized pressure increment on Metal.
            for i in range(n):
                change, r, direction, norm = cg_step(w, indices, r, direction, norm)
                delta = delta + change
                mx.eval(delta, r, direction, norm)
                if norm.item() < 1e-8:
                    break
            # Restore the original scale and pin the first pressure value.
            result += size*np.asarray(delta).astype(float)
            result -= result[0]  # Pressure gauge
    raise RuntimeError('Metal pressure residual failed to converge')
