"""Mixed precision CG on the mean-free pressure subspace."""
import numpy as np
import mlx.core as mx


@mx.compile
def cg_step(weights, neighbors, residual, direction, norm):
    product = mx.sum(weights * direction[neighbors], axis=1)
    step = norm / mx.sum(direction * product)
    residual = residual - step * product
    residual = residual - mx.mean(residual)
    updated = mx.sum(residual * residual)
    return step * direction, residual, residual + updated/norm * direction, updated


def solve_pressure(a, rhs):
    """Pack five-point CSR rows for Metal. Refine against the CPU float64 operator."""
    if not mx.metal.is_available():
        raise RuntimeError('Metal device required')
    a = a.tocsr()
    n = len(rhs)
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
        for _ in range(6):
            error = rhs - a@result
            if np.linalg.norm(error) <= max(1e-15,1e-10*scale):
                return result
            error -= error.mean()
            size = np.linalg.norm(error)
            if size == 0:
                break
            r = mx.array((error/size).astype(np.float32))
            direction = r
            norm = mx.sum(r*r)
            delta = mx.zeros_like(r)
            for i in range(n):
                change, r, direction, norm = cg_step(w, indices, r, direction, norm)
                delta = delta + change
                mx.eval(delta, r, direction, norm)
                if norm.item() < 1e-8:
                    break
            result += size*np.asarray(delta).astype(float)
            result -= result[0]
    raise RuntimeError('Metal pressure residual failed to converge')
