"""Sparse CPU solves and optional Metal pressure correction."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from scipy.sparse.linalg import splu


def workers(settings):
    cores = settings.get('cores', 1)
    if type(cores) is not int or cores not in (1, 2):
        raise ValueError('Choose one or two momentum workers')
    if settings.get('device', 'cpu') not in ('cpu', 'gpu'):
        raise ValueError('Choose cpu or gpu')
    return ThreadPoolExecutor(2) if cores == 2 else nullcontext()


def predictor(a, rhs, pool):
    if pool is None:
        return splu(a.tocsc()).solve(rhs)
    # Each worker owns its factorization and sparse buffers.
    tasks = [pool.submit(factor_solve, a.copy(), column) for column in rhs.T]
    return np.column_stack([task.result() for task in tasks])


def factor_solve(a, rhs):
    return splu(a.tocsc()).solve(rhs)


def pressure(a, rhs, device):
    if device == 'cpu':
        return factor_solve(a[1:,1:], rhs[1:])
    from .metal import solve_pressure
    return solve_pressure(a, rhs)[1:]
