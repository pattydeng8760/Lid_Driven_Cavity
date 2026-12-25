import numpy as np
from scipy.sparse import diags
from . import linear
from .operators import balance, gradient, matrix, momentum


def average(a, axis):
    return (a[:-1]+a[1:])/2 if axis == 0 else (a[:,:-1]+a[:,1:])/2


def correct(m, f, d, alpha, device="cpu"):
    """Use identical pressure mobilities in continuity and face updates."""
    gx, gy = gradient(f.p,m)
    x = average(d,0)*m.dy/m.dx
    y = average(d,1)*m.dx/m.dy
    fx, fy = f.fx[1:-1], f.fy[:,1:-1]
    fx[:] = average(f.u+d*gx,0)*m.dy - x*np.diff(f.p,axis=0)
    fy[:] = average(f.v+d*gy,1)*m.dx - y*np.diff(f.p,axis=1)
    a = matrix(x,y)
    rhs = -balance(f.fx,f.fy).ravel()
    dp = np.zeros_like(f.p)
    dp.ravel()[1:] = linear.pressure(a, rhs, device)
    fx -= x*np.diff(dp,axis=0)
    fy -= y*np.diff(dp,axis=1)
    px, py = gradient(dp,m)
    f.u -= d*px
    f.v -= d*py
    f.p += alpha*dp
    return abs(rhs).max()/m.volume


def equations(m,f,mu,lid):
    a, source = momentum(m,f,mu,lid)
    gx, gy = gradient(f.p,m)
    return a, np.column_stack(((source-m.volume*gx).ravel(),(-m.volume*gy).ravel()))


def solve(m,f,re,lid,settings,record,compute=None):
    compute = compute or {}
    with linear.workers(compute) as pool:
        return iterations(m,f,re,lid,settings,record,pool,compute.get("device","cpu"))


def iterations(m,f,re,lid,settings,record,pool,device):
    alpha = settings['velocity_relaxation']
    beta = settings['pressure_relaxation']
    tol = settings['tolerance']
    if not (re > 0 and lid > 0 and 0 < alpha <= 1 and 0 < beta <= 1 and tol > 0):
        raise ValueError("Check Re, lid speed, relaxation and tolerance")
    mu = lid/re
    a,b = equations(m,f,mu,lid)
    for step in range(1,settings['max_iterations']+1):
        extra = (1/alpha-1)*a.diagonal()
        old = np.column_stack((f.u.ravel(),f.v.ravel()))
        predictor = linear.predictor(a+diags(extra), b+extra[:,None]*old, pool)
        f.u[:], f.v[:] = predictor.T.reshape(2,*m.shape)
        defect = correct(m,f,alpha*m.volume/a.diagonal().reshape(m.shape),beta,device)
        a,b = equations(m,f,mu,lid)
        velocity = np.column_stack((f.u.ravel(),f.v.ravel()))
        residual = abs(a@velocity-b).max(axis=0)/(m.volume*lid**2)
        metrics = [*residual,defect/lid,abs(balance(f.fx,f.fy)).max()/m.volume/lid]
        if not np.isfinite(metrics).all():
            raise FloatingPointError(step)
        record(step,*metrics)
        if max(metrics) < tol:
            return
    raise RuntimeError("SIMPLE iteration limit")
