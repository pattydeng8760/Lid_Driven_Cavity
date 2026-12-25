import numpy as np
from scipy.sparse import diags


def balance(x, y):
    return np.diff(x, axis=0) + np.diff(y, axis=1)


def gradient(p, m):
    return np.gradient(p, m.dx, m.dy, edge_order=2)


def matrix(x, y):
    """Interior shared face weights to conservative cell matrix."""
    nx, ny = x.shape[0]+1, y.shape[1]+1
    east = np.pad(x, ((0,1),(0,0))).ravel()
    north = np.pad(y, ((0,0),(0,1))).ravel()
    diagonal = east + north + np.roll(east, ny) + np.roll(north, 1)
    return diags([diagonal,-east[:-ny],-north[:-1]], [0,ny,1],
                 shape=(nx*ny,)*2, format='csr') + diags(
                 [-east[:-ny],-north[:-1]], [-ny,-1], shape=(nx*ny,)*2, format='csr')


def wall_terms(m, mu, lid):
    diagonal = np.zeros(m.shape)
    source = np.zeros(m.shape)
    diagonal[[0,-1],:] += 2*mu*m.dy/m.dx
    diagonal[:,[0,-1]] += 2*mu*m.dx/m.dy
    source[:,-1] = 2*mu*m.dx/m.dy*lid
    return diagonal, source


def momentum(m, f, mu, lid):
    x, y = f.fx[1:-1], f.fy[:,1:-1]
    a = matrix(mu*m.dy/m.dx + abs(x)/2, mu*m.dx/m.dy + abs(y)/2)
    wall, source = wall_terms(m, mu, lid)
    a += diags((wall + balance(f.fx,f.fy)/2).ravel())
    for flux, stride in [(x,m.ny),(np.pad(y,((0,0),(0,1))).ravel()[:-1],1)]:
        upper = diags(flux.ravel()/2, stride, shape=a.shape)
        a = a + upper - upper.T
    return a, source
