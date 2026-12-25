"""Unit square, unit density. Cell arrays use [i,j] increasing right and up."""
from dataclasses import dataclass
import numpy as np



@dataclass
class Mesh:
    nx: int
    ny: int

    def __post_init__(self):
        if min(self.nx, self.ny) < 3:
            raise ValueError("Need at least three cells per direction")
        self.dx, self.dy = 1/self.nx, 1/self.ny
        self.volume = self.dx*self.dy
        self.shape = (self.nx, self.ny)


class Fields:
    def __init__(self, mesh):
        self.u, self.v, self.p = np.zeros((3, *mesh.shape))
        self.fx = np.zeros((mesh.nx+1, mesh.ny))
        self.fy = np.zeros((mesh.nx, mesh.ny+1))


