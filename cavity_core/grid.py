"""Unit square, mass flows per unit depth. Cell arrays use [i,j] increasing right and up."""
from dataclasses import dataclass
import numpy as np



@dataclass
class Mesh:
    nx: int
    ny: int

    def __post_init__(self):
        """
        Calculate uniform spacings and cell volume per unit depth.

        Parameters:
        -----------
        self.nx
            self.ny : int, cell counts in x and y

        Returns:
        --------
        None. Sets scalar dx, dy, volume and the (nx, ny) shape tuple.
        """
        if min(self.nx, self.ny) < 3:
            raise ValueError("Need at least three cells per direction")
        self.dx, self.dy = 1/self.nx, 1/self.ny
        self.volume = self.dx*self.dy  # Unit depth
        self.shape = (self.nx, self.ny)


class Fields:
    def __init__(self, mesh):
        """
        Allocate collocated fields and signed face flows at rest.

        Parameters:
        -----------
        mesh : Mesh
            shape (nx, ny)

        Returns:
        --------
        None. Allocates u, v, p (nx, ny), fx (nx+1, ny) and fy (nx, ny+1).
        """
        self.u, self.v, self.p = np.zeros((3, *mesh.shape))  # Cell-centered fields
        # Store each internal face once so opposite cell contributions cancel.
        self.fx = np.zeros((mesh.nx+1, mesh.ny))
        self.fy = np.zeros((mesh.nx, mesh.ny+1))


