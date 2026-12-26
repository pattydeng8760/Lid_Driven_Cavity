import numpy as np
from .operators import balance


def diagnostics(m,f,lid,rho=1.0):
    """
    Compute out-of-plane vorticity and conservative velocity divergence.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    lid : float
        upper wall speed in the positive x direction

    rho : float
        Uniform fluid density [kg/m³].

    Returns:
    --------
    Two arrays (nx, ny), vorticity and divergence in inverse time units.
    """
    # Normal components use conservative fluxes. Tangential components use wall values.
    vx = np.zeros_like(f.fx)
    uy = np.zeros_like(f.fy)
    vx[1:-1] = (f.v[1:]+f.v[:-1])/2
    uy[:,1:-1] = (f.u[:,1:]+f.u[:,:-1])/2
    uy[:,-1] = lid  # Top wall tangential speed
    omega = np.diff(vx,axis=0)/m.dx - np.diff(uy,axis=1)/m.dy
    return omega, balance(f.fx,f.fy)/(rho*m.volume)


def write_vtu(path, m, f, lid, rho=1.0):
    """
    Write the unit square as counterclockwise VTK quadrilaterals.

    Parameters:
    -----------
    path : Path
        destination VTU file
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    lid : float
        upper wall speed in the positive x direction

    rho : float
        Uniform fluid density [kg/m³].

    Returns:
    --------
    None. Writes (nx+1)*(ny+1) nodes and nx*ny cells with four cell fields.
    """
    omega, divergence = diagnostics(m,f,lid,rho)
    # Generate corner coordinates in VTK point order.
    x, y = np.meshgrid(np.linspace(0,1,m.nx+1), np.linspace(0,1,m.ny+1))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    # Connect each lower-left vertex to its three counterclockwise neighbors.
    stride = m.nx+1  # Points per row
    lower = np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
    cells = lower[:,None] + [0,1,stride+1,stride]
    # Transpose cell fields to make x vary fastest in the file.
    velocity = np.column_stack((f.u.T.ravel(), f.v.T.ravel(), np.zeros(f.u.size)))
    with path.open('w') as stream:
        def array(name, data, dtype='Float64'):
            """
            Serialize one scalar or vector array into the open VTU stream.

            Parameters:
            -----------
            name : str
                VTK array label
            data : ndarray (N,) or (N
                components), one row per tuple
            dtype : str
                VTK scalar type

            Returns:
            --------
            None. Writes one ASCII DataArray element.
            """
            components = data.shape[1] if data.ndim == 2 else 1
            stream.write(f'<DataArray type="{dtype}" Name="{name}" NumberOfComponents="{components}" format="ascii">\n')
            np.savetxt(stream,data,fmt='%.17g' if dtype == 'Float64' else '%d')
            stream.write('</DataArray>\n')

        # Write geometry and topology before the cell-centered solution.
        stream.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        stream.write(f'<UnstructuredGrid><Piece NumberOfPoints="{x.size}" NumberOfCells="{lower.size}">\n')
        stream.write('<Points>')
        array('Points',points)
        stream.write('</Points><Cells>')
        array('connectivity',cells.ravel(),'Int64')
        array('offsets',4*np.arange(1,lower.size+1),'Int64')
        array('types',np.full(lower.size,9),'UInt8')
        stream.write('</Cells><CellData Scalars="pressure" Vectors="velocity">')
        # Use the same ordering for vector and scalar quantities.
        array('velocity',velocity)
        array('pressure',f.p.T.ravel())
        array('vorticity_z',omega.T.ravel())
        array('divergence',divergence.T.ravel())
        stream.write('</CellData></Piece></UnstructuredGrid></VTKFile>\n')


def profiles(m,f,lid):
    """
    Interpolate the velocity components onto the two cavity centerlines.

    Parameters:
    -----------
    m : Mesh
        unit square with (nx, ny) cells
    f : Fields
        cell u, v, p (nx, ny) and oriented face fluxes (nx+1, ny), (nx, ny+1)
    lid : float
        upper wall speed in the positive x direction

    Returns:
    --------
    (y, u) arrays of length ny+2 and (x, v) arrays of length nx+2 including walls.
    """
    x = (np.arange(m.nx)+0.5)*m.dx
    y = (np.arange(m.ny)+0.5)*m.dy
    # Interpolate across the centerline on even grids and sample directly on odd grids.
    u = [np.interp(.5,x,row) for row in f.u.T]
    v = [np.interp(.5,y,row) for row in f.v]
    return (np.r_[0,y,1],np.r_[0,u,lid]), (np.r_[0,x,1],np.r_[0,v,0])
