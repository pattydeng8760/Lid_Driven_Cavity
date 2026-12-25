import numpy as np
from .operators import balance


def diagnostics(m,f,lid):
    # Normal components use conservative fluxes. Tangential components use wall values.
    vx = np.zeros_like(f.fx)
    uy = np.zeros_like(f.fy)
    vx[1:-1] = (f.v[1:]+f.v[:-1])/2
    uy[:,1:-1] = (f.u[:,1:]+f.u[:,:-1])/2
    uy[:,-1] = lid
    omega = np.diff(vx,axis=0)/m.dx - np.diff(uy,axis=1)/m.dy
    return omega, balance(f.fx,f.fy)/m.volume


def write_vtu(path, m, f, lid):
    """VTK XML quadrilaterals with x varying fastest and counterclockwise nodes."""
    omega, divergence = diagnostics(m,f,lid)
    x, y = np.meshgrid(np.linspace(0,1,m.nx+1), np.linspace(0,1,m.ny+1))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    stride = m.nx+1
    lower = np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
    cells = lower[:,None] + [0,1,stride+1,stride]
    velocity = np.column_stack((f.u.T.ravel(), f.v.T.ravel(), np.zeros(f.u.size)))
    with path.open('w') as stream:
        def array(name, data, dtype='Float64'):
            components = data.shape[1] if data.ndim == 2 else 1
            stream.write(f'<DataArray type="{dtype}" Name="{name}" NumberOfComponents="{components}" format="ascii">\n')
            np.savetxt(stream,data,fmt='%.17g' if dtype == 'Float64' else '%d')
            stream.write('</DataArray>\n')

        stream.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        stream.write(f'<UnstructuredGrid><Piece NumberOfPoints="{x.size}" NumberOfCells="{lower.size}">\n')
        stream.write('<Points>')
        array('Points',points)
        stream.write('</Points><Cells>')
        array('connectivity',cells.ravel(),'Int64')
        array('offsets',4*np.arange(1,lower.size+1),'Int64')
        array('types',np.full(lower.size,9),'UInt8')
        stream.write('</Cells><CellData Scalars="pressure" Vectors="velocity">')
        array('velocity',velocity)
        array('pressure',f.p.T.ravel())
        array('vorticity_z',omega.T.ravel())
        array('divergence',divergence.T.ravel())
        stream.write('</CellData></Piece></UnstructuredGrid></VTKFile>\n')


def profiles(m,f,lid):
    x = (np.arange(m.nx)+0.5)*m.dx
    y = (np.arange(m.ny)+0.5)*m.dy
    u = [np.interp(.5,x,row) for row in f.u.T]
    v = [np.interp(.5,y,row) for row in f.v]
    return (np.r_[0,y,1],np.r_[0,u,lid]), (np.r_[0,x,1],np.r_[0,v,0])
