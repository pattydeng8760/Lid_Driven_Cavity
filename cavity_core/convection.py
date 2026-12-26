"""Interior face reconstruction on a uniform Cartesian mesh."""
import numpy as np


def linear_upwind(a, b):
    """
    Extrapolate the centered gradient of the upstream cell by half a cell.
    With a = q_U - q_UU and b = q_D - q_U, the face value is q_U + (a+b)/4.

    Parameters:
    -----------
    a, b : ndarray, each (nx-1, ny) or (nx, ny-1)
        Upstream and downstream differences ordered along the flow.

    Returns:
    --------
    ndarray, same face shape as a, increment above q_U.
    """
    return (a+b)/4  # Half a centered slope


def muscl(a, b):
    """
    Reconstruct a piecewise linear upstream state using the Van Leer slope.
    For like-signed differences the slope is 2ab/(a+b). At a reversal it vanishes.

    Parameters:
    -----------
    a, b : ndarray, each (nx-1, ny) or (nx, ny-1)
        Successive upstream and downstream increments along the flow.

    Returns:
    --------
    ndarray, same face shape, half the limited slope.
    """
    # Avoid forming a slope ratio on a constant plateau.
    return np.divide(a*b, a+b, out=np.zeros_like(a), where=a*b > 0)


def quick(a, b):
    """
    Evaluate the quadratic through three equally spaced cell-center samples.
    The face weights (-1, 6, 3)/8 on (UU, U, D) give q_f - q_U = (a+3b)/8.

    Parameters:
    -----------
    a, b : ndarray, each (nx-1, ny) or (nx, ny-1)
        q_U - q_UU and q_D - q_U in flow order.

    Returns:
    --------
    ndarray, same face shape, quadratic correction to upwind.
    """
    return (a+3*b)/8


def limited_quick(a, b):
    """
    Bound the QUICK increment by the adjacent states and upstream slope.
    For ab > 0 use sign(b) min(|QUICK - q_U|, |a|, |b|), otherwise zero.

    Parameters:
    -----------
    a, b : ndarray, each (nx-1, ny) or (nx, ny-1)
        Oriented differences across the three-cell stencil.

    Returns:
    --------
    ndarray, same face shape, limited quadratic increment.
    """
    # Clip the interpolated value before multiplying by the signed flow.
    bound = np.minimum(abs(a),abs(b))
    return np.where(a*b > 0, np.clip(quick(a,b),-bound,bound), 0.0)


def tvd(a, b):
    """
    Apply the Superbee flux limiter in ratio-free form.
    For r = a/b use phi = max(0,min(2r,1),min(r,2)) and increment b*phi/2.

    Parameters:
    -----------
    a, b : ndarray, each (nx-1, ny) or (nx, ny-1)
        Successive velocity differences along the face flow.

    Returns:
    --------
    ndarray, same face shape, signed correction with zero slope at extrema.
    """
    # Evaluate both positive branches using magnitudes to handle negative slopes.
    slope = np.maximum(np.minimum(2*abs(a),abs(b)),np.minimum(abs(a),2*abs(b)))
    return np.where(a*b > 0, np.sign(b)*slope/2, 0.0)


schemes = dict(linear_upwind=linear_upwind, muscl=muscl, quick=quick,
               limited_quick=limited_quick, tvd=tvd)


def face_correction(q, flux, axis, lower, upper, scheme):
    """
    Return one conservative high-order flux increment per shared face.

    Parameters:
    -----------
    q : ndarray (nx, ny)
        Cell-centered transported velocity component.
    flux : ndarray (nx-1, ny) or (nx, ny-1)
        Signed interior mass flow per unit depth in the positive coordinate direction.
    axis : int
        0 for x-normal faces or 1 for y-normal faces.
    lower, upper : float
        Prescribed component values at the two walls along this axis.
    scheme : str
        Reconstruction key in schemes.

    Returns:
    --------
    ndarray with the shape of flux, F times the reconstructed increment.
    """
    # Reflect around the wall value to supply the missing second upstream cell.
    line = np.moveaxis(q,axis,0)
    padded = np.concatenate((2*lower-line[:1],line,2*upper-line[-1:]))
    slopes = np.diff(padded,axis=0)
    positive = np.moveaxis(flux,axis,0) >= 0

    # Reverse the stencil and the difference signs together for negative flow.
    a = np.where(positive,slopes[:-2],-slopes[2:])
    b = np.where(positive,slopes[1:-1],-slopes[1:-1])
    return flux*np.moveaxis(schemes[scheme](a,b),0,axis)
