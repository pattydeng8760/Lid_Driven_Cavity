from cavity_core import LidDrivenCavity
from cavity_core.__main__ import main


def run(case):
    """
    Run a cavity case directly from Python.

    Parameters:
    -----------
    case : dict
        one parsed TOML case

    Returns:
    --------
    Fields, final cell values (nx, ny) and x/y fluxes (nx+1, ny), (nx, ny+1)
    """
    return LidDrivenCavity(case).main()


if __name__ == '__main__':
    main()
