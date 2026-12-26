import argparse
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from . import LidDrivenCavity


def main(args=None):
    """
    Read the case file and launch the configured cavity calculation.

    Parameters:
    -----------
    args : sequence of CLI strings or None to read sys.argv

    Returns:
    --------
    Fields, final cell values (nx, ny) and x/y fluxes (nx+1, ny), (nx, ny+1)
    """
    # Read the optional TOML path from the command line.
    parser = argparse.ArgumentParser()
    parser.add_argument('case', nargs='?', default='cavity.toml')
    with open(parser.parse_args(args).case, 'rb') as stream:
        return LidDrivenCavity(tomllib.load(stream)).main()


if __name__ == '__main__':
    main()
